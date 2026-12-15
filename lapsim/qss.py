"""Quasi-steady-state lap simulation.

1. Apex limit: at every point, the highest speed at which both axles can
   produce the lateral force the curvature requires (load-sensitive tyres,
   lateral load transfer split by roll-stiffness distribution, downforce split
   by aero balance or read from the aero map), while the rear axle also holds
   speed against drag.
2. Forward pass (acceleration): full throttle from each point, limited by
   engine + ERS force and by the driven (rear) axle grip left over by the
   friction ellipse, with longitudinal load transfer.
3. Backward pass (braking): from each point backwards, limited by the grip of
   both axles (ideal brake balance) and by the brake system.
4. Speed profile = min(apex limit, forward, backward).

The passes run two laps so the start/finish line joins smoothly (closed lap).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .car import G, Car
from .track import Track
from .vehicle import (DriveMap, aero_forces, axle_capacities, axle_loads, build_drive_map,
                      lateral_demand_per_axle, rolling_resistance)

_LOAD_TRANSFER_ITERATIONS = 3


@dataclass
class LapResult:
    car_name: str
    track_name: str
    s: np.ndarray
    v: np.ndarray  # m/s
    ax: np.ndarray  # m/s^2, segment i -> i+1
    ay: np.ndarray  # m/s^2, signed (positive = left)
    t: np.ndarray  # elapsed time at each point [s]
    lap_time: float
    gear: np.ndarray
    v_apex: np.ndarray  # cornering speed limit
    limiting_axle: np.ndarray  # "front"/"rear" where the corner limit is active
    regime: np.ndarray  # "corner" | "throttle" | "brake"
    ers_energy_mj: float
    ers_budget_mj: float
    extras: dict = field(default_factory=dict)

    @property
    def v_kph(self) -> np.ndarray:
        return self.v * 3.6

    @property
    def ers_over_budget(self) -> bool:
        return self.ers_budget_mj > 0 and self.ers_energy_mj > self.ers_budget_mj + 1e-9


class _Scalar:
    """Plain-float copy of the car physics for the sequential passes (much
    faster than calling numpy on scalars). Mirrors lapsim.vehicle; the tests
    check that both give the same numbers."""

    def __init__(self, car: Car, drive_map: DriveMap, ers_on: bool, ers_cut: float = math.inf):
        a, mp, ty = car.aero, car.mass, car.tyre
        self.m = car.m
        self.h_over_l = mp.cg_height_m / mp.wheelbase_m
        self.wdf = mp.weight_dist_front
        lltd = car.suspension.lltd_front
        self.k_lat_f = lltd * self.m * mp.cg_height_m / mp.track_front_m  # dFz per ay
        self.k_lat_r = (1 - lltd) * self.m * mp.cg_height_m / mp.track_rear_m
        self.q_coef = 0.5 * a.air_density_kgm3
        self.drs_cl = a.drs.cla_factor
        self.drs_cd = a.drs.cda_factor
        if a.ramp is not None:
            self.ramp = True
            self.r_dv = float(a.ramp.v[1] - a.ramp.v[0])
            self.r_n = len(a.ramp.v)
            self.r_czf = a.ramp.czf.tolist()
            self.r_czr = a.ramp.czr.tolist()
            self.r_cx = a.ramp.cx.tolist()
        else:
            self.ramp = False
            self.czf0 = a.cla_m2 * a.balance_front
            self.czr0 = a.cla_m2 * (1 - a.balance_front)
            self.cx0 = a.cda_m2
        self.mux, self.muy = ty.mu_x, ty.mu_y
        self.fz_ref, self.ks, self.mu_min = ty.fz_ref_n, ty.load_sensitivity, ty.mu_min_factor
        self.crr = ty.rolling_resistance
        self.brake_max = car.brakes.max_force_n
        self.eta = car.powertrain.driveline_efficiency
        self.p_ers = car.powertrain.ers.power_kw * 1e3 if ers_on else 0.0
        self.ers_cut = ers_cut  # no deployment above this speed (energy limit)
        self.dm_f = drive_map.f_ice
        self.dm_dv = float(drive_map.v_grid[1] - drive_map.v_grid[0])
        self.dm_n = len(drive_map.v_grid)

    def coeffs(self, v, drs):
        if self.ramp:
            x = v / self.r_dv
            i = int(x)
            if i >= self.r_n - 1:
                czf, czr, cx = self.r_czf[-1], self.r_czr[-1], self.r_cx[-1]
            else:
                w = x - i
                czf = self.r_czf[i] * (1 - w) + self.r_czf[i + 1] * w
                czr = self.r_czr[i] * (1 - w) + self.r_czr[i + 1] * w
                cx = self.r_cx[i] * (1 - w) + self.r_cx[i + 1] * w
        else:
            czf, czr, cx = self.czf0, self.czr0, self.cx0
        if drs:
            czr = (czf + czr) * self.drs_cl - czf
            cx = cx * self.drs_cd
        return czf, czr, cx

    def tyre_force(self, mu_ref, fz):
        if fz <= 0.0:
            return 0.0
        f = 1.0 - self.ks * (fz / self.fz_ref - 1.0)
        if f < self.mu_min:
            f = self.mu_min
        return mu_ref * f * fz

    def cap(self, mu_ref, fz_axle, dfz=0.0):
        if fz_axle <= 0.0:
            return 0.0
        outer = min(0.5 * fz_axle + dfz, fz_axle)
        return self.tyre_force(mu_ref, outer) + self.tyre_force(mu_ref, fz_axle - outer)

    def loads(self, v, ax, drs):
        q = self.q_coef * v * v
        czf, czr, _ = self.coeffs(v, drs)
        tr = self.m * ax * self.h_over_l
        fzf = self.wdf * self.m * G + q * czf - tr
        fzr = (1.0 - self.wdf) * self.m * G + q * czr + tr
        return max(fzf, 0.0), max(fzr, 0.0)

    def drag(self, v, drs):
        return self.q_coef * v * v * self.coeffs(v, drs)[2]

    def ice_force(self, v):
        x = v / self.dm_dv
        i = int(x)
        if i >= self.dm_n - 1:
            return float(self.dm_f[-1])
        w = x - i
        return float(self.dm_f[i] * (1 - w) + self.dm_f[i + 1] * w)

    def ers_force(self, v):
        return self.p_ers / max(v, 1.0) * self.eta

    @staticmethod
    def ellipse(f_used, f_max):
        if f_max <= 1e-9:
            return 0.0
        r = abs(f_used) / f_max
        return math.sqrt(1.0 - r * r) if r < 1.0 else 0.0

    def accel(self, v, kappa, drs, grade=0.0, ers_on=True):
        """Max forward acceleration at speed v on curvature kappa (grade = dz/ds)."""
        ay = v * v * abs(kappa)
        fy = self.m * ay
        dem_r = fy * (1.0 - self.wdf)
        d_f, d_r = self.k_lat_f * ay, self.k_lat_r * ay
        f_power = self.ice_force(v) + (self.ers_force(v) if ers_on else 0.0)
        drag = self.drag(v, drs)
        ax = 0.0
        for _ in range(_LOAD_TRANSFER_ITERATIONS):
            fzf, fzr = self.loads(v, ax, drs)
            grip_r = self.cap(self.mux, fzr, d_r) * self.ellipse(dem_r, self.cap(self.muy, fzr, d_r))
            f_drive = min(f_power, grip_r)
            ax = (f_drive - drag - self.crr * (fzf + fzr)) / self.m - G * grade
        return ax

    def decel(self, v, kappa, drs, grade=0.0):
        """Max deceleration (positive number) at speed v on curvature kappa.
        Uphill (grade > 0) gravity helps the brakes."""
        ay = v * v * abs(kappa)
        fy = self.m * ay
        dem_f, dem_r = fy * self.wdf, fy * (1.0 - self.wdf)
        d_f, d_r = self.k_lat_f * ay, self.k_lat_r * ay
        drag = self.drag(v, drs)
        dec = 0.0
        for _ in range(_LOAD_TRANSFER_ITERATIONS):
            fzf, fzr = self.loads(v, -dec, drs)
            grip = (self.cap(self.mux, fzf, d_f) * self.ellipse(dem_f, self.cap(self.muy, fzf, d_f))
                    + self.cap(self.mux, fzr, d_r) * self.ellipse(dem_r, self.cap(self.muy, fzr, d_r)))
            f_brake = min(grip, self.brake_max)
            dec = (f_brake + drag + self.crr * (fzf + fzr)) / self.m + G * grade
        return dec


def apex_speed_limit(car: Car, kappa: np.ndarray, drs: np.ndarray, v_cap: float,
                     iterations: int = 50, grade: np.ndarray | None = None):
    """Vectorised bisection for the cornering speed limit at every point.

    Front axle: lateral force only. Rear (driven) axle: lateral force plus the
    longitudinal force needed to hold speed against drag and rolling
    resistance, combined with the friction ellipse. Without this term a car at
    the lateral limit could not hold its speed and the profile would saw-tooth.

    Returns (v_limit, limiting_axle) with limiting_axle "front"/"rear", or
    "none" where the car is not grip-limited below v_cap."""
    kappa = np.abs(np.asarray(kappa, dtype=float))
    drs = np.asarray(drs, dtype=bool)
    grade = np.zeros_like(kappa) if grade is None else np.asarray(grade, dtype=float)

    def utilisation(v):
        ay = v**2 * kappa
        cap_yf, cap_yr, _, cap_xr = axle_capacities(car, v, 0.0, ay, drs)
        fzf, fzr = axle_loads(car, v, 0.0, drs)
        dem_f, dem_r = lateral_demand_per_axle(car, v, kappa)
        fx_r = np.abs(aero_forces(car, v, drs)[1] + car.tyre.rolling_resistance * (fzf + fzr)
                      + car.m * G * grade)
        util_f = dem_f / np.maximum(cap_yf, 1e-9)
        util_r = np.hypot(dem_r / np.maximum(cap_yr, 1e-9), fx_r / np.maximum(cap_xr, 1e-9))
        return util_f, util_r

    hi = np.full_like(kappa, v_cap)
    uf, ur = utilisation(hi)
    ok_at_cap = (uf <= 1) & (ur <= 1)
    lo = np.zeros_like(kappa)
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        uf, ur = utilisation(mid)
        ok = (uf <= 1) & (ur <= 1)
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    v_lim = np.where(ok_at_cap, v_cap, lo)

    uf, ur = utilisation(v_lim)
    axle = np.where(uf >= ur, "front", "rear")
    axle = np.where(ok_at_cap, "none", axle)
    return v_lim, axle


def _forward_pass(sc: _Scalar, v_lim, kappa, drs, ds, grade):
    """Full-throttle pass. ERS deploys from each corner exit until the speed
    first reaches sc.ers_cut, then stays off until the next corner (no
    on/off dithering around the cut speed). Returns (speed, ers_on mask)."""
    n = len(v_lim)
    v = np.empty(n)
    ers_state = np.zeros(n, dtype=bool)
    cur = float(v_lim[0])
    ers_on = cur < sc.ers_cut
    for lap in range(2):
        for i in range(n):
            if cur >= sc.ers_cut:
                ers_on = False
            if lap == 1:
                v[i] = cur
                ers_state[i] = ers_on
            j = (i + 1) % n
            ax = sc.accel(cur, kappa[i], drs[i], grade[i], ers_on)
            nxt = math.sqrt(max(cur * cur + 2.0 * ax * ds[i], 0.0))
            lim = float(v_lim[j])
            if nxt >= lim:
                nxt = lim
                ers_on = lim < sc.ers_cut  # corner limit reached: a new exit starts
            cur = nxt
    return v, ers_state


def _backward_pass(sc: _Scalar, v_lim, kappa, drs, ds, grade):
    n = len(v_lim)
    v = np.empty(n)
    cur = float(v_lim[0])
    for lap in range(2):
        for k in range(n):
            i = (n - k) % n  # point we are at
            if lap == 1:
                v[i] = cur
            p = (i - 1) % n  # previous point
            dec = sc.decel(cur, kappa[i], drs[i], grade[i])
            prev = math.sqrt(cur * cur + 2.0 * dec * ds[p])
            cur = min(prev, float(v_lim[p]))
    return v


def simulate_lap(car: Car, track: Track, ers: bool = True, use_drs: bool = True,
                 ers_energy_limit: bool = True, speed_cap: np.ndarray | None = None,
                 ers_cut_kph: float | None = None) -> LapResult:
    """Simulate one closed lap.

    If the car file sets solver.curvature_sigma_m (calibrated together with the
    car, M3), the track curvature is filtered with it first.

    ERS: with ``ers_energy_limit`` the hybrid power is only deployed below a
    cut-off speed chosen so the energy used per lap matches
    ``powertrain.ers.deploy_mj_per_lap`` ("clipping" at the end of the
    straights). Deploying where the car is slowest gives the most time per
    joule, so this is a reasonable qualifying strategy. The cut-off is found
    from an unlimited lap and applied in a second run. ``ers_cut_kph`` fixes it
    instead (used to compare laps without re-optimising the ERS).

    ``speed_cap`` (m/s per track point, inf = no cap) lowers the speed limit,
    e.g. to model the driver lifting in one corner (lapsim.tyre_energy)."""
    sigma = car.curvature_sigma_m
    if sigma > 0 and abs(track.curvature_sigma_m - sigma) > 1e-9:
        track = track.with_curvature_filter(sigma)
    if ers and ers_cut_kph is not None:
        res = _simulate(car, track, ers, use_drs, ers_cut_kph / 3.6, speed_cap)
        res.extras["ers_cut_kph"] = ers_cut_kph
        return res
    res = _simulate(car, track, ers, use_drs, math.inf, speed_cap)
    budget = car.powertrain.ers.deploy_mj_per_lap
    if ers and ers_energy_limit and budget > 0 and res.ers_energy_mj > budget:
        # First guess from the unlimited lap, then secant steps on the cut speed.
        c0, e0 = res.v.max() + 1.0, res.ers_energy_mj
        c1 = _ers_cut_speed(res, budget)
        res = _simulate(car, track, ers, use_drs, c1, speed_cap)
        for _ in range(4):
            e1 = res.ers_energy_mj
            if abs(e1 - budget) <= 0.02 * budget or abs(e1 - e0) < 1e-9:
                break
            c2 = float(np.clip(c1 + (budget - e1) * (c1 - c0) / (e1 - e0), 1.0, c0))
            c0, e0, c1 = c1, e1, c2
            res = _simulate(car, track, ers, use_drs, c1, speed_cap)
        res.extras["ers_cut_kph"] = c1 * 3.6
    return res


def _ers_cut_speed(res: "LapResult", budget_mj: float) -> float:
    """Speed below which deploying the ERS uses exactly the budget, from the
    per-segment ERS energy of an unlimited lap (sorted by speed)."""
    e = res.extras["ers_energy_segments"]
    order = np.argsort(res.v)
    cum = np.cumsum(e[order]) / 1e6
    k = int(np.searchsorted(cum, budget_mj))
    return float(res.v[order][min(k, len(order) - 1)])


def _simulate(car: Car, track: Track, ers: bool, use_drs: bool, ers_cut: float,
              speed_cap: np.ndarray | None = None) -> LapResult:
    dm = build_drive_map(car)
    sc = _Scalar(car, dm, ers_on=ers, ers_cut=ers_cut)
    kappa = np.asarray(track.kappa, dtype=float)
    drs = (np.asarray(track.drs, dtype=bool) if use_drs
           else np.zeros(len(kappa), dtype=bool))
    ds = np.asarray(track.ds, dtype=float)
    grade = np.asarray(track.grade, dtype=float).tolist()
    kappa_l, drs_l, ds_l = kappa.tolist(), drs.tolist(), ds.tolist()

    v_cap = dm.v_max_gearing
    v_lim, axle = apex_speed_limit(car, kappa, drs, v_cap, grade=np.asarray(grade))
    if speed_cap is not None:
        v_lim = np.minimum(v_lim, np.asarray(speed_cap, dtype=float))
    v_fwd, ers_state = _forward_pass(sc, v_lim, kappa_l, drs_l, ds_l, grade)
    v_bwd = _backward_pass(sc, v_lim, kappa_l, drs_l, ds_l, grade)
    v = np.minimum(np.minimum(v_fwd, v_bwd), v_lim)

    v_next = np.roll(v, -1)
    ax = (v_next**2 - v**2) / (2.0 * ds)
    ay = v**2 * kappa
    dt = 2.0 * ds / np.maximum(v + v_next, 1e-6)
    t = np.r_[0.0, np.cumsum(dt)[:-1]]
    lap_time = float(np.sum(dt))

    tol = 1e-6
    regime = np.where(v_bwd < v_fwd - tol, "brake",
                      np.where(v >= v_lim - 1e-3, "corner", "throttle"))
    limiting = np.where(regime == "corner", axle, "")

    # ERS energy actually deployed on throttle segments.
    f_ice = dm.ice_force(v)
    m = car.m
    _, drag = aero_forces(car, v, drs)
    f_needed = m * ax + drag + rolling_resistance(car, v, drs) + m * G * np.asarray(grade)
    eta = car.powertrain.driveline_efficiency
    if ers:
        p_ers = car.powertrain.ers.power_kw * 1e3
        f_ers_avail = np.where(ers_state, p_ers / np.maximum(v, 1.0) * eta, 0.0)
        f_ers_used = np.clip(f_needed - f_ice, 0.0, f_ers_avail)
        f_ers_used = np.where(regime == "throttle", f_ers_used, 0.0)
        e_seg = f_ers_used / eta * ds
        ers_mj = float(np.sum(e_seg) / 1e6)
    else:
        e_seg = np.zeros_like(v)
        ers_mj = 0.0

    return LapResult(
        car_name=car.name, track_name=track.name, s=track.s.copy(), v=v, ax=ax, ay=ay,
        t=t, lap_time=lap_time, gear=dm.best_gear(v), v_apex=v_lim,
        limiting_axle=limiting, regime=regime, ers_energy_mj=ers_mj,
        ers_budget_mj=car.powertrain.ers.deploy_mj_per_lap,
        extras={"v_fwd": v_fwd, "v_bwd": v_bwd, "v_cap": v_cap, "ers_energy_segments": e_seg,
                "grade": np.asarray(grade), "drs": drs, "ds": ds, "kappa": kappa,
                "official_corners": track.official_corners},
    )
