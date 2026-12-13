"""Tyre energy proxy and lift sensitivity per corner (milestone M4).

Energy proxy
------------
A tyre that transmits force without sliding dissipates no energy. What heats
and wears the tread is the *sliding* power:

    P = |Fy| * v * tan(alpha) + |Fx| * v * |kappa|

so the energy per metre driven is ``|Fy| tan(alpha) + |Fx| |kappa|`` [J/m].

The QSS solver gives forces but no slip, so slip is estimated from force with
the inverse of a simplified Magic Formula. For a pure-slip curve

    F = D sin(C atan(B s)),   D = mu(Fz) Fz,   B s_peak = tan(pi / (2 C)),

the slip for a utilisation u = F / D (0..1) is closed-form:

    s / s_peak = tan(asin(u) / C) / tan(pi / (2 C)).

The slip grows slowly at low utilisation and steeply near the peak. That is
the point of the proxy: a few km/h less at the limit saves a lot more energy
than the same lift in a corner taken at 80 %.

Combined slip uses the friction-ellipse utilisation rho = hypot(ux, uy) of
each axle. The slip magnitude comes from rho and is split between alpha and
kappa in proportion to uy and ux (similarity method). Within an axle both
tyres work at the same utilisation (so the same slip) and share the force in
proportion to their grip; the outer tyre does more work.

Forces per axle at every point of a simulated lap:

* lateral, from yaw-moment balance: Fy_front = m ay * (weight on front);
* longitudinal: the tyre force the lap needs, m ax + drag + rolling + m g grade.
  Under traction it is all on the rear axle; under braking it is split in
  proportion to the axles' longitudinal grip (ideal brake balance, as in the solver).

It is a proxy, not a wear model: it ignores temperature, compound, track
abrasiveness and the transient slip of a real car. Use it to *rank* corners
and setups, not as an absolute number.

Lift sensitivity
----------------
For each corner the solver re-runs the lap with the speed capped ``dv`` km/h
below the baseline over the arc of the corner (where the curvature is at
least 60 % of its peak): the driver takes the whole corner dv slower. Braking, the corner and the exit all
adapt, and so does the energy of the whole lap. The ERS cut-off speed is
fixed to the baseline's, so the comparison does not include ERS
re-optimisation. Ranking metric: tyre energy saved per tenth of a second lost.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .analysis import find_corners
from .car import G, Car
from .qss import LapResult, simulate_lap
from .track import Track
from .tyre import mu_at_load
from .vehicle import aero_forces, axle_capacities, axle_loads, lateral_load_transfer

WHEELS = ("FL", "FR", "RL", "RR")


def slip_from_utilisation(u, shape_c: float) -> np.ndarray:
    """Normalised slip s/s_peak (0..1) for a force utilisation u = F/D (0..1),
    inverse of the pure-slip Magic Formula with E = 0."""
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    return np.tan(np.arcsin(u) / shape_c) / np.tan(np.pi / (2 * shape_c))


def utilisation_from_slip(s_norm, shape_c: float) -> np.ndarray:
    """Forward Magic Formula: F/D for a normalised slip s/s_peak."""
    s = np.asarray(s_norm, dtype=float)
    return np.sin(shape_c * np.arctan(s * np.tan(np.pi / (2 * shape_c))))


@dataclass
class TyreEnergy:
    s: np.ndarray
    ds: np.ndarray
    energy_per_m: np.ndarray  # (4, n) J/m, rows FL, FR, RL, RR
    utilisation: np.ndarray  # (2, n) combined utilisation front, rear (0..1)
    slip_angle_deg: np.ndarray  # (2, n) front, rear
    slip_ratio: np.ndarray  # (2, n) front, rear

    @property
    def per_wheel_kj(self) -> dict[str, float]:
        return {w: float(np.sum(e * self.ds) / 1e3) for w, e in zip(WHEELS, self.energy_per_m)}

    @property
    def front_per_m(self) -> np.ndarray:
        return self.energy_per_m[0] + self.energy_per_m[1]

    @property
    def rear_per_m(self) -> np.ndarray:
        return self.energy_per_m[2] + self.energy_per_m[3]

    @property
    def total_per_m(self) -> np.ndarray:
        return self.energy_per_m.sum(axis=0)

    def axle_kj(self) -> dict[str, float]:
        return {"front": float(np.sum(self.front_per_m * self.ds) / 1e3),
                "rear": float(np.sum(self.rear_per_m * self.ds) / 1e3)}

    @property
    def total_kj(self) -> float:
        return float(np.sum(self.total_per_m * self.ds) / 1e3)


def tyre_energy(car: Car, result: LapResult) -> TyreEnergy:
    """Sliding-energy proxy per wheel along a simulated lap."""
    v, ax, ay = result.v, result.ax, result.ay
    ex = result.extras
    drs = ex.get("drs", np.zeros(len(v), bool))
    grade = ex.get("grade", np.zeros(len(v)))
    ds = ex.get("ds", np.r_[np.diff(result.s), np.median(np.diff(result.s))])
    m = car.m
    wdf = car.mass.weight_dist_front
    t = car.tyre

    # Forces the lap needs from each axle.
    fy_f = np.abs(m * ay * wdf)
    fy_r = np.abs(m * ay * (1 - wdf))
    _, drag = aero_forces(car, v, drs)
    fz_f, fz_r = axle_loads(car, v, ax, drs)
    fx_total = m * ax + drag + t.rolling_resistance * (fz_f + fz_r) + m * G * grade
    cy_f, cy_r, cx_f, cx_r = axle_capacities(car, v, ax, ay, drs)
    brake_share_f = cx_f / np.maximum(cx_f + cx_r, 1e-9)
    fx_f = np.where(fx_total < 0, -fx_total * brake_share_f, 0.0)
    fx_r = np.where(fx_total < 0, -fx_total * (1 - brake_share_f), fx_total)

    a_peak = np.radians(t.peak_slip_angle_deg)
    k_peak = t.peak_slip_ratio
    d_f, d_r = lateral_load_transfer(car, ay)

    rows, util, alphas, kappas = [], [], [], []
    for fy, fx, cy, cx, fz, dfz in ((fy_f, fx_f, cy_f, cx_f, fz_f, d_f),
                                    (fy_r, fx_r, cy_r, cx_r, fz_r, d_r)):
        uy = fy / np.maximum(cy, 1e-9)
        ux = fx / np.maximum(cx, 1e-9)
        rho = np.hypot(ux, uy)
        rho_c = np.clip(rho, 1e-12, 1.0)
        alpha = slip_from_utilisation(rho_c, t.shape_y) * a_peak * (uy / np.maximum(rho, 1e-12))
        kappa = slip_from_utilisation(rho_c, t.shape_x) * k_peak * (ux / np.maximum(rho, 1e-12))
        e_axle = fy * np.tan(alpha) + fx * kappa  # J/m
        # Share between the two tyres of the axle in proportion to their grip.
        outer = np.minimum(fz / 2 + dfz, fz)
        inner = fz - outer
        cap_o = mu_at_load(t.mu_y, outer, t) * outer
        cap_i = mu_at_load(t.mu_y, inner, t) * inner
        share_o = cap_o / np.maximum(cap_o + cap_i, 1e-9)
        left_turn = ay > 0  # outer tyre is on the right
        e_left = np.where(left_turn, 1 - share_o, share_o) * e_axle
        e_right = e_axle - e_left
        rows += [e_left, e_right]
        util.append(np.minimum(rho, 1.0))
        alphas.append(np.degrees(alpha))
        kappas.append(kappa)
    return TyreEnergy(s=result.s, ds=np.asarray(ds, dtype=float), energy_per_m=np.array(rows),
                      utilisation=np.array(util), slip_angle_deg=np.array(alphas),
                      slip_ratio=np.array(kappas))


# ------------------------------------------------------------------ corners

def corner_segments(result: LapResult, prominence_kph: float = 8.0):
    """Corners (lapsim.analysis.find_corners) and the stretch of track each
    one owns: from the midpoint with the previous corner to the midpoint with
    the next. Returns list of (corner, start_index, end_index)."""
    kappa = result.extras.get("kappa", result.ay / np.maximum(result.v**2, 1e-6))
    corners = find_corners(result, kappa, prominence_kph)
    if not corners:
        return []
    n = len(result.s)
    idx = [c.index for c in corners]
    ends = [((a + b) // 2) % n for a, b in zip(idx, idx[1:] + [idx[0] + n])]
    starts = [ends[-1]] + ends[:-1]
    return list(zip(corners, starts, ends))


def _sum_over(values: np.ndarray, ds: np.ndarray, i0: int, i1: int) -> float:
    if i1 > i0:
        return float(np.sum(values[i0:i1] * ds[i0:i1]))
    return float(np.sum(values[i0:] * ds[i0:]) + np.sum(values[:i1] * ds[:i1]))


def energy_by_corner(result: LapResult, energy: TyreEnergy, prominence_kph: float = 8.0):
    """Tyre energy per corner segment and axle [kJ] (segments cover the lap)."""
    rows = []
    for c, i0, i1 in corner_segments(result, prominence_kph):
        f = _sum_over(energy.front_per_m, energy.ds, i0, i1) / 1e3
        r = _sum_over(energy.rear_per_m, energy.ds, i0, i1) / 1e3
        rows.append({"corner": f"C{c.number}", "s_m": round(c.s), "v_min_kph": round(c.v_min_kph, 1),
                     "front_kj": f, "rear_kj": r, "total_kj": f + r,
                     "peak_util_front": float(energy.utilisation[0][c.index]),
                     "peak_util_rear": float(energy.utilisation[1][c.index])})
    return rows


def corner_arc(result: LapResult, apex_index: int, threshold: float = 0.6,
               search_m: float = 50.0) -> np.ndarray:
    """Indices of the corner's arc: contiguous points around the curvature
    peak near the apex where |curvature| >= threshold x peak."""
    kappa = np.abs(result.extras.get("kappa", result.ay / np.maximum(result.v**2, 1e-6)))
    n = len(kappa)
    ds = float(np.median(np.diff(result.s)))
    w = int(search_m / ds)
    window = np.arange(apex_index - w, apex_index + w + 1) % n
    peak = int(window[np.argmax(kappa[window])])
    level = threshold * kappa[peak]
    lo = peak
    while kappa[(lo - 1) % n] >= level and (peak - lo) < n // 4:
        lo -= 1
    hi = peak
    while kappa[(hi + 1) % n] >= level and (hi - peak) < n // 4:
        hi += 1
    return np.arange(lo, hi + 1) % n


@dataclass
class LiftResult:
    corner: str
    s_m: float
    direction: str
    v_min_kph: float
    dv_kph: float
    dt_s: float  # lap time lost
    de_front_kj: float  # tyre energy saved over the lap (positive = saved)
    de_rear_kj: float
    limiting_axle: str

    @property
    def de_total_kj(self) -> float:
        return self.de_front_kj + self.de_rear_kj

    @property
    def kj_per_tenth(self) -> float:
        """Energy saved per 0.1 s lost (higher = better place to lift)."""
        return self.de_total_kj / max(self.dt_s / 0.1, 1e-6)

    def per_tenth(self, axle: str) -> float:
        de = {"front": self.de_front_kj, "rear": self.de_rear_kj}.get(axle, self.de_total_kj)
        return de / max(self.dt_s / 0.1, 1e-6)


def lift_sensitivity(car: Car, track: Track, dv_kph: float = 5.0, ers: bool = True,
                     prominence_kph: float = 8.0,
                     baseline: LapResult | None = None) -> tuple[list[LiftResult], LapResult]:
    """Time lost and tyre energy saved when the driver lifts dv km/h in each
    corner (one corner at a time). Returns (results sorted by kJ per tenth,
    baseline lap)."""
    base = baseline or simulate_lap(car, track, ers=ers)
    cut = base.extras.get("ers_cut_kph")
    e_base = tyre_energy(car, base).axle_kj()
    out = []
    for c, _, _ in corner_segments(base, prominence_kph):
        arc = corner_arc(base, c.index)
        cap = np.full(len(base.v), np.inf)
        cap[arc] = np.maximum(base.v[arc] - dv_kph / 3.6, 5.0 / 3.6)
        lifted = simulate_lap(car, track, ers=ers, speed_cap=cap, ers_cut_kph=cut)
        e = tyre_energy(car, lifted).axle_kj()
        out.append(LiftResult(corner=f"C{c.number}", s_m=c.s, direction=c.direction,
                              v_min_kph=c.v_min_kph, dv_kph=dv_kph,
                              dt_s=lifted.lap_time - base.lap_time,
                              de_front_kj=e_base["front"] - e["front"],
                              de_rear_kj=e_base["rear"] - e["rear"],
                              limiting_axle=c.limiting_axle))
    out.sort(key=lambda r: r.kj_per_tenth, reverse=True)
    return out, base
