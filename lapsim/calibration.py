"""Calibration of car parameters against real laps (milestone M3).

The free parameters are fitted by non-linear least squares on the speed traces
of several sessions at once, so that one set of numbers has to explain every
circuit (no per-track tuning):

* ``power_scale``  - multiplies the ICE torque curve (straights)
* ``cda_m2``       - drag (straights, top speed)
* ``cla_m2``       - downforce (fast corners)
* ``grip_scale``   - multiplies mu_x and mu_y (slow corners, braking, traction)
* ``curvature_sigma_m`` - track curvature filter (see Track.with_curvature_filter)

Each session runs with its own air density, DRS zones (from telemetry) and
elevation (grade from Z). Residuals are speed differences on the track grid,
each session weighted equally. Identifiability is reported from the Jacobian
at the solution (parameter correlations), and generalisation with
leave-one-out (fit on all sessions but one, predict the one left out).
"""

from __future__ import annotations

import dataclasses as dc
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .car import Car, finalize_car
from .qss import LapResult, simulate_lap
from .reference import ReferenceOnTrack


@dataclass(frozen=True)
class FitParam:
    name: str
    x0: float
    lo: float
    hi: float
    scale: float  # typical size, for the optimiser
    unit: str = ""


ALL_PARAMS = {
    "power_scale": FitParam("power_scale", 1.0, 0.75, 1.25, 0.05, "x"),
    "cda_m2": FitParam("cda_m2", 1.35, 0.8, 2.2, 0.1, "m²"),
    "cla_m2": FitParam("cla_m2", 5.5, 3.0, 12.0, 0.3, "m²"),
    "grip_scale": FitParam("grip_scale", 1.0, 0.75, 1.5, 0.05, "x"),
    "mu_x": FitParam("mu_x", 1.85, 0.8, 2.8, 0.05, ""),
    "mu_y": FitParam("mu_y", 1.90, 1.2, 2.8, 0.05, ""),
    "load_sensitivity": FitParam("load_sensitivity", 0.10, 0.0, 0.30, 0.02, ""),
    "balance_front": FitParam("balance_front", 0.42, 0.35, 0.50, 0.01, ""),
    "curvature_sigma_m": FitParam("curvature_sigma_m", 8.0, 0.0, 40.0, 4.0, "m"),
}
# Power and drag are not separable from speed traces (correlation ~0.95), so
# power stays at its nominal value and drag is fitted. Longitudinal and lateral
# grip are fitted separately (braking/traction vs cornering).
DEFAULT_PARAMS = [ALL_PARAMS[k] for k in
                  ("cda_m2", "cla_m2", "mu_x", "mu_y", "curvature_sigma_m")]


def fit_aligned(car: Car, refs: list[ReferenceOnTrack], params: list[FitParam] = DEFAULT_PARAMS,
                x0: dict[str, float] | None = None, rounds: int = 2, **kw):
    """Fit, re-estimating the along-track shift of each session between rounds.
    Returns (FitResult, aligned refs)."""
    start_car = apply_params(car, x0) if x0 else apply_params(car, {"curvature_sigma_m": 15.0})
    res, aligned, current = None, refs, start_car
    for _ in range(rounds):
        aligned = align_references(current, refs)
        res = fit(car, aligned, params, x0=x0, **kw)
        x0, current = res.values, res.car
    return res, aligned


def apply_params(car: Car, values: dict[str, float]) -> Car:
    """Car with fitted parameters applied (constant-aero cars)."""
    pt, ty, ae = car.powertrain, car.tyre, car.aero
    if "power_scale" in values:
        pt = dc.replace(pt, torque_nm=pt.torque_nm * values["power_scale"])
    if "grip_scale" in values:
        ty = dc.replace(ty, mu_x=ty.mu_x * values["grip_scale"], mu_y=ty.mu_y * values["grip_scale"])
    if "mu_x" in values:
        ty = dc.replace(ty, mu_x=values["mu_x"])
    if "mu_y" in values:
        ty = dc.replace(ty, mu_y=values["mu_y"])
    if "cda_m2" in values:
        ae = dc.replace(ae, cda_m2=values["cda_m2"])
    if "cla_m2" in values:
        ae = dc.replace(ae, cla_m2=values["cla_m2"])
    if "load_sensitivity" in values:
        ty = dc.replace(ty, load_sensitivity=values["load_sensitivity"])
    if "balance_front" in values:
        ae = dc.replace(ae, balance_front=values["balance_front"])
    new = dc.replace(car, powertrain=pt, tyre=ty, aero=ae,
                     curvature_sigma_m=values.get("curvature_sigma_m", car.curvature_sigma_m))
    return finalize_car(new)


def car_for_session(car: Car, ref: ReferenceOnTrack) -> Car:
    rho = ref.session.air_density
    if rho is None:
        return car
    return finalize_car(dc.replace(car, aero=dc.replace(car.aero, air_density_kgm3=rho)))


def track_for_session(ref: ReferenceOnTrack):
    track = dc.replace(ref.track)
    track.drs = ref.drs.copy()
    track.grade = ref.grade.copy()
    return track


def simulate_session(car: Car, ref: ReferenceOnTrack) -> LapResult:
    return simulate_lap(car_for_session(car, ref), track_for_session(ref))


@dataclass
class SessionScore:
    label: str
    lap_time_real: float
    lap_time_sim: float
    rmse_kph: float
    rmse_by_regime: dict[str, float]
    bias_by_regime: dict[str, float]

    @property
    def delta_pct(self) -> float:
        return 100 * (self.lap_time_sim / self.lap_time_real - 1)


def score(car: Car, ref: ReferenceOnTrack) -> tuple[SessionScore, LapResult]:
    res = simulate_session(car, ref)
    err = res.v_kph - ref.v_kph
    reg = ref.regime()
    by = {r: float(np.sqrt(np.mean(err[reg == r] ** 2))) for r in np.unique(reg)}
    bias = {r: float(np.mean(err[reg == r])) for r in np.unique(reg)}
    return SessionScore(ref.session.label, ref.lap_time_s, res.lap_time,
                        float(np.sqrt(np.mean(err**2))), by, bias), res


def estimate_shift(car: Car, ref: ReferenceOnTrack, max_shift_m: float = 30.0) -> float:
    """Along-track shift [m] of the real trace that best matches the simulated
    one (RMSE). Negative = real events happen later than the simulated ones."""
    res = simulate_session(car, ref)
    ds = float(np.mean(ref.track.ds))
    ks = np.arange(-int(max_shift_m / ds), int(max_shift_m / ds) + 1)
    rmse = [np.sqrt(np.mean((res.v_kph - np.roll(ref.v_kph, -k)) ** 2)) for k in ks]
    return float(-ks[int(np.argmin(rmse))] * ds)


def align_references(car: Car, refs: list[ReferenceOnTrack],
                     max_shift_m: float = 30.0) -> list[ReferenceOnTrack]:
    return [r.shifted(estimate_shift(car, r, max_shift_m)) for r in refs]


@dataclass
class FitResult:
    params: list[FitParam]
    values: dict[str, float]
    std: dict[str, float]
    correlation: np.ndarray
    cost: float
    n_evals: int
    car: Car
    sessions: list[str]


def fit(car: Car, refs: list[ReferenceOnTrack], params: list[FitParam] = DEFAULT_PARAMS,
        x0: dict[str, float] | None = None, stride: int = 4, lap_time_weight: float = 10.0,
        verbose: int = 0, max_nfev: int = 60) -> FitResult:
    """Least-squares fit of ``params`` to the speed traces of ``refs``.

    Residuals per session: speed error [km/h] at every ``stride``-th grid point,
    scaled so each session weighs the same, plus ``lap_time_weight`` x lap-time
    error [s] (10 means 0.1 s counts like 1 km/h RMSE)."""
    names = [p.name for p in params]
    start = np.array([(x0 or {}).get(p.name, p.x0) for p in params])
    scale = np.array([p.scale for p in params])
    lo = np.array([p.lo for p in params])
    hi = np.array([p.hi for p in params])
    targets = [r.v_kph[::stride] for r in refs]
    weights = [1.0 / np.sqrt(len(t)) for t in targets]

    def residuals(z):
        values = dict(zip(names, z * scale))
        c = apply_params(car, values)
        out = []
        for ref, tgt, w in zip(refs, targets, weights):
            res = simulate_session(c, ref)
            out.append(w * (res.v_kph[::stride] - tgt))
            out.append([lap_time_weight * (res.lap_time - ref.lap_time_s)])
        return np.concatenate(out)

    sol = least_squares(residuals, start / scale, bounds=(lo / scale, hi / scale),
                        diff_step=0.02, x_scale=1.0, method="trf", verbose=verbose,
                        max_nfev=max_nfev)
    values = dict(zip(names, sol.x * scale))
    # Uncertainty from the Jacobian (Gauss-Newton approximation).
    j = sol.jac * (1.0 / scale)  # d r / d theta
    dof = max(len(sol.fun) - len(names), 1)
    s2 = 2 * sol.cost / dof
    try:
        cov = np.linalg.inv(j.T @ j) * s2
        std = np.sqrt(np.clip(np.diag(cov), 0, None))
        corr = cov / np.outer(std, std)
    except np.linalg.LinAlgError:
        std = np.full(len(names), np.nan)
        corr = np.full((len(names), len(names)), np.nan)
    return FitResult(params=params, values=values, std=dict(zip(names, std)), correlation=corr,
                     cost=float(sol.cost), n_evals=int(sol.nfev), car=apply_params(car, values),
                     sessions=[r.session.label for r in refs])


# ----------------------------------------------------------- drag polar (M5)

@dataclass
class SessionAero:
    """Downforce and drag that best explain one session, with grip fixed."""
    label: str
    track: str
    cla_m2: float
    cda_m2: float
    cla_std: float
    cda_std: float
    correlation: float
    lap_time_real: float
    lap_time_sim: float
    v_max_real: float
    v_max_sim: float
    rmse_kph: float
    shift_m: float


def without_polar(car: Car) -> Car:
    """Same car with ClA and CdA as independent parameters (for fitting them)."""
    return finalize_car(dc.replace(car, aero=dc.replace(car.aero, polar_cda0_m2=None, polar_k=None)))


def fit_session_aero(car: Car, ref: ReferenceOnTrack, track_name: str = "") -> SessionAero:
    """Fit ClA and CdA to one session; grip, power and the curvature filter stay
    as in ``car`` (the calibrated values). The result is the aero level the
    teams ran there, as seen through this model."""
    base = without_polar(car)
    params = [ALL_PARAMS["cla_m2"], ALL_PARAMS["cda_m2"]]
    res, aligned = fit_aligned(base, [ref], params,
                               x0={"cla_m2": base.aero.cla_m2, "cda_m2": base.aero.cda_m2},
                               rounds=2, max_nfev=40)
    sc, lap = score(res.car, aligned[0])
    return SessionAero(label=ref.session.label, track=track_name, cla_m2=res.values["cla_m2"],
                       cda_m2=res.values["cda_m2"], cla_std=res.std["cla_m2"],
                       cda_std=res.std["cda_m2"], correlation=float(res.correlation[0, 1]),
                       lap_time_real=ref.lap_time_s, lap_time_sim=lap.lap_time,
                       v_max_real=float(aligned[0].v_kph.max()), v_max_sim=float(lap.v_kph.max()),
                       rmse_kph=sc.rmse_kph, shift_m=aligned[0].shift_m)


@dataclass
class PolarFit:
    cda0_m2: float
    k: float
    cda0_std: float
    k_std: float
    r2: float
    residuals: np.ndarray
    outliers: list[str]

    def cda(self, cla):
        return self.cda0_m2 + self.k * np.asarray(cla) ** 2

    def marginal_efficiency(self, cla: float) -> float:
        """dClA/dCdA at a given downforce level."""
        return 1.0 / (2 * self.k * cla)


def fit_polar(points: list[SessionAero], outlier_sigma: float = 3.0) -> PolarFit:
    """Robust weighted fit of CdA = CdA0 + k ClA^2 to per-session points.

    Weights from each point's CdA uncertainty; soft-L1 loss so that a session
    whose aero level is distorted by something else (low-grip street circuit,
    wet patches) does not drag the polar."""
    x = np.array([p.cla_m2 for p in points])
    y = np.array([p.cda_m2 for p in points])
    w = 1.0 / np.maximum(np.array([p.cda_std for p in points]), 0.01)

    def resid(z):
        return w * (z[0] + z[1] * x**2 - y)

    sol = least_squares(resid, [0.5, 0.015], loss="soft_l1", f_scale=1.0)
    j = sol.jac
    dof = max(len(x) - 2, 1)
    cov = np.linalg.pinv(j.T @ j) * (2 * sol.cost / dof)
    std = np.sqrt(np.clip(np.diag(cov), 0, None))
    pred = sol.x[0] + sol.x[1] * x**2
    r = y - pred
    r2 = 1 - np.sum(r**2) / np.sum((y - y.mean()) ** 2)
    scale = 1.4826 * np.median(np.abs(r - np.median(r)))
    outliers = [p.label for p, ri in zip(points, r) if abs(ri) > outlier_sigma * max(scale, 1e-6)]
    return PolarFit(cda0_m2=float(sol.x[0]), k=float(sol.x[1]), cda0_std=float(std[0]),
                    k_std=float(std[1]), r2=float(r2), residuals=r, outliers=outliers)
