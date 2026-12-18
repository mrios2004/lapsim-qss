"""Optimum downforce level and aero balance per circuit (milestone M5).

Downforce level sweep
---------------------
* Constant-aero cars need a drag polar (``aero.polar`` in the car file:
  CdA = CdA0 + k ClA^2). The level is ClA; drag follows the polar. Without a
  polar more downforce would cost nothing and the answer would always be
  "maximum".
* Aero-map cars (e.g. the F2) sweep the wing angles: both wings move together
  across their ranges, and downforce, drag and balance come from the map at
  the ride heights of each speed.

Each level is a full lap simulation (the ERS deployment is re-optimised for
each one, since top speed changes). The ClA range is 0.6-1.4 x the car file's
value: when the optimum is the highest level, the honest reading is "as much
downforce as the car can make", not a precise number. The gearing is not
changed with the level: at very low downforce a car can reach the rev limiter
in top gear, where a team would fit a longer gear. The lap time is split into time on the
straights (full throttle with almost no curvature in the baseline lap) and time
in the corners (everything else: braking, corner, traction). That split shows
why the optimum moves: downforce buys time in the corners and costs time on
the straights.

Race criteria are reported next to lap time: top speed (overtaking and
defending) and tyre energy (lapsim.tyre_energy). More downforce means less
sliding for the same speed, so it also saves tyre.

Aero balance
------------
At the optimum level, the front share of downforce (constant model) or the
front wing angle (map model) is swept. The best balance makes both axles
saturate together in the corners that matter for lap time.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .car import Car
from .qss import LapResult, simulate_lap
from .setup import apply_setup
from .track import Track
from .tyre_energy import tyre_energy

STRAIGHT_MAX_CURVATURE = 1 / 500.0  # 1/m: radius above 500 m counts as straight


@dataclass
class LevelPoint:
    value: float  # ClA [m^2] or rear wing [deg]
    setup: dict
    lap_time: float
    t_straights: float
    t_corners: float
    v_max_kph: float
    tyre_kj: float
    tyre_front_kj: float
    tyre_rear_kj: float
    cla_m2: float  # effective at 200 km/h
    cda_m2: float
    balance_front: float
    label: str = ""


@dataclass
class AeroSweep:
    car_name: str
    track_name: str
    kind: str  # "cla" or "wings"
    unit: str
    baseline: LevelPoint
    levels: list[LevelPoint]
    best_value: float  # interpolated optimum of the level
    best_lap_time: float
    balance: list[LevelPoint] = field(default_factory=list)
    best_balance: LevelPoint | None = None

    @property
    def at_upper_limit(self) -> bool:
        """Best level is the highest one tried: the car wants all the downforce
        available (as teams run at Monaco or Budapest)."""
        return self.best_level is self.levels[-1]

    @property
    def at_lower_limit(self) -> bool:
        return self.best_level is self.levels[0]

    @property
    def best_level(self) -> LevelPoint:
        return min(self.levels, key=lambda p: p.lap_time)

    @property
    def best_setup(self) -> dict:
        return (self.best_balance or self.best_level).setup

    def gain_vs_baseline(self) -> float:
        best = self.best_balance or self.best_level
        return self.baseline.lap_time - best.lap_time


def _straight_mask(base: LapResult) -> np.ndarray:
    kappa = np.abs(base.extras.get("kappa", base.ay / np.maximum(base.v**2, 1e-6)))
    return (base.regime == "throttle") & (kappa < STRAIGHT_MAX_CURVATURE)


def _segment_times(res: LapResult) -> np.ndarray:
    ds = res.extras["ds"]
    return 2.0 * ds / np.maximum(res.v + np.roll(res.v, -1), 1e-6)


def _effective_aero(car: Car, v_ref: float = 200 / 3.6):
    from .vehicle import aero_coeffs
    czf, czr, cx = (float(x) for x in aero_coeffs(car, v_ref))
    return czf + czr, cx, czf / (czf + czr)


def evaluate(car: Car, track: Track, setup: dict, straight: np.ndarray, ers: bool = True,
             value: float = float("nan"), label: str = "") -> LevelPoint:
    c = apply_setup(car, setup) if setup else car
    res = simulate_lap(c, track, ers=ers)
    dt = _segment_times(res)
    e = tyre_energy(c, res)
    axle = e.axle_kj()
    cla, cda, bal = _effective_aero(c)
    return LevelPoint(value=value, setup=dict(setup), lap_time=res.lap_time,
                      t_straights=float(dt[straight].sum()), t_corners=float(dt[~straight].sum()),
                      v_max_kph=float(res.v_kph.max()), tyre_kj=e.total_kj,
                      tyre_front_kj=axle["front"], tyre_rear_kj=axle["rear"],
                      cla_m2=cla, cda_m2=cda, balance_front=bal, label=label)


LEVEL_RANGE = (0.6, 1.4)  # ClA sweep as a fraction of the car file's value


def level_setups(car: Car, n: int = 13, lo: float | None = None, hi: float | None = None):
    """(kind, unit, [(value, setup, label)]) for the downforce-level sweep."""
    lo = LEVEL_RANGE[0] if lo is None else lo
    hi = LEVEL_RANGE[1] if hi is None else hi
    a = car.aero
    if a.model == "map":
        fw, rw = a.map.front_wing, a.map.rear_wing
        if fw is None or rw is None:
            raise ValueError("The aero map has no wing tables: cannot sweep the downforce level")
        out = []
        for u in np.linspace(0, 1, n):
            f = fw.range[0] + u * (fw.range[1] - fw.range[0])
            r = rw.range[0] + u * (rw.range[1] - rw.range[0])
            out.append((float(r), {"aero.front_wing_deg": float(f), "aero.rear_wing_deg": float(r)},
                        f"FW {f:.1f}° / RW {r:.1f}°"))
        return "wings", "° rear wing", out
    if not a.has_polar:
        raise ValueError("This car has no drag polar (aero.polar in the car file): a downforce "
                         "sweep would always pick maximum downforce")
    out = []
    for x in np.linspace(lo, hi, n) * a.cla_m2:
        cda = a.polar_cda0_m2 + a.polar_k * x**2
        out.append((float(x), {"aero.cla_m2": float(x)}, f"ClA {x:.2f} / CdA {cda:.2f}"))
    return "cla", "m² ClA", out


def balance_setups(car: Car, level_setup: dict, n: int = 9):
    """[(value, setup, label)] for the balance sweep at a given level."""
    a = car.aero
    if a.model == "map":
        fw = a.map.front_wing
        out = []
        for f in np.linspace(fw.range[0], fw.range[1], n):
            s = dict(level_setup)
            s["aero.front_wing_deg"] = float(f)
            out.append((float(f), s, f"FW {f:.1f}°"))
        return out
    out = []
    for b in np.linspace(0.36, 0.50, n):
        s = dict(level_setup)
        s["aero.balance_front"] = float(b)
        out.append((float(b), s, f"{100 * b:.1f} % front"))
    return out


def _parabolic_min(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float]:
    i = int(np.argmin(ys))
    if 0 < i < len(xs) - 1:
        x0, x1, x2 = xs[i - 1:i + 2]
        y0, y1, y2 = ys[i - 1:i + 2]
        den = (x0 - x1) * (x0 - x2) * (x1 - x2)
        a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
        b = (x2**2 * (y0 - y1) + x1**2 * (y2 - y0) + x0**2 * (y1 - y2)) / den
        if a > 0:
            xv = -b / (2 * a)
            yv = y1 + a * (xv - x1) ** 2 + (2 * a * x1 + b) * (xv - x1)
            return float(xv), float(min(yv, y1))
    return float(xs[i]), float(ys[i])


def sweep(car: Car, track: Track, n_levels: int = 13, n_balance: int = 9, ers: bool = True,
          optimise_balance: bool = True, progress=None) -> AeroSweep:
    """Downforce-level sweep, then (optionally) a balance sweep at the best level."""
    base_res = simulate_lap(car, track, ers=ers)
    straight = _straight_mask(base_res)
    kind, unit, setups = level_setups(car, n_levels)
    base_value = (car.aero.rear_wing_deg if kind == "wings" else car.aero.cla_m2)
    baseline = evaluate(car, track, {}, straight, ers, value=float(base_value), label="baseline")
    levels = []
    total = len(setups) + (n_balance if optimise_balance else 0)
    for k, (value, setup, label) in enumerate(setups):
        levels.append(evaluate(car, track, setup, straight, ers, value, label))
        if progress:
            progress((k + 1) / total)
    xs = np.array([p.value for p in levels])
    ys = np.array([p.lap_time for p in levels])
    best_value, best_time = _parabolic_min(xs, ys)
    result = AeroSweep(car_name=car.name, track_name=track.name, kind=kind, unit=unit,
                       baseline=baseline, levels=levels, best_value=best_value,
                       best_lap_time=best_time)
    if optimise_balance:
        best = result.best_level
        bal = []
        for k, (value, setup, label) in enumerate(balance_setups(car, best.setup, n_balance)):
            bal.append(evaluate(car, track, setup, straight, ers, value, label))
            if progress:
                progress((len(setups) + k + 1) / total)
        result.balance = bal
        result.best_balance = min(bal + [best], key=lambda p: p.lap_time)
    return result
