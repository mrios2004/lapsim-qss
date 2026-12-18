"""Aero map mode: coefficients from ride heights, and the ride-height ramp.

An aero map gives, on a grid of front/rear ride heights (FRH, RRH):

* ``czf`` = CzF·S, downforce coefficient x area acting on the front axle
* ``czr`` = CzR·S, the same on the rear axle
* ``cx``  = Cx·S, drag coefficient x area

The aero balance is not an input: it is ``czf / (czf + czr)`` at the operating
point. Wing angles shift the map by deltas (per axle and drag) relative to the
reference angles of the map.

The ride-height ramp solves, for every speed, the fixed point

    FRH = FRH0 - F_front / (2 * k_wheel_front) - F_front / (2 * k_tyre)
    RRH = RRH0 - F_rear  / (2 * k_wheel_rear)  - F_rear  / (2 * k_tyre)

where F_front = q * czf(FRH, RRH) and F_rear = q * czr(FRH, RRH): the downforce
compresses springs and tyres, the car lowers, the map changes, and so on until
the heights stop changing. Static heights already include the static weight.
Pitch from braking/acceleration and the fuel burn are not modelled.

File format (YAML), rows = FRH, columns = RRH::

    name: ...
    synthetic: true            # false for measured / manufacturer data
    frh_mm: [...]
    rrh_mm: [...]
    czf: [[...], ...]          # null for missing points (filled from nearest)
    czr: [[...], ...]
    cx:  [[...], ...]
    wings:                     # optional
      front: {reference_deg: 26, angle_deg: [...], d_czf: [...], d_czr: [...], d_cx: [...]}
      rear:  {reference_deg: 28, angle_deg: [...], d_czf: [...], d_czr: [...], d_cx: [...]}

Measured or manufacturer maps are usually confidential: keep them (and the car
files that use them) in ``cars/private/``, which git ignores.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.interpolate import NearestNDInterpolator, RegularGridInterpolator


@dataclass(frozen=True, eq=False)
class WingDeltas:
    reference_deg: float
    angle_deg: np.ndarray
    d_czf: np.ndarray
    d_czr: np.ndarray
    d_cx: np.ndarray

    def at(self, angle: float):
        a = float(angle)
        return (float(np.interp(a, self.angle_deg, self.d_czf)),
                float(np.interp(a, self.angle_deg, self.d_czr)),
                float(np.interp(a, self.angle_deg, self.d_cx)))

    @property
    def range(self) -> tuple[float, float]:
        return float(self.angle_deg[0]), float(self.angle_deg[-1])


@dataclass(frozen=True, eq=False)
class AeroMap:
    name: str
    synthetic: bool
    frh_mm: np.ndarray
    rrh_mm: np.ndarray
    czf: np.ndarray  # shape (len(frh), len(rrh))
    czr: np.ndarray
    cx: np.ndarray
    front_wing: WingDeltas | None = None
    rear_wing: WingDeltas | None = None
    source_file: str = ""

    def __post_init__(self):
        object.__setattr__(self, "_interp", {
            k: RegularGridInterpolator((self.frh_mm, self.rrh_mm), getattr(self, k),
                                       method="linear")
            for k in ("czf", "czr", "cx")})

    def wing_deltas(self, front_deg: float | None, rear_deg: float | None):
        d = np.zeros(3)
        if self.front_wing is not None and front_deg is not None:
            d += self.front_wing.at(front_deg)
        if self.rear_wing is not None and rear_deg is not None:
            d += self.rear_wing.at(rear_deg)
        return d  # (d_czf, d_czr, d_cx)

    def coeffs(self, frh, rrh, front_deg=None, rear_deg=None):
        """(czf, czr, cx, inside) at the given heights. Heights outside the
        map are clamped to its edge and reported with inside=False."""
        frh = np.atleast_1d(np.asarray(frh, dtype=float))
        rrh = np.atleast_1d(np.asarray(rrh, dtype=float))
        fc = np.clip(frh, self.frh_mm[0], self.frh_mm[-1])
        rc = np.clip(rrh, self.rrh_mm[0], self.rrh_mm[-1])
        inside = (fc == frh) & (rc == rrh)
        pts = np.c_[fc, rc]
        dczf, dczr, dcx = self.wing_deltas(front_deg, rear_deg)
        return (self._interp["czf"](pts) + dczf, self._interp["czr"](pts) + dczr,
                self._interp["cx"](pts) + dcx, inside)


def _fill_missing(frh, rrh, table) -> np.ndarray:
    arr = np.array([[np.nan if v is None else float(v) for v in row] for row in table])
    if arr.shape != (len(frh), len(rrh)):
        raise ValueError(f"map table shape {arr.shape} != ({len(frh)}, {len(rrh)})")
    missing = np.isnan(arr)
    if missing.any():
        ff, rr = np.meshgrid(frh, rrh, indexing="ij")
        nearest = NearestNDInterpolator(np.c_[ff[~missing], rr[~missing]], arr[~missing])
        arr[missing] = nearest(ff[missing], rr[missing])
    return arr


def _wings(raw: dict | None) -> WingDeltas | None:
    if not raw:
        return None
    ang = np.asarray(raw["angle_deg"], dtype=float)
    if np.any(np.diff(ang) <= 0):
        raise ValueError("wing angle_deg must be increasing")
    return WingDeltas(reference_deg=float(raw["reference_deg"]), angle_deg=ang,
                      d_czf=np.asarray(raw["d_czf"], float), d_czr=np.asarray(raw["d_czr"], float),
                      d_cx=np.asarray(raw["d_cx"], float))


def load_aero_map(path: str | Path) -> AeroMap:
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    frh = np.asarray(raw["frh_mm"], dtype=float)
    rrh = np.asarray(raw["rrh_mm"], dtype=float)
    if np.any(np.diff(frh) <= 0) or np.any(np.diff(rrh) <= 0):
        raise ValueError("frh_mm and rrh_mm must be increasing")
    wings = raw.get("wings") or {}
    return AeroMap(name=str(raw.get("name", path.stem)), synthetic=bool(raw.get("synthetic", False)),
                   frh_mm=frh, rrh_mm=rrh,
                   czf=_fill_missing(frh, rrh, raw["czf"]), czr=_fill_missing(frh, rrh, raw["czr"]),
                   cx=_fill_missing(frh, rrh, raw["cx"]),
                   front_wing=_wings(wings.get("front")), rear_wing=_wings(wings.get("rear")),
                   source_file=str(path))


@dataclass(frozen=True, eq=False)
class AeroRamp:
    """Converged aero state vs speed for one setup."""
    v: np.ndarray  # m/s, uniform grid starting at 0
    frh_mm: np.ndarray
    rrh_mm: np.ndarray
    czf: np.ndarray
    czr: np.ndarray
    cx: np.ndarray
    inside_map: np.ndarray  # bool: heights within the map range
    iterations: np.ndarray

    @property
    def balance_front(self) -> np.ndarray:
        return self.czf / (self.czf + self.czr)

    @property
    def czt(self) -> np.ndarray:
        return self.czf + self.czr

    def first_speed_outside(self) -> float | None:
        out = np.flatnonzero(~self.inside_map)
        return float(self.v[out[0]]) if len(out) else None


def compute_ramp(aero_map: AeroMap, *, frh0_mm: float, rrh0_mm: float,
                 wheel_rate_front_n_mm: float, wheel_rate_rear_n_mm: float,
                 tyre_rate_n_mm: float, front_wing_deg: float | None,
                 rear_wing_deg: float | None, air_density: float,
                 cz_scale: float = 1.0, cx_scale: float = 1.0, v_max: float = 120.0, dv: float = 1.0, tol_mm: float = 0.005,
                 max_iter: int = 200, relaxation: float = 0.7) -> AeroRamp:
    """Fixed-point ride-height iteration at every speed of a uniform grid.

    cz_scale and cx_scale multiply the map's downforce and drag coefficients
    (the ride heights respond to the scaled downforce)."""
    v_grid = np.arange(0.0, v_max + dv, dv)
    # Axle compliance [mm/N]: two springs (wheel rates) and two tyres in series.
    c_f = 1.0 / (2 * wheel_rate_front_n_mm) + 1.0 / (2 * tyre_rate_n_mm)
    c_r = 1.0 / (2 * wheel_rate_rear_n_mm) + 1.0 / (2 * tyre_rate_n_mm)
    out = {k: np.empty_like(v_grid) for k in ("frh", "rrh", "czf", "czr", "cx")}
    inside = np.empty(len(v_grid), dtype=bool)
    iters = np.empty(len(v_grid), dtype=int)
    frh, rrh = frh0_mm, rrh0_mm
    for i, v in enumerate(v_grid):
        q = 0.5 * air_density * v * v
        for k in range(1, max_iter + 1):
            czf, czr, cx, ins = aero_map.coeffs(frh, rrh, front_wing_deg, rear_wing_deg)
            czf, czr = czf * cz_scale, czr * cz_scale
            frh_new = max(frh0_mm - q * czf[0] * c_f, 0.0)  # 0 mm = on the ground
            rrh_new = max(rrh0_mm - q * czr[0] * c_r, 0.0)
            change = max(abs(frh_new - frh), abs(rrh_new - rrh))
            frh += relaxation * (frh_new - frh)
            rrh += relaxation * (rrh_new - rrh)
            if change < tol_mm:
                break
        czf, czr, cx, ins = aero_map.coeffs(frh, rrh, front_wing_deg, rear_wing_deg)
        czf, czr, cx = czf * cz_scale, czr * cz_scale, cx * cx_scale
        out["frh"][i], out["rrh"][i] = frh, rrh
        out["czf"][i], out["czr"][i], out["cx"][i] = czf[0], czr[0], cx[0]
        inside[i], iters[i] = bool(ins[0]), k
    return AeroRamp(v=v_grid, frh_mm=out["frh"], rrh_mm=out["rrh"], czf=out["czf"],
                    czr=out["czr"], cx=out["cx"], inside_map=inside, iterations=iters)
