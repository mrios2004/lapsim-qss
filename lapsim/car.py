"""Car parameter model and YAML loader.

Every car is described by one YAML file in ``cars/``. The simulator code is
identical for all categories; only the parameters change.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import yaml

from .aeromap import AeroMap, AeroRamp, compute_ramp, load_aero_map

G = 9.81  # m/s^2


@dataclass(frozen=True)
class MassProps:
    car_with_driver_kg: float
    fuel_kg: float
    cg_height_m: float
    wheelbase_m: float
    track_front_m: float
    track_rear_m: float
    weight_dist_front: float  # static fraction of weight on the front axle

    @property
    def total_kg(self) -> float:
        return self.car_with_driver_kg + self.fuel_kg


@dataclass(frozen=True)
class DRS:
    cla_factor: float = 1.0
    cda_factor: float = 1.0


@dataclass(frozen=True, eq=False)
class Aero:
    """Two models:

    * ``constant``: ClA, CdA and aero balance fixed (cla_m2, cda_m2, balance_front).
    * ``map``: coefficients from an aero map at the ride heights reached at each
      speed (see lapsim.aeromap). Needs the ``suspension`` section. cla_m2,
      cda_m2 and balance_front are then informative only (static values).
    """
    cla_m2: float  # downforce coefficient x reference area (positive = downforce)
    cda_m2: float
    balance_front: float  # fraction of downforce on the front axle
    air_density_kgm3: float = 1.20
    drs: DRS = field(default_factory=DRS)
    model: str = "constant"  # "constant" | "map"
    map_file: str = ""  # as written in the car file (relative to it)
    map: AeroMap | None = None
    front_wing_deg: float | None = None
    rear_wing_deg: float | None = None
    ramp: AeroRamp | None = None  # computed by finalize_car() in map mode
    # Drag polar (constant model): CdA = polar_cda0_m2 + polar_k * ClA^2. When set,
    # cda_m2 is derived from cla_m2, so changing the downforce level costs drag.
    polar_cda0_m2: float | None = None
    polar_k: float | None = None
    # Map model: overall scale of the map's downforce (CzF, CzR) and drag (Cx),
    # e.g. to calibrate a generic map against lap and sector times (M6).
    map_cz_scale: float = 1.0
    map_cx_scale: float = 1.0

    @property
    def has_polar(self) -> bool:
        return self.model == "constant" and self.polar_cda0_m2 is not None and self.polar_k is not None


@dataclass(frozen=True)
class Suspension:
    """lltd_front: share of the total lateral load transfer carried by the front
    axle (roll-stiffness distribution incl. anti-roll bars; geometric roll-centre
    effects are lumped in). The other fields are only needed in aero map mode."""
    lltd_front: float = 0.5
    ride_height_front_mm: float | None = None  # static, with driver and fuel
    ride_height_rear_mm: float | None = None
    wheel_rate_front_n_mm: float | None = None  # per corner, at the wheel
    wheel_rate_rear_n_mm: float | None = None
    tyre_rate_n_mm: float | None = None  # vertical stiffness of one tyre


@dataclass(frozen=True)
class Tyre:
    mu_x: float  # longitudinal friction coefficient at fz_ref_n
    mu_y: float  # lateral friction coefficient at fz_ref_n
    fz_ref_n: float  # reference vertical load per tyre
    load_sensitivity: float  # fractional mu drop per +100 % load above fz_ref
    mu_min_factor: float  # lower clamp for mu, as a fraction of mu at fz_ref
    radius_m: float
    rolling_resistance: float
    # Slip model (simplified Magic Formula, used by the tyre-energy proxy, M4):
    # F = D sin(C atan(B s)), D = mu(Fz) Fz, B set so the peak is at the given slip.
    peak_slip_angle_deg: float = 6.0
    peak_slip_ratio: float = 0.10
    shape_y: float = 1.30  # Magic Formula C, lateral
    shape_x: float = 1.60  # Magic Formula C, longitudinal


@dataclass(frozen=True)
class ERS:
    power_kw: float = 0.0
    deploy_mj_per_lap: float = 0.0


@dataclass(frozen=True, eq=False)
class Powertrain:
    drive: str  # "rwd" (only option for now)
    torque_rpm: np.ndarray
    torque_nm: np.ndarray
    rev_limit_rpm: float
    gear_ratios: tuple[float, ...]  # overall engine:wheel ratios, 1st gear first
    driveline_efficiency: float
    shift_time_s: float
    ers: ERS = field(default_factory=ERS)

    def engine_torque(self, rpm: np.ndarray | float) -> np.ndarray:
        """Full-throttle engine torque. Below the first table point the torque
        is held constant (clutch slip at launch); above the rev limit it is 0."""
        rpm = np.asarray(rpm, dtype=float)
        torque = np.interp(rpm, self.torque_rpm, self.torque_nm)
        return np.where(rpm > self.rev_limit_rpm, 0.0, torque)


@dataclass(frozen=True)
class Brakes:
    max_force_n: float  # brake-system limit (total, all wheels)


@dataclass(frozen=True, eq=False)
class Car:
    name: str
    category: str
    season: int | None
    mass: MassProps
    aero: Aero
    tyre: Tyre
    powertrain: Powertrain
    brakes: Brakes
    suspension: Suspension = field(default_factory=Suspension)
    curvature_sigma_m: float = 0.0  # solver setting: track curvature filter (see Track)
    source_file: str = ""

    @property
    def m(self) -> float:
        return self.mass.total_kg


def _require(d: dict, key: str, section: str):
    if key not in d:
        raise KeyError(f"Missing '{section}.{key}' in car file")
    return d[key]


def load_car(path: str | Path) -> Car:
    """Load and validate a car YAML file."""
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    m = raw["mass"]
    mass = MassProps(**{k: float(_require(m, k, "mass")) for k in (
        "car_with_driver_kg", "fuel_kg", "cg_height_m", "wheelbase_m",
        "track_front_m", "track_rear_m", "weight_dist_front")})

    a = raw["aero"]
    model = str(a.get("model", "constant"))
    if model not in ("constant", "map"):
        raise ValueError("aero.model must be 'constant' or 'map'")
    aero_map, map_file = None, ""
    if model == "map":
        map_file = str(_require(a, "map_file", "aero"))
        aero_map = load_aero_map((path.parent / map_file).resolve())
    aero = Aero(
        cla_m2=float(a.get("cla_m2", 0.0) if model == "map" else _require(a, "cla_m2", "aero")),
        cda_m2=float(a.get("cda_m2", 0.0) if model == "map" else _require(a, "cda_m2", "aero")),
        balance_front=float(a.get("balance_front", 0.5) if model == "map"
                            else _require(a, "balance_front", "aero")),
        air_density_kgm3=float(a.get("air_density_kgm3", 1.20)),
        drs=DRS(**{k: float(v) for k, v in (a.get("drs") or {}).items()}),
        model=model, map_file=map_file, map=aero_map,
        front_wing_deg=_opt_float(a.get("front_wing_deg")),
        rear_wing_deg=_opt_float(a.get("rear_wing_deg")),
        polar_cda0_m2=_opt_float((a.get("polar") or {}).get("cda0_m2")),
        polar_k=_opt_float((a.get("polar") or {}).get("k_per_m2")),
        map_cz_scale=float((a.get("map_scale") or {}).get("downforce", 1.0)),
        map_cx_scale=float((a.get("map_scale") or {}).get("drag", 1.0)),
    )

    s = raw.get("suspension") or {}
    suspension = Suspension(**{k: (float(v) if v is not None else None) for k, v in s.items()})

    t = raw["tyre"]
    tyre = Tyre(**{k: float(_require(t, k, "tyre")) for k in (
        "mu_x", "mu_y", "fz_ref_n", "load_sensitivity", "mu_min_factor",
        "radius_m", "rolling_resistance")},
        **{k: float(t[k]) for k in ("peak_slip_angle_deg", "peak_slip_ratio", "shape_y", "shape_x")
           if k in t})

    p = raw["powertrain"]
    tc = _require(p, "torque_curve", "powertrain")
    rpm = np.asarray(tc["rpm"], dtype=float)
    nm = np.asarray(tc["nm"], dtype=float)
    if rpm.shape != nm.shape or np.any(np.diff(rpm) <= 0):
        raise ValueError("torque_curve.rpm must be strictly increasing and match nm")
    ratios = tuple(float(r) for r in _require(p, "gear_ratios", "powertrain"))
    if any(r2 >= r1 for r1, r2 in zip(ratios, ratios[1:])):
        raise ValueError("gear_ratios must decrease from 1st to top gear")
    drive = p.get("drive", "rwd")
    if drive != "rwd":
        raise NotImplementedError("Only rear-wheel drive is supported")
    powertrain = Powertrain(
        drive=drive,
        torque_rpm=rpm,
        torque_nm=nm,
        rev_limit_rpm=float(_require(p, "rev_limit_rpm", "powertrain")),
        gear_ratios=ratios,
        driveline_efficiency=float(_require(p, "driveline_efficiency", "powertrain")),
        shift_time_s=float(p.get("shift_time_s", 0.0)),
        ers=ERS(**{k: float(v) for k, v in (p.get("ers") or {}).items()}),
    )

    brakes = Brakes(max_force_n=float(raw["brakes"]["max_force_n"]))

    car = Car(
        name=str(raw.get("name", path.stem)),
        category=str(raw.get("category", path.stem)),
        season=raw.get("season"),
        mass=mass, aero=aero, tyre=tyre, powertrain=powertrain, brakes=brakes,
        suspension=suspension,
        curvature_sigma_m=float((raw.get("solver") or {}).get("curvature_sigma_m", 0.0)),
        source_file=str(path),
    )
    return finalize_car(car)


def _opt_float(v):
    return None if v is None else float(v)


def finalize_car(car: Car) -> Car:
    """Validate and, in aero map mode, compute the ride-height ramp. Call after
    any change to a Car (lapsim.setup.apply_setup does it)."""
    _validate(car)
    if car.aero.has_polar:
        cda = car.aero.polar_cda0_m2 + car.aero.polar_k * car.aero.cla_m2**2
        car = replace(car, aero=replace(car.aero, cda_m2=float(cda)))
    if car.aero.model != "map":
        return car
    s = car.suspension
    needed = ("ride_height_front_mm", "ride_height_rear_mm", "wheel_rate_front_n_mm",
              "wheel_rate_rear_n_mm", "tyre_rate_n_mm")
    missing = [k for k in needed if getattr(s, k) is None]
    if missing:
        raise ValueError(f"aero.model 'map' needs suspension.{', suspension.'.join(missing)}")
    ramp = compute_ramp(
        car.aero.map, frh0_mm=s.ride_height_front_mm, rrh0_mm=s.ride_height_rear_mm,
        wheel_rate_front_n_mm=s.wheel_rate_front_n_mm, wheel_rate_rear_n_mm=s.wheel_rate_rear_n_mm,
        tyre_rate_n_mm=s.tyre_rate_n_mm, front_wing_deg=car.aero.front_wing_deg,
        rear_wing_deg=car.aero.rear_wing_deg, air_density=car.aero.air_density_kgm3,
        cz_scale=car.aero.map_cz_scale, cx_scale=car.aero.map_cx_scale)
    czt0 = ramp.czf[0] + ramp.czr[0]
    aero = replace(car.aero, ramp=ramp, cla_m2=float(czt0), cda_m2=float(ramp.cx[0]),
                   balance_front=float(ramp.czf[0] / czt0))
    return replace(car, aero=aero)


def _validate(car: Car) -> None:
    checks = {
        "mass.weight_dist_front in (0, 1)": 0 < car.mass.weight_dist_front < 1,
        "aero.balance_front in [0, 1]": 0 <= car.aero.balance_front <= 1,
        "tyre.mu_x > 0 and tyre.mu_y > 0": car.tyre.mu_x > 0 and car.tyre.mu_y > 0,
        "tyre.mu_min_factor in (0, 1]": 0 < car.tyre.mu_min_factor <= 1,
        "powertrain.driveline_efficiency in (0, 1]": 0 < car.powertrain.driveline_efficiency <= 1,
        "mass.cg_height_m > 0": car.mass.cg_height_m > 0,
        "suspension.lltd_front in [0, 1]": 0 <= car.suspension.lltd_front <= 1,
        "tyre slip peaks > 0": car.tyre.peak_slip_angle_deg > 0 and car.tyre.peak_slip_ratio > 0,
        "aero map scales > 0": car.aero.map_cz_scale > 0 and car.aero.map_cx_scale > 0,
        "tyre shape factors in (1, 2)": 1 < car.tyre.shape_y < 2 and 1 < car.tyre.shape_x < 2,
        "wheel/tyre rates > 0": all(
            v is None or v > 0 for v in (car.suspension.wheel_rate_front_n_mm,
                                         car.suspension.wheel_rate_rear_n_mm,
                                         car.suspension.tyre_rate_n_mm)),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError("Invalid car parameters: " + ", ".join(failed))
