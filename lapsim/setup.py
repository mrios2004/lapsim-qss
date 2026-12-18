"""Setup changes on top of a baseline car file, and YAML export.

The editable parameters are described in ``SETUP_PARAMS`` (label, unit,
range, step). Any front end (the Streamlit app now, a REST API later) builds
its controls from this list and calls ``apply_setup``; no physics or
validation lives in the UI.
"""

from __future__ import annotations

import dataclasses as dc
from dataclasses import dataclass
from typing import Any

import numpy as np
import yaml

from .car import Car, finalize_car

GEAR_SCALE = "powertrain.gear_scale"  # virtual parameter: multiplies all ratios


@dataclass(frozen=True)
class SetupParam:
    path: str  # dotted path in the car model, e.g. "aero.cla_m2"
    group: str
    label: str
    unit: str
    min: float
    max: float
    step: float
    help: str = ""
    display_scale: float = 1.0  # e.g. 100 to show a fraction as %


_MASS = [
    SetupParam("mass.fuel_kg", "Mass & fuel", "Fuel load", "kg", 0, 110, 1,
               "Fuel on board. Race start is ~100 kg in F1."),
    SetupParam("mass.weight_dist_front", "Mass & fuel", "Weight on front axle", "%",
               0.38, 0.52, 0.005, "Static weight distribution (ballast position).", 100),
    SetupParam("mass.cg_height_m", "Mass & fuel", "CG height", "mm", 0.20, 0.40, 0.005,
               "Higher CG = more load transfer, longitudinal and lateral.", 1000),
]
_ENV = [
    SetupParam("aero.air_density_kgm3", "Environment", "Air density", "kg/m³", 0.95, 1.30, 0.005,
               "Altitude and temperature: ~1.09 at Spielberg (700 m) on a hot day, ~1.17 at "
               "Silverstone. Scales downforce and drag."),
]
_AERO_CONSTANT = [
    SetupParam("aero.cla_m2", "Aero", "Downforce ClA", "m²", 1.0, 14.0, 0.05,
               "Lift coefficient x reference area (downforce level). With a drag polar in the "
               "car file, drag follows: CdA = CdA0 + k ClA²."),
    SetupParam("aero.cda_m2", "Aero", "Drag CdA", "m²", 0.5, 2.0, 0.01,
               "Drag coefficient x reference area."),
    SetupParam("aero.balance_front", "Aero", "Aero balance (front)", "%", 0.30, 0.55, 0.005,
               "Fraction of downforce on the front axle.", 100),
]
_AERO_MAP = [
    SetupParam("aero.front_wing_deg", "Aero", "Front wing angle", "°", 18, 32, 0.5,
               "Shifts the map: mostly front downforce, a little drag."),
    SetupParam("aero.rear_wing_deg", "Aero", "Rear wing angle", "°", 20, 34, 0.5,
               "Shifts the map: mostly rear downforce and drag."),
    SetupParam("suspension.ride_height_front_mm", "Aero", "Front ride height (static)", "mm",
               10, 40, 0.5, "Lower = closer to the floor optimum, but stalls sooner at speed."),
    SetupParam("suspension.ride_height_rear_mm", "Aero", "Rear ride height (static)", "mm",
               25, 70, 0.5, "With the front height it sets the rake."),
]
_DRS = [
    SetupParam("aero.drs.cda_factor", "Aero", "DRS drag kept", "%", 0.60, 1.0, 0.01,
               "Drag with DRS open, as a fraction of closed.", 100),
    SetupParam("aero.drs.cla_factor", "Aero", "DRS downforce kept", "%", 0.70, 1.0, 0.01,
               "Downforce with DRS open, as a fraction of closed.", 100),
]
_SUSPENSION = [
    SetupParam("suspension.lltd_front", "Suspension", "Roll stiffness on front (LLTD)", "%",
               0.30, 0.70, 0.01, "Share of lateral load transfer taken by the front axle "
               "(anti-roll bars). Higher = less front grip = more understeer.", 100),
]
_SPRINGS = [
    SetupParam("suspension.wheel_rate_front_n_mm", "Suspension", "Front wheel rate", "N/mm",
               200, 1200, 10, "Per corner, at the wheel (spring rate x installation "
               "ratio², with ratio = spring travel / wheel travel). Sets how much the "
               "front drops with downforce."),
    SetupParam("suspension.wheel_rate_rear_n_mm", "Suspension", "Rear wheel rate", "N/mm",
               100, 800, 10, "Per corner, at the wheel."),
]
_TYRE = [
    SetupParam("tyre.mu_x", "Tyre", "Longitudinal grip μx", "-", 1.0, 2.5, 0.01,
               "Friction coefficient at the reference load."),
    SetupParam("tyre.mu_y", "Tyre", "Lateral grip μy", "-", 1.0, 2.5, 0.01,
               "Friction coefficient at the reference load."),
    SetupParam("tyre.load_sensitivity", "Tyre", "Load sensitivity", "%/100% load", 0.0, 0.30,
               0.01, "Grip coefficient lost per +100 % vertical load.", 100),
]
_PU = [
    SetupParam(GEAR_SCALE, "Gearbox & PU", "Gearing (all ratios)", "%", 0.85, 1.15, 0.01,
               ">100 % = shorter gears (more acceleration, lower top speed).", 100),
    SetupParam("powertrain.ers.power_kw", "Gearbox & PU", "ERS power", "kW", 0, 200, 5,
               "Hybrid power at the crank (0 for cars without ERS)."),
    SetupParam("brakes.max_force_n", "Brakes", "Max brake force", "kN", 20000, 80000, 1000,
               "Brake-system limit (all wheels).", 0.001),
]

# All parameters any car may expose (for reference / API schema).
SETUP_PARAMS: list[SetupParam] = (_MASS + _ENV + _AERO_CONSTANT + _AERO_MAP + _DRS + _SUSPENSION
                                  + _SPRINGS + _TYRE + _PU)


def setup_params(car: Car) -> list[SetupParam]:
    """Parameters that make sense for this car: garage setup (wings, ride
    heights, springs) in aero map mode, ClA/CdA/balance in constant mode.
    With a drag polar, CdA follows ClA and is not a separate control."""
    if car.aero.model == "map":
        return _MASS + _ENV + _AERO_MAP + _DRS + _SUSPENSION + _SPRINGS + _TYRE + _PU
    aero = [p for p in _AERO_CONSTANT if not (car.aero.has_polar and p.path == "aero.cda_m2")]
    return _MASS + _ENV + aero + _DRS + _SUSPENSION + _TYRE + _PU


def _get(obj: Any, path: str) -> Any:
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def _set(obj: Any, parts: list[str], value: Any) -> Any:
    """Return a copy of a (nested) frozen dataclass with one field replaced."""
    head = parts[0]
    if len(parts) == 1:
        return dc.replace(obj, **{head: value})
    return dc.replace(obj, **{head: _set(getattr(obj, head), parts[1:], value)})


def current_setup(car: Car) -> dict[str, float]:
    """Values of this car's setup parameters (gear scale = 1)."""
    return {p.path: (1.0 if p.path == GEAR_SCALE else float(_get(car, p.path)))
            for p in setup_params(car)}


def apply_setup(car: Car, setup: dict[str, float]) -> Car:
    """Return a new Car with the given parameter values (dotted paths)."""
    new = car
    for path, value in setup.items():
        if path == GEAR_SCALE:
            ratios = tuple(float(r) * float(value) for r in car.powertrain.gear_ratios)
            new = _set(new, ["powertrain", "gear_ratios"], ratios)
        else:
            new = _set(new, path.split("."), float(value))
    return finalize_car(new)  # validates and recomputes the aero ramp


def setup_changes(base: Car, setup: dict[str, float]) -> list[tuple[SetupParam, float, float]]:
    """(param, baseline value, new value) for every parameter that changed."""
    ref = current_setup(base)
    out = []
    for p in setup_params(base):
        if p.path in setup and not np.isclose(setup[p.path], ref[p.path], rtol=1e-9, atol=1e-12):
            out.append((p, ref[p.path], setup[p.path]))
    return out


def car_to_dict(car: Car) -> dict:
    m, a, t, pt = car.mass, car.aero, car.tyre, car.powertrain

    def r(x, n=4):
        return float(round(float(x), n))

    return {
        "name": car.name,
        "category": car.category,
        "season": car.season,
        "mass": {k: r(v) for k, v in dc.asdict(m).items()},
        "aero": ({
            "model": "map", "map_file": a.map_file,
            "front_wing_deg": r(a.front_wing_deg, 2), "rear_wing_deg": r(a.rear_wing_deg, 2),
        } | ({"map_scale": {"downforce": r(a.map_cz_scale), "drag": r(a.map_cx_scale)}}
             if (a.map_cz_scale, a.map_cx_scale) != (1.0, 1.0) else {})
          if a.model == "map" else {
            "cla_m2": r(a.cla_m2), "cda_m2": r(a.cda_m2), "balance_front": r(a.balance_front),
        }) | ({"polar": {"cda0_m2": r(a.polar_cda0_m2), "k_per_m2": r(a.polar_k, 6)}}
              if a.has_polar else {}) | {
            "air_density_kgm3": r(a.air_density_kgm3),
            "drs": {"cla_factor": r(a.drs.cla_factor), "cda_factor": r(a.drs.cda_factor)},
        },
        "suspension": {k: (None if v is None else r(v)) for k, v in dc.asdict(car.suspension).items()
                       if v is not None},
        "tyre": {k: r(v) for k, v in dc.asdict(t).items()},
        "powertrain": {
            "drive": pt.drive,
            "torque_curve": {"rpm": [r(x, 1) for x in pt.torque_rpm],
                             "nm": [r(x, 1) for x in pt.torque_nm]},
            "rev_limit_rpm": r(pt.rev_limit_rpm, 1),
            "gear_ratios": [r(x) for x in pt.gear_ratios],
            "driveline_efficiency": r(pt.driveline_efficiency),
            "shift_time_s": r(pt.shift_time_s),
            "ers": {"power_kw": r(pt.ers.power_kw, 2),
                    "deploy_mj_per_lap": r(pt.ers.deploy_mj_per_lap, 3)},
        },
        "brakes": {"max_force_n": r(car.brakes.max_force_n, 1)},
        **({"solver": {"curvature_sigma_m": r(car.curvature_sigma_m, 2)}}
           if car.curvature_sigma_m > 0 else {}),
    }


def car_to_yaml(car: Car, comment: str = "") -> str:
    header = "".join(f"# {line}\n" for line in comment.splitlines()) if comment else ""
    return header + yaml.safe_dump(car_to_dict(car), sort_keys=False, allow_unicode=True)
