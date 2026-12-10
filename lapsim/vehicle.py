"""Vehicle-level forces: aero, axle and wheel loads, axle grip, drive force.

Two axles with two wheels each:

* vertical load per axle = static weight share + downforce on that axle
  + longitudinal load transfer (m * ax * h / L);
* lateral load transfer m * ay * h is split between the axles by the
  roll-stiffness distribution (suspension.lltd_front) and divided by each
  track width: outer wheel + dfz, inner wheel - dfz;
* each tyre has load-sensitive grip, so an axle's capacity is the sum of its
  two tyres (lapsim.tyre.axle_force_capacity).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .car import G, Car
from .tyre import axle_force_capacity


def aero_coeffs(car: Car, v, drs=False):
    """(CzF·S, CzR·S, Cx·S) at speed v [m/s].

    Constant model: fixed ClA split by aero balance. Map model: interpolated
    from the converged ride-height ramp. DRS scales total downforce by
    drs.cla_factor (the loss is taken from the rear axle) and drag by
    drs.cda_factor."""
    v = np.asarray(v, dtype=float)
    drs = np.asarray(drs, dtype=bool)
    a = car.aero
    if a.ramp is not None:
        czf = np.interp(v, a.ramp.v, a.ramp.czf)
        czr = np.interp(v, a.ramp.v, a.ramp.czr)
        cx = np.interp(v, a.ramp.v, a.ramp.cx)
    else:
        czf = np.full_like(v, a.cla_m2 * a.balance_front)
        czr = np.full_like(v, a.cla_m2 * (1.0 - a.balance_front))
        cx = np.full_like(v, a.cda_m2)
    czr = np.where(drs, (czf + czr) * a.drs.cla_factor - czf, czr)
    cx = np.where(drs, cx * a.drs.cda_factor, cx)
    return czf, czr, cx


def aero_forces(car: Car, v, drs=False):
    """Return (downforce, drag) in N for speed v [m/s]."""
    q = 0.5 * car.aero.air_density_kgm3 * np.asarray(v, dtype=float) ** 2
    czf, czr, cx = aero_coeffs(car, v, drs)
    return q * (czf + czr), q * cx


def axle_loads(car: Car, v, ax=0.0, drs=False):
    """Vertical load on (front, rear) axle in N.
    ax > 0 (accelerating) moves load to the rear, ax < 0 (braking) to the front."""
    m = car.m
    q = 0.5 * car.aero.air_density_kgm3 * np.asarray(v, dtype=float) ** 2
    czf, czr, _ = aero_coeffs(car, v, drs)
    transfer = m * np.asarray(ax, dtype=float) * car.mass.cg_height_m / car.mass.wheelbase_m
    fz_f = car.mass.weight_dist_front * m * G + q * czf - transfer
    fz_r = (1.0 - car.mass.weight_dist_front) * m * G + q * czr + transfer
    return np.maximum(fz_f, 0.0), np.maximum(fz_r, 0.0)


def lateral_load_transfer(car: Car, ay):
    """Load moved from inner to outer wheel on (front, rear) axle [N]."""
    moment = car.m * np.abs(np.asarray(ay, dtype=float)) * car.mass.cg_height_m
    lltd = car.suspension.lltd_front
    return lltd * moment / car.mass.track_front_m, (1 - lltd) * moment / car.mass.track_rear_m


def lateral_demand_per_axle(car: Car, v, kappa):
    """Steady-state lateral force each axle must produce in a corner:
    yaw-moment balance gives F_front = m*ay*lr/L = m*ay*weight_dist_front."""
    ay = np.asarray(v, dtype=float) ** 2 * np.abs(np.asarray(kappa, dtype=float))
    fy = car.m * ay
    return fy * car.mass.weight_dist_front, fy * (1.0 - car.mass.weight_dist_front)


def axle_capacities(car: Car, v, ax=0.0, ay=0.0, drs=False):
    """Peak (lateral front, lateral rear, longitudinal front, longitudinal rear)
    forces [N], with longitudinal and lateral load transfer."""
    fz_f, fz_r = axle_loads(car, v, ax, drs)
    d_f, d_r = lateral_load_transfer(car, ay)
    t = car.tyre
    return (axle_force_capacity(t.mu_y, fz_f, t, d_f), axle_force_capacity(t.mu_y, fz_r, t, d_r),
            axle_force_capacity(t.mu_x, fz_f, t, d_f), axle_force_capacity(t.mu_x, fz_r, t, d_r))


def lateral_capacity_per_axle(car: Car, v, ax=0.0, drs=False, ay=0.0):
    cy_f, cy_r, _, _ = axle_capacities(car, v, ax, ay, drs)
    return cy_f, cy_r


def rolling_resistance(car: Car, v, drs=False):
    fz_f, fz_r = axle_loads(car, v, 0.0, drs)
    return car.tyre.rolling_resistance * (fz_f + fz_r)


@dataclass(frozen=True, eq=False)
class DriveMap:
    """Full-throttle tractive force at the wheels vs speed, best gear chosen.

    Precomputed on a speed grid so the solver can interpolate.
    """
    v_grid: np.ndarray
    f_ice: np.ndarray  # combustion engine force at the wheels [N]
    gear: np.ndarray  # best gear index (1-based)
    v_max_gearing: float  # speed at rev limit in top gear

    def ice_force(self, v):
        return np.interp(v, self.v_grid, self.f_ice)

    def best_gear(self, v):
        idx = np.clip(np.searchsorted(self.v_grid, v), 0, len(self.v_grid) - 1)
        return self.gear[idx]


def build_drive_map(car: Car, dv: float = 0.25) -> DriveMap:
    pt = car.powertrain
    r = car.tyre.radius_m
    ratios = np.asarray(pt.gear_ratios)
    v_max = pt.rev_limit_rpm * 2 * np.pi / 60 / ratios[-1] * r
    v_grid = np.arange(0.0, v_max + dv, dv)
    wheel_omega = v_grid / r  # rad/s
    rpm = wheel_omega[:, None] * ratios[None, :] * 60 / (2 * np.pi)
    torque = pt.engine_torque(rpm)
    force = torque * ratios[None, :] * pt.driveline_efficiency / r
    best = np.argmax(force, axis=1)
    f_ice = force[np.arange(len(v_grid)), best]
    return DriveMap(v_grid=v_grid, f_ice=f_ice, gear=best + 1, v_max_gearing=float(v_max))


def ers_force(car: Car, v, enabled=True):
    """Extra tractive force from the hybrid system (constant power)."""
    p = car.powertrain.ers.power_kw * 1e3 if enabled else 0.0
    v = np.maximum(np.asarray(v, dtype=float), 1.0)
    return p / v * car.powertrain.driveline_efficiency
