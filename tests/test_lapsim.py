"""Physics and plumbing tests. Run with: py -3.12 -m pytest"""

from __future__ import annotations

import dataclasses as dc
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from lapsim import build_track, circle_track, from_curvature, load_car, simulate_lap
from lapsim.car import G
from lapsim.qss import _Scalar
from lapsim.track import DATA_DIR, tum_csv_path
from lapsim.tyre import mu_at_load
from lapsim.vehicle import (aero_forces, axle_capacities, axle_loads, build_drive_map, ers_force,
                            rolling_resistance)

ROOT = Path(__file__).resolve().parent.parent
CARS = sorted((ROOT / "cars").glob("*.yaml"))


@pytest.fixture(scope="module")
def f1():
    return load_car(ROOT / "cars" / "f1_2025.yaml")


def simple(car, cla=None, cda=None, ks=None, crr=None, balance=None, lltd=None):
    """Copy of a car with selected parameters overridden (for analytic tests)."""
    if lltd is not None:
        car = dc.replace(car, suspension=dc.replace(car.suspension, lltd_front=lltd))
    aero = dc.replace(car.aero,
                      cla_m2=car.aero.cla_m2 if cla is None else cla,
                      cda_m2=car.aero.cda_m2 if cda is None else cda,
                      balance_front=car.aero.balance_front if balance is None else balance)
    tyre = dc.replace(car.tyre,
                      load_sensitivity=car.tyre.load_sensitivity if ks is None else ks,
                      rolling_resistance=car.tyre.rolling_resistance if crr is None else crr)
    return dc.replace(car, aero=aero, tyre=tyre)


@pytest.mark.parametrize("path", CARS, ids=[p.stem for p in CARS])
def test_car_files_load(path):
    car = load_car(path)
    assert car.m > 500
    dm = build_drive_map(car)
    assert dm.v_max_gearing * 3.6 > 200
    assert np.all(dm.f_ice >= 0)


def test_load_sensitivity(f1):
    t = f1.tyre
    mus = mu_at_load(t.mu_y, np.array([0.5, 1.0, 2.0, 100.0]) * t.fz_ref_n, t)
    assert mus[1] == pytest.approx(t.mu_y)
    assert np.all(np.diff(mus) <= 0)
    assert mus[-1] == pytest.approx(t.mu_y * t.mu_min_factor)


def test_circle_without_aero_matches_mu_g_r(f1):
    car = simple(f1, cla=0.0, cda=0.0, ks=0.0, crr=0.0)
    radius = 60.0
    res = simulate_lap(car, circle_track(radius))
    v_exact = math.sqrt(car.tyre.mu_y * G * radius)
    assert np.allclose(res.v, v_exact, rtol=1e-4)
    assert res.lap_time == pytest.approx(2 * math.pi * radius / v_exact, rel=1e-3)


def test_circle_with_aero_matches_closed_form(f1):
    # No load sensitivity and aero balance = weight distribution, so both axles
    # saturate together: m v^2 / R = mu (m g + 0.5 rho ClA v^2). No drag.
    car = simple(f1, cda=0.0, ks=0.0, crr=0.0, balance=f1.mass.weight_dist_front)
    radius = 100.0
    res = simulate_lap(car, circle_track(radius))
    mu, rho, cla, m = car.tyre.mu_y, car.aero.air_density_kgm3, car.aero.cla_m2, car.m
    v_exact = math.sqrt(mu * G / (1 / radius - mu * rho * cla / (2 * m)))
    assert v_exact < build_drive_map(car).v_max_gearing
    assert np.allclose(res.v, v_exact, rtol=1e-4)


def test_circle_with_drag_holds_constant_speed(f1):
    # With drag the rear axle must also push: the corner limit is a bit lower
    # than the pure-lateral one, and the car holds it with no saw-tooth.
    car = simple(f1, lltd=0.25)  # soft front: rear-limited, so the drive force matters
    res = simulate_lap(car, circle_track(100.0))
    no_drag = simulate_lap(simple(car, cda=0.0, crr=0.0), circle_track(100.0))
    assert set(res.limiting_axle) == {"rear"}
    assert np.ptp(res.v) < 1e-6 * res.v.mean()
    assert res.v.mean() < no_drag.v.mean()


def test_lateral_load_transfer_costs_grip_only_with_load_sensitivity(f1):
    from lapsim.tyre import axle_force_capacity
    t = f1.tyre
    even = axle_force_capacity(t.mu_y, 8000.0, t, 0.0)
    uneven = axle_force_capacity(t.mu_y, 8000.0, t, 2500.0)
    lifted = axle_force_capacity(t.mu_y, 8000.0, t, 6000.0)  # inner wheel off the ground
    assert uneven < even and lifted < uneven
    linear = dc.replace(t, load_sensitivity=0.0)
    assert axle_force_capacity(linear.mu_y, 8000.0, linear, 2500.0) == pytest.approx(
        axle_force_capacity(linear.mu_y, 8000.0, linear, 0.0))


def test_lltd_moves_the_balance(f1):
    """More roll stiffness at the front (anti-roll bar) takes grip from the
    front axle: the car turns from rear-limited to front-limited (understeer)."""
    track = circle_track(80.0)
    soft_front = simulate_lap(simple(f1, lltd=0.25), track)
    stiff_front = simulate_lap(simple(f1, lltd=0.75), track)
    assert set(soft_front.limiting_axle) == {"rear"}
    assert set(stiff_front.limiting_axle) == {"front"}
    # Both extremes are slower than a balanced split somewhere in between.
    mid = max(simulate_lap(simple(f1, lltd=x), track).v.mean() for x in np.linspace(0.3, 0.7, 9))
    assert mid > soft_front.v.mean() and mid > stiff_front.v.mean()


def test_scalar_physics_matches_vectorised(f1):
    dm = build_drive_map(f1)
    sc = _Scalar(f1, dm, ers_on=True)
    rng = np.random.default_rng(0)
    for v, ax, drs in zip(rng.uniform(5, 90, 50), rng.uniform(-40, 15, 50), rng.random(50) > 0.5):
        fzf, fzr = axle_loads(f1, v, ax, drs)
        assert sc.loads(v, ax, drs) == pytest.approx((float(fzf), float(fzr)))
        ay = float(rng.uniform(0, 40))
        cyf, cyr, cxf, cxr = axle_capacities(f1, v, ax, ay, drs)
        d_f, d_r = sc.k_lat_f * ay, sc.k_lat_r * ay
        assert sc.cap(sc.muy, sc.loads(v, ax, drs)[0], d_f) == pytest.approx(float(cyf))
        assert sc.cap(sc.mux, sc.loads(v, ax, drs)[1], d_r) == pytest.approx(float(cxr))
        assert sc.drag(v, drs) == pytest.approx(float(aero_forces(f1, v, drs)[1]))
        assert sc.ice_force(v) == pytest.approx(float(dm.ice_force(v)), rel=1e-9)
        assert sc.ers_force(v) == pytest.approx(float(ers_force(f1, v)))


def _corner_then_straight(ds=1.0):
    kappa = np.r_[np.full(150, 1 / 20.0), np.zeros(1200), np.full(150, 1 / 20.0)]
    return from_curvature(kappa, ds)


def test_speed_never_exceeds_corner_limit(f1):
    res = simulate_lap(f1, _corner_then_straight())
    assert np.all(res.v <= res.v_apex + 1e-9)
    assert np.all(res.v > 0)


def test_straight_acceleration_matches_ode(f1):
    """Forward pass on the straight vs an independent ODE integration built
    from the vectorised vehicle functions (traction limit + power + drag)."""
    car = f1
    track = _corner_then_straight()
    res = simulate_lap(car, track)
    dm = build_drive_map(car)
    i0 = 150  # first point of the straight (corner exit)
    v0 = res.v[i0]

    def dvds(_s, y):
        v = max(y[0], 0.1)
        ax = 0.0
        for _ in range(3):
            fzf, fzr = axle_loads(car, v, ax)
            grip = car.tyre.mu_x * fzr * (1 - car.tyre.load_sensitivity * (fzr / 2 / car.tyre.fz_ref_n - 1))
            f = min(float(dm.ice_force(v) + ers_force(car, v)), float(grip))
            ax = (f - float(aero_forces(car, v)[1]) - float(rolling_resistance(car, v))) / car.m
        return [ax / v]

    s_eval = np.arange(0, 600.0, 1.0)
    sol = solve_ivp(dvds, (0, s_eval[-1]), [v0], t_eval=s_eval, rtol=1e-8, max_step=0.5)
    sim = res.extras["v_fwd"][i0:i0 + len(s_eval)]
    assert np.allclose(sim, sol.y[0], rtol=5e-3)


def test_braking_within_grip_limit(f1):
    res = simulate_lap(f1, _corner_then_straight())
    braking = res.regime == "brake"
    assert braking.any()
    # Deceleration can never exceed (total grip + drag + rolling) / m at mu_ref
    # with no load sensitivity, i.e. a loose physical upper bound.
    fzf, fzr = axle_loads(f1, res.v, 0.0)
    _, drag = aero_forces(f1, res.v)
    upper = (f1.tyre.mu_x * (fzf + fzr) + drag + rolling_resistance(f1, res.v)) / f1.m
    assert np.all(-res.ax[braking] <= upper[braking] * 1.05)


def test_drs_reduces_lap_time(f1):
    track = _corner_then_straight()
    base = simulate_lap(f1, track).lap_time
    track.set_drs_zones([(0.12, 0.85)])
    assert simulate_lap(f1, track).lap_time < base


def test_f2_slower_than_f1(f1):
    f2 = load_car(ROOT / "cars" / "f2_2024.yaml")
    track = _corner_then_straight()
    assert simulate_lap(f2, track).lap_time > simulate_lap(f1, track).lap_time


needs_data = pytest.mark.skipif(not tum_csv_path("Spielberg").exists(),
                                reason=f"run scripts/fetch_tracks.py (data in {DATA_DIR})")


@needs_data
def test_mincurv_line_stays_on_track_and_is_smoother():
    centre = build_track("Spielberg", line="centre")
    mincurv = build_track("Spielberg", line="mincurv")
    k2 = lambda t: float(np.sum(t.kappa**2 * t.ds))  # noqa: E731
    assert k2(mincurv) < k2(centre)
    # Every racing-line point lies within the track edges: signed offset from
    # the mid-line between the edges is smaller than half the track width.
    (lx, ly), (rx, ry) = centre.edges["left"], centre.edges["right"]
    mx, my = (lx + rx) / 2, (ly + ry) / 2
    nearest = np.argmin(np.hypot(mincurv.x[:, None] - mx[None, :],
                                 mincurv.y[:, None] - my[None, :]), axis=1)
    half = np.hypot(lx - rx, ly - ry)[nearest] / 2
    offset = np.hypot(mincurv.x - mx[nearest], mincurv.y - my[nearest])
    assert np.all(offset <= half + 0.3)


@needs_data
def test_racing_lines_rank_as_expected(f1):
    times = {line: simulate_lap(f1, build_track("Spielberg", line=line)).lap_time
             for line in ("tum", "mincurv", "centre")}
    assert times["tum"] < times["mincurv"] < times["centre"]


def test_alignment_recovers_start_offset(f1):
    from lapsim.analysis import align_to_reference
    track = _corner_then_straight()
    res = simulate_lap(f1, track)
    # Fake "real" lap: same trace starting 30 % into the lap, 1 % longer.
    k = int(0.3 * len(res.v))
    ref_v = np.roll(res.v_kph, -k)
    ref_s = res.s * 1.01
    shift, sim_on_ref, grid = align_to_reference(res.s, res.v_kph, track.length, ref_s, ref_v)
    assert abs(((shift - 0.7) + 0.5) % 1 - 0.5) < 0.01
    ref_on_grid = np.interp(grid, ref_s / ref_s[-1], ref_v)
    assert np.sqrt(np.mean((sim_on_ref - ref_on_grid) ** 2)) < 3.0


def test_setup_overrides_and_yaml_roundtrip(f1, tmp_path):
    from lapsim.setup import GEAR_SCALE, apply_setup, car_to_yaml, current_setup, setup_changes
    setup = current_setup(f1)
    assert setup_changes(f1, setup) == []
    setup.update({"aero.cla_m2": 5.0, "aero.drs.cda_factor": 0.8, GEAR_SCALE: 1.05,
                  "mass.fuel_kg": 50.0})
    car = apply_setup(f1, setup)
    assert car.aero.cla_m2 == 5.0 and car.aero.drs.cda_factor == 0.8
    assert car.m == pytest.approx(f1.m + 40.0)
    assert car.powertrain.gear_ratios[0] == pytest.approx(f1.powertrain.gear_ratios[0] * 1.05)
    assert f1.aero.cla_m2 != 5.0  # baseline untouched
    assert {p.path for p, _, _ in setup_changes(f1, setup)} == {
        "aero.cla_m2", "aero.drs.cda_factor", GEAR_SCALE, "mass.fuel_kg"}
    path = tmp_path / "car.yaml"
    path.write_text(car_to_yaml(car, "round trip"), encoding="utf-8")
    again = load_car(path)
    track = _corner_then_straight()
    assert simulate_lap(again, track).lap_time == pytest.approx(simulate_lap(car, track).lap_time,
                                                                rel=1e-6)
    with pytest.raises(ValueError):
        apply_setup(f1, {"aero.balance_front": 1.5})


def test_corner_deltas_add_up_to_lap_delta(f1):
    from lapsim.analysis import compare_corners
    from lapsim.setup import apply_setup
    track = from_curvature(np.r_[np.full(120, 1 / 25.0), np.zeros(600), np.full(200, 1 / 120.0),
                                 np.zeros(500), np.full(100, -1 / 40.0), np.zeros(400)], 1.0)
    base = simulate_lap(f1, track)
    new = simulate_lap(apply_setup(f1, {"aero.cla_m2": 4.5}), track)
    rows = compare_corners(base, new, track.kappa)
    assert len(rows) >= 2
    assert sum(r["dt_s"] for r in rows) == pytest.approx(new.lap_time - base.lap_time, abs=5e-3)


def test_app_runs_headless():
    pytest.importorskip("streamlit")
    if not tum_csv_path("Silverstone").exists():
        pytest.skip("Silverstone data not downloaded")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    slider = next(s for s in at.slider if s.label.startswith("Downforce"))
    slider.set_value(5.0).run()
    assert not at.exception
    assert at.metric[0].delta.startswith("+")


# ------------------------------------------------------------------ aero map mode

MAP_FILE = ROOT / "cars" / "aero_maps" / "synthetic_ground_effect.yaml"


@pytest.fixture(scope="module")
def f2():
    return load_car(ROOT / "cars" / "f2_2024.yaml")


def test_aero_map_wings_at_reference_change_nothing():
    from lapsim.aeromap import load_aero_map
    m = load_aero_map(MAP_FILE)
    base = m.coeffs(20.0, 40.0)
    ref = m.coeffs(20.0, 40.0, m.front_wing.reference_deg, m.rear_wing.reference_deg)
    for a, b in zip(base[:3], ref[:3]):
        assert float(a[0]) == pytest.approx(float(b[0]), abs=1e-9)
    more_rear = m.coeffs(20.0, 40.0, m.front_wing.reference_deg, m.rear_wing.reference_deg + 4)
    assert more_rear[1][0] > ref[1][0] and more_rear[2][0] > ref[2][0]  # more CzR, more drag
    _, _, _, inside = m.coeffs([2.0, 20.0], [40.0, 40.0])
    assert inside.tolist() == [False, True]


def test_ride_height_ramp_is_a_fixed_point(f2):
    ramp = f2.aero.ramp
    s = f2.suspension
    assert ramp.frh_mm[0] == pytest.approx(s.ride_height_front_mm)
    assert ramp.rrh_mm[0] == pytest.approx(s.ride_height_rear_mm)
    inside = ramp.inside_map
    assert np.all(np.diff(ramp.frh_mm[inside]) <= 1e-9)  # the car only goes down
    # Residual of the ride-height equations at the converged point.
    i = 60
    q = 0.5 * f2.aero.air_density_kgm3 * ramp.v[i] ** 2
    c_f = 1 / (2 * s.wheel_rate_front_n_mm) + 1 / (2 * s.tyre_rate_n_mm)
    c_r = 1 / (2 * s.wheel_rate_rear_n_mm) + 1 / (2 * s.tyre_rate_n_mm)
    assert ramp.frh_mm[i] == pytest.approx(s.ride_height_front_mm - q * ramp.czf[i] * c_f, abs=0.02)
    assert ramp.rrh_mm[i] == pytest.approx(s.ride_height_rear_mm - q * ramp.czr[i] * c_r, abs=0.02)
    # The balance is read from the map, not fixed: it moves with speed.
    assert np.ptp(ramp.balance_front[: 80]) > 0.01


def test_garage_setup_changes_the_ramp(f2):
    from lapsim.setup import apply_setup
    soft = apply_setup(f2, {"suspension.wheel_rate_front_n_mm": 300.0})
    assert soft.aero.ramp.frh_mm[60] < f2.aero.ramp.frh_mm[60]
    wing = apply_setup(f2, {"aero.rear_wing_deg": f2.aero.rear_wing_deg + 3})
    assert wing.aero.ramp.balance_front[60] < f2.aero.ramp.balance_front[60]
    low = apply_setup(f2, {"suspension.ride_height_front_mm": 12.0,
                           "suspension.wheel_rate_front_n_mm": 250.0})
    assert low.aero.ramp.first_speed_outside() < f2.aero.ramp.first_speed_outside()
    track = _corner_then_straight()
    assert simulate_lap(wing, track).lap_time != simulate_lap(f2, track).lap_time


def test_private_car_with_relative_map_path(tmp_path):
    import shutil
    shutil.copy(MAP_FILE, tmp_path / "my_map.yaml")
    text = (ROOT / "cars" / "f2_2024.yaml").read_text(encoding="utf-8")
    text = text.replace("map_file: aero_maps/synthetic_ground_effect.yaml", "map_file: my_map.yaml")
    (tmp_path / "car.yaml").write_text(text, encoding="utf-8")
    car = load_car(tmp_path / "car.yaml")
    assert car.aero.map.source_file.endswith("my_map.yaml")


def test_aero_map_missing_points_are_filled(tmp_path):
    from lapsim.aeromap import load_aero_map
    doc = {"name": "tiny", "frh_mm": [10, 20], "rrh_mm": [20, 40],
           "czf": [[1.0, None], [1.2, 1.3]], "czr": [[2.0, 2.1], [2.2, 2.3]],
           "cx": [[1.0, 1.0], [1.0, 1.0]]}
    import yaml as _yaml
    (tmp_path / "m.yaml").write_text(_yaml.safe_dump(doc), encoding="utf-8")
    m = load_aero_map(tmp_path / "m.yaml")
    assert np.isfinite(m.czf).all()


def test_scalar_matches_vectorised_in_map_mode(f2):
    from lapsim.vehicle import aero_coeffs
    sc = _Scalar(f2, build_drive_map(f2), ers_on=False)
    for v in (0.0, 13.3, 47.9, 80.2):
        for drs in (False, True):
            vec = [float(x) for x in aero_coeffs(f2, v, drs)]
            assert sc.coeffs(v, drs) == pytest.approx(vec, rel=1e-9)


def test_app_runs_with_map_car():
    pytest.importorskip("streamlit")
    if not tum_csv_path("Silverstone").exists():
        pytest.skip("Silverstone data not downloaded")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    at.sidebar.selectbox[0].set_value("Formula 2 2024 (Dallara F2 2024)").run()
    assert not at.exception
    labels = [s.label for s in at.slider]
    assert any(lab.startswith("Rear wing angle") for lab in labels)
    assert not any(lab.startswith("Downforce ClA") for lab in labels)
    next(s for s in at.slider if s.label.startswith("Rear wing angle")).set_value(31.0).run()
    assert not at.exception
    assert at.metric[0].delta not in (None, "")


# --------------------------------------------------------- M3: grade, ERS, reference

def test_uphill_is_slower_and_helps_braking(f1):
    track = _corner_then_straight()
    flat = simulate_lap(f1, track)
    up = dc.replace(track)
    up.grade = np.full(len(track.s), 0.05)
    hill = simulate_lap(f1, up)
    assert hill.lap_time > flat.lap_time
    from lapsim.qss import _Scalar
    sc = _Scalar(f1, build_drive_map(f1), ers_on=True)
    assert sc.accel(50.0, 0.0, False, 0.05) == pytest.approx(sc.accel(50.0, 0.0, False) - 9.81 * 0.05)
    assert sc.decel(50.0, 0.0, False, 0.05) == pytest.approx(sc.decel(50.0, 0.0, False) + 9.81 * 0.05,
                                                     rel=1e-3)


def test_curvature_filter_keeps_heading_and_lowers_peaks():
    kappa = np.r_[np.zeros(300), np.full(20, 1 / 15.0), np.zeros(300)]
    track = from_curvature(kappa, 1.0)
    smooth = track.with_curvature_filter(10.0)
    assert np.sum(smooth.kappa) == pytest.approx(np.sum(track.kappa), rel=1e-9)  # same turn angle
    assert smooth.kappa.max() < track.kappa.max()
    again = smooth.with_curvature_filter(0.0)  # filters always start from the raw curvature
    assert np.allclose(again.kappa, track.kappa)


def test_ers_energy_limit(f1):
    track = from_curvature(np.r_[np.full(150, 1 / 20.0), np.zeros(2500)], 1.0)
    unlimited = simulate_lap(f1, track, ers_energy_limit=False)
    car = dc.replace(f1, powertrain=dc.replace(
        f1.powertrain, ers=dc.replace(f1.powertrain.ers, deploy_mj_per_lap=unlimited.ers_energy_mj / 2)))
    limited = simulate_lap(car, track)
    assert limited.ers_energy_mj == pytest.approx(unlimited.ers_energy_mj / 2, rel=0.03)
    assert limited.lap_time > unlimited.lap_time
    assert "ers_cut_kph" in limited.extras


@needs_data
def test_fit_transform_recovers_a_rigid_motion():
    from lapsim.reference import fit_transform
    track = build_track("Spielberg")
    rng = np.random.default_rng(1)
    pts = np.c_[track.x, track.y][::7]
    a = np.radians(33.0)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    moved = (pts - 120.0) @ rot.T + rng.normal(0, 0.5, pts.shape)  # FastF1-like frame
    tf = fit_transform(moved, track)
    assert tf.mean_error_m < 1.0
    assert np.abs(tf.apply(moved) - pts).mean() < 1.0


def _fake_reference(car, track):
    from lapsim.reference import RefSession, ReferenceOnTrack, RigidTransform
    res = simulate_lap(car, track)
    ses = RefSession(folder=Path("fake_00_Nowhere_Q"), year=2025, event="Fake", location="Nowhere",
                     session="Q", laps=[])
    n = len(track.s)
    return ReferenceOnTrack(session=ses, track=track, transform=RigidTransform(np.eye(2), np.zeros(2)),
                            v_kph=res.v_kph, v_kph_laps=res.v_kph[None, :], throttle=np.full(n, 100.0),
                            brake=np.zeros(n), drs=np.zeros(n, bool), z_m=np.zeros(n),
                            grade=np.zeros(n), lap_time_s=res.lap_time, lap_times_s=[res.lap_time])


def test_shifted_reference_rolls_the_trace(f1):
    ref = _fake_reference(f1, _corner_then_straight())
    moved = ref.shifted(10.0)
    assert np.allclose(moved.v_kph, np.roll(ref.v_kph, 10))
    assert moved.shift_m == pytest.approx(10.0)


def test_calibration_recovers_known_parameters(f1):
    from lapsim.calibration import ALL_PARAMS, apply_params, fit
    kappa = np.r_[np.full(80, 1 / 18.0), np.zeros(500), np.full(250, 1 / 110.0), np.zeros(600),
                  np.full(120, -1 / 45.0), np.zeros(400)]
    track = from_curvature(kappa, 2.0)
    truth = {"cla_m2": 6.4, "mu_y": 2.05}
    ref = _fake_reference(apply_params(f1, truth), track)
    res = fit(f1, [ref], [ALL_PARAMS["cla_m2"], ALL_PARAMS["mu_y"]], stride=2)
    assert res.values["cla_m2"] == pytest.approx(truth["cla_m2"], rel=0.03)
    assert res.values["mu_y"] == pytest.approx(truth["mu_y"], rel=0.02)


# ------------------------------------------------------- M4: tyre energy, lifts

def test_magic_formula_inverse_roundtrip():
    from lapsim.tyre_energy import slip_from_utilisation, utilisation_from_slip
    u = np.linspace(0, 1, 21)
    for c in (1.3, 1.6):
        s = slip_from_utilisation(u, c)
        assert np.allclose(utilisation_from_slip(s, c), u, atol=1e-9)
        assert s[-1] == pytest.approx(1.0)  # full utilisation = peak slip
        # Slip rises steeply near the peak: the last 10 % of grip costs much more
        # slip than the first 10 %.
        assert (s[-1] - s[-3]) > 5 * (s[2] - s[0])


def test_tyre_energy_wheels_and_axles(f1):
    from lapsim.tyre_energy import tyre_energy
    track = circle_track(80.0)  # left turn
    res = simulate_lap(f1, track)
    e = tyre_energy(f1, res)
    assert np.allclose(e.front_per_m + e.rear_per_m, e.total_per_m)
    fl, fr, rl, rr = (e.per_wheel_kj[w] for w in ("FL", "FR", "RL", "RR"))
    assert fr > fl and rr > rl  # outer (right) tyres work harder in a left turn
    assert sum(e.per_wheel_kj.values()) == pytest.approx(e.total_kj)


def test_tyre_energy_grows_faster_than_force(f1):
    """Same corner at 95 % and 70 % of the limit speed: lateral force scales
    with v^2, energy must scale much faster because slip rises near the peak."""
    from lapsim.tyre_energy import tyre_energy
    track = circle_track(80.0)
    fast = simulate_lap(f1, track)
    cap = np.full(len(track.s), 0.70 * fast.v.mean())
    slow = simulate_lap(f1, track, speed_cap=cap)
    e_fast = tyre_energy(f1, fast).total_kj
    e_slow = tyre_energy(f1, slow).total_kj
    force_ratio = (fast.v.mean() / slow.v.mean()) ** 2
    assert e_fast / e_slow > 2 * force_ratio


def test_corner_segments_cover_the_lap(f1):
    from lapsim.tyre_energy import energy_by_corner, tyre_energy
    track = from_curvature(np.r_[np.full(120, 1 / 25.0), np.zeros(600), np.full(200, 1 / 120.0),
                                 np.zeros(500), np.full(100, -1 / 40.0), np.zeros(400)], 1.0)
    res = simulate_lap(f1, track)
    e = tyre_energy(f1, res)
    rows = energy_by_corner(res, e)
    assert len(rows) >= 2
    assert sum(r["total_kj"] for r in rows) == pytest.approx(e.total_kj, rel=1e-9)


def test_lifting_costs_time_and_saves_energy(f1):
    from lapsim.tyre_energy import lift_sensitivity
    track = from_curvature(np.r_[np.full(120, 1 / 25.0), np.zeros(600), np.full(200, 1 / 120.0),
                                 np.zeros(500), np.full(100, -1 / 40.0), np.zeros(400)], 1.0)
    small, base = lift_sensitivity(f1, track, dv_kph=3)
    big, _ = lift_sensitivity(f1, track, dv_kph=10, baseline=base)
    assert all(r.dt_s > 0 and r.de_total_kj > 0 for r in small)
    by_corner = {r.corner: r for r in small}
    for r in big:
        assert r.dt_s > by_corner[r.corner].dt_s
        assert r.de_total_kj > by_corner[r.corner].de_total_kj
    assert small == sorted(small, key=lambda r: r.kj_per_tenth, reverse=True)


def test_app_lift_ranking():
    pytest.importorskip("streamlit")
    if not tum_csv_path("Silverstone").exists():
        pytest.skip("Silverstone data not downloaded")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    next(b for b in at.button if b.label == "Compute lift ranking").click().run()
    assert not at.exception
    assert at.success and "Best place to lift" in at.success[0].value


# ------------------------------------------- FastF1 tracks and official corners

def _figure_eight(n=2000, a=300.0):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x, y = a * np.sin(t), a * np.sin(t) * np.cos(t)  # lemniscate of Gerono: crosses at (0, 0)
    from lapsim.track import Track, curvature_closed, resample_closed
    x, y, _ = resample_closed(x, y, 2.0)
    seg = np.hypot(np.diff(np.r_[x, x[0]]), np.diff(np.r_[y, y[0]]))
    return Track("eight", s=np.r_[0, np.cumsum(seg)[:-1]], x=x, y=y,
                 kappa=curvature_closed(x, y), ds=seg)


def test_ordered_projection_stays_on_its_branch_at_a_crossing():
    from lapsim.reference import project
    track = _figure_eight()
    rng = np.random.default_rng(3)
    # Samples of one lap, starting a quarter lap away from the crossing (a real
    # lap starts at the finish line, not on the bridge).
    idx = (np.arange(0, len(track.s), 5) + len(track.s) // 4) % len(track.s)
    pts = np.c_[track.x[idx], track.y[idx]] + rng.normal(0, 1.5, (len(idx), 2))
    s_ord, _ = project(track, pts, ordered=True)
    err = np.abs((s_ord - track.s[idx] + track.length / 2) % track.length - track.length / 2)
    assert err.max() < 10.0  # never jumps to the other branch
    # A sample right at the crossing is equally close to both branches; the
    # ordered projection keeps the branch the lap is on.
    k = int(np.argmin(np.hypot(track.x, track.y)))  # crossing point on this branch
    seq = np.r_[np.arange(k - 300, k, 5), [k]] % len(track.s)
    pts = np.c_[track.x[seq], track.y[seq]]
    s_seq, _ = project(track, pts, ordered=True)
    assert abs((s_seq[-1] - track.s[k] + track.length / 2) % track.length - track.length / 2) < 10


def test_official_corner_labels():
    from lapsim.analysis import find_corners
    kappa = np.r_[np.zeros(300), np.full(60, 1 / 30.0), np.zeros(400),
                  np.full(40, -1 / 25.0), np.full(40, 1 / 25.0), np.zeros(500)]
    track = from_curvature(kappa, 1.0)
    # Official turns: T1 in the first corner, T2/T3 in the chicane, T4 far away.
    track.official_corners = (["1", "2", "3", "4"], np.array([330.0, 775.0, 805.0, 1300.0]))
    f1 = load_car(ROOT / "cars" / "f1_2025.yaml")
    res = simulate_lap(f1, track)
    labels = [c.label for c in find_corners(res, res.extras["kappa"])]
    assert labels[0] == "T1"
    assert any(lab in ("T2-T3", "T2", "T3") for lab in labels[1:])
    assert "T4" not in labels  # no corner there
    track.official_corners = None
    res = simulate_lap(f1, track)
    assert [c.label for c in find_corners(res, res.extras["kappa"])][0] == "C1"


REF_SPIELBERG = ROOT / "data" / "reference" / "2025_11_Spielberg_Q"


@pytest.mark.skipif(not (REF_SPIELBERG.exists() and tum_csv_path("Spielberg").exists()),
                    reason="needs exported FastF1 data and the TUM Spielberg track")
def test_line_rebuilt_from_fastf1_matches_tum(f1):
    from lapsim.f1tracks import line_from_session
    from lapsim.reference import load_session
    from lapsim.track import Track, curvature_closed
    x, y, z = line_from_session(load_session(REF_SPIELBERG))
    seg = np.hypot(np.diff(np.r_[x, x[0]]), np.diff(np.r_[y, y[0]]))
    rebuilt = Track("rebuilt", s=np.r_[0, np.cumsum(seg)[:-1]], x=x, y=y,
                    kappa=curvature_closed(x, y, 0.1), ds=seg)
    tum = build_track("Spielberg", attach_f1=False)
    assert rebuilt.length == pytest.approx(tum.length, rel=0.01)
    assert np.ptp(z) == pytest.approx(63, abs=8)  # Red Bull Ring elevation
    assert simulate_lap(f1, rebuilt).lap_time == pytest.approx(simulate_lap(f1, tum).lap_time, rel=0.015)


# ------------------------------------------------------- M5: downforce and balance

def test_drag_polar_follows_downforce(f1):
    from lapsim.setup import apply_setup, setup_params
    assert f1.aero.has_polar
    assert f1.aero.cda_m2 == pytest.approx(f1.aero.polar_cda0_m2 + f1.aero.polar_k * f1.aero.cla_m2**2)
    more = apply_setup(f1, {"aero.cla_m2": f1.aero.cla_m2 * 1.2})
    assert more.aero.cda_m2 > f1.aero.cda_m2
    assert "aero.cda_m2" not in {p.path for p in setup_params(f1)}  # derived, not a control


def _straight_heavy():
    return from_curvature(np.r_[np.full(80, 1 / 40.0), np.zeros(1500), np.full(80, 1 / 40.0),
                                np.zeros(1500)], 2.0)


def _twisty():
    bits = []
    for r in (25, -30, 35, -28, 22, -40, 30, -26):
        bits += [np.full(40, 1 / r), np.zeros(120)]
    return from_curvature(np.concatenate(bits), 2.0)


def test_downforce_optimum_moves_with_the_circuit(f1):
    from lapsim.aero_opt import sweep
    fast = sweep(f1, _straight_heavy(), n_levels=9, optimise_balance=False)
    slow = sweep(f1, _twisty(), n_levels=9, optimise_balance=False)
    assert fast.best_value < slow.best_value
    # Downforce buys corner time; on long straights it costs time and top speed.
    # (On short straights after slow corners it can even help, through traction.)
    assert fast.levels[-1].t_corners < fast.levels[0].t_corners
    assert fast.levels[-1].t_straights > fast.levels[0].t_straights
    assert fast.levels[-1].v_max_kph < fast.levels[0].v_max_kph
    assert slow.levels[-1].t_corners < slow.levels[0].t_corners
    for res in (fast, slow):
        for q in res.levels:
            assert q.t_corners + q.t_straights == pytest.approx(q.lap_time, rel=1e-9)


def test_balance_sweep_never_worse_than_level_optimum(f1):
    from lapsim.aero_opt import sweep
    res = sweep(f1, _twisty(), n_levels=7, n_balance=7)
    assert res.best_balance.lap_time <= res.best_level.lap_time + 1e-9
    assert len({round(p.balance_front, 3) for p in res.balance}) == 7


def test_sweep_needs_a_polar(f1):
    from lapsim.aero_opt import sweep
    no_polar = dc.replace(f1, aero=dc.replace(f1.aero, polar_cda0_m2=None, polar_k=None))
    with pytest.raises(ValueError):
        sweep(no_polar, _twisty(), n_levels=5)


def test_f2_wing_sweep(f2):
    from lapsim.aero_opt import sweep
    res = sweep(f2, _straight_heavy(), n_levels=5, optimise_balance=False)
    assert res.kind == "wings"
    assert res.levels[-1].cla_m2 > res.levels[0].cla_m2
    assert res.levels[-1].cda_m2 > res.levels[0].cda_m2


def test_app_downforce_tab():
    pytest.importorskip("streamlit")
    if not tum_csv_path("Silverstone").exists():
        pytest.skip("Silverstone data not downloaded")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=150).run()
    next(b for b in at.button if b.label == "Find optimum downforce").click().run()
    assert not at.exception
    assert at.success and "Optimum level" in at.success[0].value


# ------------------------------------------------------ M5: polar from real data

def test_with_polar_passes_through_the_reference(f1):
    from lapsim.polar import with_polar
    car = with_polar(f1, 0.01, cla_ref=8.0, cda_ref=1.4)
    assert car.aero.polar_cda0_m2 == pytest.approx(1.4 - 0.01 * 64)
    from lapsim.setup import apply_setup
    assert apply_setup(car, {"aero.cla_m2": 8.0}).aero.cda_m2 == pytest.approx(1.4)


def test_score_slope_rank_and_centring():
    from lapsim.polar import score_slope
    team = {"a": 1.3, "b": 1.5, "c": 1.9}
    model = {"a": 1.6, "b": 1.8, "c": 2.2}  # same ranking, offset by +0.3
    s = score_slope(0.01, 8.0, {k: 0 for k in team}, model, team, {k: False for k in team})
    assert s.spearman == pytest.approx(1.0)
    assert s.centred_rmse == pytest.approx(0.0, abs=1e-12)


def test_session_aero_fit_recovers_drag_and_downforce(f1):
    from lapsim.calibration import fit_session_aero, without_polar
    kappa = np.r_[np.full(80, 1 / 18.0), np.zeros(700), np.full(250, 1 / 110.0), np.zeros(600),
                  np.full(120, -1 / 45.0), np.zeros(400)]
    track = from_curvature(kappa, 2.0)
    truth = without_polar(f1)
    truth = dc.replace(truth, aero=dc.replace(truth.aero, cla_m2=6.2, cda_m2=1.55))
    from lapsim.car import finalize_car
    ref = _fake_reference(finalize_car(truth), track)
    r = fit_session_aero(f1, ref, "synthetic")
    assert r.cda_m2 == pytest.approx(1.55, rel=0.03)
    assert r.cla_m2 == pytest.approx(6.2, rel=0.05)


# ------------------------------------------------------ M6: F2 timing data

SECTOR_TEXT = """Qualifying Session Sector Analysis
LAP TIME KM/H TIME KM/H TIME KM/H TIME LAP TIME KM/H TIME KM/H TIME KM/H TIME
1 225.4 52.296 216.9 29.688 217.3 15:02:41 11 40.975 211.1 51.083 213.7 36.114 223.9 2:08.172
13 31.243 288.6 41.358 232.2 27.400 221.3 1:40.001 12 31.300 285.0 41.254 232.2 27.625 220.0 1:40.179
14 31.000 290.0 41.000 233.0 27.000 222.0 1:39.500
15 P 23.820 181.9 47.935 138.0 43.205 1:54.960
2 69.394 179.6 27.033 222.2 51.176 219.5 2:27.603
13 31.243 288.6 41.358 232.2 27.400 221.3 1:40.001
"""


def test_sector_analysis_parser():
    from lapsim.f2timing import parse_sector_analysis
    laps = parse_sector_analysis(SECTOR_TEXT)
    times = sorted(lp.lap_time_s for lp in laps)
    # out lap, pit lap and the row whose sectors don't add up (14) are dropped;
    # the row read twice counts once
    assert times == pytest.approx([100.001, 100.179, 128.172, 147.603])
    best = min(laps, key=lambda lp: lp.lap_time_s)
    assert best.sectors_s == pytest.approx((31.243, 41.358, 27.4))
    assert best.speeds_kph == pytest.approx((288.6, 232.2, 221.3))


def test_classification_drops_deleted_laps_and_trap_median():
    from lapsim.f2timing import build_target, parse_classification, parse_sector_analysis, parse_speed_trap
    cls = parse_classification("NO DRIVER NAT TEAM TIME LAPS\n"
                               "1 5 Zane MALONEY Rodin Motorsport 1:40.179 12 100.000 15:44:05\n"
                               "2 4 Andrea Kimi ANTONELLI PREMA Racing 2:08.172 13 1.2 15:40:00\n")
    assert [c[2] for c in cls] == pytest.approx([100.179, 128.172])
    trap = parse_speed_trap("SPEED TRAP KM/H\n1 5 Z. MALONEY 296.7\n2 9 K. MAINI 295.0\n"
                            "3 14 E. FITTIPALDI 294.9\nINTERMEDIATE 1 KM/H\n1 5 Z. MALONEY 250.0\n")
    assert trap == [296.7, 295.0, 294.9]
    t = build_target(2024, 12, "Silverstone", parse_sector_analysis(SECTOR_TEXT), cls, trap, n_best=1)
    assert t.lap_time_s == pytest.approx(100.179)  # 1:40.001 is not classified (deleted)
    assert t.speeds_kph["ST"] == pytest.approx(295.0)


def test_sim_sectors_add_up_and_points_read_the_speed(f1):
    from lapsim.f2timing import TimingPoints, timing_from_result
    track = _corner_then_straight()
    res = simulate_lap(f1, track)
    L = track.length
    pts = TimingPoints(finish_m=0.8 * L, sector1_m=0.1 * L, sector2_m=0.5 * L,
                       speed_m={"I1": 0.3 * L, "FL": 0.8 * L}, match_rms_kph={})
    sim = timing_from_result(res, pts)
    assert sum(sim.sectors_s) == pytest.approx(res.lap_time, rel=1e-6)
    i = int(np.argmin(np.abs(res.s - 0.3 * L)))
    assert sim.speeds_kph["I1"] == pytest.approx(res.v_kph[i], abs=2.0)


def test_aero_map_scale_and_f2_params(f2, tmp_path):
    from lapsim.f2timing import apply_f2_params
    from lapsim.setup import car_to_yaml
    c = apply_f2_params(f2, {"downforce_scale": 1.2, "drag_scale": 0.9, "mu_y": 1.9})
    assert c.aero.ramp.czt[0] == pytest.approx(1.2 * f2.aero.ramp.czt[0], rel=1e-6)  # static: same heights
    assert c.aero.ramp.cx[0] == pytest.approx(0.9 * f2.aero.ramp.cx[0], rel=1e-6)
    assert c.aero.ramp.czt[-1] > 1.2 * f2.aero.ramp.czt[-1] * 0.99  # more downforce, lower, ground effect
    assert c.tyre.mu_y == 1.9
    path = tmp_path / "cars" / "f2_scaled.yaml"
    path.parent.mkdir()
    (path.parent / "aero_maps").mkdir()
    import shutil
    shutil.copy(ROOT / "cars" / f2.aero.map_file, path.parent / f2.aero.map_file)
    path.write_text(car_to_yaml(c), encoding="utf-8")
    back = load_car(path)
    assert (back.aero.map_cz_scale, back.aero.map_cx_scale) == (1.2, 0.9)


def test_speed_trap_parser_with_lists_side_by_side():
    from lapsim.f2timing import parse_speed_trap
    text = ("SPEED TRAP KM/H FINISH LINE KM/H INTERMEDIATE 1 KM/H\n"
            "1 16 A. CORDEEL 287.1 5 O. GOETHE 224.7 21 C. SHIELDS 282.9\n"
            "2 22 S. MEGUETOUNIF 286.4 22 S. MEGUETOUNIF 223.9 1 L. FORNAROLI 282.0\n"
            "3 2 Z. O'SULLIVAN 285.9 9 S. MONTOYA 223.2\n"
            "1 16 A. CORDEEL 287.1\n")  # the same page read again in halves
    assert parse_speed_trap(text) == [287.1, 286.4, 285.9]
