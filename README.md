# lapsim-qss

Quasi-steady-state (QSS) lap time simulator for single-seaters. One solver, one
YAML file per car: `cars/f1_2025.yaml`, `cars/f2_2024.yaml`, ...

The goal is a performance-engineering tool rather than a lap-time number:

- **Tyre management:** which corners the driver should lift in to save the most tyre energy for the least lap time *(planned, M4)*.
- **Optimum downforce per circuit:** a sweep of downforce levels along a fitted drag polar, separating the time gained in corners from the time lost on straights *(planned, M5)*.

Results are model outputs. They should be read as sensitivities with
uncertainty, not as exact values.

![F1 2025 at Silverstone](docs/img/f1_silverstone_map.png)

![F1 vs F2 speed trace at Silverstone](docs/img/f1_vs_f2_silverstone_speed.png)

## Status

| Milestone | Content | Status |
|---|---|---|
| M1 | Track pipeline (TUM), car YAMLs, QSS solver with two axles, tests | **done** |
| UI | Streamlit setup tool (car, track, setup, comparison vs baseline) | **done** |
| M2 | Lateral load transfer per wheel (roll-stiffness distribution), load-sensitive tyres per wheel | **done** |
| Aero map | Aero map mode: ride-height ramp (springs + tyres), wing angles, balance read from the map | **done** |
| M3 | F1 calibration with FastF1: power and CdA from full-throttle acceleration, mu and ClA from slow vs fast corners | |
| M4 | Tyre-energy proxy (sliding power via an inverse simplified Magic Formula) and corner ranking: energy saved per tenth lost | |
| M5 | Drag polar, downforce sweep, speed-trap validation, race criteria (top speed, tyre energy) | |
| M6 | F2 calibration from lap times, sectors and speed traps (no public telemetry) | |
| M7 | ERS deployment within the per-lap energy limit (greedy on dt/dE) | |
| Later | Pitch under braking/acceleration in the aero map, transient bicycle / four-wheel model, optimal-control lap | |

## Quick start (Windows, Python 3.12)

```bash
py -3.12 -m pip install -r requirements.txt
py -3.12 scripts/fetch_tracks.py                     # downloads the TUM track database to data/tum/
py -3.12 -m pytest                                   # 27 tests
py -3.12 -m streamlit run app.py                     # interactive setup tool in the browser
```

### Setup tool (Streamlit)

![Setup tool](docs/img/app_speed_trace.png)

![Aero vs speed with an aero map](docs/img/app_aero_ramp.png)

The app lets you pick a car, a track (it downloads missing tracks for you) and
a driven line, add DRS zones, and change the setup. The controls depend on the
car's aero model:

- **Aero map cars (e.g. the F2):** garage setup. Front and rear wing angles,
  static ride heights, wheel rates and roll-stiffness distribution. Downforce,
  drag and balance follow from the aero map at the ride heights the car reaches
  at each speed.
- **Constant-aero cars (e.g. the F1):** ClA, CdA, aero balance and
  roll-stiffness distribution.
- **Both:** fuel, weight distribution, CG height, DRS efficiency, tyre grip and
  load sensitivity, gearing, ERS power and brake force.

Deep links select a car and a track: `http://localhost:8501/?car=f2_2024&track=Monza`.

Every change is compared with the baseline car file. The app shows:

- lap time and its delta;
- speed and gear traces;
- a cumulative Δt trace along the lap;
- a track map coloured by speed, or by speed change;
- a per-corner table, whose Δt values add up to the lap delta, with the axle that limits each corner;
- ride heights, downforce, aero balance and L/D vs speed. A warning appears when the setup takes the car outside the aero map (too low or too soft).

The modified setup can be downloaded as a new car YAML.

The app only draws. Setup changes, simulation, corner comparison and YAML
export all live in the `lapsim` package (`lapsim/setup.py`,
`lapsim/analysis.py`). A future REST API (FastAPI) with a separate front end can
reuse them unchanged.

### Command line

```bash
py -3.12 scripts/run_lap.py --car cars/f1_2025.yaml --track Silverstone --compare cars/f2_2024.yaml
```

`run_lap.py` prints lap time, top speed and a corner table (minimum speed and
which axle limits the corner). It also saves a track map, the speed trace and
the full profile as CSV in `outputs/`.

Validation against a real lap (needs internet access for FastF1 on the first run):

```bash
py -3.12 scripts/validate_fastf1.py --year 2025 --gp Austria --track Spielberg
```

The script aligns the simulated lap to the real fastest lap: it finds the
start offset by cross-correlating the speed traces and rescales the distance.
It then reports the lap-time delta and the speed RMSE, and saves an overlay plot.

## Model

**Track.** Centreline and widths come from the
[TUM racetrack-database](https://github.com/TUMFTM/racetrack-database). The
data are resampled at 2 m with a periodic smoothing spline. Curvature is taken
from the spline derivatives, not from finite differences of noisy X/Y. Three
driven lines are available:

- `tum`: TUM's published racing line (default).
- `mincurv`: our own minimum-curvature line. It is a convex QP over the lateral offsets within the track limits, solved with OSQP.
- `centre`: the centreline.

Racing-line choice is worth seconds. With the F1 car at Spielberg, the order is
`tum` < `mincurv` < `centre`, and a test checks it.

**Car.** The car has four wheels on two axles; it is not a point mass. Each
axle's vertical load is the sum of three terms: its share of static weight, its
share of downforce and the longitudinal load transfer `m·ax·h/L`. The lateral
load transfer `m·ay·h` is split between the axles by the roll-stiffness
distribution (`suspension.lltd_front`) and divided by each track width, so the
outer wheel gains load and the inner one loses it, possibly lifting. Grip is
computed per wheel:

- Load-sensitive friction: `mu(Fz) = mu_ref · max(1 − k·(Fz/Fz_ref − 1), mu_min)` per tyre. Because of it, an axle with an uneven left/right split has less total grip. That is why moving roll stiffness (anti-roll bars) between the axles moves the balance; a test checks that the car goes from rear-limited to front-limited as LLTD rises.
- Friction ellipse between lateral and longitudinal force.
- Steady-state lateral demand per axle from yaw-moment balance: `Fy_front = m·ay·(weight fraction on the front axle)`.
- The car is rear-wheel drive. The drive force is the best gear's wheel force, taken from the engine torque curve and the overall ratios, plus ERS power, and capped by the rear-axle grip left over by the ellipse.
- Braking uses both axles with ideal balance, capped by the brake-system force.
- DRS scales ClA and CdA inside zones given as lap fractions.

**Aero, two models.**

- `constant`: ClA, CdA and aero balance are fixed.
- `map`: an aero map gives CzF·S, CzR·S and Cx·S on a grid of front/rear ride heights, with wing angles applied as deltas. For each speed the solver finds the ride heights where the downforce compressing springs and tyres matches the height it produces: `FRH = FRH0 − F_front·(1/(2·k_wheel) + 1/(2·k_tyre))`, and the same at the rear. It iterates this to a fixed point. Downforce, drag and aero balance are then read from the map, so the balance moves with speed instead of being chosen. Static ride heights, wheel rates and wing angles become setup parameters. Pitch under braking/acceleration and fuel burn are not modelled yet.

The public aero map (`cars/aero_maps/synthetic_ground_effect.yaml`) is
**synthetic**: an analytic shape generated by `scripts/make_synthetic_aeromap.py`
with ground-effect behaviour (a floor optimum, then stall when the car gets too
low; rake; the front wing gaining load in ground effect; a parabolic drag polar)
and F2-like magnitudes. It is not measured data.

**Private data.** Real aero maps (team or manufacturer data) usually cannot be
published. Put them, with the car files that use them, in `cars/private/`,
which git ignores; the app lists those cars with a "(private)" tag. The
`map_file` path is relative to the car file. Missing map points (`null`) are
filled from the nearest valid point.

**Solver.**

1. Corner speed limit by bisection. Both axles must hold the lateral force, and the rear axle must also produce the drive force that balances drag at that speed.
2. Forward pass at full throttle and backward pass at full braking, each run over two laps so the start/finish line joins smoothly.
3. The speed profile is the minimum of the three.

A lap takes about 0.1 s.

**Checks (tests).**

- Constant-radius circle matches `v = sqrt(mu·g·R)` and the closed form with downforce.
- Acceleration on a straight matches an independent ODE integration.
- The scalar fast path matches the vectorised physics.
- Braking stays within the grip bound.
- DRS reduces the lap time.
- The racing line stays inside the track edges.
- Lap alignment recovers a known start offset.

## Current numbers (uncalibrated parameters)

These were produced with the estimated parameters in `cars/` and the TUM line,
with no DRS. The F2 uses the synthetic aero map. Lateral load transfer (M2) made
both cars about 2 % slower than in M1, because grip parameters were estimated
without it; recalibrating them is milestone M3.

| Track | Length [m] | F1 2025 | Vmax F1 [km/h] | F2 2024 | Vmax F2 [km/h] |
|---|---|---|---|---|---|
| Spielberg | 4285 | 1:06.471 | 326 | 1:16.283 | 285 |
| Silverstone | 5800 | 1:27.160 | 329 | 1:40.685 | 288 |
| Spa | 6939 | 1:44.613 | 334 | 2:00.255 | 295 |
| Budapest | 4318 | 1:18.300 | 324 | 1:30.226 | 283 |
| Monza | 5758 | 1:22.348 | 333 | 1:34.550 | 294 |
| Catalunya* | 4573 | 1:18.541 | 331 | 1:30.563 | 290 |

For reference, the 2025 F1 pole times were 1:24.892 at Silverstone and 1:03.971
at the Red Bull Ring. Monza uses the same medium-downforce aero as every other
track, so it is slower than reality. \*The TUM Catalunya layout still has the
final-sector chicane, which F1 dropped in 2023.

## Car parameters

Each value in the YAML files is tagged:

- `[reg]` / `[spec]`: regulations or the official specification, e.g. F1 2025 minimum mass of 800 kg; F2 2024 wheelbase of 3135 mm and 620 hp at 8750 rpm.
- `[deriv]`: derived from a rule plus an estimate, e.g. the F1 torque curve shaped by the fuel-flow limit.
- `[est]`: engineering estimate, to be calibrated.
- `[check]`: public sources disagree, e.g. the F2 2024 mass.

F2 has no public telemetry. Its parameters come from published specifications
and will be calibrated from lap times, sectors and speed traps only, so they
are less certain than the F1 ones.

## Limitations

- A QSS solver has no transients: no yaw dynamics and no slip build-up.
- Aero coefficients are effective values. There is no aero map (ride height, rake, yaw, dirty air).
- Roll-stiffness distribution is a single number (LLTD). Roll centres, anti-roll geometry and camber are lumped into it. There is no shift time.
- The aero map ignores pitch, roll and yaw: ride heights come from downforce only, not from braking dive or cornering roll.
- F1 ERS is applied at full power whenever it helps. The deployed energy is reported against the 4 MJ energy-store limit; MGU-H → MGU-K energy, which is unlimited, is not modelled.
- Wear depends on more than energy (temperature, sliding).

## Data and references

- TUMFTM/racetrack-database (LGPL-3.0): track centrelines, widths and racing lines. It is downloaded by `scripts/fetch_tracks.py` and not redistributed in this repo.
- TUMFTM/laptime-simulation: reference QSS implementation in Python.
- FastF1: F1 timing and telemetry used for validation.
