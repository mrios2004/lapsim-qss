# lapsim-qss

Quasi-steady-state (QSS) lap time simulator for single-seaters. One solver, one
YAML file per car: `cars/f1_2025.yaml`, `cars/f2_2024.yaml`, ...

The goal is a performance-engineering tool rather than a lap-time number:

- **Tyre management:** which corners the driver should lift in to save the most tyre energy for the least lap time ([M4](#tyre-management-m4)).
- **Optimum downforce per circuit:** a sweep of downforce levels along a drag polar, separating the time gained in corners from the time lost on straights, plus the best aero balance ([M5](#optimum-downforce-and-aero-balance-m5)).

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
| M3 | F1 calibration against FastF1 laps (4 circuits, leave-one-out validation) | **done** |
| M4 | Tyre-energy proxy (sliding power via an inverse simplified Magic Formula) and corner ranking: energy saved per tenth lost | **done** |
| Tracks | Lines rebuilt from FastF1 positions (all 24 circuits of 2025), official corner labels, real elevation | **done** |
| M5 | Drag polar fitted to the 2025 season, downforce sweep and aero balance per circuit, race criteria (top speed, tyre energy) | **done** |
| M6 | F2 calibration from FIA timing: sector times and speed traps (no public telemetry) | in progress: pipeline and tests done, fit pending the 2024–2025 data |
| M7 | ERS deployment within the per-lap energy limit (greedy on dt/dE) | partly: cut-off speed strategy |
| Later | Pitch under braking/acceleration in the aero map, transient bicycle / four-wheel model, optimal-control lap | |

## Quick start (Windows, Python 3.12)

```bash
py -3.12 -m pip install -r requirements.txt
py -3.12 scripts/fetch_tracks.py                     # downloads the TUM track database to data/tum/
py -3.12 -m pytest                                   # 57 tests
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
- tyre energy per wheel, a map of where the tyres slide, energy per corner and axle, and the lift ranking: where the driver should lift to save the most tyre energy for the least time (M4);
- the optimum downforce level and aero balance for the circuit, with the corner/straight trade-off, top speed and tyre energy at every level. One button applies the optimum to the setup (M5);
- ride heights, downforce, aero balance and L/D vs speed. A warning appears when the setup takes the car outside the aero map (too low or too soft).

The modified setup can be downloaded as a new car YAML.

The app only draws. Setup changes, simulation, corner comparison and YAML
export all live in the `lapsim` package (`lapsim/setup.py`,
`lapsim/analysis.py`). A future REST API (FastAPI) with a separate front end can
reuse them unchanged.

### Command line

```bash
py -3.12 scripts/run_lap.py --car cars/f1_2025.yaml --track Silverstone --compare cars/f2_2024.yaml
py -3.12 scripts/run_lap.py --car cars/f1_2025_calibrated.yaml --track Spielberg --lift 5   # tyre energy + lift ranking
py -3.12 scripts/aero_sweep.py --car cars/f1_2025_calibrated.yaml --track Monza           # optimum downforce + balance
py -3.12 scripts/aero_sweep.py --car cars/f1_2025_calibrated.yaml --track all --no-balance
```

`run_lap.py` prints lap time, top speed and a corner table (minimum speed and
which axle limits the corner). It also saves a track map, the speed trace and
the full profile as CSV in `outputs/`.

### Real data: tracks, validation and calibration

```bash
py -3.12 scripts/export_reference.py --season 2025   # FastF1 -> data/reference/ (top-3 laps per qualifying)
py -3.12 scripts/build_tracks.py                     # lines, official corners, elevation -> data/tracks_f1/
py -3.12 scripts/calibrate.py                        # fit + leave-one-out -> cars/f1_2025_calibrated.yaml
py -3.12 scripts/fit_polar.py --write                # drag polar from the teams' 2025 choices (10-20 min)
py -3.12 scripts/fetch_f2_timing.py                  # FIA F2 timing PDFs -> data/f2_timing/ (2024, 2025)
py -3.12 scripts/calibrate_f2.py                     # F2 fit on 2025, check on 2024 -> cars/f2_2024_calibrated.yaml
py -3.12 scripts/validate_fastf1.py --reference-dir data/reference/2025_08_Monaco_Q --car cars/f1_2025_calibrated.yaml
```

The first two commands and `fetch_f2_timing.py` need internet access. The
exported data stay local: `data/reference/` and `data/f2_timing/` are ignored by git.

`export_reference.py` saves the fastest lap of the top three qualifiers in
each session: telemetry, X/Y/Z positions, sectors, speed traps and weather.
`calibrate.py` then fits the car to all sessions at once. See
[M3 below](#calibration-m3) and the full
[calibration report](docs/calibration_report.md).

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

## Calibration (M3)

**Data.** The fastest laps of the top three qualifiers in four 2025 sessions:
Red Bull Ring, Silverstone, Spa and Hungaroring.

**How real laps are placed on the simulated track.** The FastF1 X/Y frame is
aligned to the TUM track with a rigid transform (coarse rotation search plus
ICP); the mean error is 1.6–2.0 m. Every sample then gets its distance along
the simulated line from its position, so each real corner lands on the same
simulated corner. A scaled distance would not guarantee that.

**What each session brings in.** Each session runs with:

- its own air density, from the weather data (1.09 kg/m³ at the Red Bull Ring, 1.17 at Silverstone);
- the DRS zones the drivers actually used, read from the telemetry;
- the elevation profile: Z gives the grade, and gravity enters both passes (63 m of climb at the Red Bull Ring, 102 m at Spa).

**What is fitted.** One parameter set for all four circuits, by non-linear
least squares on the speed traces plus lap time: CdA, ClA, μx, μy and a
curvature filter length. The ERS is limited to 4 MJ per lap. It deploys from
each corner exit up to a cut-off speed found by a secant search, which
reproduces the "clipping" at the end of the straights.

**What the data could not determine.** These limits are part of the result:

- **Power vs drag.** In a free fit they correlate at 0.95: from speed traces, more power with more drag looks the same. Power is therefore fixed at its nominal value and only drag is fitted.
- **ClA vs lateral grip.** They correlate at about −0.9. The split between mechanical and aerodynamic grip is weakly determined; the total grip at each speed is well determined.
- **Curvature filter.** The solver takes each corner's speed from the curvature peak. The racing-line peaks are sharper than what a real car "feels": with the raw curvature, matching the real corner speeds would need 5.5–6.6 g in fast corners. The calibrated filter, a Gaussian with σ of about 18 m, brings that to credible values.
- **Systematic shift.** The real traces fit best when moved 12–16 m along the lap, the same sign and size on every circuit. The real cars brake, apex and accelerate later than the curvature peaks of the TUM line, consistent with late-apex driving. The shift is estimated per session and reported, not hidden.

**Headline numbers.**

- **In the fit:** lap time within ±0.8 % on all four circuits (it was +2.8 to +5.1 % before), and speed RMSE down from 18–22 km/h to 10–13 km/h.
- **Leave-one-out** (fit on three circuits, predict the fourth): −1.5 % to +2.1 %, RMSE 12–14 km/h.

The calibrated values are *effective*: they make this QSS model match real
laps and are not measured quantities. ClA = 8.4 m² and μx = 1.15 compensate
for what the model lacks (transients, the driver, tyre temperature).

Results are in [docs/calibration_report.md](docs/calibration_report.md):
lap-time errors before/after, speed RMSE by regime (braking, cornering, full
throttle), parameter uncertainty and correlations, and leave-one-out
predictions (fit on three circuits, predict the fourth).

![Calibrated F1 vs real laps at the Red Bull Ring](docs/img/calibration_spielberg.png)

## Tracks from real positions and official corner numbers

The TUM database lacks eight 2025 circuits: Jeddah, Miami, Imola, Monaco, Baku,
Singapore, Las Vegas and Lusail. `scripts/build_tracks.py` rebuilds the driven
line of every exported session from the real F1 positions
(`lapsim/f1tracks.py`):

1. Fit a periodic smoothing spline through the fastest lap's position samples.
2. Project all three laps onto it and average their lateral offsets along the lap. The kernel width follows the speed: FastF1 samples positions at about 4 Hz, which means a sample every 6 m in a hairpin and every 22 m at 300 km/h.
3. Resample; the grade comes from Z.

Projection follows the lap order, so the line does not jump branches where a
circuit crosses itself (Suzuka's bridge; a test covers it).

Where the circuit is also in the TUM database, the rebuilt line is compared
with it after alignment:

- **Layout check.** 13 TUM layouts match 2025 (99 % of points within 10 m). Three do not: Melbourne (changed 2022), Catalunya (the old final chicane) and Abu Dhabi (changed 2021), with local deviations of 25–60 m. The default line is TUM's where the layout matches and the rebuilt one elsewhere.
- **Line accuracy.** On matching circuits the rebuilt line's lap time is mostly within ±1 % of the TUM line's. Suzuka (+4 %) and Austin (+2 %) are worse, because of sparse samples in fast sweeps.

The same data give every circuit:

- **Official corner labels.** The FastF1 corner positions are projected onto the simulated line, so detected corners read `T4` or `T10-T11` instead of `C1, C2…`. Only corners with a speed minimum appear: flat-out corners such as Copse or 130R have none. The detection threshold (minimum speed drop) is a control in the app.
- **Real elevation (grade).** Spa: 102 m of climb, the Red Bull Ring: 63 m, Monaco: 41 m.

### The calibrated F1 on the whole 2025 season

The calibrated car (fitted on four circuits) was run on all 24 qualifying
sessions:

- **Prediction error on the 19 dry circuits not used in the fit:** 3.2 % mean absolute lap-time error (median 2.8 %).
- **Rebuilt lines vs TUM lines:** about the same accuracy (3.1 % vs 3.3 %).

The largest misses are expected for a single medium-downforce, smooth-surface
car:

- **Monaco** −7 % and **Singapore** −4 %: low grip and walls the model does not know about.
- **Mexico City** −4 %: very thin air, 0.91 kg/m³.
- **Lusail** +6 % and **Jeddah** +5 %: very fast sweeps on rebuilt lines.

Circuit-specific downforce (M5) should close part of this.

| Circuit | Line | Real (median top 3) | Simulated | Δ | Note |
|---|---|---|---|---|---|
| Melbourne | fastf1 | 1:15.481 | 1:16.894 | +1.9 % |  |
| Shanghai | tum | 1:30.787 | 1:30.112 | -0.7 % |  |
| Suzuka | tum | 1:27.027 | 1:24.714 | -2.7 % |  |
| Sakhir | tum | 1:30.175 | 1:25.552 | -5.1 % |  |
| Jeddah | fastf1 | 1:27.407 | 1:31.725 | +4.9 % |  |
| Miami | fastf1 | 1:26.269 | 1:24.276 | -2.3 % |  |
| Imola | fastf1 | 1:14.704 | 1:14.681 | -0.0 % |  |
| Monaco | fastf1 | 1:10.063 | 1:05.141 | -7.0 % |  |
| Catalunya | fastf1 | 1:11.755 | 1:12.436 | +0.9 % |  |
| Montreal | tum | 1:11.599 | 1:08.508 | -4.3 % |  |
| Spielberg | tum | 1:04.554 | 1:04.791 | +0.4 % | used in the fit |
| Silverstone | tum | 1:24.995 | 1:24.324 | -0.8 % | used in the fit |
| Spa | tum | 1:40.626 | 1:41.460 | +0.8 % | used in the fit |
| Budapest | tum | 1:14.941 | 1:14.534 | -0.5 % | used in the fit |
| Zandvoort | tum | 1:08.674 | 1:11.110 | +3.5 % |  |
| Monza | tum | 1:18.982 | 1:17.212 | -2.2 % |  |
| Baku | fastf1 | 1:41.322 | 1:39.587 | -1.7 % |  |
| Singapore | fastf1 | 1:29.340 | 1:25.410 | -4.4 % |  |
| Austin | tum | 1:33.084 | 1:30.468 | -2.8 % |  |
| MexicoCity | tum | 1:15.938 | 1:12.647 | -4.3 % |  |
| SaoPaulo | tum | 1:09.835 | 1:07.033 | -4.0 % |  |
| LasVegas | fastf1 | 1:48.803 | 1:30.083 | -17.2 % | wet qualifying (excluded) |
| Lusail | fastf1 | 1:19.495 | 1:24.512 | +6.3 % |  |
| YasMarina | fastf1 | 1:22.408 | 1:23.828 | +1.7 % |  |

## Tyre management (M4)

**The question.** In which corners should the driver lift to save the most
tyre for the least lap time ("lift 5 km/h here: little time lost, lots of
tyre saved")?

**Energy proxy.** A tyre that transmits force without sliding dissipates no
energy. What heats and wears it is the sliding power
`P = |Fy|·v·tan(α) + |Fx|·v·|κ|`, so energy per metre = `|Fy|·tan α + |Fx|·|κ|`.
The QSS solver gives forces but no slip, so the slip is recovered from the force
with the inverse of a simplified Magic Formula (`F = D·sin(C·atan(B·s))`,
`D = μ(Fz)·Fz`):

`s/s_peak = tan(asin(F/D)/C) / tan(π/(2C))`

Slip grows slowly at low utilisation and steeply near the peak. That
non-linearity is the point: a few km/h at the limit save far more than the same
lift in a corner taken at 80 %. Further modelling choices:

- **Combined slip:** the friction-ellipse utilisation of each axle sets the slip magnitude, split between α and κ in proportion to the lateral and longitudinal demand.
- **Left/right split:** both tyres of an axle work at the same utilisation; the outer tyre carries more force and does more work.
- **Longitudinal force:** traction goes on the rear axle; braking is split by ideal brake balance.
- **Slip parameters:** peak slip angle, peak slip ratio and the shape factors C are in the `tyre` section of each car file, tagged `[est]`.

**Lift sensitivity.** For each corner the lap is re-simulated with the whole
arc of that corner taken `dv` km/h slower (the arc is where the curvature is at
least 60 % of its peak). Braking and exit adapt, and the tyre energy of the
whole lap is compared. The ranking metric is **energy saved per tenth of a
second lost**, overall or per axle (front-limited and rear-limited tyres need
different advice). The ERS cut-off speed is kept from the baseline lap, so
lifts are compared without re-optimising the hybrid deployment.

Example, calibrated F1 at the Red Bull Ring, each corner 5 km/h slower:

| Corner | Min speed | Time lost | Saved front | Saved rear | kJ per tenth |
|---|---|---|---|---|---|
| C6 | 230 km/h | 0.054 s | 6.3 kJ | 33.5 kJ | 74 |
| C4 | 185 km/h | 0.101 s | 12.8 kJ | 52.3 kJ | 64 |
| C5 | 192 km/h | 0.098 s | 10.1 kJ | 43.9 kJ | 55 |
| … | | | | | |
| C2 | 91 km/h | 0.256 s | 9.6 kJ | 24.4 kJ | 13 |

Fast corners taken at the limit are the cheapest place to save tyre. In slow
corners a lift costs time all the way down the next straight.

![Tyre energy tab](docs/img/app_tyre_energy.png)

**Limits.** This is a proxy, not a wear model. It has no tyre temperature,
compound or track abrasiveness, and the slip comes from a steady-state curve
with estimated parameters. Rear energy dominates because the car is rear-wheel
drive and traction-limited on corner exits. Use it to *rank* corners and setups.
Validating it against per-wheel slip and force telemetry (e.g. Assetto Corsa
Competizione) is a possible next step.

## Optimum downforce and aero balance (M5)

**The polar.** For a constant-aero car, more downforce must cost drag, or the
answer is always "maximum". The car file has a drag polar,
`CdA = CdA0 + k·ClA²`; `cda_m2` follows `cla_m2`, and the app hides the CdA
control. For the calibrated F1 the polar passes through the calibrated point
(ClA 8.36, CdA 1.44) and its slope is **fitted to the 2025 season**
(`scripts/fit_polar.py`, `lapsim/polar.py`, full report in
[docs/polar_report.md](docs/polar_report.md)).

1. **Per circuit,** with grip and power fixed at the calibrated values, ClA and CdA are fitted to each of the 23 dry qualifying sessions.
   - **CdA** comes out clean, and its ranking matches the wing levels teams are known to run: Baku 1.31, Monza and Spa 1.39 at the bottom; Mexico, Singapore, Budapest and Monaco 1.84–1.89 at the top.
   - **ClA** does not, because it also absorbs surface grip and track-geometry errors (Monaco comes out *low*). The (ClA, CdA) pairs are uncorrelated, so a direct polar fit is meaningless.
2. **Revealed preference.** Teams pick the fastest wing for each circuit, so their drag levels carry the missing information. For each candidate slope, the downforce sweep finds the model's optimum at every circuit, with that session's air density, DRS zones and elevation. The slope whose optima rank the circuits most like the teams' drag is kept, among physical polars (CdA0 ≥ 0.5 m²): **k = 0.010**, CdA0 = 0.74 m², a marginal efficiency of 6 at the calibrated point.

**Result.** The model's optimum drag ranks the 23 circuits like the teams'
drag with **Spearman ρ = 0.71 (p = 0.0002)**.

- **Mexico** comes out near the top of both rankings: with 0.91 kg/m³, both the model and the teams add wing.
- **Baku** is the clear outlier: the teams ran the lowest drag of the year there, and the model ranks it 11th. Teams set Baku up for straight-line speed in the race and for the slipstream, which a qualifying lap time does not reward.
- **Limits of the fit.** The slope is only loosely determined: ρ stays around 0.7 for slopes from 0.008 to 0.055.

![Polar validation](docs/img/polar_validation.png)

**Sweep.** `lapsim/aero_opt.py` re-simulates the lap at 13 levels between 0.6×
and 1.4× the car's ClA, re-optimising the ERS each time since top speed
changes. Each lap is split into time on the straights (full throttle, radius
above 500 m) and time in the corners (everything else): downforce buys corner
time and costs straight-line time, and the optimum is where the two balance.
Top speed and tyre energy (M4) are reported at each level, because a race setup
trades them against lap time. For aero-map cars (the F2) both wing angles move
together and the map gives downforce, drag and balance; no polar is needed.

**Balance.** At the optimum level the front share of downforce is swept from 36
to 50 % (map cars: the front wing angle).

The per-circuit optima of the calibrated F1 with the fitted polar, compared
with what the teams ran, are tabulated in
[docs/polar_report.md](docs/polar_report.md). The balance moves rearward
(38–41 % front) on most circuits, because the car is often rear-limited.

![Downforce tab](docs/img/app_downforce.png)

## F2 from FIA timing (M6)

F2 has no public telemetry, but the FIA publishes the timing documents of
every F2 session. For qualifying, the *Sector Analysis* gives every lap of
every driver: S1, I1 speed, S2, I2 speed, S3, finish-line speed and lap time.
The *Maximum Speeds* document gives the speed trap.

1. **Data** (`scripts/fetch_f2_timing.py`, `lapsim/f2timing.py`).
   - The script downloads the qualifying documents of 2024 and 2025 and reads the tables with pdfplumber.
   - A row only counts if S1 + S2 + S3 equals the lap time. This drops out laps, pit laps and misread rows without knowing which driver a row belongs to.
   - Laps deleted for track limits are dropped by checking them against the classification.
   - The target for each session is the average of the three fastest counted laps. The speed trap is the median of the ten best maxima, which damps the effect of a tow.
   - Air density comes from the F1 sessions held the same day (FastF1 weather).
2. **Where the timing loops are.** F2 uses the same loops as F1. They are located from the F1 laps of `data/reference`:
   - **Sector ends:** where each F1 lap is at its own sector times.
   - **I1, I2, FL and ST:** where the F1 speeds match the speeds FastF1 reports there, to within 1–4 km/h RMS.
3. **Fit** (`scripts/calibrate_f2.py`).
   - **Fitted:** a scale on the aero map's downforce and drag (`aero.map_scale`), plus longitudinal and lateral grip. The map's shape and the ride-height model stay.
   - **Fixed:** power, at the published 620 hp.
   - **Residuals:** sector-time errors and point-speed errors, both in %.
   - **Track correction (default):** the calibrated F1 car's own errors on the same sectors and points are subtracted from the F2 errors. Line and surface errors affect both cars alike, so the fit compares the F2 car with the F1 car instead of the track model with reality.
   - **Check:** the fit uses the 2025 sessions, and 2024 is kept back as a check.

On synthetic targets (a known car plus timing noise), the fit recovers the
downforce and drag scales and both grip values to within 1–2 σ. The
results on the real data will go here.

## Current numbers (uncalibrated parameters)

For the calibrated F1 see the calibration report; at Silverstone it gives 1:24.6
at 1.20 kg/m³ (the 2025 pole was 1:24.892).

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
- The drag polar's slope is fitted from the teams' choices but only loosely determined (rank correlation ~0.7 over a wide range of slopes); per-circuit downforce cannot be separated from surface grip with lap data alone. The gearing is not re-optimised with the downforce level.
- Tyre energy is a sliding-energy proxy: wear also depends on temperature, compound and surface, and the slip curve parameters are estimates.
- The calibration uses four qualifying sessions of one season. With more circuits (especially low-downforce ones such as Monza) ClA and grip would separate better.

## Data and references

- TUMFTM/racetrack-database (LGPL-3.0): track centrelines, widths and racing lines. It is downloaded by `scripts/fetch_tracks.py` and not redistributed in this repo.
- FastF1 / F1 live timing: reference laps, positions, official corner positions and weather. Everything derived from them (`data/reference/`, `data/tracks_f1/`) is generated locally and kept out of the repo.
- TUMFTM/laptime-simulation: reference QSS implementation in Python.
- FastF1: F1 timing and telemetry used for validation.
