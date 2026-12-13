# Calibration report

Car: `f1_2025.yaml` · sessions: 4 · parameters: cda_m2, cla_m2, mu_x, mu_y, curvature_sigma_m

Power is fixed at its nominal value: from speed traces alone it cannot be separated from drag (correlation ~0.95 in a free fit).

## Parameters

| Parameter | Before | Calibrated | ± 1σ |
|---|---|---|---|
| cda_m2 | 1.350 | 1.439 | 0.007 |
| cla_m2 | 5.500 | 8.360 | 0.168 |
| mu_x | 1.850 | 1.147 | 0.012 |
| mu_y | 1.900 | 1.763 | 0.019 |
| curvature_sigma_m | 0.000 | 18.020 | 0.309 |

σ is the Gauss-Newton estimate: it ignores model error, so read it as a lower bound.

## Parameter correlations

| | cda_m2 | cla_m2 | mu_x | mu_y | curvature_sigma_m |
|---|---|---|---|---|---|
| cda_m2 | +1.00 | -0.39 | +0.12 | +0.50 | -0.03 |
| cla_m2 | -0.39 | +1.00 | -0.59 | -0.91 | +0.04 |
| mu_x | +0.12 | -0.59 | +1.00 | +0.39 | -0.18 |
| mu_y | +0.50 | -0.91 | +0.39 | +1.00 | -0.32 |
| curvature_sigma_m | -0.03 | +0.04 | -0.18 | -0.32 | +1.00 |

|corr| > 0.9 means the data cannot tell those two parameters apart well: the fit trades one for the other.

## Fit quality (all sessions in the fit)

| Session | Real | Before | Calibrated | Δ | RMSE before | RMSE after | RMSE braking | RMSE cornering | RMSE full throttle | Shift |
|---|---|---|---|---|---|---|---|---|---|---|
| 2025 Austrian Grand Prix Q | 1:04.492 | 1:06.294 | 1:04.795 | +0.47 % | 22.2 | 13.0 | 13.2 | 21.5 | 10.2 | -16 m |
| 2025 British Grand Prix Q | 1:24.995 | 1:27.476 | 1:24.322 | -0.79 % | 20.7 | 11.2 | 16.0 | 20.6 | 7.0 | -14 m |
| 2025 Belgian Grand Prix Q | 1:40.626 | 1:45.786 | 1:41.411 | +0.78 % | 18.5 | 10.4 | 10.6 | 15.7 | 9.0 | -12 m |
| 2025 Hungarian Grand Prix Q | 1:14.941 | 1:18.659 | 1:14.535 | -0.54 % | 20.2 | 11.8 | 10.5 | 13.5 | 11.5 | -16 m |

## Leave-one-out (prediction of a session not used in the fit)

| Held-out session | Predicted | Real | Δ | RMSE | cda_m2 | cla_m2 | mu_x | mu_y | curvature_sigma_m |
|---|---|---|---|---|---|---|---|---|---|
| 2025 Austrian Grand Prix Q | 1:04.787 | 1:04.492 | +0.46 % | 13.9 | 1.405 | 8.087 | 1.163 | 1.752 | 19.133 |
| 2025 British Grand Prix Q | 1:23.719 | 1:24.995 | -1.50 % | 11.5 | 1.372 | 8.479 | 1.158 | 1.805 | 14.919 |
| 2025 Belgian Grand Prix Q | 1:42.702 | 1:40.626 | +2.06 % | 12.9 | 1.579 | 8.436 | 1.211 | 1.847 | 12.864 |
| 2025 Hungarian Grand Prix Q | 1:14.000 | 1:14.941 | -1.26 % | 12.1 | 1.494 | 7.903 | 1.182 | 1.797 | 20.130 |

Speeds in km/h. Shift = along-track offset applied to the real trace (negative: the real car brakes, apexes and accelerates later than the simulated line suggests).
