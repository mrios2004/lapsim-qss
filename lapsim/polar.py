"""Drag polar from real data: what the 2025 teams' choices reveal (M5).

Step 1: per-circuit fits (lapsim.calibration.fit_session_aero). With grip and
power fixed at the calibrated values, ClA and CdA are fitted to each
qualifying session.

* CdA comes out clean. It is set by the straights (top speed, acceleration
  at high speed), and its ranking across circuits matches the wing levels
  teams are known to run: Baku, Monza, Spa lowest; Monaco, Budapest,
  Singapore, Mexico highest.
* ClA does not. It also absorbs everything that changes cornering speed at
  one circuit and not another: surface grip, temperature, and errors of the
  track geometry. Monaco comes out with *low* downforce (a slippery street
  surface), Jeddah and Lusail with very high downforce (lines rebuilt from
  sparse positions in fast sweeps). Per-circuit (ClA, CdA) pairs show no
  correlation, so a direct polar fit is meaningless.

Step 2: revealed preference. Teams pick the wing level that is fastest for
them at each circuit, so their chosen drag carries the information the ClA
fits lack. For a candidate polar slope k (through the calibrated point), the
downforce sweep (lapsim.aero_opt) gives the optimum level at every circuit
and hence its drag. The slope whose optimal drags line up best with the
teams' drags (rank correlation, and centred RMS difference, since absolute
CdA also carries power/ERS effects) is the estimate.

Teams also weigh race pace, tyres and overtaking (Baku, Las Vegas), so the
match is not expected to be perfect; that is reported, not hidden.
"""

from __future__ import annotations

import dataclasses as dc
from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr

from .car import Car, finalize_car


def with_polar(car: Car, k: float, cla_ref: float | None = None,
               cda_ref: float | None = None) -> Car:
    """Car whose polar has slope k and passes through (cla_ref, cda_ref)
    (default: the car's current ClA and CdA)."""
    cla_ref = car.aero.cla_m2 if cla_ref is None else cla_ref
    cda_ref = car.aero.cda_m2 if cda_ref is None else cda_ref
    return finalize_car(dc.replace(car, aero=dc.replace(
        car.aero, polar_k=float(k), polar_cda0_m2=float(cda_ref - k * cla_ref**2))))


@dataclass
class SlopeScore:
    k: float
    marginal_efficiency: float  # dClA/dCdA at the reference ClA
    spearman: float
    centred_rmse: float  # CdA units, after removing the mean offset
    optimum_cla: dict[str, float]
    optimum_cda: dict[str, float]
    at_limit: dict[str, bool]


def score_slope(k: float, cla_ref: float, optimum_cla: dict[str, float],
                optimum_cda: dict[str, float], team_cda: dict[str, float],
                at_limit: dict[str, bool]) -> SlopeScore:
    names = sorted(set(optimum_cda) & set(team_cda))
    m = np.array([optimum_cda[n] for n in names])
    t = np.array([team_cda[n] for n in names])
    rho = float(spearmanr(m, t).statistic)
    rmse = float(np.sqrt(np.mean(((m - m.mean()) - (t - t.mean())) ** 2)))
    return SlopeScore(k=k, marginal_efficiency=1 / (2 * k * cla_ref), spearman=rho,
                      centred_rmse=rmse, optimum_cla=optimum_cla, optimum_cda=optimum_cda,
                      at_limit=at_limit)


def best_slope(scores: list[SlopeScore]) -> SlopeScore:
    """Highest rank correlation; ties broken by the smaller centred RMSE."""
    return max(scores, key=lambda s: (round(s.spearman, 2), -s.centred_rmse))
