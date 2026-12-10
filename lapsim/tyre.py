"""Tyre grip model: load-sensitive friction coefficient and friction ellipse.

The quasi-steady-state solver only needs the *peak* force a tyre can deliver,
so no slip curve is modelled here. A simplified Magic Formula (needed for the
tyre-energy proxy, which estimates slip from force) comes in a later milestone.
"""

from __future__ import annotations

import numpy as np

from .car import Tyre


def mu_at_load(mu_ref: float, fz_per_tyre, tyre: Tyre) -> np.ndarray:
    """Friction coefficient as a function of vertical load per tyre.

    Linear load sensitivity: mu drops by ``load_sensitivity`` (fraction) for each
    +100 % of load above ``fz_ref_n``, clamped to ``mu_min_factor * mu_ref``.
    """
    fz = np.asarray(fz_per_tyre, dtype=float)
    factor = 1.0 - tyre.load_sensitivity * (fz / tyre.fz_ref_n - 1.0)
    factor = np.clip(factor, tyre.mu_min_factor, None)
    return mu_ref * factor


def axle_force_capacity(mu_ref: float, fz_axle, tyre: Tyre, dfz=0.0) -> np.ndarray:
    """Peak force of one axle: sum of its two tyres.

    dfz is the lateral load transfer on this axle: the outer tyre carries
    fz/2 + dfz and the inner one fz/2 - dfz (the inner wheel lifts when
    dfz >= fz/2). With load sensitivity, the more uneven the split, the less
    grip the axle has in total: the axle that takes more load transfer loses
    more grip. That is why roll-stiffness distribution tunes the balance."""
    fz_axle = np.maximum(np.asarray(fz_axle, dtype=float), 0.0)
    outer = np.minimum(fz_axle / 2.0 + np.abs(dfz), fz_axle)
    inner = fz_axle - outer
    return mu_at_load(mu_ref, outer, tyre) * outer + mu_at_load(mu_ref, inner, tyre) * inner


def ellipse_remaining(f_used, f_max) -> np.ndarray:
    """Fraction of the force capacity left in the other direction (friction
    ellipse): sqrt(1 - (f_used / f_max)^2), clipped to [0, 1]."""
    f_max = np.maximum(np.asarray(f_max, dtype=float), 1e-9)
    ratio = np.clip(np.abs(np.asarray(f_used, dtype=float)) / f_max, 0.0, 1.0)
    return np.sqrt(1.0 - ratio**2)
