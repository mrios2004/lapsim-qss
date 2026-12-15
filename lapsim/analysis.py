"""Post-processing helpers: corner table, alignment against a reference trace."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from .qss import LapResult


@dataclass
class Corner:
    number: int
    index: int
    s: float
    v_min_kph: float
    limiting_axle: str
    direction: str  # "left" / "right"
    label: str = ""  # official turn(s), e.g. "T4" or "T10-T11"; "C<n>" if unknown

    def __post_init__(self):
        if not self.label:
            self.label = f"C{self.number}"


def corner_arc(result: LapResult, apex_index: int, threshold: float = 0.6,
               search_m: float = 50.0) -> np.ndarray:
    """Indices of a corner's arc: contiguous points around the curvature peak
    near the apex where |curvature| >= threshold x peak."""
    kappa = np.abs(result.extras.get("kappa", result.ay / np.maximum(result.v**2, 1e-6)))
    n = len(kappa)
    ds = float(np.median(np.diff(result.s)))
    w = int(search_m / ds)
    window = np.arange(apex_index - w, apex_index + w + 1) % n
    peak = int(window[np.argmax(kappa[window])])
    level = threshold * kappa[peak]
    lo = peak
    while kappa[(lo - 1) % n] >= level and (peak - lo) < n // 4:
        lo -= 1
    hi = peak
    while kappa[(hi + 1) % n] >= level and (hi - peak) < n // 4:
        hi += 1
    return np.arange(lo, hi + 1) % n


def official_label(result: LapResult, corner: "Corner", margin_m: float = 25.0,
                   nearest_m: float = 150.0) -> str | None:
    """Official turn label(s) for a detected corner, from the FastF1 corner
    positions projected on the track: every official turn inside the corner's
    arc (+ margin) -> "T10-T11"; none inside -> the nearest within nearest_m."""
    oc = result.extras.get("official_corners")
    if not oc:
        return None
    labels, s_off = oc
    s_off = np.asarray(s_off, dtype=float)
    length = float(result.s[-1] + np.median(np.diff(result.s)))
    arc = corner_arc(result, corner.index)
    s_lo = float(result.s[arc[0]]) - margin_m
    span = float((result.s[arc[-1]] - result.s[arc[0]]) % length) + 2 * margin_m
    rel = (s_off - s_lo) % length
    inside = np.flatnonzero(rel <= span)
    if len(inside):
        inside = inside[np.argsort(rel[inside])]
        first, last = labels[inside[0]], labels[inside[-1]]
        return f"T{first}" if first == last else f"T{first}-T{last}"
    d = np.abs((s_off - corner.s + length / 2) % length - length / 2)
    k = int(np.argmin(d))
    return f"T{labels[k]}" if d[k] <= nearest_m else None


def find_corners(result: LapResult, curvature: np.ndarray, prominence_kph: float = 8.0,
                 min_separation_m: float = 60.0) -> list[Corner]:
    """Corners = local speed minima with a given prominence (km/h), numbered
    from the start of the track. The prominence filter drops small lifts in
    fast sweeps; flat-out corners have no speed minimum and are not listed.
    When official corner positions are available (lapsim.f1tracks), each corner
    is labelled with the official turn number(s) it covers."""
    ds = float(np.median(np.diff(result.s)))
    # Pad circularly so a minimum near the start/finish line is not lost.
    n = len(result.v)
    pad = n // 10
    v = np.r_[result.v_kph[-pad:], result.v_kph, result.v_kph[:pad]]
    idx, _ = find_peaks(-v, prominence=prominence_kph,
                        distance=max(int(min_separation_m / ds), 1))
    idx = sorted({int(i - pad) % n for i in idx if pad <= i < n + pad})
    corners = []
    for k, i in enumerate(idx, start=1):
        # Limiting axle of the closest point where the corner limit is active.
        window = np.arange(i - 15, i + 16) % n
        active = window[result.regime[window] == "corner"]
        axle = result.limiting_axle[active[0]] if len(active) else "-"
        corners.append(Corner(number=k, index=i, s=float(result.s[i]),
                              v_min_kph=float(result.v_kph[i]), limiting_axle=str(axle),
                              direction="left" if curvature[i] > 0 else "right"))
    for c in corners:
        c.label = official_label(result, c) or c.label
    return corners


def align_to_reference(sim_s: np.ndarray, sim_v: np.ndarray, sim_length: float,
                       ref_s: np.ndarray, ref_v: np.ndarray, n: int = 2000):
    """Align a simulated lap to a reference lap (e.g. FastF1) that may start at
    a different point and have a slightly different length.

    Both traces are mapped to lap fraction [0, 1) and the circular shift that
    maximises the correlation of the speed traces is found with an FFT.
    Returns (shift_fraction, sim_v_on_ref_grid, ref_grid_fraction):
    the simulated speed resampled on the reference's lap-fraction grid."""
    grid = np.linspace(0, 1, n, endpoint=False)
    ref_len = float(ref_s[-1])
    ref = np.interp(grid, np.asarray(ref_s) / ref_len, ref_v)
    sim = np.interp(grid, np.asarray(sim_s) / sim_length, sim_v, period=1.0)
    a = ref - ref.mean()
    b = sim - sim.mean()
    xcorr = np.fft.irfft(np.fft.rfft(a) * np.conj(np.fft.rfft(b)), n)
    shift = int(np.argmax(xcorr))  # sim index k matches ref index k + shift
    sim_aligned = np.roll(sim, shift)
    return shift / n, sim_aligned, grid


def delta_time(base: LapResult, new: LapResult) -> np.ndarray:
    """Cumulative time difference new - base along base.s (same track).
    Positive = the new setup is behind at that point."""
    t_new = np.interp(base.s, new.s, new.t)
    return t_new - base.t


def compare_corners(base: LapResult, new: LapResult, curvature: np.ndarray,
                    prominence_kph: float = 8.0) -> list[dict]:  # noqa: D417
    """Per-corner comparison on the same track.

    Corners come from the baseline lap. Each corner owns the stretch of track
    from the midpoint with the previous corner to the midpoint with the next
    one (braking zone + corner + exit), so the time deltas add up to the lap
    delta."""
    corners = find_corners(base, curvature, prominence_kph)
    if not corners:
        return []
    n = len(base.s)
    length = float(base.s[-1] + (base.s[-1] - base.s[-2]))
    dt = delta_time(base, new)
    dt_end = new.lap_time - base.lap_time  # delta at the finish line
    idx = [c.index for c in corners]
    # Boundaries halfway between consecutive corners (wrapping around).
    bounds = []
    for a, b in zip(idx, idx[1:] + [idx[0] + n]):
        bounds.append(((a + b) // 2) % n)
    starts = [bounds[-1]] + bounds[:-1]

    def dt_at(i_from, i_to):
        # delta accumulated from i_from to i_to, crossing the line if needed
        if i_to >= i_from:
            return dt[i_to] - dt[i_from]
        return (dt_end - dt[i_from]) + dt[i_to]

    rows = []
    for c, i0, i1 in zip(corners, starts, bounds):
        rows.append({
            "corner": c.label,
            "s_m": round(c.s),
            "direction": c.direction,
            "v_min_base_kph": round(c.v_min_kph, 1),
            "v_min_new_kph": round(float(new.v_kph[c.index]), 1),
            "dv_kph": round(float(new.v_kph[c.index]) - c.v_min_kph, 1),
            "dt_s": round(float(dt_at(i0, i1)), 3),
            "limiting_axle": c.limiting_axle,
            "segment_m": (round(float(base.s[i0])), round(float(base.s[i1]) if i1 else length)),
        })
    return rows


def result_to_dict(result: LapResult, decimate: int = 1) -> dict:
    """JSON-serialisable summary + traces (for an API or for export)."""
    sl = slice(None, None, max(int(decimate), 1))
    return {
        "car": result.car_name,
        "track": result.track_name,
        "lap_time_s": result.lap_time,
        "v_max_kph": float(result.v_kph.max()),
        "v_min_kph": float(result.v_kph.min()),
        "ers_energy_mj": result.ers_energy_mj,
        "ers_budget_mj": result.ers_budget_mj,
        "trace": {
            "s_m": result.s[sl].round(2).tolist(),
            "v_kph": result.v_kph[sl].round(2).tolist(),
            "ax_g": (result.ax[sl] / 9.81).round(3).tolist(),
            "ay_g": (result.ay[sl] / 9.81).round(3).tolist(),
            "gear": result.gear[sl].astype(int).tolist(),
            "regime": result.regime[sl].tolist(),
        },
    }
