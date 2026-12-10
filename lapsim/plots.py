"""Matplotlib helpers for lap results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from .qss import LapResult  # noqa: E402
from .track import Track  # noqa: E402


def plot_track_speed(track: Track, result: LapResult, path: str | Path | None = None,
                     show_edges: bool = True):
    """Track map coloured by speed, with the track edges and corner apexes."""
    fig, ax = plt.subplots(figsize=(8, 7))
    if show_edges and track.edges:
        for ex, ey in track.edges.values():
            ax.plot(np.r_[ex, ex[0]], np.r_[ey, ey[0]], color="0.6", lw=0.8)
    pts = np.c_[track.x, track.y].reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap="viridis", linewidths=2.5)
    lc.set_array(result.v_kph[:-1])
    ax.add_collection(lc)
    cb = fig.colorbar(lc, ax=ax, shrink=0.8)
    cb.set_label("Speed [km/h]")
    apex = result.regime == "corner"
    ax.scatter(track.x[apex], track.y[apex], s=12, color="crimson", zorder=3,
               label="Corner speed limit active")
    ax.plot(track.x[0], track.y[0], "k>", ms=9, label="Start/finish")
    ax.set_aspect("equal")
    ax.set_title(f"{result.car_name} - {result.track_name} ({track.line} line): "
                 f"{format_lap_time(result.lap_time)}")
    ax.legend(loc="best", fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    return _finish(fig, path)


def plot_speed_trace(results: list[LapResult], path: str | Path | None = None,
                     reference: tuple[np.ndarray, np.ndarray, str] | None = None):
    """Speed vs distance for one or more results, plus an optional reference
    trace (distance [m], speed [km/h], label), e.g. FastF1 telemetry."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1.3]})
    if reference is not None:
        ax1.plot(reference[0], reference[1], color="0.25", lw=1.4, label=reference[2])
    for r in results:
        ax1.plot(r.s, r.v_kph, lw=1.3,
                 label=f"{r.car_name} (sim) {format_lap_time(r.lap_time)}")
        ax2.plot(r.s, r.ax / 9.81, lw=1.0, label=f"{r.car_name} ax")
    ax1.set_ylabel("Speed [km/h]")
    ax1.legend(fontsize=8, loc="lower right")
    ax1.grid(alpha=0.3)
    ax2.set_ylabel("ax [g]")
    ax2.set_xlabel("Distance [m]")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    return _finish(fig, path)


def format_lap_time(seconds: float) -> str:
    minutes = int(seconds // 60)
    return f"{minutes}:{seconds - 60 * minutes:06.3f}"


def _finish(fig, path):
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130)
        plt.close(fig)
    return fig
