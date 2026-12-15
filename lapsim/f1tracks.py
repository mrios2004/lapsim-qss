"""Tracks built from real F1 positions (FastF1 exports), and official corners.

Why: the TUM database lacks eight 2025 circuits (Jeddah, Miami, Imola, Monaco,
Baku, Singapore, Las Vegas, Lusail), and four of its layouts differ from the
2025 ones (Melbourne after 2022, Catalunya with the old chicane, Abu Dhabi
before 2021, and a distorted Monza). The driven line can be rebuilt from the
X/Y/Z positions of the exported laps:

1. fit a periodic smoothing spline through the position samples of the
   fastest lap (time order) as a base line;
2. project the samples of all three laps onto it and average their lateral
   offsets and heights along the lap (Gaussian kernel);
3. resample at uniform spacing; the curvature comes from the spline, the
   grade from Z.

On circuits where the TUM layout matches, the rebuilt line gives nearly the
same lap time as the TUM racing line (see tests / README), which is the check
that the method works.

The official corner numbers and positions (FastF1 circuit info) are kept in
the same folder and projected onto whatever line is simulated, so corners can
be labelled T1, T10-T11, ... instead of C1, C2, ...

Everything here is derived from F1 timing data and is generated locally by
scripts/build_tracks.py into data/tracks_f1/ (ignored by git).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .reference import TUM_NAMES, RefSession, _kernel_on_grid, fit_transform, project
from .track import Track, curvature_closed, normals, resample_closed

F1_TRACKS_DIR = Path(__file__).resolve().parent.parent / "data" / "tracks_f1"

# FastF1 location (export folder key) -> track name used by lapsim
CANONICAL_NAMES = {
    **TUM_NAMES,
    "Jeddah": "Jeddah", "MiamiGardens": "Miami", "Miami": "Miami", "Imola": "Imola",
    "Monaco": "Monaco", "MonteCarlo": "Monaco", "Baku": "Baku", "MarinaBay": "Singapore",
    "Singapore": "Singapore", "LasVegas": "LasVegas", "Lusail": "Lusail",
}
# A TUM layout "matches" the real circuit if 99 % of the rebuilt line lies
# within this distance of the TUM line after alignment. Changed sections
# (Melbourne 2022, Catalunya's old chicane, Abu Dhabi before 2021) give
# local deviations of 25-60 m; matching layouts stay under ~8 m.
TUM_MATCH_P99_M = 12.0


def session_track_name(session: RefSession) -> str:
    key = Path(session.folder).name.split("_")[2]
    if key not in CANONICAL_NAMES:
        raise KeyError(f"No track name for {key!r}; add it to f1tracks.CANONICAL_NAMES")
    return CANONICAL_NAMES[key]


def _lap_line(lap, ds: float, sigma_m: float):
    """Periodic smoothing spline through one lap's position samples (time order)."""
    pos = lap.position.sort_values("Time") if "Time" in lap.position else lap.position
    x = pos["X"].to_numpy(dtype=float) / 10.0
    y = pos["Y"].to_numpy(dtype=float) / 10.0
    z = pos["Z"].to_numpy(dtype=float) / 10.0
    keep = np.r_[True, np.hypot(np.diff(x), np.diff(y)) > 0.05]  # drop repeated samples
    xr, yr, (zr,) = resample_closed(x[keep], y[keep], ds, sigma_m, [z[keep]])
    return xr, yr, zr


def line_from_session(session: RefSession, ds: float = 2.0, sigma_m: float = 1.0,
                      offset_time_s: float = 0.25, offset_sigma_range_m: tuple = (5.0, 30.0)):
    """Driven line (x, y, z in metres, FastF1 frame) from the exported laps.

    The fastest lap gives a base line (periodic smoothing spline through its
    position samples, in time order). The samples of every lap are then
    projected onto it, and the lateral offsets and heights are averaged along
    the lap with a Gaussian kernel. Averaging three laps removes most of the
    position noise of a single lap (its lap time scatters by ~0.5 s).

    The kernel width follows the speed (offset_time_s x speed, clipped to
    offset_sigma_range_m): FastF1 samples positions at ~4 Hz, so samples are
    ~6 m apart in a hairpin but ~22 m apart at 300 km/h, where a narrow kernel
    would leave wiggles that the solver reads as corners.
    """
    laps = sorted(session.laps, key=lambda lap: lap.lap_time_s)
    bx, by, _ = _lap_line(laps[0], ds, sigma_m)
    seg = np.hypot(np.diff(np.r_[bx, bx[0]]), np.diff(np.r_[by, by[0]]))
    base = Track("base", s=np.r_[0, np.cumsum(seg)[:-1]], x=bx, y=by,
                 kappa=np.zeros(len(bx)), ds=seg)
    s_pts, n_pts, z_pts, sv_pts, v_pts = [], [], [], [], []
    for lap in laps:
        tel = lap.telemetry
        sv, _ = project(base, np.c_[tel["X"].to_numpy(dtype=float), tel["Y"].to_numpy(dtype=float)] / 10.0,
                        ordered=True)
        sv_pts.append(sv)
        v_pts.append(tel["Speed"].to_numpy(dtype=float) / 3.6)
        pos = lap.position.sort_values("Time") if "Time" in lap.position else lap.position
        xy = np.c_[pos["X"].to_numpy(dtype=float), pos["Y"].to_numpy(dtype=float)] / 10.0
        s, n = project(base, xy, ordered=True)
        s_pts.append(s)
        n_pts.append(n)
        z_pts.append(pos["Z"].to_numpy(dtype=float) / 10.0)
    s_pts, n_pts, z_pts, sv_pts, v_pts = map(np.concatenate, (s_pts, n_pts, z_pts, sv_pts, v_pts))
    v_grid = _kernel_on_grid(sv_pts, v_pts, base.s, base.length, 10.0)
    sigma = np.clip(offset_time_s * v_grid, *offset_sigma_range_m)
    near = np.abs(n_pts) < 10.0  # ignore stray samples
    n_mean = _kernel_on_grid(s_pts[near], n_pts[near], base.s, base.length, sigma)
    z_mean = _kernel_on_grid(s_pts[near], z_pts[near], base.s, base.length, 20.0)
    nx, ny = normals(bx, by)
    x, y = bx + n_mean * nx, by + n_mean * ny
    xr, yr, (zr,) = resample_closed(x, y, ds, 0.2, [z_mean])
    return xr, yr, zr


@dataclass
class OfficialCorners:
    labels: list[str]  # "1", "11a", ...
    x: np.ndarray  # FastF1 frame, metres
    y: np.ndarray


def load_official_corners(path: Path) -> OfficialCorners | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    letters = df["Letter"].fillna("").astype(str) if "Letter" in df else [""] * len(df)
    labels = [f"{int(n)}{str(l).strip()}" for n, l in zip(df["Number"], letters)]
    return OfficialCorners(labels=labels, x=df["X"].to_numpy() / 10.0, y=df["Y"].to_numpy() / 10.0)


def save_track(name: str, session: RefSession, out_dir: Path = F1_TRACKS_DIR,
               tum_track=None) -> dict:
    """Write <name>.csv (x, y, z), <name>_corners.csv and <name>.json (metadata,
    incl. the rigid transform FastF1 -> TUM frame when a TUM track exists)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    x, y, z = line_from_session(session)
    pd.DataFrame({"x_m": x, "y_m": y, "z_m": z}).to_csv(out_dir / f"{name}.csv", index=False,
                                                        float_format="%.3f")
    corners_src = Path(session.folder) / "corners.csv"
    if corners_src.exists():
        (out_dir / f"{name}_corners.csv").write_text(corners_src.read_text(encoding="utf-8"),
                                                     encoding="utf-8")
    meta = {"name": name, "session": session.label, "folder": Path(session.folder).name,
            "length_m": float(np.sum(np.hypot(np.diff(np.r_[x, x[0]]), np.diff(np.r_[y, y[0]])))),
            "elevation_range_m": float(np.ptp(z))}
    if tum_track is not None:
        from scipy.spatial import cKDTree
        tf = fit_transform(np.c_[x, y], tum_track)
        d, _ = cKDTree(np.c_[tum_track.x, tum_track.y]).query(tf.apply(np.c_[x, y]))
        p99 = float(np.percentile(d, 99))
        meta["tum"] = {"rotation": tf.rotation.tolist(), "translation": tf.translation.tolist(),
                       "mean_error_m": tf.mean_error_m, "p99_error_m": p99,
                       "layout_matches": bool(p99 <= TUM_MATCH_P99_M)}
    (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def available_f1_tracks(out_dir: Path = F1_TRACKS_DIR) -> list[str]:
    return sorted(p.stem for p in Path(out_dir).glob("*.json"))


def load_meta(name: str, out_dir: Path = F1_TRACKS_DIR) -> dict | None:
    p = Path(out_dir) / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def load_f1_line(name: str, out_dir: Path = F1_TRACKS_DIR):
    df = pd.read_csv(Path(out_dir) / f"{name}.csv")
    return df["x_m"].to_numpy(), df["y_m"].to_numpy(), df["z_m"].to_numpy()


def curvature_of_line(x, y, smoothing_sigma: float = 0.1):
    return curvature_closed(x, y, smoothing_sigma)


# ------------------------------------------------------------ use in tracks

def _ordered_projection_with_hint(track: Track, xy: np.ndarray, s_hint: np.ndarray,
                                  window_m: float = 150.0) -> np.ndarray:
    """Nearest track point to each xy, searched only near s_hint."""
    target = np.c_[track.x, track.y]
    n = len(target)
    step = float(np.mean(track.ds))
    w = int(window_m / step)
    out = np.empty(len(xy))
    for k, (p, sh) in enumerate(zip(xy, s_hint)):
        c = (int(round(sh / step)) + np.arange(-w, w + 1)) % n
        out[k] = track.s[c[np.argmin(np.hypot(*(target[c] - p).T))]]
    return out


def attach_f1_data(track: Track, out_dir: Path = F1_TRACKS_DIR) -> None:
    """Add official corners and (if the layout matches) the real grade to a
    TUM-based track, using data/tracks_f1/<name>.* if present."""
    meta = load_meta(track.name, out_dir)
    if meta is None:
        return
    if track.line != "fastf1":
        tum = meta.get("tum")
        if tum is None:
            return
        rot, trans = np.array(tum["rotation"]), np.array(tum["translation"])
        to_track = lambda xy: np.asarray(xy) @ rot.T + trans  # noqa: E731
        matches = bool(tum["layout_matches"])
        track.info["tum_layout_matches"] = matches
        track.info["tum_layout_error_m"] = tum["mean_error_m"]
    else:
        to_track = lambda xy: np.asarray(xy)  # noqa: E731
        matches = True
    lx, ly, lz = load_f1_line(track.name, out_dir)
    line_xy = to_track(np.c_[lx, ly])
    s_line, _ = project(track, line_xy, ordered=True)
    s0 = float(s_line[0])  # where the real start/finish line is on this track
    track.info["start_finish_s"] = s0
    if matches:
        z = _kernel_on_grid(s_line, lz, track.s, track.length, 15.0)
        ds = np.asarray(track.ds, dtype=float)
        track.grade = (np.roll(z, -1) - np.roll(z, 1)) / (ds + np.roll(ds, 1))
        track.info["elevation_range_m"] = float(np.ptp(z))
    corners = load_official_corners(Path(out_dir) / f"{track.name}_corners.csv")
    if corners is not None:
        cdf = pd.read_csv(Path(out_dir) / f"{track.name}_corners.csv")
        real_len = float(meta["length_m"])
        hint = (s0 + cdf["Distance"].to_numpy(dtype=float) * track.length / real_len) % track.length
        s_c = _ordered_projection_with_hint(track, to_track(np.c_[corners.x, corners.y]), hint)
        track.official_corners = (corners.labels, s_c)


def build_f1_track(name: str, ds: float = 2.0, line_smoothing: float = 0.1,
                   out_dir: Path = F1_TRACKS_DIR) -> Track:
    """Track on the line rebuilt from real positions (see module docstring)."""
    if load_meta(name, out_dir) is None:
        raise FileNotFoundError(
            f"No rebuilt line for {name!r} in {out_dir}. Run: py -3.12 scripts/export_reference.py "
            "and py -3.12 scripts/build_tracks.py")
    x, y, _ = load_f1_line(name, out_dir)
    x, y, _ = resample_closed(x, y, ds, line_smoothing)
    kappa = curvature_closed(x, y, line_smoothing)
    seg = np.hypot(np.diff(np.r_[x, x[0]]), np.diff(np.r_[y, y[0]]))
    track = Track(name=name, s=np.r_[0, np.cumsum(seg)[:-1]], x=x, y=y, kappa=kappa, ds=seg,
                  line="fastf1")
    track.info["source"] = load_meta(name, out_dir)["session"]
    attach_f1_data(track, out_dir)
    return track


def default_line(name: str) -> str:
    """Best available line: TUM's if the circuit is in the TUM database and its
    layout matches the real one (or there are no real data to check), else
    the line rebuilt from FastF1 positions."""
    from .datasets import TRACKS
    meta = load_meta(name)
    if name not in TRACKS:
        return "fastf1"
    if meta is not None and meta.get("tum") and not meta["tum"]["layout_matches"]:
        return "fastf1"
    return "tum"
