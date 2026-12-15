"""Real reference laps (exported from FastF1 with scripts/export_reference.py).

Pipeline for one session:

1. Load the fastest laps (telemetry + raw positions + meta.json).
2. Align the FastF1 X/Y frame to the TUM track frame (rigid transform:
   coarse rotation search + ICP), so every sample gets a distance ``s`` along
   the simulated track. Matching by position, not by scaled distance, puts
   each corner of the real lap on the same corner of the simulated one.
3. Put everything on the track grid: speed (median of the laps), DRS open
   (majority of the laps), elevation (smoothed Z) -> grade, air density.

The exported data stay out of git (data/reference/ is ignored).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .track import Track, normals, smooth_circular

REFERENCE_DIR = Path(__file__).resolve().parent.parent / "data" / "reference"

# FastF1 location (as used in the export folder name) -> TUM track name
TUM_NAMES = {
    "Spielberg": "Spielberg", "Silverstone": "Silverstone", "SpaFrancorchamps": "Spa",
    "Budapest": "Budapest", "Monza": "Monza", "Barcelona": "Catalunya", "Montral": "Montreal",
    "Montreal": "Montreal", "Zandvoort": "Zandvoort", "Suzuka": "Suzuka", "Shanghai": "Shanghai",
    "Austin": "Austin", "MexicoCity": "MexicoCity", "SoPaulo": "SaoPaulo", "SaoPaulo": "SaoPaulo",
    "Sakhir": "Sakhir", "YasIsland": "YasMarina", "YasMarina": "YasMarina", "Melbourne": "Melbourne",
}
DRS_OPEN_MIN = 10  # FastF1 DRS channel: 10, 12, 14 = open


@dataclass
class RefLap:
    driver: str
    team: str
    lap_time_s: float
    telemetry: pd.DataFrame
    position: pd.DataFrame
    meta: dict


@dataclass
class RefSession:
    folder: Path
    year: int
    event: str
    location: str
    session: str
    laps: list[RefLap]

    @property
    def tum_name(self) -> str:
        key = Path(self.folder).name.split("_")[2]
        if key not in TUM_NAMES:
            raise KeyError(f"No TUM track mapped for {key!r}; add it to reference.TUM_NAMES")
        return TUM_NAMES[key]

    @property
    def label(self) -> str:
        return f"{self.year} {self.event} {self.session}"

    @property
    def wet(self) -> bool:
        """Any lap on intermediate/wet tyres or in rain (not comparable with a dry model)."""
        return any(str(lap.meta.get("compound", "")).upper() in ("INTERMEDIATE", "WET")
                   or (lap.meta.get("weather") or {}).get("Rainfall") for lap in self.laps)

    @property
    def air_density(self) -> float | None:
        vals = [lap.meta.get("air_density_kgm3") for lap in self.laps]
        vals = [v for v in vals if v]
        return float(np.mean(vals)) if vals else None


def list_sessions(root: str | Path = REFERENCE_DIR) -> list[Path]:
    return sorted(p for p in Path(root).glob("*") if (p / "meta.json").exists())


def load_session(folder: str | Path) -> RefSession:
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    laps = []
    for lm in meta["laps"]:
        drv = lm["driver"]
        tel = pd.read_csv(folder / f"{drv}_telemetry.csv")
        pos = pd.read_csv(folder / f"{drv}_position.csv")
        laps.append(RefLap(driver=drv, team=lm.get("team", ""), lap_time_s=lm["lap_time_s"],
                           telemetry=tel, position=pos, meta=lm))
    return RefSession(folder=folder, year=int(meta["year"]), event=meta["event"],
                      location=meta["location"], session=meta["session"], laps=laps)


# ------------------------------------------------------------------ alignment

@dataclass
class RigidTransform:
    rotation: np.ndarray  # 2x2
    translation: np.ndarray  # 2
    mean_error_m: float = float("nan")

    def apply(self, xy: np.ndarray) -> np.ndarray:
        return np.asarray(xy) @ self.rotation.T + self.translation


def fit_transform(points_m: np.ndarray, track: Track, coarse_step_deg: float = 2.0,
                  icp_iterations: int = 30, inlier_m: float = 15.0) -> RigidTransform:
    """Rigid transform mapping FastF1 X/Y (metres) onto the track line."""
    target = np.c_[track.x, track.y]
    tree = cKDTree(target)

    def rot(deg):
        a = np.radians(deg)
        return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

    coarse = []
    for ang in np.arange(0.0, 360.0, coarse_step_deg):
        r = rot(ang)
        t = target.mean(0) - (points_m @ r.T).mean(0)
        d, _ = tree.query(points_m @ r.T + t)
        coarse.append((float(np.mean(np.minimum(d, 30.0))), ang, r, t))
    coarse.sort(key=lambda c: c[0])

    def icp(r, t):
        for _ in range(icp_iterations):  # point-to-point ICP (Kabsch)
            d, idx = tree.query(points_m @ r.T + t)
            w = d < inlier_m
            a, b = points_m[w], target[idx[w]]
            ca, cb = a.mean(0), b.mean(0)
            u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
            r = (u @ vt).T
            if np.linalg.det(r) < 0:
                vt[-1] *= -1
                r = (u @ vt).T
            t = cb - ca @ r.T
        d, _ = tree.query(points_m @ r.T + t)
        return float(np.mean(d)), r, t

    # Multi-start: elongated circuits (e.g. Monza) can trap a single ICP run.
    best = min((icp(r, t) for _, _, r, t in coarse[:5]), key=lambda c: c[0])
    _, r, t = best
    d, _ = tree.query(points_m @ r.T + t)
    return RigidTransform(rotation=r, translation=t, mean_error_m=float(d.mean()))


def project(track: Track, xy: np.ndarray, ordered: bool = False, window_m: float = 150.0):
    """Distance along the track (s, wrapped) and signed lateral offset of points.

    ordered=True: the points are consecutive samples of one lap (time order).
    Each point is then matched only to track points near where the lap should
    be (from the path length travelled so far), which avoids jumping to the
    other branch where the track crosses itself (e.g. Suzuka's bridge)."""
    target = np.c_[track.x, track.y]
    xy = np.asarray(xy, dtype=float)
    if not ordered:
        _, idx = cKDTree(target).query(xy)
    else:
        n = len(target)
        step = float(np.mean(track.ds))
        path = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
        _, i0 = cKDTree(target).query(xy[0])
        ratio = path[-1] / track.length
        scale = 1.0 / ratio if 0.9 < ratio < 1.1 else 1.0  # full lap: absorb length mismatch
        s_hint = track.s[i0] + path * scale
        w = int(window_m / step)
        idx = np.empty(len(xy), dtype=int)
        for k, (p, sh) in enumerate(zip(xy, s_hint)):
            c = (int(round(sh / step)) + np.arange(-w, w + 1)) % n
            idx[k] = c[np.argmin(np.hypot(*(target[c] - p).T))]
    nx, ny = normals(track.x, track.y)
    tx, ty = ny, -nx  # unit tangent
    dv = xy - target[idx]
    s = (track.s[idx] + dv[:, 0] * tx[idx] + dv[:, 1] * ty[idx]) % track.length
    n = dv[:, 0] * nx[idx] + dv[:, 1] * ny[idx]
    return s, n


def _on_grid(s_pts, values, grid, length):
    """Periodic linear interpolation of samples at s_pts onto the grid."""
    order = np.argsort(s_pts)
    return np.interp(grid, s_pts[order], np.asarray(values, dtype=float)[order], period=length)


def _kernel_on_grid(s_pts, values, grid, length, sigma_m):
    """Gaussian kernel average on a periodic grid; sigma_m can vary per grid point."""
    d = (grid[:, None] - s_pts[None, :] + length / 2) % length - length / 2
    sig = np.broadcast_to(np.asarray(sigma_m, dtype=float), grid.shape)[:, None]
    w = np.exp(-0.5 * (d / sig) ** 2)
    return (w @ np.asarray(values, dtype=float)) / np.maximum(w.sum(1), 1e-12)


@dataclass
class ReferenceOnTrack:
    """A session's laps mapped onto a simulated track grid."""
    session: RefSession
    track: Track
    transform: RigidTransform
    v_kph: np.ndarray  # median of the laps, on track.s
    v_kph_laps: np.ndarray  # (n_laps, n_points)
    throttle: np.ndarray  # median, %
    brake: np.ndarray  # fraction of laps braking
    drs: np.ndarray  # bool, majority of laps
    z_m: np.ndarray
    grade: np.ndarray
    lap_time_s: float  # median of the laps
    lap_times_s: list[float] = field(default_factory=list)
    shift_m: float = 0.0  # applied along-track shift (see shifted())

    def shifted(self, meters: float) -> "ReferenceOnTrack":
        """Copy with the real traces moved ``meters`` along the lap (positive =
        real events placed later). Used to compensate a systematic offset
        between where the real car and the simulated line place each corner
        (e.g. later apexes than the racing line's curvature peak)."""
        k = int(round(meters / float(np.mean(self.track.ds))))
        roll = lambda a: np.roll(a, k, axis=-1)  # noqa: E731
        from dataclasses import replace as _replace
        return _replace(self, v_kph=roll(self.v_kph), v_kph_laps=roll(self.v_kph_laps),
                        throttle=roll(self.throttle), brake=roll(self.brake), drs=roll(self.drs),
                        shift_m=self.shift_m + k * float(np.mean(self.track.ds)))

    def regime(self) -> np.ndarray:
        """'full throttle' / 'braking' / 'cornering' per grid point (from the real laps)."""
        return np.where(self.brake >= 0.5, "braking",
                        np.where(self.throttle >= 98, "full throttle", "cornering"))


def reference_on_track(session: RefSession, track: Track, z_sigma_m: float = 40.0) -> ReferenceOnTrack:
    pts = np.vstack([lap.position[["X", "Y"]].to_numpy() / 10.0 for lap in session.laps])
    tf = fit_transform(pts, track)
    grid = track.s
    v_laps, thr, brk, drs = [], [], [], []
    z_s, z_v = [], []
    for lap in session.laps:
        tel = lap.telemetry
        s, _ = project(track, tf.apply(tel[["X", "Y"]].to_numpy() / 10.0), ordered=True)
        v_laps.append(_on_grid(s, tel["Speed"], grid, track.length))
        thr.append(_on_grid(s, tel["Throttle"].clip(0, 100), grid, track.length))
        brk.append(_on_grid(s, tel["Brake"].astype(float), grid, track.length))
        drs.append(_on_grid(s, (tel["DRS"] >= DRS_OPEN_MIN).astype(float), grid, track.length))
        ps, _ = project(track, tf.apply(lap.position[["X", "Y"]].to_numpy() / 10.0), ordered=True)
        z_s.append(ps)
        z_v.append(lap.position["Z"].to_numpy() / 10.0)
    z = _kernel_on_grid(np.concatenate(z_s), np.concatenate(z_v), grid, track.length, z_sigma_m)
    z = smooth_circular(z, float(np.mean(track.ds)), 10.0)
    ds = np.asarray(track.ds, dtype=float)
    grade = (np.roll(z, -1) - np.roll(z, 1)) / (ds + np.roll(ds, 1))  # central, wraps
    v_laps = np.array(v_laps)
    times = [lap.lap_time_s for lap in session.laps]
    return ReferenceOnTrack(
        session=session, track=track, transform=tf, v_kph=np.median(v_laps, axis=0),
        v_kph_laps=v_laps, throttle=np.median(np.array(thr), axis=0),
        brake=np.mean(np.array(brk) > 0.5, axis=0), drs=np.mean(np.array(drs), axis=0) >= 0.5,
        z_m=z, grade=grade, lap_time_s=float(np.median(times)), lap_times_s=times)
