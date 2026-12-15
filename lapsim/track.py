"""Track geometry: TUM racetrack-database loader, resampling, racing line, curvature.

Data come from TUMFTM/racetrack-database (LGPL-3.0), downloaded by
``scripts/fetch_tracks.py`` into ``data/tum/``:

    data/tum/tracks/<Name>.csv     centreline: x_m, y_m, w_tr_right_m, w_tr_left_m
    data/tum/racelines/<Name>.csv  racing line computed by TUM: x_m, y_m

Driven line options (``build_track(..., line=...)``):

* ``"tum"``     TUM's published racing line (default; the best line available).
* ``"mincurv"`` our own minimum-curvature line: the lateral offset of every
  centreline point is chosen to minimise the sum of squared second differences
  of the path (~ curvature^2), within the track limits. Convex QP solved with
  OSQP, repeated a few times around the updated line. Minimum curvature is not
  minimum time, so it is slower than the TUM line; useful for tracks that have
  no published line or for a modified layout.
* ``"centre"``  the centreline (worst case, for comparison).
* ``"fastf1"``  line rebuilt from real F1 positions (lapsim.f1tracks, after
  scripts/build_tracks.py). The only option for circuits missing from the TUM
  database, and for TUM layouts that differ from the current circuit.

If data/tracks_f1/ has data for the circuit, the track also gets the official
corner numbers and, where the layout matches, the real elevation (grade).

Note: some TUM layouts are older than the current F1 layout (e.g. Catalunya
includes the final-sector chicane removed in 2023). Check before validating
against recent FastF1 data.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import osqp
from scipy import sparse
from scipy.interpolate import splev, splprep

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "tum"
TUM_RAW_URL = "https://raw.githubusercontent.com/TUMFTM/racetrack-database/master/{kind}/{name}.csv"
LINES = ("tum", "mincurv", "centre", "fastf1")


@dataclass
class Track:
    name: str
    s: np.ndarray  # distance along the driven line [m], s[0] = 0
    x: np.ndarray
    y: np.ndarray
    kappa: np.ndarray  # signed curvature [1/m], positive = left turn
    ds: np.ndarray = None  # segment length from point i to i+1 (wraps at the end)
    drs: np.ndarray = None  # bool mask per point
    grade: np.ndarray = None  # dz/ds along the driving direction (+ = uphill)
    kappa_raw: np.ndarray = field(default=None, repr=False)  # before curvature filtering
    curvature_sigma_m: float = 0.0
    official_corners: tuple | None = field(default=None, repr=False)  # (labels, s positions)
    info: dict = field(default_factory=dict, repr=False)  # notes, e.g. where the line comes from
    line: str = "custom"
    edges: dict | None = field(default=None, repr=False)  # {"left": (x, y), "right": (x, y)}

    def __post_init__(self):
        if self.ds is None:
            dx = np.roll(self.x, -1) - self.x
            dy = np.roll(self.y, -1) - self.y
            self.ds = np.hypot(dx, dy)
        if self.drs is None:
            self.drs = np.zeros(len(self.s), dtype=bool)
        if self.grade is None:
            self.grade = np.zeros(len(self.s))
        if self.kappa_raw is None:
            self.kappa_raw = np.asarray(self.kappa, dtype=float).copy()

    def with_curvature_filter(self, sigma_m: float) -> "Track":
        """Copy with the curvature smoothed by a circular Gaussian of standard
        deviation sigma_m along the lap (applied to the unfiltered curvature).

        Why: the solver sets the corner speed from the curvature peak, but a car
        cannot follow a curvature spike much shorter than itself, and racing-line
        curvature peaks are sharpened by the line optimisation and resampling.
        The filter length is part of the track model and is calibrated (M3)."""
        new = replace(self)
        new.kappa = smooth_circular(self.kappa_raw, float(np.mean(self.ds)), sigma_m)
        new.curvature_sigma_m = float(sigma_m)
        new.drs = self.drs.copy()
        new.grade = self.grade.copy()
        new.info = dict(self.info)
        return new

    @property
    def length(self) -> float:
        """Closed-loop length (includes the segment from last to first point)."""
        return float(np.sum(self.ds))

    def set_drs_zones(self, zones_frac: list[tuple[float, float]]) -> None:
        """DRS zones as (start, end) fractions of the lap, e.g. (0.95, 0.10)."""
        frac = self.s / self.length
        mask = np.zeros_like(frac, dtype=bool)
        for start, end in zones_frac:
            if start <= end:
                mask |= (frac >= start) & (frac <= end)
            else:  # zone crosses the start/finish line
                mask |= (frac >= start) | (frac <= end)
        self.drs = mask


# --------------------------------------------------------------------- loading

def tum_csv_path(name: str, kind: str = "tracks", data_dir: Path = DATA_DIR) -> Path:
    return Path(data_dir) / kind / f"{name}.csv"


def load_csv(path: str | Path, n_cols: int) -> np.ndarray:
    data = np.loadtxt(path, delimiter=",", comments="#")
    if data.ndim != 2 or data.shape[1] < n_cols:
        raise ValueError(f"{path}: expected at least {n_cols} columns")
    return data[:, :n_cols]


# ------------------------------------------------------------------ geometry

def _periodic_spline(x, y, smoothing: float):
    # splprep with per=1 needs the first point repeated at the end.
    tck, _ = splprep([np.r_[x, x[0]], np.r_[y, y[0]]], s=smoothing, per=1, k=3)
    return tck


def resample_closed(x, y, ds: float, smoothing_sigma: float = 0.0,
                    extra: list[np.ndarray] | None = None):
    """Resample a closed curve to uniform spacing ``ds`` with a periodic
    smoothing spline. ``smoothing_sigma`` is the expected RMS position noise
    [m] (spline s = n * sigma^2). ``extra`` arrays (e.g. track widths) are
    interpolated by arc length. Returns (x, y, extra)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    tck = _periodic_spline(x, y, len(x) * smoothing_sigma**2)
    u_fine = np.linspace(0, 1, 20 * len(x) + 1)
    xf, yf = splev(u_fine, tck)
    s_fine = np.r_[0, np.cumsum(np.hypot(np.diff(xf), np.diff(yf)))]
    length = s_fine[-1]
    n = int(round(length / ds))
    s_new = np.linspace(0, length, n, endpoint=False)
    xn, yn = splev(np.interp(s_new, s_fine, u_fine), tck)

    extra_new = []
    if extra:
        seg = np.hypot(np.diff(np.r_[x, x[0]]), np.diff(np.r_[y, y[0]]))
        s_orig = np.r_[0, np.cumsum(seg)][:-1] * length / seg.sum()
        extra_new = [np.interp(s_new, s_orig, e, period=length) for e in extra]
    return np.asarray(xn), np.asarray(yn), extra_new


def smooth_circular(values: np.ndarray, ds: float, sigma_m: float) -> np.ndarray:
    """Gaussian smoothing of a periodic signal sampled every ds metres."""
    values = np.asarray(values, dtype=float)
    if sigma_m <= 0:
        return values.copy()
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(values, sigma=sigma_m / ds, mode="wrap")


def normals(x, y):
    """Unit left-pointing normals of a closed polyline (central differences)."""
    tx = np.roll(x, -1) - np.roll(x, 1)
    ty = np.roll(y, -1) - np.roll(y, 1)
    norm = np.hypot(tx, ty)
    return -ty / norm, tx / norm


def curvature_closed(x, y, smoothing_sigma: float = 0.0):
    """Signed curvature of a closed, uniformly spaced curve (periodic spline)."""
    tck = _periodic_spline(x, y, len(x) * smoothing_sigma**2)
    u = np.linspace(0, 1, len(x), endpoint=False)
    dx, dy = splev(u, tck, der=1)
    ddx, ddy = splev(u, tck, der=2)
    return (dx * ddy - dy * ddx) / np.power(dx**2 + dy**2, 1.5)


def _second_difference_matrix(n: int) -> sparse.csr_matrix:
    off = np.ones(n - 1)
    d2 = sparse.diags([off, -2.0 * np.ones(n), off], [-1, 0, 1], shape=(n, n), format="lil")
    d2[0, n - 1] = 1.0
    d2[n - 1, 0] = 1.0
    return d2.tocsr()


def min_curvature_line(x, y, w_right, w_left, half_width: float, iterations: int = 3):
    """Minimum-curvature line inside the track limits. Returns (x, y)."""
    n = len(x)
    d2 = _second_difference_matrix(n)
    lo = -(np.asarray(w_right) - half_width)
    hi = np.asarray(w_left) - half_width
    if np.any(lo >= hi):
        raise ValueError("Track narrower than the car (plus margin) at some points")
    nx, ny = normals(x, y)
    rx, ry = np.array(x, dtype=float), np.array(y, dtype=float)
    offset = np.zeros(n)
    for _ in range(iterations):
        # min || D2 (r + alpha * n) ||^2, scaled by 1/ds^2 (curvature-sized).
        # OSQP form: 0.5 a'Pa + q'a  s.t.  l <= a <= u.
        ds_mean = np.mean(np.hypot(np.diff(rx), np.diff(ry)))
        scale = 1.0 / ds_mean**2
        a = scale * sparse.vstack([d2 @ sparse.diags(nx), d2 @ sparse.diags(ny)]).tocsc()
        b = -scale * np.r_[d2 @ rx, d2 @ ry]
        solver = osqp.OSQP()
        solver.setup(sparse.triu(2.0 * (a.T @ a)).tocsc(), -2.0 * (a.T @ b),
                     sparse.identity(n, format="csc"), lo - offset, hi - offset,
                     verbose=False, eps_abs=1e-5, eps_rel=1e-5, max_iter=100000,
                     polishing=True)
        with warnings.catch_warnings():  # osqp>=1.0 warns about a future default
            warnings.simplefilter("ignore", PendingDeprecationWarning)
            res = solver.solve()
        if res.x is None or not np.all(np.isfinite(res.x)):
            raise RuntimeError(f"Racing-line QP failed: {res.info.status}")
        alpha = np.clip(res.x, lo - offset, hi - offset)
        rx, ry = rx + alpha * nx, ry + alpha * ny
        offset += alpha
    return rx, ry


# --------------------------------------------------------------------- build

def build_track(name: str, line: str = "tum", ds: float = 2.0,
                data_dir: str | Path = DATA_DIR, car_width_m: float = 2.0,
                margin_m: float = 0.5, centre_smoothing: float = 0.25,
                line_smoothing: float = 0.1, curvature_sigma_m: float = 0.0,
                attach_f1: bool = True) -> Track:
    """Build a Track from the TUM database.

    centre_smoothing / line_smoothing: expected RMS position noise [m] used by
    the smoothing splines of the centreline and of the driven line.
    """
    if line not in LINES:
        raise ValueError(f"line must be one of {LINES}")
    if line == "fastf1":
        from .f1tracks import build_f1_track
        track = build_f1_track(name, ds=ds, line_smoothing=line_smoothing)
        return track.with_curvature_filter(curvature_sigma_m) if curvature_sigma_m > 0 else track
    data_dir = Path(data_dir)
    centre_path = tum_csv_path(name, "tracks", data_dir)
    if not centre_path.exists():
        raise FileNotFoundError(
            f"{centre_path} not found. Run: py -3.12 scripts/fetch_tracks.py {name}")
    cx0, cy0, wr0, wl0 = load_csv(centre_path, 4).T
    cx, cy, (wr, wl) = resample_closed(cx0, cy0, ds, centre_smoothing, [wr0, wl0])
    nx, ny = normals(cx, cy)
    edges = {"left": (cx + wl * nx, cy + wl * ny), "right": (cx - wr * nx, cy - wr * ny)}

    if line == "tum":
        line_path = tum_csv_path(name, "racelines", data_dir)
        if not line_path.exists():
            raise FileNotFoundError(
                f"{line_path} not found. Run: py -3.12 scripts/fetch_tracks.py {name}"
                " (or use line='mincurv')")
        lx, ly = load_csv(line_path, 2).T
        # TUM racelines may start at a different point than the centreline:
        # rotate so the line starts next to the centreline start.
        start = int(np.argmin(np.hypot(lx - cx0[0], ly - cy0[0])))
        lx, ly = np.roll(lx, -start), np.roll(ly, -start)
    elif line == "mincurv":
        lx, ly = min_curvature_line(cx, cy, wr, wl, half_width=car_width_m / 2 + margin_m)
    else:
        lx, ly = cx, cy

    x, y, _ = resample_closed(lx, ly, ds, line_smoothing)
    kappa = curvature_closed(x, y, line_smoothing)
    seg = np.hypot(np.diff(np.r_[x, x[0]]), np.diff(np.r_[y, y[0]]))
    s = np.r_[0, np.cumsum(seg)[:-1]]
    track = Track(name=name, s=s, x=x, y=y, kappa=kappa, ds=seg, line=line, edges=edges)
    if attach_f1:
        from .f1tracks import attach_f1_data
        attach_f1_data(track)
    return track.with_curvature_filter(curvature_sigma_m) if curvature_sigma_m > 0 else track


# ------------------------------------------------------------- test tracks

def circle_track(radius: float, ds: float = 1.0, name: str = "circle") -> Track:
    """Constant-radius test track (counter-clockwise)."""
    n = int(round(2 * np.pi * radius / ds))
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return Track(name=name, s=th * radius, x=radius * np.cos(th), y=radius * np.sin(th),
                 kappa=np.full(n, 1.0 / radius), ds=np.full(n, 2 * np.pi * radius / n))


def from_curvature(kappa: np.ndarray, ds: float, name: str = "synthetic") -> Track:
    """Track defined directly by a curvature profile (for tests). The loop does
    not need to close geometrically: the solver only uses s, ds and kappa."""
    kappa = np.asarray(kappa, dtype=float)
    n = len(kappa)
    heading = np.cumsum(kappa) * ds
    return Track(name=name, s=np.arange(n) * ds, x=np.cumsum(np.cos(heading)) * ds,
                 y=np.cumsum(np.sin(heading)) * ds, kappa=kappa, ds=np.full(n, ds))
