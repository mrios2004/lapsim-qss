"""F2 timing data: sector times and speed traps from the FIA timing PDFs (M6).

F2 has no public telemetry. The FIA publishes the timing documents of every
session; for qualifying they give, for every lap of every driver,

    S1 time, I1 speed, S2 time, I2 speed, S3 time, FL speed, lap time

plus the session's maximum speeds (speed trap). F2 runs at F1 weekends on the
same timing loops, so where those loops are on the track can be read from the
F1 laps of data/reference (FastF1 gives the F1 sector times and the speeds at
the same points). The F2 car is then calibrated against sector times and point
speeds instead of a speed trace.

Pipeline:
    scripts/fetch_f2_timing.py   PDFs -> data/f2_timing/<year>_<round>_<track>.json
    timing_points(ref)           where S1/S2 end and where I1, I2, FL, ST are
    simulate_timing(car, ...)    the same quantities from a simulated lap
    scripts/calibrate_f2.py      fit + check against another season
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .car import Car
from .qss import LapResult, simulate_lap
from .reference import ReferenceOnTrack, project
from .track import Track

ROOT = Path(__file__).resolve().parent.parent
F2_TIMING_DIR = ROOT / "data" / "f2_timing"

# F2 qualifying sessions with their FIA document codes: (F1 round, code, track).
# The round is the F1 round of the weekend (it is in the document names).
F2_EVENTS: dict[int, list[tuple[int, str, str]]] = {
    2024: [(1, "brn", "Sakhir"), (2, "ksa", "Jeddah"), (3, "aus", "Melbourne"),
           (7, "ita", "Imola"), (8, "mon", "Monaco"), (10, "esp", "Catalunya"),
           (11, "aut", "Spielberg"), (12, "gbr", "Silverstone"), (13, "hun", "Budapest"),
           (14, "bel", "Spa"), (16, "ita", "Monza"), (17, "aze", "Baku"),
           (23, "qat", "Lusail"), (24, "uae", "YasMarina")],
    2025: [(1, "aus", "Melbourne"), (4, "brn", "Sakhir"), (5, "ksa", "Jeddah"),
           (7, "ita", "Imola"), (8, "mon", "Monaco"), (9, "esp", "Catalunya"),
           (11, "aut", "Spielberg"), (12, "gbr", "Silverstone"), (13, "bel", "Spa"),
           (14, "hun", "Budapest"), (16, "ita", "Monza"), (17, "aze", "Baku"),
           (23, "qat", "Lusail"), (24, "uae", "YasMarina")],
}

SPEED_POINTS = ("I1", "I2", "FL", "ST")


# ---------------------------------------------------------------- PDF parsing

_T = r"(?:\d{1,2}:)?\d{1,3}\.\d{3}"  # sector time: 35.022, 69.394 or 1:09.394
_V = r"\d{2,3}\.\d"  # speed: 253.9
_LAP = r"\d{1,2}:\d{2}\.\d{3}"  # lap time: 1:40.001
_ROW = re.compile(
    rf"(?<![\d.:])(\d{{1,2}})\s+(P\s+)?({_T})\s+({_V})\s+({_T})\s+({_V})\s+({_T})\s+({_V})\s+({_LAP})(?![\d.:])")
_CLASS_ROW = re.compile(
    r"^\s*(\d{1,2})\s+(\d{1,2})\s+([A-Z][^\d]*?[A-Z]{2,}[^\d]*?)\s+(\d{1,2}:\d{2}\.\d{3})\b")
_TRAP_ROW = re.compile(r"(?<![\d.:])(\d{1,2})\s+(\d{1,2})\s+([A-Z]\.\s?[A-Z][A-Za-z'\- ]*?)\s+(\d{2,3}\.\d)(?![\d.])")


def to_seconds(text: str) -> float:
    """'1:40.001' -> 100.001, '35.022' -> 35.022."""
    if ":" in text:
        m, s = text.split(":")
        return 60 * int(m) + float(s)
    return float(text)


@dataclass(frozen=True)
class TimedLap:
    """One complete lap of the sector analysis."""
    lap: int
    sectors_s: tuple[float, float, float]
    speeds_kph: tuple[float, float, float]  # I1, I2, FL
    lap_time_s: float
    pit: bool = False


def parse_sector_analysis(text: str, tolerance_s: float = 0.0025) -> list[TimedLap]:
    """Complete laps in the text of a 'Sector Analysis' PDF.

    Rows are matched anywhere in a line (a page can have two drivers side by
    side) and kept only if S1 + S2 + S3 equals the lap time, which rejects out
    laps, pit laps and anything mis-read. The driver of each lap is not needed."""
    laps, seen = [], set()
    for m in _ROW.finditer(text):
        lap, pit, s1, v1, s2, v2, s3, v3, lt = m.groups()
        sectors = (to_seconds(s1), to_seconds(s2), to_seconds(s3))
        lap_time = to_seconds(lt)
        if abs(sum(sectors) - lap_time) > tolerance_s:
            continue
        key = (int(lap), sectors, (float(v1), float(v2), float(v3)))
        if key in seen:  # same row read twice (full page and half page)
            continue
        seen.add(key)
        laps.append(TimedLap(lap=int(lap), sectors_s=sectors,
                             speeds_kph=(float(v1), float(v2), float(v3)),
                             lap_time_s=lap_time, pit=bool(pit)))
    return laps


def parse_classification(text: str) -> list[tuple[int, str, float]]:
    """(position, driver, best lap) from a qualifying classification PDF."""
    out = []
    for line in text.splitlines():
        m = _CLASS_ROW.match(line)
        if m:
            out.append((int(m.group(1)), " ".join(m.group(3).split()), to_seconds(m.group(4))))
    return sorted(set(out))


def parse_speed_trap(text: str) -> list[float]:
    """Speed-trap maxima (km/h) from a 'Maximum Speeds' PDF, fastest first.

    The page has four lists side by side (speed trap, finish line, I1, I2),
    so a text line can hold an entry of each. Only the speed-trap list has a
    rank before the car number ("1 16 A. CORDEEL 287.1"); the other lists
    start with the car number. Entries are matched anywhere in a line, and
    each rank is kept once, in reading order (the same page can be read whole
    and in halves)."""
    ranks: dict[int, float] = {}
    for m in _TRAP_ROW.finditer(text):
        rank, speed = int(m.group(1)), float(m.group(4))
        ranks.setdefault(rank, speed)
    return sorted(ranks.values(), reverse=True)


# ---------------------------------------------------------------- targets

@dataclass
class TimingTarget:
    """What the calibration compares against, for one F2 qualifying."""
    year: int
    round: int
    track: str  # canonical track name (lapsim.f1tracks)
    sectors_s: list[float]
    lap_time_s: float
    speeds_kph: dict[str, float]  # I1, I2, FL (from the best laps), ST (session maxima)
    n_laps: int  # laps averaged
    air_density: float | None = None
    rain: bool | None = None
    best_laps_s: list[float] = field(default_factory=list)
    source: str = ""

    @property
    def label(self) -> str:
        return f"{self.year} {self.track} F2 Q"

    @property
    def key(self) -> str:
        return f"{self.year}_{self.round:02d}_{self.track}"


def build_target(year: int, rnd: int, track: str, laps: list[TimedLap],
                 classification: list[tuple[int, str, float]] | None = None,
                 trap_kph: list[float] | None = None, n_best: int = 3,
                 n_trap: int = 10) -> TimingTarget:
    """Average of the n_best fastest laps that count.

    With a classification, only laps whose time is a classified best lap are
    used (a lap deleted for track limits is in the sector analysis but not in
    the classification). The speed trap is the median of the n_trap highest
    session maxima, which damps the effect of a tow on a single driver."""
    pool = sorted((lp for lp in laps if not lp.pit), key=lambda lp: lp.lap_time_s)
    if classification:
        valid = {round(t, 3) for _, _, t in classification}
        counted = [lp for lp in pool if round(lp.lap_time_s, 3) in valid]
        pool = counted or pool
    best = pool[:n_best]
    if not best:
        raise ValueError(f"{year} {track}: no complete laps")
    sectors = np.mean([lp.sectors_s for lp in best], axis=0)
    speeds = np.mean([lp.speeds_kph for lp in best], axis=0)
    sp = {"I1": float(speeds[0]), "I2": float(speeds[1]), "FL": float(speeds[2])}
    if trap_kph:
        sp["ST"] = float(np.median(sorted(trap_kph, reverse=True)[:n_trap]))
    return TimingTarget(year=year, round=rnd, track=track, sectors_s=[float(x) for x in sectors],
                        lap_time_s=float(sectors.sum()), speeds_kph=sp, n_laps=len(best),
                        best_laps_s=[lp.lap_time_s for lp in best])


def save_target(target: TimingTarget, folder: Path = F2_TIMING_DIR) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{target.key}.json"
    path.write_text(json.dumps(asdict(target), indent=2), encoding="utf-8")
    return path


def load_targets(year: int | None = None, folder: Path = F2_TIMING_DIR) -> list[TimingTarget]:
    out = []
    for p in sorted(Path(folder).glob("*.json")):
        t = TimingTarget(**json.loads(p.read_text(encoding="utf-8")))
        if year is None or t.year == year:
            out.append(t)
    return out


# ---------------------------------------------------------------- timing points

@dataclass
class TimingPoints:
    """Where the timing loops are, as distances along the simulated track [m]."""
    finish_m: float  # start/finish line (FL speed)
    sector1_m: float  # end of sector 1
    sector2_m: float  # end of sector 2
    speed_m: dict[str, float]  # I1, I2, FL, ST
    match_rms_kph: dict[str, float]  # how well the F1 speeds match there

    def to_dict(self) -> dict:
        return asdict(self)


def _lap_distance(track: Track, s: np.ndarray) -> np.ndarray:
    """Distance from the lap's first sample, increasing (ordered projection)."""
    L = track.length
    step = np.diff(s)
    step = np.where(step < -L / 2, step + L, np.where(step > L / 2, step - L, step))  # wrap
    return np.maximum.accumulate(np.r_[0.0, np.cumsum(step)])  # ignore small backward steps


def _circular_mean(values: list[float], length: float) -> float:
    ang = 2 * np.pi * np.asarray(values) / length
    return float((np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) % (2 * np.pi)) * length / (2 * np.pi))


def timing_points(ref: ReferenceOnTrack, window_rms_kph: float = 2.0,
                  fl_window_m: tuple[float, float] = (400.0, 100.0)) -> TimingPoints:
    """Locate the timing loops on ref.track from the F1 laps of the session.

    Sector ends: where each F1 lap is at its own sector times (telemetry time
    vs projected distance). Speed points: where the F1 laps' speeds best match
    the speeds FastF1 reports at I1, I2 and ST, searched within the sector
    that contains them. A speed is reached twice on a straight (accelerating
    and braking); among the near-equal matches the one where speed changes
    slowest is kept, which is where timing loops sit and where a small error
    in the position matters least. FL is searched from fl_window_m[0] before
    to fl_window_m[1] after the line: in the F1 laps the speed at the line
    itself often differs from SpeedFL by 5-20 km/h."""
    track, tf = ref.track, ref.transform
    L = track.length
    starts, s1_ends, s2_ends = [], [], []
    for lap in ref.session.laps:
        tel = lap.telemetry
        s, _ = project(track, tf.apply(tel[["X", "Y"]].to_numpy() / 10.0), ordered=True)
        d = _lap_distance(track, s)
        t = tel["Time"].to_numpy(dtype=float)
        sec = lap.meta.get("sectors_s") or []
        starts.append(float(s[0]))
        if len(sec) == 3 and all(x is not None for x in sec):
            s1_ends.append((s[0] + np.interp(sec[0], t, d)) % L)
            s2_ends.append((s[0] + np.interp(sec[0] + sec[1], t, d)) % L)
    if not s1_ends:
        raise ValueError(f"{ref.session.label}: no sector times in meta.json")
    finish = _circular_mean(starts, L)
    s1, s2 = _circular_mean(s1_ends, L), _circular_mean(s2_ends, L)

    grid = track.s
    rel = (grid - finish) % L  # distance from the line
    r1, r2 = (s1 - finish) % L, (s2 - finish) % L
    # FL is "at the finish line", but the loop can sit a little before it
    ranges = {"I1": [(0, r1)], "I2": [(r1, r2)], "ST": [(0, L)],
              "FL": [(L - fl_window_m[0], L), (0, fl_window_m[1])]}
    v_laps = ref.v_kph_laps
    dv = np.abs(np.gradient(np.median(v_laps, axis=0), grid))
    speed_m, rms = {}, {}
    for key, spans in ranges.items():
        target = np.array([(lap.meta.get("speed_traps_kph") or {}).get(f"Speed{key}")
                           for lap in ref.session.laps], dtype=float)
        ok = np.isfinite(target)
        if not ok.any():
            continue
        err = np.sqrt(np.mean((v_laps[ok] - target[ok, None]) ** 2, axis=0))
        inside = np.zeros(len(grid), dtype=bool)
        for lo, hi in spans:
            inside |= (rel >= lo) & (rel <= hi)
        e = np.where(inside, err, np.inf)
        cand = np.flatnonzero(e <= float(e.min()) + window_rms_kph)
        i = int(cand[np.argmin(dv[cand])])
        speed_m[key], rms[key] = float(grid[i]), float(err[i])
    return TimingPoints(finish_m=finish, sector1_m=s1, sector2_m=s2, speed_m=speed_m, match_rms_kph=rms)


# ---------------------------------------------------------------- simulation

@dataclass
class SimTiming:
    sectors_s: list[float]
    lap_time_s: float
    speeds_kph: dict[str, float]


def timing_from_result(res: LapResult, points: TimingPoints) -> SimTiming:
    """Sector times and point speeds of a simulated lap (periodic, so the
    sectors can start anywhere on the track)."""
    L = float(res.s[-1] + (res.s[1] - res.s[0]))
    s_ext = np.r_[res.s, L]
    t_ext = np.r_[res.t, res.lap_time]
    v_ext = np.r_[res.v, res.v[0]]

    def t_at(x):
        return float(np.interp(x % L, s_ext, t_ext))

    def elapsed(a, b):
        dt = t_at(b) - t_at(a)
        return dt if dt > 0 else dt + res.lap_time

    f, a, b = points.finish_m, points.sector1_m, points.sector2_m
    sectors = [elapsed(f, a), elapsed(a, b), elapsed(b, f)]
    speeds = {k: float(np.interp(x % L, s_ext, v_ext) * 3.6) for k, x in points.speed_m.items()}
    return SimTiming(sectors_s=sectors, lap_time_s=float(res.lap_time), speeds_kph=speeds)


def simulate_timing(car: Car, track: Track, points: TimingPoints) -> tuple[SimTiming, LapResult]:
    res = simulate_lap(car, track)
    return timing_from_result(res, points), res


def residuals(sim: SimTiming, target: TimingTarget, speed_weight: float = 0.5,
              speeds: tuple[str, ...] = SPEED_POINTS) -> np.ndarray:
    """Sector errors in % of each sector and speed errors in % (weighted)."""
    r = [100 * (s / t - 1) for s, t in zip(sim.sectors_s, target.sectors_s)]
    for k in speeds:
        if k in sim.speeds_kph and k in target.speeds_kph:
            r.append(speed_weight * 100 * (sim.speeds_kph[k] / target.speeds_kph[k] - 1))
    return np.asarray(r)


# ---------------------------------------------------------------- calibration

@dataclass(frozen=True)
class F2Param:
    name: str
    x0: float
    lo: float
    hi: float
    scale: float


F2_PARAMS = {
    "downforce_scale": F2Param("downforce_scale", 1.0, 0.5, 2.5, 0.05),  # aero map Cz
    "drag_scale": F2Param("drag_scale", 1.0, 0.5, 2.0, 0.05),  # aero map Cx
    "mu_x": F2Param("mu_x", 1.70, 0.8, 2.6, 0.05),
    "mu_y": F2Param("mu_y", 1.75, 0.8, 2.6, 0.05),
    "power_scale": F2Param("power_scale", 1.0, 0.8, 1.2, 0.03),
}
# Power is fixed at the published 620 hp: with speeds and times only it trades
# off against drag, like in the F1 calibration.
DEFAULT_F2_PARAMS = [F2_PARAMS[k] for k in ("downforce_scale", "drag_scale", "mu_x", "mu_y")]


def apply_f2_params(car: Car, values: dict[str, float]) -> Car:
    """Car with the F2 fit parameters applied (map or constant aero)."""
    import dataclasses as dc

    from .car import finalize_car
    ae, ty, pt = car.aero, car.tyre, car.powertrain
    if "downforce_scale" in values:
        ae = (dc.replace(ae, map_cz_scale=values["downforce_scale"]) if ae.model == "map"
              else dc.replace(ae, cla_m2=ae.cla_m2 * values["downforce_scale"]))
    if "drag_scale" in values:
        ae = (dc.replace(ae, map_cx_scale=values["drag_scale"]) if ae.model == "map"
              else dc.replace(ae, cda_m2=ae.cda_m2 * values["drag_scale"]))
    if "mu_x" in values:
        ty = dc.replace(ty, mu_x=values["mu_x"])
    if "mu_y" in values:
        ty = dc.replace(ty, mu_y=values["mu_y"])
    if "power_scale" in values:
        pt = dc.replace(pt, torque_nm=pt.torque_nm * values["power_scale"])
    return finalize_car(dc.replace(car, aero=ae, tyre=ty, powertrain=pt))


@dataclass
class F2Session:
    """An F2 target with the track, timing points and F1 reference it is simulated on."""
    target: TimingTarget
    ref: ReferenceOnTrack
    track: Track  # with the session's DRS zones and grade
    points: TimingPoints
    offsets: np.ndarray | None = None  # per-residual model error seen on the F1 laps (optional)

    @property
    def air_density(self) -> float | None:
        return self.target.air_density or self.ref.session.air_density


def prepare_sessions(targets: list[TimingTarget], reference_dir: Path | None = None,
                     progress=None) -> list[F2Session]:
    """Build the track, the F1 reference and the timing points for each target
    (one F1 qualifying of data/reference per circuit)."""
    from . import build_track
    from .calibration import track_for_session
    from .f1tracks import default_line, session_track_name
    from .reference import REFERENCE_DIR, list_sessions, load_session, reference_on_track

    by_track = {}
    for folder in list_sessions(reference_dir or REFERENCE_DIR):
        ses = load_session(folder)
        if not ses.wet:
            by_track.setdefault(session_track_name(ses), ses)
    cache, out = {}, []
    for tg in targets:
        if tg.track not in by_track:
            if progress:
                progress(f"{tg.label}: no F1 reference session for {tg.track}, skipped")
            continue
        if tg.track not in cache:
            ref = reference_on_track(by_track[tg.track], build_track(tg.track, line=default_line(tg.track)))
            cache[tg.track] = (ref, track_for_session(ref), timing_points(ref))
        ref, track, pts = cache[tg.track]
        out.append(F2Session(target=tg, ref=ref, track=track, points=pts))
    return out


def car_for(car: Car, session: F2Session) -> Car:
    import dataclasses as dc

    from .car import finalize_car
    rho = session.air_density
    if rho is None:
        return car
    return finalize_car(dc.replace(car, aero=dc.replace(car.aero, air_density_kgm3=rho)))


def session_residuals(car: Car, session: F2Session, speed_weight: float = 0.5) -> np.ndarray:
    sim, _ = simulate_timing(car_for(car, session), session.track, session.points)
    r = residuals(sim, session.target, speed_weight)
    if session.offsets is not None and len(session.offsets) == len(r):
        r = r - session.offsets
    return r


def f1_offsets(f1_car: Car, session: F2Session, speed_weight: float = 0.5) -> np.ndarray:
    """The calibrated F1 car's errors on the same sectors and points [%].

    Errors that come from the track model (line, curvature, surface grip)
    affect both cars alike; subtracting them makes the F2 fit compare the
    two cars rather than the track model with reality."""
    from .calibration import car_for_session
    res = simulate_lap(car_for_session(f1_car, session.ref), session.track)
    sim = timing_from_result(res, session.points)
    laps = session.ref.session.laps
    real = TimingTarget(
        year=session.ref.session.year, round=0, track=session.target.track,
        sectors_s=list(np.mean([lp.meta["sectors_s"] for lp in laps], axis=0)),
        lap_time_s=float(np.mean([lp.lap_time_s for lp in laps])),
        speeds_kph={k: float(np.nanmean([float((lp.meta.get("speed_traps_kph") or {}).get(f"Speed{k}") or np.nan)
                                          for lp in laps])) for k in SPEED_POINTS},
        n_laps=len(laps))
    keys = tuple(k for k in SPEED_POINTS if k in session.target.speeds_kph)
    return residuals(sim, real, speed_weight, speeds=keys)


@dataclass
class F2Fit:
    values: dict[str, float]
    std: dict[str, float]
    correlation: np.ndarray
    names: list[str]
    cost: float
    n_evals: int
    car: Car


def fit_f2(car: Car, sessions: list[F2Session], params: list[F2Param] = DEFAULT_F2_PARAMS,
           speed_weight: float = 0.5, max_nfev: int = 40, verbose: int = 0) -> F2Fit:
    """Least squares on sector-time errors [%] and point-speed errors [%]."""
    from scipy.optimize import least_squares

    names = [p.name for p in params]
    scale = np.array([p.scale for p in params])
    x0 = np.array([p.x0 for p in params])
    if "downforce_scale" in names and car.aero.model == "map":
        x0[names.index("downforce_scale")] = car.aero.map_cz_scale
    if "drag_scale" in names and car.aero.model == "map":
        x0[names.index("drag_scale")] = car.aero.map_cx_scale
    for k in ("mu_x", "mu_y"):
        if k in names:
            x0[names.index(k)] = getattr(car.tyre, k)
    lo = np.array([p.lo for p in params])
    hi = np.array([p.hi for p in params])

    def fun(z):
        c = apply_f2_params(car, dict(zip(names, z * scale)))
        return np.concatenate([session_residuals(c, s, speed_weight) for s in sessions])

    sol = least_squares(fun, np.clip(x0, lo, hi) / scale, bounds=(lo / scale, hi / scale),
                        diff_step=0.02, method="trf", max_nfev=max_nfev, verbose=verbose)
    values = dict(zip(names, sol.x * scale))
    j = sol.jac / scale
    s2 = 2 * sol.cost / max(len(sol.fun) - len(names), 1)
    try:
        cov = np.linalg.inv(j.T @ j) * s2
        std = np.sqrt(np.clip(np.diag(cov), 0, None))
        corr = cov / np.outer(std, std)
    except np.linalg.LinAlgError:
        std, corr = np.full(len(names), np.nan), np.full((len(names), len(names)), np.nan)
    return F2Fit(values=values, std=dict(zip(names, std)), correlation=corr, names=names,
                 cost=float(sol.cost), n_evals=int(sol.nfev), car=apply_f2_params(car, values))


@dataclass
class SessionReport:
    label: str
    lap_real: float
    lap_sim: float
    sector_err_pct: list[float]
    speed_err_kph: dict[str, float]

    @property
    def lap_err_pct(self) -> float:
        return 100 * (self.lap_sim / self.lap_real - 1)


def report_session(car: Car, session: F2Session) -> SessionReport:
    sim, _ = simulate_timing(car_for(car, session), session.track, session.points)
    tg = session.target
    return SessionReport(
        label=tg.label, lap_real=tg.lap_time_s, lap_sim=sim.lap_time_s,
        sector_err_pct=[100 * (s / t - 1) for s, t in zip(sim.sectors_s, tg.sectors_s)],
        speed_err_kph={k: sim.speeds_kph[k] - tg.speeds_kph[k] for k in tg.speeds_kph
                       if k in sim.speeds_kph})
