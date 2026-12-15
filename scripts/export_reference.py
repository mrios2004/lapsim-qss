"""Export real reference laps from FastF1 to plain CSV/JSON (for calibration, M3).

For each session it saves the fastest lap of the top-N qualifiers:

    data/reference/<year>_<round>_<location>_<session>/
        <DRV>_telemetry.csv   car + position data merged (Distance, Speed, RPM, nGear,
                              Throttle, Brake, DRS, X, Y, Z, ...); times in seconds
        <DRV>_position.csv    raw position samples (X, Y, Z in 1/10 m, as FastF1 gives them)
        corners.csv           official corner numbers and positions (FastF1 circuit info)
        meta.json             lap times, sectors, speed traps, tyre, weather, air density

and packs everything into data/reference_export.zip, ready to share.

Examples:
    py -3.12 scripts/export_reference.py --season 2025          # every 2025 qualifying
    py -3.12 scripts/export_reference.py                        # default 2025 sessions
    py -3.12 scripts/export_reference.py --sessions 2025:Austria:Q 2024:Monza:Q --top 5

Sessions already exported are skipped (use --overwrite to redo them).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "reference"
DEFAULT_SESSIONS = ["2025:Austria:Q", "2025:British Grand Prix:Q",
                    "2025:Belgian Grand Prix:Q", "2025:Hungarian Grand Prix:Q"]


def seconds(value):
    """Timedelta / NaT -> float seconds or None."""
    if value is None or pd.isna(value):
        return None
    return float(pd.Timedelta(value).total_seconds())


def number(value):
    return None if value is None or pd.isna(value) else float(value)


def frame_to_csv(df: pd.DataFrame, path: Path) -> None:
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_timedelta64_dtype(df[col]):
            df[col] = df[col].dt.total_seconds()
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].astype(str)
    df.to_csv(path, index=False, float_format="%.4f")


def air_density(pressure_hpa, temp_c, humidity_pct):
    """Moist-air density [kg/m^3] (Tetens saturation pressure)."""
    if pressure_hpa is None or temp_c is None:
        return None
    rh = 0.0 if humidity_pct is None else humidity_pct / 100.0
    p_sat = 6.1078 * 10 ** (7.5 * temp_c / (temp_c + 237.3))  # hPa
    p_v = rh * p_sat * 100.0
    p_d = pressure_hpa * 100.0 - p_v
    t_k = temp_c + 273.15
    return p_d / (287.058 * t_k) + p_v / (461.495 * t_k)


def session_folder(year: int, round_number: int, location: str, session_name: str) -> Path:
    slug = re.sub(r"[^A-Za-z0-9]+", "", str(location)) or "event"
    return OUT_DIR / f"{year}_{int(round_number):02d}_{slug}_{session_name}"


def export_session(year: int, gp: str | int, session_name: str, top: int) -> Path | None:
    import fastf1

    session = fastf1.get_session(year, gp, session_name)
    session.load(laps=True, telemetry=True, weather=True, messages=False)
    ev = session.event
    folder = session_folder(year, ev["RoundNumber"], ev["Location"], session_name)
    folder.mkdir(parents=True, exist_ok=True)

    try:  # official corner numbering (FastF1 circuit info)
        ci = session.get_circuit_info()
        corners = ci.corners.copy()
        corners["Letter"] = corners["Letter"].fillna("").astype(str)
        frame_to_csv(corners, folder / "corners.csv")
        rotation = float(ci.rotation)
    except Exception as e:  # not available for every session
        print(f"  circuit info not available: {e}")
        rotation = None

    results = session.results.sort_values("Position")
    drivers = [d for d in results["Abbreviation"].tolist() if isinstance(d, str)][:top]
    meta = {"year": year, "event": str(ev["EventName"]), "location": str(ev["Location"]),
            "round": int(ev["RoundNumber"]), "session": session_name,
            "position_units": "X, Y, Z in 1/10 m (FastF1 raw)", "circuit_rotation_deg": rotation,
            "laps": []}

    for drv in drivers:
        laps = session.laps.pick_drivers(drv)
        if laps.empty:
            continue
        lap = laps.pick_fastest()
        if lap is None or pd.isna(lap["LapTime"]):
            print(f"  {drv}: no timed lap, skipped")
            continue
        frame_to_csv(lap.get_telemetry(), folder / f"{drv}_telemetry.csv")
        frame_to_csv(lap.get_pos_data(), folder / f"{drv}_position.csv")
        w = lap.get_weather_data()
        weather = {k: number(w.get(k)) for k in
                   ("AirTemp", "TrackTemp", "Humidity", "Pressure", "WindSpeed", "WindDirection")}
        weather["Rainfall"] = bool(w.get("Rainfall")) if w.get("Rainfall") is not None else None
        meta["laps"].append({
            "driver": drv, "team": str(lap["Team"]), "lap_number": number(lap["LapNumber"]),
            "lap_time_s": seconds(lap["LapTime"]),
            "sectors_s": [seconds(lap[f"Sector{i}Time"]) for i in (1, 2, 3)],
            "speed_traps_kph": {k: number(lap[k]) for k in ("SpeedI1", "SpeedI2", "SpeedFL", "SpeedST")},
            "compound": str(lap["Compound"]), "tyre_life_laps": number(lap["TyreLife"]),
            "weather": weather,
            "air_density_kgm3": air_density(weather["Pressure"], weather["AirTemp"], weather["Humidity"]),
        })
        print(f"  {drv}: {meta['laps'][-1]['lap_time_s']:.3f} s")

    (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return folder


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sessions", nargs="*", default=DEFAULT_SESSIONS,
                   metavar="YEAR:EVENT:SESSION", help="event name or round number")
    p.add_argument("--season", type=int, default=None,
                   help="export the qualifying of every race of this season")
    p.add_argument("--session", default="Q", help="session for --season (Q, SQ, R, FP1...)")
    p.add_argument("--top", type=int, default=3, help="fastest lap of the top-N classified drivers")
    p.add_argument("--overwrite", action="store_true", help="re-export sessions already exported")
    args = p.parse_args()

    import fastf1
    cache = ROOT / "cache" / "fastf1"
    cache.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache))
    fastf1.set_log_level("WARNING")

    specs = list(args.sessions)
    if args.season:
        schedule = fastf1.get_event_schedule(args.season, include_testing=False)
        specs = [f"{args.season}:{int(r)}:{args.session}" for r in schedule["RoundNumber"] if int(r) > 0]
        known = {int(r): str(loc) for r, loc in zip(schedule["RoundNumber"], schedule["Location"])}
    else:
        known = {}

    done = []
    for spec in specs:
        try:
            year, gp, sess = spec.split(":")
        except ValueError:
            sys.exit(f"Bad session spec {spec!r}: use YEAR:EVENT:SESSION, e.g. 2025:Austria:Q")
        gp_arg: str | int = int(gp) if gp.isdigit() else gp
        if isinstance(gp_arg, int) and gp_arg in known and not args.overwrite:
            existing = session_folder(int(year), gp_arg, known[gp_arg], sess)
            if (existing / "meta.json").exists() and (existing / "corners.csv").exists():
                print(f"{spec} ({known[gp_arg]}): already exported, skipped")
                done.append(existing)
                continue
        print(f"{spec}" + (f" ({known[gp_arg]})" if isinstance(gp_arg, int) and gp_arg in known else ""))
        try:
            folder = export_session(int(year), gp_arg, sess, args.top)
        except Exception as e:  # keep going with the other sessions
            print(f"  FAILED: {e}")
            continue
        if folder is not None:
            done.append(folder)

    if not done:
        sys.exit("Nothing exported.")
    archive = shutil.make_archive(str(ROOT / "data" / "reference_export"), "zip",
                                  root_dir=OUT_DIR.parent, base_dir=OUT_DIR.name)
    print(f"\nExported {len(done)} session(s). Share this file: {archive}")


if __name__ == "__main__":
    main()
