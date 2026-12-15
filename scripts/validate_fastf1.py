"""Compare a simulated lap with real laps from FastF1.

Uses the same pipeline as the calibration (lapsim.reference): the real laps are
placed on the simulated track by their X/Y positions, and the simulation runs
with the session's air density, the DRS zones the drivers actually used and
the elevation profile (grade).

Needs internet access to the F1 live-timing API on the first run; data are
cached in cache/fastf1/.

Examples:
    py -3.12 scripts/validate_fastf1.py --year 2025 --gp Austria --track Spielberg
    py -3.12 scripts/validate_fastf1.py --year 2025 --gp "British Grand Prix" --track Silverstone \\
        --car cars/f1_2025_calibrated.yaml
    py -3.12 scripts/validate_fastf1.py --year 2025 --gp Austria --track Spielberg --reference-dir data/reference

Pick a layout that matches the TUM database: Catalunya in TUM still has the
final-sector chicane (used until 2022), so compare it with 2022 or earlier.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lapsim import build_track, load_car  # noqa: E402
from lapsim.calibration import estimate_shift, score  # noqa: E402
from lapsim.plots import format_lap_time  # noqa: E402
from lapsim.reference import (RefLap, RefSession, load_session,  # noqa: E402
                              reference_on_track)


def session_from_fastf1(year: int, gp, session_name: str, drivers: list[str] | None, top: int):
    import fastf1

    sys.path.insert(0, str(ROOT / "scripts"))
    from export_reference import air_density  # same formula as the exporter

    cache = ROOT / "cache" / "fastf1"
    cache.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache))
    fastf1.set_log_level("WARNING")
    ses = fastf1.get_session(year, gp, session_name)
    ses.load(laps=True, telemetry=True, weather=True, messages=False)
    if not drivers:
        drivers = [d for d in ses.results.sort_values("Position")["Abbreviation"] if isinstance(d, str)][:top]
    laps = []
    for drv in drivers:
        lap = ses.laps.pick_drivers(drv).pick_fastest()
        if lap is None or pd.isna(lap["LapTime"]):
            continue
        w = lap.get_weather_data()
        rho = air_density(float(w["Pressure"]), float(w["AirTemp"]), float(w["Humidity"]))
        laps.append(RefLap(driver=drv, team=str(lap["Team"]),
                           lap_time_s=lap["LapTime"].total_seconds(),
                           telemetry=lap.get_telemetry(), position=lap.get_pos_data(),
                           meta={"air_density_kgm3": rho}))
    ev = ses.event
    return RefSession(folder=Path(f"{year}_{int(ev['RoundNumber']):02d}_{ev['Location']}_{session_name}"),
                      year=year, event=str(ev["EventName"]), location=str(ev["Location"]),
                      session=session_name, laps=laps)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--year", type=int)
    p.add_argument("--gp", help="FastF1 event name or round number")
    p.add_argument("--session", default="Q")
    p.add_argument("--driver", nargs="*", default=None, help="three-letter codes; default: top 3")
    p.add_argument("--top", type=int, default=3)
    p.add_argument("--reference-dir", default=None,
                   help="use an exported session folder instead of downloading")
    p.add_argument("--track", default=None,
                   help="track name (default: from --reference-dir)")
    p.add_argument("--car", default=str(ROOT / "cars" / "f1_2025.yaml"))
    p.add_argument("--line", default=None, choices=["tum", "mincurv", "centre", "fastf1"])
    p.add_argument("--no-shift", action="store_true", help="do not align the traces along the lap")
    p.add_argument("--out", default=str(ROOT / "outputs"))
    args = p.parse_args()

    if args.reference_dir:
        session = load_session(args.reference_dir)
    else:
        if args.year is None or args.gp is None:
            sys.exit("Give --year and --gp, or --reference-dir")
        gp = int(args.gp) if args.gp.isdigit() else args.gp
        session = session_from_fastf1(args.year, gp, args.session, args.driver, args.top)
    if not session.laps:
        sys.exit("No timed laps found.")
    if session.wet:
        print("WARNING: wet session (intermediate/wet tyres or rain): the model is for dry laps.")

    from lapsim.f1tracks import default_line, session_track_name
    name = args.track or session_track_name(session)
    args.track = name
    track = build_track(name, line=args.line or default_line(name))
    car = load_car(args.car)
    ref = reference_on_track(session, track)
    if not args.no_shift:
        ref = ref.shifted(estimate_shift(car, ref))
    sc, res = score(car, ref)

    print(f"Reference : {session.label}, {len(session.laps)} laps, median "
          f"{format_lap_time(ref.lap_time_s)}  (XY alignment {ref.transform.mean_error_m:.1f} m)")
    print(f"Simulation: {car.name}  {format_lap_time(res.lap_time)}  ({track.length:.0f} m, "
          f"{track.line} line, air density {session.air_density:.3f} kg/m³, "
          f"DRS {100 * ref.drs.mean():.0f} % of the lap)")
    print(f"Lap time delta  {res.lap_time - ref.lap_time_s:+.3f} s ({sc.delta_pct:+.1f} %)")
    print(f"Speed RMSE      {sc.rmse_kph:.1f} km/h  "
          + "  ".join(f"{k}: {v:.1f}" for k, v in sc.rmse_by_regime.items()))
    print(f"Top speed       sim {res.v_kph.max():.1f} / real {ref.v_kph.max():.1f} km/h")
    print(f"Along-track shift applied to the real trace: {ref.shift_m:+.0f} m")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = track.s
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1.3]})
    a1.fill_between(s, ref.v_kph_laps.min(0), ref.v_kph_laps.max(0), color="0.8", label="real laps (range)")
    a1.plot(s, ref.v_kph, color="0.25", lw=1.4, label=f"real median {format_lap_time(ref.lap_time_s)}")
    a1.plot(s, res.v_kph, lw=1.3, color="#e8590c",
            label=f"{car.name} (sim) {format_lap_time(res.lap_time)}")
    a1.set_ylabel("Speed [km/h]")
    a1.legend(fontsize=8, loc="lower right")
    a1.grid(alpha=0.3)
    a2.plot(s, res.v_kph - ref.v_kph, lw=1.0, color="#e8590c")
    a2.axhline(0, color="0.5", lw=0.8)
    a2.set_ylabel("sim - real [km/h]")
    a2.set_xlabel("Distance along the simulated line [m]")
    a2.grid(alpha=0.3)
    fig.tight_layout()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"validation_{session.year}_{args.track}_{Path(args.car).stem}.png"
    fig.savefig(path, dpi=130)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
