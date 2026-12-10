"""Compare a simulated F1 lap with the real fastest lap from FastF1.

Needs internet access to the F1 live-timing API (first run) and `fastf1`.
Data are cached in cache/fastf1/.

Examples:
    py -3.12 scripts/validate_fastf1.py --year 2025 --gp Austria --track Spielberg
    py -3.12 scripts/validate_fastf1.py --year 2025 --gp "British Grand Prix" --track Silverstone --driver VER
    py -3.12 scripts/validate_fastf1.py --year 2022 --gp Spain --track Catalunya   # TUM layout has the chicane

Pick a layout that matches the TUM database: Catalunya in TUM still has the
final-sector chicane (used until 2022), so compare it with 2022 or earlier.
The real lap uses DRS; pass --drs zones (lap fractions) for a fair comparison.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lapsim import build_track, load_car, simulate_lap  # noqa: E402
from lapsim.analysis import align_to_reference  # noqa: E402
from lapsim.plots import format_lap_time  # noqa: E402


def load_reference(year: int, gp: str, session_name: str, driver: str | None):
    import fastf1

    cache = ROOT / "cache" / "fastf1"
    cache.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache))
    session = fastf1.get_session(year, gp, session_name)
    session.load(laps=True, telemetry=True, weather=False, messages=False)
    laps = session.laps.pick_drivers(driver) if driver else session.laps
    lap = laps.pick_fastest()
    tel = lap.get_car_data().add_distance()
    label = f"{lap['Driver']} {year} {session.event['EventName']} {session_name}"
    return (tel["Distance"].to_numpy(), tel["Speed"].to_numpy(),
            lap["LapTime"].total_seconds(), label)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--gp", required=True, help="FastF1 event name or round number")
    p.add_argument("--session", default="Q")
    p.add_argument("--driver", default=None, help="three-letter code; default: fastest lap")
    p.add_argument("--track", required=True, help="TUM track name")
    p.add_argument("--car", default=str(ROOT / "cars" / "f1_2025.yaml"))
    p.add_argument("--line", default="tum", choices=["tum", "mincurv", "centre"])
    p.add_argument("--drs", nargs="*", default=[], metavar="START:END")
    p.add_argument("--out", default=str(ROOT / "outputs"))
    args = p.parse_args()

    gp = int(args.gp) if args.gp.isdigit() else args.gp
    ref_s, ref_v, ref_time, label = load_reference(args.year, gp, args.session, args.driver)

    track = build_track(args.track, line=args.line)
    if args.drs:
        track.set_drs_zones([tuple(float(v) for v in z.split(":")) for z in args.drs])
    car = load_car(args.car)
    res = simulate_lap(car, track)

    shift, sim_v, grid = align_to_reference(res.s, res.v_kph, track.length, ref_s, ref_v)
    ref_on_grid = np.interp(grid, ref_s / ref_s[-1], ref_v)
    err = sim_v - ref_on_grid
    print(f"Reference : {label}  {format_lap_time(ref_time)}  ({ref_s[-1]:.0f} m)")
    print(f"Simulation: {car.name}  {format_lap_time(res.lap_time)}  ({track.length:.0f} m, "
          f"{track.line} line)")
    print(f"Lap time delta  {res.lap_time - ref_time:+.3f} s "
          f"({100 * (res.lap_time / ref_time - 1):+.1f} %)")
    print(f"Speed RMSE      {np.sqrt(np.mean(err**2)):.1f} km/h, mean bias {err.mean():+.1f} km/h")
    print(f"Top speed       sim {res.v_kph.max():.1f} / real {ref_v.max():.1f} km/h")
    print(f"Start offset    {shift * track.length:.0f} m along the simulated lap")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = grid * ref_s[-1]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1.3]})
    a1.plot(d, ref_on_grid, color="0.25", lw=1.4, label=f"{label} {format_lap_time(ref_time)}")
    a1.plot(d, sim_v, lw=1.3, label=f"{car.name} (sim) {format_lap_time(res.lap_time)}")
    a1.set_ylabel("Speed [km/h]")
    a1.legend(fontsize=8, loc="lower right")
    a1.grid(alpha=0.3)
    a2.plot(d, err, lw=1.0)
    a2.axhline(0, color="0.5", lw=0.8)
    a2.set_ylabel("sim - real [km/h]")
    a2.set_xlabel("Distance [m] (real lap)")
    a2.grid(alpha=0.3)
    fig.tight_layout()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"validation_{args.year}_{args.track}_{Path(args.car).stem}.png"
    fig.savefig(path, dpi=130)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
