"""Simulate one lap and save plots + the speed profile.

Examples:
    py -3.12 scripts/run_lap.py --car cars/f1_2025.yaml --track Spielberg
    py -3.12 scripts/run_lap.py --car cars/f2_2024.yaml --track Silverstone --compare cars/f1_2025.yaml
    py -3.12 scripts/run_lap.py --car cars/f1_2025.yaml --track Monza --drs 0.93:0.05 0.62:0.70
    py -3.12 scripts/run_lap.py --car cars/f1_2025_calibrated.yaml --track Silverstone --lift 5
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lapsim import build_track, load_car, simulate_lap  # noqa: E402
from lapsim.analysis import find_corners  # noqa: E402
from lapsim.plots import format_lap_time, plot_speed_trace, plot_track_speed  # noqa: E402


def parse_zone(text: str) -> tuple[float, float]:
    start, end = (float(v) for v in text.split(":"))
    return start, end


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--car", required=True, help="car YAML file")
    p.add_argument("--track", required=True, help="TUM track name, e.g. Spielberg")
    p.add_argument("--line", default=None, choices=["tum", "mincurv", "centre", "fastf1"],
                   help="driven line (default: tum if its layout matches the real one, else fastf1)")
    p.add_argument("--drs", nargs="*", type=parse_zone, default=[],
                   metavar="START:END", help="DRS zones as lap fractions")
    p.add_argument("--no-ers", action="store_true", help="disable the hybrid system")
    p.add_argument("--compare", nargs="*", default=[], help="other car YAMLs to overlay")
    p.add_argument("--lift", type=float, default=None, metavar="KPH",
                   help="tyre energy per wheel and lift ranking: each corner taken KPH slower")
    p.add_argument("--out", default=str(ROOT / "outputs"), help="output folder")
    args = p.parse_args()

    from lapsim.f1tracks import default_line
    track = build_track(args.track, line=args.line or default_line(args.track))
    if args.drs:
        track.set_drs_zones(args.drs)

    results = []
    for path in [args.car, *args.compare]:
        car = load_car(path)
        res = simulate_lap(car, track, ers=not args.no_ers)
        results.append(res)
        print(f"\n{car.name} @ {track.name} ({track.line} line, {track.length:.0f} m)")
        print(f"  lap time      {format_lap_time(res.lap_time)}")
        print(f"  top speed     {res.v_kph.max():.1f} km/h")
        if res.ers_budget_mj > 0:
            flag = "  (over the ES budget: MGU-H supply / not modelled)" if res.ers_over_budget else ""
            print(f"  ERS deployed  {res.ers_energy_mj:.2f} MJ{flag}")
        print("  corners (min speed, limiting axle):")
        for c in find_corners(res, track.kappa):
            print(f"    {c.label:8s} s={c.s:6.0f} m  {c.v_min_kph:5.1f} km/h  "
                  f"{c.direction:5s} {c.limiting_axle}")

    if args.lift:
        from lapsim.tyre_energy import lift_sensitivity, tyre_energy
        car = load_car(args.car)
        e = tyre_energy(car, results[0])
        print("\nTyre energy proxy [kJ/lap]: " + "  ".join(f"{w} {v:.0f}" for w, v in e.per_wheel_kj.items())
              + f"  total {e.total_kj:.0f}")
        lifts, _ = lift_sensitivity(car, track, dv_kph=args.lift, ers=not args.no_ers,
                                    baseline=results[0])
        print(f"Lift ranking (each corner {args.lift:g} km/h slower), best first:")
        print("   corner    s [m]  vmin   time lost  saved F  saved R  kJ/0.1s")
        for r in lifts:
            print(f"   {r.corner:8s} {r.s_m:6.0f} {r.v_min_kph:5.0f}   {r.dt_s:7.3f} s  "
                  f"{r.de_front_kj:6.1f}  {r.de_rear_kj:6.1f}  {r.kj_per_tenth:7.1f}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{Path(args.car).stem}_{track.name}_{track.line}"
    plot_track_speed(track, results[0], out / f"{stem}_map.png")
    plot_speed_trace(results, out / f"{stem}_speed.png")
    with (out / f"{stem}_profile.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["s_m", "x_m", "y_m", "kappa_1pm", "v_kph", "ax_g", "ay_g", "gear", "regime"])
        r = results[0]
        for i in range(len(r.s)):
            w.writerow([f"{r.s[i]:.2f}", f"{track.x[i]:.2f}", f"{track.y[i]:.2f}",
                        f"{track.kappa[i]:.6f}", f"{r.v_kph[i]:.2f}", f"{r.ax[i] / 9.81:.3f}",
                        f"{r.ay[i] / 9.81:.3f}", int(r.gear[i]), r.regime[i]])
    print(f"\nSaved plots and profile to {out}")


if __name__ == "__main__":
    main()
