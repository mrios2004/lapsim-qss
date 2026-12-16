"""Optimum downforce level and aero balance for a car on a circuit (M5).

    py -3.12 scripts/aero_sweep.py --car cars/f1_2025_calibrated.yaml --track Monza
    py -3.12 scripts/aero_sweep.py --car cars/f2_2024.yaml --track Budapest --no-balance
    py -3.12 scripts/aero_sweep.py --car cars/f1_2025_calibrated.yaml --track all

Prints the lap time, time on straights / in corners, top speed and tyre energy
for each level, the optimum, and the best aero balance at that level. Saves a
plot in outputs/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from lapsim import build_track, load_car  # noqa: E402
from lapsim.aero_opt import sweep  # noqa: E402
from lapsim.datasets import TRACKS  # noqa: E402
from lapsim.f1tracks import available_f1_tracks, default_line  # noqa: E402
from lapsim.track import tum_csv_path  # noqa: E402


def plot(res, path):
    xs = [p.value for p in res.levels]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    axs[0].plot(xs, [p.lap_time for p in res.levels], "o-", color="#e8590c")
    axs[0].axvline(res.best_value, color="0.4", ls="--")
    axs[0].set_title(f"Lap time - optimum {res.best_value:.2f} {res.unit}")
    t_s0, t_c0 = res.levels[0].t_straights, res.levels[0].t_corners
    axs[1].plot(xs, [p.t_corners - t_c0 for p in res.levels], "o-", label="corners")
    axs[1].plot(xs, [p.t_straights - t_s0 for p in res.levels], "o-", label="straights")
    axs[1].set_title("Time vs lowest level [s]")
    axs[1].legend()
    ax2 = axs[2].twinx()
    axs[2].plot(xs, [p.v_max_kph for p in res.levels], "o-", color="#4c6ef5")
    ax2.plot(xs, [p.tyre_kj for p in res.levels], "s-", color="#2b8a3e")
    axs[2].set_ylabel("Top speed [km/h]", color="#4c6ef5")
    ax2.set_ylabel("Tyre energy [kJ/lap]", color="#2b8a3e")
    axs[2].set_title("Race criteria")
    for a in axs:
        a.set_xlabel(res.unit)
        a.grid(alpha=0.3)
    fig.suptitle(f"{res.car_name} - {res.track_name}")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_one(car, name, args):
    track = build_track(name, line=default_line(name))
    res = sweep(car, track, n_levels=args.levels, optimise_balance=not args.no_balance)
    print(f"\n{res.car_name} @ {name} ({track.line} line)")
    print(f"  {'level':24s} {'lap':>8s} {'straights':>9s} {'corners':>8s} {'vmax':>6s} {'tyre kJ':>8s}")
    for p in res.levels:
        mark = " <" if p is res.best_level else ""
        print(f"  {p.label:24s} {p.lap_time:8.3f} {p.t_straights:9.3f} {p.t_corners:8.3f} "
              f"{p.v_max_kph:6.0f} {p.tyre_kj:8.0f}{mark}")
    limit = (" (upper limit of the range: maximum downforce)" if res.at_upper_limit else
             " (lower limit of the range)" if res.at_lower_limit else "")
    print(f"  optimum level: {res.best_value:.2f} {res.unit}{limit}, lap {res.best_lap_time:.3f} "
          f"(baseline {res.baseline.lap_time:.3f})")
    if res.best_balance is not None:
        b = res.best_balance
        print(f"  best balance at that level: {b.label} ({100 * b.balance_front:.1f} % front at 200 km/h), "
              f"lap {b.lap_time:.3f} -> total gain {res.gain_vs_baseline():+.3f} s vs baseline")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plot(res, out / f"aero_sweep_{Path(args.car).stem}_{name}.png")
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--car", required=True)
    p.add_argument("--track", required=True, help="track name, or 'all'")
    p.add_argument("--levels", type=int, default=13)
    p.add_argument("--no-balance", action="store_true")
    p.add_argument("--out", default=str(ROOT / "outputs"))
    args = p.parse_args()
    car = load_car(args.car)
    if args.track == "all":
        names = sorted(set(available_f1_tracks()) | {t for t in TRACKS if tum_csv_path(t).exists()})
        rows = [(n, run_one(car, n, args)) for n in names]
        print("\nSummary (optimum level per circuit):")
        for n, r in sorted(rows, key=lambda x: x[1].best_value):
            flag = "  (max)" if r.at_upper_limit else "  (min)" if r.at_lower_limit else ""
            print(f"  {n:12s} {r.best_value:6.2f} {r.unit}{flag}")
    else:
        run_one(car, args.track, args)


if __name__ == "__main__":
    main()
