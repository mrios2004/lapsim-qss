"""Fit the F1 drag polar to the 2025 season and validate the downforce optimum (M5).

    py -3.12 scripts/fit_polar.py                  # report + figure in outputs/polar/
    py -3.12 scripts/fit_polar.py --write          # also update the polar in the car file

Needs the exported sessions (scripts/export_reference.py --season 2025) and
the rebuilt tracks (scripts/build_tracks.py). Takes 10-20 minutes: about 23
per-circuit fits plus 23 downforce sweeps per candidate slope, run in parallel.

Steps (see lapsim/polar.py for the reasoning):
1. For every dry session, fit ClA and CdA with grip and power fixed at the
   calibrated values: the aero level the teams ran there, as this model sees it.
2. Try polar slopes k (through the calibrated point). For each, find the model's
   optimum downforce at every circuit with that session's air density, DRS
   zones and elevation, and compare the optimum drags with the teams' drags.
3. Keep the slope with the best rank correlation among physical polars
   (CdA0 >= --min-cda0).
"""

from __future__ import annotations

import argparse
import dataclasses as dc
import json
import os
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

DEFAULT_KS = [0.004, 0.006, 0.008, 0.010, 0.012, 0.015, 0.022, 0.030, 0.040]


def _prepare(folder):
    from lapsim import build_track
    from lapsim.f1tracks import default_line, session_track_name
    from lapsim.reference import load_session, reference_on_track
    ses = load_session(folder)
    if ses.wet:
        return None
    name = session_track_name(ses)
    return name, reference_on_track(ses, build_track(name, line=default_line(name)))


def _fit_one(job):
    car_path, folder = job
    from lapsim import load_car
    from lapsim.calibration import fit_session_aero
    prep = _prepare(folder)
    if prep is None:
        return None
    name, ref = prep
    r = fit_session_aero(load_car(car_path), ref, name)
    print(f"  {name:12s} ClA {r.cla_m2:5.2f}  CdA {r.cda_m2:4.2f}  lap {r.lap_time_sim:7.3f} / "
          f"{r.lap_time_real:7.3f}", flush=True)
    return dc.asdict(r)


def _sweep_one(job):
    car_path, folder, k, lo, hi = job
    from lapsim import load_car
    import lapsim.aero_opt as ao
    from lapsim.calibration import car_for_session, track_for_session
    from lapsim.polar import with_polar
    prep = _prepare(folder)
    if prep is None:
        return None
    name, ref = prep
    ao.LEVEL_RANGE = (lo, hi)
    car = car_for_session(with_polar(load_car(car_path), k), ref)
    res = ao.sweep(car, track_for_session(ref), n_levels=12, optimise_balance=False)
    return dict(k=k, track=name, cla=res.best_value,
                cda=car.aero.polar_cda0_m2 + k * res.best_value**2,
                limit=bool(res.at_upper_limit or res.at_lower_limit),
                air_density=ref.session.air_density)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--car", default=str(ROOT / "cars" / "f1_2025_calibrated.yaml"))
    p.add_argument("--slopes", nargs="*", type=float, default=DEFAULT_KS)
    p.add_argument("--min-cda0", type=float, default=0.5,
                   help="smallest physical CdA0 (drag with no downforce) [m^2]")
    p.add_argument("--processes", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    p.add_argument("--write", action="store_true", help="write the fitted polar into the car file")
    p.add_argument("--out", default=str(ROOT / "outputs" / "polar"))
    args = p.parse_args()

    from lapsim import load_car
    from lapsim.calibration import SessionAero
    from lapsim.polar import score_slope
    from lapsim.reference import list_sessions

    car = load_car(args.car)
    folders = list_sessions()
    if len(folders) < 5:
        sys.exit("Export a season first: py -3.12 scripts/export_reference.py --season 2025")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"1/2 Fitting ClA and CdA per circuit ({len(folders)} sessions, {args.processes} processes)")
    with Pool(args.processes) as pool:
        fits = [SessionAero(**r) for r in pool.map(_fit_one, [(args.car, f) for f in folders]) if r]
    team = {f.track: f.cda_m2 for f in fits}

    cla_ref, cda_ref = car.aero.cla_m2, car.aero.cda_m2
    print(f"2/2 Downforce sweeps for {len(args.slopes)} polar slopes")
    jobs = [(args.car, f, k, 0.5, 1.6) for k in args.slopes for f in folders]
    with Pool(args.processes) as pool:
        sweeps = [r for r in pool.map(_sweep_one, jobs) if r]

    scores = []
    for k in args.slopes:
        rows = [s for s in sweeps if s["k"] == k]
        scores.append(score_slope(k, cla_ref, {r["track"]: r["cla"] for r in rows},
                                  {r["track"]: r["cda"] for r in rows}, team,
                                  {r["track"]: r["limit"] for r in rows}))
    physical = [s for s in scores if cda_ref - s.k * cla_ref**2 >= args.min_cda0]
    if not physical:
        sys.exit("No candidate slope gives a physical polar; lower --min-cda0 or add smaller slopes")
    best = max(physical, key=lambda s: (round(s.spearman, 2), -s.centred_rmse))
    cda0 = cda_ref - best.k * cla_ref**2
    from scipy.stats import spearmanr
    names = sorted(team)
    rho = spearmanr([best.optimum_cda[n] for n in names], [team[n] for n in names])

    lines = ["# Drag polar fitted to the 2025 season", "",
             f"Car: `{Path(args.car).name}` · {len(fits)} dry sessions · "
             f"{time.time() - t0:.0f} s", "",
             f"**Fitted polar:** CdA = {cda0:.3f} + {best.k:.4f}·ClA² "
             f"(marginal efficiency dClA/dCdA = {best.marginal_efficiency:.1f} at ClA {cla_ref:.2f}).",
             f"Rank correlation between the model's optimum drag and the drag the teams ran: "
             f"**{rho.statistic:.2f}** (p = {rho.pvalue:.4f}).", "",
             "## Slopes tried", "", "| k | dClA/dCdA | CdA0 | Spearman | centred RMSE | physical |",
             "|---|---|---|---|---|---|"]
    for s in scores:
        c0 = cda_ref - s.k * cla_ref**2
        lines.append(f"| {s.k:.4f} | {s.marginal_efficiency:.1f} | {c0:+.2f} | {s.spearman:+.2f} | "
                     f"{s.centred_rmse:.3f} | {'yes' if c0 >= args.min_cda0 else 'no'} |")
    lines += ["", "## Per circuit (best slope)", "",
              "| Circuit | Air density | CdA teams ran | ClA fitted | Model optimum ClA | "
              "Model optimum CdA | Rank teams | Rank model |", "|---" * 8 + "|"]
    rt = {n: i + 1 for i, n in enumerate(sorted(names, key=lambda n: team[n]))}
    rm = {n: i + 1 for i, n in enumerate(sorted(names, key=lambda n: best.optimum_cda[n]))}
    rho_by = {r["track"]: r["air_density"] for r in sweeps if r["k"] == best.k}
    fit_by = {f.track: f for f in fits}
    for n in sorted(names, key=lambda n: team[n]):
        lines.append(f"| {n} | {rho_by.get(n, float('nan')):.3f} | {team[n]:.2f} | "
                     f"{fit_by[n].cla_m2:.2f} | {best.optimum_cla[n]:.2f}"
                     f"{' (limit)' if best.at_limit[n] else ''} | {best.optimum_cda[n]:.2f} | "
                     f"{rt[n]} | {rm[n]} |")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "results.json").write_text(json.dumps({"fits": [dc.asdict(f) for f in fits],
                                                  "sweeps": sweeps}, indent=1), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2))
    x = np.array([team[n] for n in names])
    y = np.array([best.optimum_cda[n] for n in names])
    a1.scatter(x, y, color="#e8590c")
    for n, xi, yi in zip(names, x, y):
        a1.annotate(n, (xi, yi), fontsize=7, xytext=(3, 2), textcoords="offset points")
    a1.set_xlabel("CdA the teams ran [m²]")
    a1.set_ylabel(f"Model optimum CdA (k = {best.k:.3f}) [m²]")
    a1.set_title(f"Spearman ρ = {rho.statistic:.2f} (p = {rho.pvalue:.4f})")
    a1.grid(alpha=0.3)
    a2.plot([s.k for s in scores], [s.spearman for s in scores], "o-", color="#4c6ef5")
    a2.axvline(best.k, color="#666666", ls="--")
    a2.set_xlabel("Polar slope k [1/m²]")
    a2.set_ylabel("Rank correlation with the teams")
    a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "polar_validation.png", dpi=120)

    print(f"\nBest physical slope k = {best.k:.4f}: CdA = {cda0:.3f} + {best.k:.4f} ClA^2, "
          f"Spearman {rho.statistic:.2f}. Report: {out / 'report.md'}")
    if args.write:
        path = Path(args.car)
        text = path.read_text(encoding="utf-8")
        new = re.sub(r"(polar:\s*\n\s*cda0_m2:\s*)[-0-9.]+(\s*\n\s*k_per_m2:\s*)[-0-9.]+",
                     lambda m: f"{m.group(1)}{cda0:.4f}{m.group(2)}{best.k:.6f}", text)
        if new == text:
            print("Could not find the polar block in the car file; not written.")
        else:
            path.write_text(new, encoding="utf-8")
            print(f"Updated the polar in {path}")


if __name__ == "__main__":
    main()
