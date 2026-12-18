"""Calibrate the F2 car against FIA timing data (sector times and speed traps), M6.

    py -3.12 scripts/fetch_f2_timing.py          # first: targets in data/f2_timing/
    py -3.12 scripts/calibrate_f2.py             # fit on 2025, check on 2024
    py -3.12 scripts/calibrate_f2.py --absolute  # without the F1 track correction

Fitted: scale of the aero map's downforce and drag, longitudinal and lateral
grip. Power stays at the published 620 hp. Each circuit is simulated on the
line, DRS zones and elevation of its 2025 F1 qualifying (data/reference), with
the timing loops located from the F1 laps (lapsim.f2timing.timing_points).

Track correction (default): the calibrated F1 car's own errors on each sector
and speed point are subtracted from the F2 errors. Line, curvature and
surface grip errors affect both cars alike, so the F2 fit then measures how
the F2 car differs from the F1 car rather than how the track model differs
from reality.

Writes:
    cars/f2_2024_calibrated.yaml
    outputs/f2_calibration/report.md
    outputs/f2_calibration/lap_errors.png
"""

from __future__ import annotations

import argparse
import dataclasses as dc
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lapsim import load_car  # noqa: E402
from lapsim.f2timing import (DEFAULT_F2_PARAMS, F2_PARAMS, f1_offsets, fit_f2, load_targets,  # noqa: E402
                             prepare_sessions, report_session)
from lapsim.setup import car_to_yaml  # noqa: E402


def table(car, sessions, title):
    rows = [report_session(car, s) for s in sessions]
    lines = [f"### {title}", "",
             "| Session | Real | Sim | Lap error | S1 | S2 | S3 | I1 | I2 | FL | ST |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        sp = r.speed_err_kph
        lines.append(f"| {r.label} | {r.lap_real:.3f} | {r.lap_sim:.3f} | {r.lap_err_pct:+.1f} % | "
                     + " | ".join(f"{e:+.1f} %" for e in r.sector_err_pct) + " | "
                     + " | ".join(f"{sp[k]:+.0f}" if k in sp else "-" for k in ("I1", "I2", "FL", "ST")) + " |")
    errs = np.array([r.lap_err_pct for r in rows])
    lines += ["", f"Mean |lap error| {np.mean(np.abs(errs)):.1f} % (median {np.median(np.abs(errs)):.1f} %), "
              f"bias {np.mean(errs):+.1f} %. Sector errors in % of the sector, speed errors in km/h.", ""]
    return lines, rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--car", default=str(ROOT / "cars" / "f2_2024.yaml"))
    p.add_argument("--f1-car", default=str(ROOT / "cars" / "f1_2025_calibrated.yaml"),
                   help="calibrated F1 car: track correction and curvature filter")
    p.add_argument("--fit-year", type=int, default=2025)
    p.add_argument("--check-year", type=int, default=2024, help="season used only to check the fit")
    p.add_argument("--absolute", action="store_true", help="no F1 track correction")
    p.add_argument("--exclude", nargs="*", default=[], help="tracks left out (e.g. Monaco)")
    p.add_argument("--include-wet", action="store_true")
    p.add_argument("--fit-power", action="store_true", help="also fit a power scale (trades off with drag)")
    p.add_argument("--speed-weight", type=float, default=0.5,
                   help="weight of a 1 %% speed error relative to a 1 %% sector-time error")
    p.add_argument("--timing-dir", default=str(ROOT / "data" / "f2_timing"))
    p.add_argument("--out-dir", default=str(ROOT / "outputs" / "f2_calibration"))
    args = p.parse_args()

    t0 = time.time()
    car = load_car(args.car)
    f1 = load_car(args.f1_car)
    if car.curvature_sigma_m <= 0 and f1.curvature_sigma_m > 0:
        # the curvature filter belongs to the track lines, calibrated with the F1 car
        car = dc.replace(car, curvature_sigma_m=f1.curvature_sigma_m)

    def usable(t):
        return t.track not in args.exclude and (args.include_wet or not t.rain)

    fit_targets = [t for t in load_targets(args.fit_year, Path(args.timing_dir)) if usable(t)]
    check_targets = [t for t in load_targets(args.check_year, Path(args.timing_dir)) if usable(t)]
    wet = [t.label for t in load_targets(None, Path(args.timing_dir)) if t.rain and not args.include_wet]
    if not fit_targets:
        sys.exit(f"No {args.fit_year} targets in data/f2_timing: run scripts/fetch_f2_timing.py first")
    print(f"Preparing {len(fit_targets)} + {len(check_targets)} sessions")
    fit_s = prepare_sessions(fit_targets, progress=print)
    check_s = prepare_sessions(check_targets, progress=print)
    if not args.absolute:
        for s in fit_s + check_s:
            s.offsets = f1_offsets(f1, s, args.speed_weight)

    params = list(DEFAULT_F2_PARAMS) + ([F2_PARAMS["power_scale"]] if args.fit_power else [])
    print(f"Fitting {', '.join(p.name for p in params)} on {len(fit_s)} sessions")
    res = fit_f2(car, fit_s, params, speed_weight=args.speed_weight, verbose=1)
    print({k: round(v, 3) for k, v in res.values.items()})

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mode = "absolute" if args.absolute else "with F1 track correction"
    lines = [f"# F2 calibration against FIA timing ({args.fit_year} qualifying, {mode})", "",
             f"Base car `{Path(args.car).name}` · {len(fit_s)} sessions fitted · "
             f"{len(check_s)} sessions of {args.check_year} for checking · {time.time() - t0:.0f} s", ""]
    if wet:
        lines += [f"Left out as wet: {', '.join(wet)}.", ""]
    lines += ["## Parameters", "", "| Parameter | Before | Fitted | ± 1σ |", "|---|---|---|---|"]
    before = {"downforce_scale": car.aero.map_cz_scale, "drag_scale": car.aero.map_cx_scale,
              "mu_x": car.tyre.mu_x, "mu_y": car.tyre.mu_y, "power_scale": 1.0}
    for k in res.names:
        lines.append(f"| {k} | {before[k]:.3f} | {res.values[k]:.3f} | {res.std[k]:.3f} |")
    a0, a1 = car.aero, res.car.aero
    lines += ["", f"Static ClA {a0.cla_m2:.2f} → {a1.cla_m2:.2f} m², CdA {a0.cda_m2:.2f} → {a1.cda_m2:.2f} m². "
              f"At 250 km/h: ClA {np.interp(250 / 3.6, a1.ramp.v, a1.ramp.czt):.2f} m², "
              f"CdA {np.interp(250 / 3.6, a1.ramp.v, a1.ramp.cx):.2f} m².", "",
              "Correlation of the fitted parameters:", "",
              "| | " + " | ".join(res.names) + " |", "|---" * (len(res.names) + 1) + "|"]
    for i, k in enumerate(res.names):
        lines.append(f"| {k} | " + " | ".join(f"{res.correlation[i, j]:+.2f}" for j in range(len(res.names))) + " |")
    lines += ["", "## Errors (absolute, sim − real)", ""]
    t_before, _ = table(car, fit_s, f"{args.fit_year}, before")
    t_after, rows_fit = table(res.car, fit_s, f"{args.fit_year}, calibrated (fitted)")
    lines += t_before + t_after
    rows_chk = []
    if check_s:
        t_chk, rows_chk = table(res.car, check_s, f"{args.check_year}, calibrated (not fitted)")
        lines += t_chk
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = sorted({r.label.split()[1] for r in rows_fit + rows_chk})
    by = {(r.label.split()[0], r.label.split()[1]): r.lap_err_pct for r in rows_fit + rows_chk}
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for k, (yr, col) in enumerate(((args.fit_year, "#e8590c"), (args.check_year, "#4c6ef5"))):
        vals = [by.get((str(yr), n), np.nan) for n in names]
        ax.bar(x + (k - 0.5) * 0.38, vals, 0.38, color=col,
               label=f"{yr} ({'fitted' if yr == args.fit_year else 'check, not fitted'})")
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set_xticks(x, names, rotation=40, ha="right")
    ax.set_ylabel("Lap time error, sim vs real [%]")
    ax.set_title(f"Calibrated F2 vs FIA timing, F2 qualifying ({mode})")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "lap_errors.png", dpi=120)

    header = (f"{car.name}, calibrated against FIA timing of {len(fit_s)} F2 qualifying sessions "
              f"({args.fit_year}, {mode}):\nsector times and speeds at I1, I2, FL and the speed trap. "
              f"Fitted: {', '.join(res.names)}. See scripts/calibrate_f2.py.")
    calibrated = dc.replace(res.car, name=f"{car.name} calibrated")
    path = Path(args.car).with_name(Path(args.car).stem + "_calibrated.yaml")
    path.write_text(car_to_yaml(calibrated, header), encoding="utf-8")
    print(f"\nWrote {path}\nReport: {out / 'report.md'}")


if __name__ == "__main__":
    main()
