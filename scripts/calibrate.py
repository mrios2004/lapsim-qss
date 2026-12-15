"""Calibrate a car against real laps exported with scripts/export_reference.py (M3).

    py -3.12 scripts/calibrate.py                         # the four sessions of the report
    py -3.12 scripts/calibrate.py --sessions Monza Suzuka Spielberg Budapest
    py -3.12 scripts/calibrate.py --all --no-loo          # every exported session (slow)

Writes:
    cars/<car>_calibrated.yaml        calibrated car (fit summary in the header)
    outputs/calibration/report.md     parameters, uncertainty, correlations, errors
    outputs/calibration/<session>.png real vs simulated speed, before and after
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from lapsim import build_track, load_car  # noqa: E402
from lapsim.calibration import DEFAULT_PARAMS, fit_aligned, score  # noqa: E402
from lapsim.f1tracks import default_line, session_track_name  # noqa: E402
from lapsim.plots import format_lap_time  # noqa: E402
from lapsim.reference import list_sessions, load_session, reference_on_track  # noqa: E402
from lapsim.setup import car_to_yaml  # noqa: E402


def plot_session(ref, base_res, fit_res, path):
    s = ref.track.s
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1.3]})
    a1.fill_between(s, ref.v_kph_laps.min(0), ref.v_kph_laps.max(0), color="0.8",
                    label="real laps (range)")
    a1.plot(s, ref.v_kph, color="0.2", lw=1.3, label=f"real median {format_lap_time(ref.lap_time_s)}")
    a1.plot(s, base_res.v_kph, color="#8a8f98", lw=1.0, ls="--",
            label=f"sim before {format_lap_time(base_res.lap_time)}")
    a1.plot(s, fit_res.v_kph, color="#e8590c", lw=1.3,
            label=f"sim calibrated {format_lap_time(fit_res.lap_time)}")
    for k in np.flatnonzero(np.diff(ref.drs.astype(int)) == 1):
        end = k + 1 + np.argmax(~ref.drs[k + 1:]) if (~ref.drs[k + 1:]).any() else len(s) - 1
        a1.axvspan(s[k], s[end], color="green", alpha=0.07, lw=0)
    a1.set_ylabel("Speed [km/h]")
    a1.set_title(f"{ref.session.label} · air density {ref.session.air_density:.3f} kg/m³ · "
                 f"shift {ref.shift_m:+.0f} m · green = DRS open")
    a1.legend(fontsize=8, loc="lower right")
    a1.grid(alpha=0.3)
    a2.plot(s, fit_res.v_kph - ref.v_kph, color="#e8590c", lw=1.0)
    a2.axhline(0, color="0.5", lw=0.8)
    a2.set_ylabel("sim - real [km/h]")
    a2.set_xlabel("Distance along the simulated line [m]")
    a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--car", default=str(ROOT / "cars" / "f1_2025.yaml"))
    p.add_argument("--reference-dir", default=str(ROOT / "data" / "reference"))
    p.add_argument("--no-loo", action="store_true", help="skip leave-one-out validation")
    p.add_argument("--sessions", nargs="*", default=["Spielberg", "Silverstone", "Spa", "Budapest"],
                   help="sessions whose folder name contains any of these (default: the report's four)")
    p.add_argument("--all", action="store_true", help="use every exported session")
    p.add_argument("--out-dir", default=str(ROOT / "outputs" / "calibration"))
    args = p.parse_args()

    car_path = Path(args.car)
    car = load_car(car_path)
    if car.aero.model != "constant":
        sys.exit("Calibration currently supports constant-aero cars (the F1 file).")
    folders = list_sessions(args.reference_dir)
    if not args.all:
        folders = [f for f in folders if any(k.lower() in f.name.lower() for k in args.sessions)]
    if len(folders) < 2:
        sys.exit("Need at least two exported sessions in data/reference/ "
                 "(run scripts/export_reference.py).")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading sessions and aligning to the TUM tracks...")
    refs = []
    for f in folders:
        ses = load_session(f)
        if ses.wet:
            print(f"  {ses.label}: wet session, skipped")
            continue
        name = session_track_name(ses)
        line = default_line(name)
        ref = reference_on_track(ses, build_track(name, line=line))
        print(f"  {ses.label}: {len(ses.laps)} laps on {name} ({line} line), XY alignment "
              f"{ref.transform.mean_error_m:.1f} m, air density {ses.air_density:.3f}")
        refs.append(ref)

    t0 = time.time()
    print("Fitting on all sessions...")
    res, aligned = fit_aligned(car, refs)
    print(f"  done in {time.time() - t0:.0f} s ({res.n_evals} evaluations in the last round)")

    rows = []
    for ref in aligned:
        before, base_res = score(car, ref)
        after, fit_res = score(res.car, ref)
        rows.append((ref, before, after))
        plot_session(ref, base_res, fit_res, out / f"{Path(ref.session.folder).name}.png")

    loo = []
    if not args.no_loo:
        print("Leave-one-out validation...")
        for i, held in enumerate(refs):
            train = refs[:i] + refs[i + 1:]
            r_loo, _ = fit_aligned(car, train, x0=res.values, rounds=1)
            held_aligned = aligned[i]
            sc, _ = score(r_loo.car, held_aligned)
            loo.append((held.session.label, r_loo.values, sc))
            print(f"  without {held.session.label}: predicted {sc.lap_time_sim:.3f} vs real "
                  f"{sc.lap_time_real:.3f} ({sc.delta_pct:+.2f} %), RMSE {sc.rmse_kph:.1f} km/h")

    names = [q.name for q in DEFAULT_PARAMS]
    lines = ["# Calibration report", "",
             f"Car: `{car_path.name}` · sessions: {len(refs)} · parameters: {', '.join(names)}", "",
             "Power is fixed at its nominal value: from speed traces alone it cannot be "
             "separated from drag (correlation ~0.95 in a free fit).", "",
             "## Parameters", "", "| Parameter | Before | Calibrated | ± 1σ |", "|---|---|---|---|"]
    before_vals = {"cda_m2": car.aero.cda_m2, "cla_m2": car.aero.cla_m2, "mu_x": car.tyre.mu_x,
                   "mu_y": car.tyre.mu_y, "curvature_sigma_m": car.curvature_sigma_m,
                   "load_sensitivity": car.tyre.load_sensitivity,
                   "balance_front": car.aero.balance_front}
    for n in names:
        lines.append(f"| {n} | {before_vals.get(n, float('nan')):.3f} | {res.values[n]:.3f} | "
                     f"{res.std[n]:.3f} |")
    lines += ["", "σ is the Gauss-Newton estimate: it ignores model error, so read it as a lower "
              "bound.", "", "## Parameter correlations", "",
              "| | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for n, row in zip(names, res.correlation):
        lines.append(f"| {n} | " + " | ".join(f"{c:+.2f}" for c in row) + " |")
    lines += ["", "|corr| > 0.9 means the data cannot tell those two parameters apart well: "
              "the fit trades one for the other.", "", "## Fit quality (all sessions in the fit)", "",
              "| Session | Real | Before | Calibrated | Δ | RMSE before | RMSE after | RMSE braking | "
              "RMSE cornering | RMSE full throttle | Shift |", "|---" * 11 + "|"]
    for ref, b, a in rows:
        rr = a.rmse_by_regime
        lines.append(f"| {a.label} | {format_lap_time(a.lap_time_real)} | {format_lap_time(b.lap_time_sim)} | "
                     f"{format_lap_time(a.lap_time_sim)} | {a.delta_pct:+.2f} % | {b.rmse_kph:.1f} | "
                     f"{a.rmse_kph:.1f} | {rr.get('braking', float('nan')):.1f} | "
                     f"{rr.get('cornering', float('nan')):.1f} | {rr.get('full throttle', float('nan')):.1f} | "
                     f"{ref.shift_m:+.0f} m |")
    if loo:
        lines += ["", "## Leave-one-out (prediction of a session not used in the fit)", "",
                  "| Held-out session | Predicted | Real | Δ | RMSE | " + " | ".join(names) + " |",
                  "|---" * (5 + len(names)) + "|"]
        for label, vals, sc in loo:
            lines.append(f"| {label} | {format_lap_time(sc.lap_time_sim)} | {format_lap_time(sc.lap_time_real)} | "
                         f"{sc.delta_pct:+.2f} % | {sc.rmse_kph:.1f} | "
                         + " | ".join(f"{vals[n]:.3f}" for n in names) + " |")
    lines += ["", "Speeds in km/h. Shift = along-track offset applied to the real trace "
              "(negative: the real car brakes, apexes and accelerates later than the simulated "
              "line suggests)."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    stem = car_path.stem + "_calibrated"
    header = (f"{car.name}, calibrated against {len(refs)} sessions:\n"
              + "\n".join(f"  {r.session.label}" for r in refs)
              + "\nGenerated by scripts/calibrate.py. Parameters fitted: " + ", ".join(names)
              + "\nThese are effective values for this QSS model, not measured quantities."
              + "\nAir density is per session during the fit; set it for the track you simulate.")
    from lapsim.calibration import apply_params
    calibrated = apply_params(car, res.values)
    import dataclasses as dc
    calibrated = dc.replace(calibrated, name=car.name + " (calibrated)")
    (car_path.parent / f"{stem}.yaml").write_text(car_to_yaml(calibrated, header), encoding="utf-8")
    print(f"\nWrote {car_path.parent / (stem + '.yaml')}")
    print(f"Report and plots in {out}")


if __name__ == "__main__":
    main()
