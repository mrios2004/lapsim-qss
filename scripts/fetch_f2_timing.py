"""Download the FIA timing PDFs of F2 qualifying and extract the calibration targets (M6).

    py -3.12 scripts/fetch_f2_timing.py                     # 2024 and 2025
    py -3.12 scripts/fetch_f2_timing.py --years 2025 --no-weather

For each qualifying it downloads from fia.com (public timing documents):

    Sector Analysis   every lap: S1, I1 speed, S2, I2 speed, S3, FL speed, lap time
    Maximum Speeds    speed trap maxima of the session
    Classification    best lap of each driver (to drop laps deleted for track limits)

and writes data/f2_timing/<year>_<round>_<track>.json with the average of the
three fastest counted laps, the speed trap, and the air density of the F1
sessions held the same day (FastF1 weather; skip with --no-weather).
PDFs and their extracted text are kept in data/f2_timing/pdf/, and everything
is packed into data/f2_timing_export.zip, ready to share.

Needs: pip install pdfplumber
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from lapsim.f2timing import (F2_EVENTS, F2_TIMING_DIR, build_target, parse_classification,  # noqa: E402
                             parse_sector_analysis, parse_speed_trap, save_target)

HOSTS = ("https://www.fia.com/sites/default/files/", "https://api.fia.com/sites/default/files/")
VERSIONS = ("v03", "v02", "v01")
# Monaco qualifying runs in two groups, each with its own documents.
GROUPS = {"mon": [("qa", "groupa-"), ("qb", "groupb-")]}
DOCS = {
    "sectors": ["qualifyingsessionsectoranalysis"],
    "speeds": ["qualifyingsessionmaximumspeeds"],
    "classification": ["qualifyingsessionclassification", "qualifyingsessionprovisionalclassification"],
}
UA = {"User-Agent": "Mozilla/5.0 (lapsim-qss; F2 timing for lap simulation research)"}


def download(names: list[str], dest: Path, pause_s: float = 0.3) -> Path | None:
    """First URL that exists among hosts x versions x names; cached on disk."""
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    for name in names:
        for v in VERSIONS:
            for host in HOSTS:
                url = f"{host}{name}_{v}.pdf"
                try:
                    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                        data = r.read()
                except urllib.error.HTTPError as e:
                    if e.code in (403, 404):
                        continue
                    print(f"    {url}: HTTP {e.code}")
                    continue
                except Exception as e:  # network trouble: try the next host
                    print(f"    {url}: {e}")
                    continue
                finally:
                    time.sleep(pause_s)
                if data[:4] != b"%PDF":
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
                return dest
    return None


def pdf_text(path: Path) -> str:
    """Text of every page, read whole and in left/right halves (some pages put
    two drivers side by side). Saved next to the PDF for checking."""
    import pdfplumber
    parts = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            w, h = page.width, page.height
            parts.append(page.extract_text() or "")
            for box in ((0, 0, w / 2, h), (w / 2, 0, w, h)):
                parts.append(page.crop(box).extract_text() or "")
    text = "\n".join(parts)
    path.with_suffix(".txt").write_text(text, encoding="utf-8")
    return text


def fetch_docs(year: int, rnd: int, code: str, folder: Path) -> dict[str, list[str]]:
    """Text of each document type (one per Monaco group)."""
    out: dict[str, list[str]] = {k: [] for k in DOCS}
    sessions = GROUPS.get(code, [("q0", "")])
    for kind, docs in DOCS.items():
        variants = list(sessions)
        if kind == "classification" and code in GROUPS:
            variants = [("q0", "")] + variants  # combined classification, if published
        for sess, prefix in variants:
            names = [f"{year}_{rnd:02d}_{code}_f2_{sess}_timing_{prefix}{d}" for d in docs]
            path = download(names, folder / f"{kind}_{sess}.pdf")
            if path is not None:
                out[kind].append(pdf_text(path))
                if kind == "classification" and sess == "q0":
                    break
    return out


def weather(year: int, rnd: int) -> dict:
    """Mean weather of the F1 sessions on the day of F2 qualifying (Friday)."""
    import fastf1
    from export_reference import air_density

    ev = fastf1.get_event_schedule(year, include_testing=False).get_event_by_round(rnd)
    day = ev["Session1Date"].date()
    rows = []
    for i in range(1, 6):
        name, date = ev.get(f"Session{i}"), ev.get(f"Session{i}Date")
        if not name or date is None or str(date) == "NaT" or date.date() != day:
            continue
        s = fastf1.get_session(year, rnd, name)
        s.load(laps=False, telemetry=False, weather=True, messages=False)
        if s.weather_data is not None and len(s.weather_data):
            rows.append(s.weather_data)
    if not rows:
        return {}
    import pandas as pd
    w = pd.concat(rows)
    mean = {k: float(w[k].mean()) for k in ("AirTemp", "TrackTemp", "Humidity", "Pressure")}
    rain = float(w["Rainfall"].astype(float).mean())
    return {"air_density": air_density(mean["Pressure"], mean["AirTemp"], mean["Humidity"]),
            "rain_fraction": rain, **mean}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--years", nargs="*", type=int, default=sorted(F2_EVENTS))
    p.add_argument("--tracks", nargs="*", default=None, help="only these tracks (e.g. Monza Spa)")
    p.add_argument("--no-weather", action="store_true", help="skip FastF1 weather (no air density)")
    p.add_argument("--n-best", type=int, default=3, help="laps averaged per session")
    args = p.parse_args()

    try:
        import pdfplumber  # noqa: F401
    except ImportError:
        sys.exit("Install pdfplumber first: py -3.12 -m pip install pdfplumber")
    if not args.no_weather:
        import fastf1
        cache = ROOT / "cache" / "fastf1"
        cache.mkdir(parents=True, exist_ok=True)
        fastf1.Cache.enable_cache(str(cache))
        fastf1.set_log_level("ERROR")

    done = []
    print(f"{'session':28s} {'laps':>4s} {'best':>9s} {'top avg':>9s}   I1    I2    FL    ST   rho   rain")
    for year in args.years:
        for rnd, code, track in F2_EVENTS.get(year, []):
            if args.tracks and track not in args.tracks:
                continue
            label = f"{year} {track}"
            folder = F2_TIMING_DIR / "pdf" / f"{year}_{rnd:02d}_{code}"
            texts = fetch_docs(year, rnd, code, folder)
            if not texts["sectors"]:
                print(f"{label:28s} sector analysis not found, skipped")
                continue
            laps = [lp for t in texts["sectors"] for lp in parse_sector_analysis(t)]
            cls = [row for t in texts["classification"] for row in parse_classification(t)]
            trap = [v for t in texts["speeds"] for v in parse_speed_trap(t)]
            try:
                target = build_target(year, rnd, track, laps, cls or None, trap or None, n_best=args.n_best)
            except ValueError as e:
                print(f"{label:28s} {e}")
                continue
            target.source = "FIA F2 timing: " + ", ".join(sorted(p.name for p in folder.glob("*.pdf")))
            if not args.no_weather:
                try:
                    w = weather(year, rnd)
                    target.air_density = w.get("air_density")
                    target.rain = (w.get("rain_fraction") or 0) > 0.05
                except Exception as e:
                    print(f"    weather: {e}")
            save_target(target)
            done.append(target)
            sp = target.speeds_kph
            print(f"{label:28s} {len(laps):4d} {min(target.best_laps_s):9.3f} {target.lap_time_s:9.3f} "
                  + " ".join(f"{sp.get(k, float('nan')):5.1f}" for k in ("I1", "I2", "FL", "ST"))
                  + f" {target.air_density or float('nan'):5.3f} {'yes' if target.rain else '-'}")
    if not done:
        sys.exit("Nothing extracted.")
    archive = shutil.make_archive(str(ROOT / "data" / "f2_timing_export"), "zip",
                                  root_dir=F2_TIMING_DIR.parent, base_dir=F2_TIMING_DIR.name)
    print(f"\n{len(done)} session(s) in {F2_TIMING_DIR}. Share this file: {archive}")


if __name__ == "__main__":
    main()
