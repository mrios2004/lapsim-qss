"""Build driven lines and official corners from the exported FastF1 laps.

    py -3.12 scripts/build_tracks.py            # every session in data/reference/

For every session it writes data/tracks_f1/<Track>.csv (x, y, z of the line
rebuilt from the real positions), <Track>_corners.csv (official corners) and
<Track>.json (metadata; for circuits in the TUM database also the transform
to the TUM frame and whether the TUM layout matches the real one).

Afterwards:
* circuits missing from the TUM database can be simulated with line "fastf1";
* every circuit gets official corner labels (T1, T10-T11, ...) and, where the
  layout matches, the real elevation profile.
If several sessions exist for one circuit, the most recent one is used.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lapsim.datasets import TRACKS  # noqa: E402
from lapsim.f1tracks import F1_TRACKS_DIR, save_track, session_track_name  # noqa: E402
from lapsim.reference import list_sessions, load_session  # noqa: E402
from lapsim.track import build_track, tum_csv_path  # noqa: E402


def main() -> None:
    folders = list_sessions()
    if not folders:
        sys.exit("No sessions in data/reference/ (run scripts/export_reference.py first).")
    latest = {}
    for f in folders:  # folders sort by year_round, so later sessions overwrite earlier ones
        ses = load_session(f)
        latest[session_track_name(ses)] = ses
    print(f"Building {len(latest)} track(s) into {F1_TRACKS_DIR}")
    for name, ses in sorted(latest.items()):
        tum = None
        if name in TRACKS and tum_csv_path(name).exists():
            tum = build_track(name, attach_f1=False)
        meta = save_track(name, ses, tum_track=tum)
        tum_info = meta.get("tum")
        status = ("no TUM track" if tum_info is None else
                  f"TUM layout {'matches' if tum_info['layout_matches'] else 'DIFFERS'} "
                  f"(mean {tum_info['mean_error_m']:.1f} m, p99 {tum_info['p99_error_m']:.1f} m)")
        print(f"  {name:12s} {meta['length_m']:6.0f} m, elevation {meta['elevation_range_m']:4.0f} m, "
              f"{status}  <- {ses.label}")


if __name__ == "__main__":
    main()
