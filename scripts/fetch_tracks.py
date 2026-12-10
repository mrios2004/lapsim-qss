"""Download track data from TUMFTM/racetrack-database (LGPL-3.0) into data/tum/.

Usage:
    py -3.12 scripts/fetch_tracks.py                 # all tracks
    py -3.12 scripts/fetch_tracks.py Catalunya Spa   # selected tracks
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lapsim.datasets import TRACKS, fetch_track  # noqa: E402
from lapsim.track import DATA_DIR  # noqa: E402


def main(argv: list[str]) -> None:
    names = argv or TRACKS
    unknown = [n for n in names if n not in TRACKS]
    if unknown:
        sys.exit(f"Unknown track(s): {unknown}. Available: {', '.join(TRACKS)}")
    print(f"Downloading {len(names)} track(s) to {DATA_DIR}")
    for name in names:
        for f in fetch_track(name):
            print(f"  {f}")


if __name__ == "__main__":
    main(sys.argv[1:])
