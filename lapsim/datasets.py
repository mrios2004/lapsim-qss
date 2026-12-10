"""TUM racetrack-database download helpers (data are LGPL-3.0, not bundled)."""

from __future__ import annotations

import urllib.error
import urllib.request
from pathlib import Path

from .track import DATA_DIR, tum_csv_path

TRACKS = [
    "Austin", "BrandsHatch", "Budapest", "Catalunya", "Hockenheim", "IMS", "Melbourne",
    "MexicoCity", "Montreal", "Monza", "MoscowRaceway", "Norisring", "Nuerburgring",
    "Oschersleben", "Sakhir", "SaoPaulo", "Sepang", "Shanghai", "Silverstone", "Sochi",
    "Spa", "Spielberg", "Suzuka", "YasMarina", "Zandvoort",
]
URL = "https://raw.githubusercontent.com/TUMFTM/racetrack-database/master/{kind}/{name}.csv"


def is_downloaded(name: str, data_dir: Path = DATA_DIR) -> bool:
    return tum_csv_path(name, "tracks", data_dir).exists()


def fetch_track(name: str, data_dir: Path = DATA_DIR) -> list[str]:
    """Download centreline and racing line for one track. Returns the files written."""
    if name not in TRACKS:
        raise ValueError(f"Unknown track {name!r}. Available: {', '.join(TRACKS)}")
    written = []
    for kind in ("tracks", "racelines"):
        dest = tum_csv_path(name, kind, data_dir)
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(URL.format(kind=kind, name=name), timeout=30) as r:
                dest.write_bytes(r.read())
            written.append(f"{kind}/{name}.csv")
        except urllib.error.HTTPError:
            pass  # some tracks have no racing line; build_track(line="mincurv") still works
    return written
