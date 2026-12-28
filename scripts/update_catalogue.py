"""Update the orbits in backend/data/catalog.tle from CelesTrak.

Keeps the same satellites. Any that CelesTrak no longer lists as active are
dropped once their orbit data is too old to predict from.

Usage: python scripts/update_catalogue.py [downloaded.tle]
"""
from __future__ import annotations

import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

CATALOGUE = Path(__file__).resolve().parent.parent / "backend" / "data" / "catalog.tle"
SOURCE = "https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=tle"
MAX_AGE = timedelta(days=14)
MIN_FOUND = 0.8  # Fewer than this means a bad download, not lost satellites.


def valid(line: str) -> bool:
    digits = sum(int(c) if c.isdigit() else c == "-" for c in line[:68])
    return len(line) == 69 and line[68] == str(digits % 10)


def parse(text: str) -> dict[str, tuple[str, str, str]]:
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    return {
        first[2:7]: (name, first, second)
        for name, first, second in zip(lines[::3], lines[1::3], lines[2::3])
        if first.startswith("1 ") and second.startswith("2 ") and valid(first) and valid(second)
    }


def epoch(entry: tuple[str, str, str]) -> datetime:
    year, day = int(entry[1][18:20]), float(entry[1][20:32])
    start = datetime(year + (2000 if year < 57 else 1900), 1, 1, tzinfo=timezone.utc)
    return start + timedelta(days=day - 1)


def main() -> None:
    if len(sys.argv) > 1:
        text = Path(sys.argv[1]).read_text()
    else:
        request = urllib.request.Request(SOURCE, headers={"User-Agent": "OrbitGuard catalogue update"})
        with urllib.request.urlopen(request, timeout=60) as response:
            text = response.read().decode()

    current, latest = parse(CATALOGUE.read_text()), parse(text)
    found = sum(norad_id in latest for norad_id in current)
    if found < MIN_FOUND * len(current):
        sys.exit(f"Only {found} of {len(current)} satellites in the download; catalogue left alone")

    now = datetime.now(timezone.utc)
    kept = {}
    for norad_id, entry in current.items():
        newest = max(entry, latest.get(norad_id, entry), key=epoch)
        if now - epoch(newest) <= MAX_AGE:
            kept[norad_id] = newest
        else:
            print(f"Dropped {entry[0]} ({norad_id}): last orbit data {epoch(newest):%Y-%m-%d}")
    CATALOGUE.write_text("".join("\n".join(entry) + "\n" for entry in kept.values()))
    print(f"{len(kept)} satellites, {found} found in the download")


if __name__ == "__main__":
    main()
