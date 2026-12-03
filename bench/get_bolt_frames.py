"""Download the ten real back-lit bolt frames (20 MB BMPs, 5496x3672).

They live in the original bolt_dimensions repository rather than here, to
keep this repository small.

    python bench/get_bolt_frames.py [--out data/bolt_frames]
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/pranayr710/bolt_dimensions/main/testcases/"
FRAMES = [f"Pic_2026_03_31_{t}_{i}.bmp" for t, i in [
    ("143103", 1), ("143108", 2), ("143112", 3), ("143118", 4), ("143122", 5),
    ("143127", 6), ("143135", 8), ("143139", 9), ("143143", 10), ("143146", 11)]]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="data/bolt_frames")
    out = Path(ap.parse_args(argv).out)
    out.mkdir(parents=True, exist_ok=True)
    for name in FRAMES:
        dst = out / name
        if dst.exists() and dst.stat().st_size > 1_000_000:
            continue
        print("fetching", name)
        urllib.request.urlretrieve(BASE + name, dst)
    print(f"{len(FRAMES)} frames in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
