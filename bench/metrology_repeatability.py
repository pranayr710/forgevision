"""Repeatability of the C++ caliper on real frames of one bolt.

The ten frames in the original bolt_dimensions repo show the same M16 banjo
bolt on the back-light, moved ~100 px along the belt between shots. With no
caliper ground truth, the honest measurement is repeatability: the same part
should measure the same wherever it sits. Spread (max - min) and standard
deviation across the frames are reported for each caliper build given.

    python bench/get_bolt_frames.py                      # -> data/bolt_frames/
    python bench/metrology_repeatability.py \\
        --caliper "fixed windows=build/metrology/caliper --fixed-windows" \\
        --caliper "located=build/metrology/caliper" \\
        --out results/metrology_repeatability.json

Absolute accuracy needs a reference: the mm/px scales in MetrologyEngine.cpp
were tuned by hand to read ~47.00 mm under the old fixed windows. Recalibrate
them against a gauge block (calibration/README.md) before trusting the mean.
"""

from __future__ import annotations

import argparse
import json
import shlex
import statistics
import subprocess
from pathlib import Path


def run(cmd: list[str], image: Path) -> dict:
    out = subprocess.run([*cmd, str(image), "--json"], capture_output=True, text=True, check=False)
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("{")]
    if not line:
        return {"valid": False, "errorMessage": out.stderr.strip() or "no output"}
    return json.loads(line[-1])


def summarise(values: list[float]) -> dict:
    if not values:
        return {}
    return {
        "mean": round(statistics.fmean(values), 4),
        "std": round(statistics.pstdev(values), 4),
        "spread": round(max(values) - min(values), 4),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--images", default="data/bolt_frames")
    ap.add_argument("--caliper", action="append", required=True,
                    help='"label=command", e.g. "located=build/metrology/caliper"')
    ap.add_argument("--out", default="results/metrology_repeatability.json")
    args = ap.parse_args(argv)

    images = sorted(p for p in Path(args.images).iterdir()
                    if p.suffix.lower() in {".bmp", ".png", ".jpg", ".jpeg", ".tif"})
    if not images:
        raise SystemExit(f"no images in {args.images} -- run bench/get_bolt_frames.py")

    report = {"what": "same bolt, different positions; mm", "frames": [p.name for p in images],
              "builds": {}}
    for spec in args.caliper:
        label, cmd = spec.split("=", 1)
        rows = [run(shlex.split(cmd), p) for p in images]
        ok = [r for r in rows if r.get("valid")]
        report["builds"][label] = {
            "command": cmd,
            "accepted": f"{len(ok)}/{len(rows)}",
            # every frame, accepted or not: a rejected frame still measured something
            "length_mm": summarise([r["length_mm"] for r in rows if r.get("length_mm")]),
            "diameter_mm": summarise([r["diameter_mm"] for r in rows if r.get("diameter_mm")]),
            "per_frame": [{k: r.get(k) for k in ("valid", "length_mm", "diameter_mm",
                                                 "errorMessage")} for r in rows],
        }
        b = report["builds"][label]
        print(f"{label:16s} accepted {b['accepted']:6s} length {b['length_mm']}  "
              f"diameter {b['diameter_mm']}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
