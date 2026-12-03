"""Benchmark every anomaly backend on one MVTec AD category.

    python bench/anomaly.py --data data/mvtec/screw --out results/anomaly.json
    python bench/anomaly.py --data data/mvtec/screw --models patchcore_lite --quick

The data is MVTec AD (CC BY-NC-SA 4.0), never committed: see
anomaly/DATA_LICENSE.md for where to get it. Layout expected:
<data>/train/good/*.png, <data>/test/<type>/*.png,
<data>/ground_truth/<type>/*_mask.png.

Images are resized to --eval-size (256) for scoring, so pixel metrics are at
256x256 as in the published benchmarks. CPU timings are this machine's,
batch 1, median of --timing-runs images, after warm-up.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from anomaly import make  # noqa: E402
from anomaly.metrics import aupro, image_auroc, pixel_auroc  # noqa: E402
from decision.decide import fit_thresholds, triage_rates  # noqa: E402


def two_fold_triage(scores: np.ndarray, labels: np.ndarray) -> dict:
    """PASS/REVIEW/REJECT on held-out parts: thresholds fitted on one half of
    the test set (alternate images), applied to the other, then swapped."""
    idx = np.arange(len(scores))
    total = {"escaped_defects": 0, "false_rejects": 0, "reviewed": 0, "parts": 0}
    for fold in (0, 1):
        fit, held = idx % 2 == fold, idx % 2 != fold
        thr = fit_thresholds(scores[fit & (labels == 0)], scores[fit & (labels == 1)])
        r = triage_rates(thr, scores[held & (labels == 0)], scores[held & (labels == 1)])
        total["escaped_defects"] += r["escaped_defects"]
        total["false_rejects"] += r["false_rejects"]
        total["reviewed"] += round(r["review_rate"] * (r["good"] + r["defective"]))
        total["parts"] += r["good"] + r["defective"]
    total["review_rate"] = round(total["reviewed"] / total["parts"], 3)
    return total


def load(path: Path, size: int, mask: bool = False) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE if mask else cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    if not mask:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return cv2.resize(im, (size, size), interpolation=cv2.INTER_NEAREST if mask else cv2.INTER_AREA)


def load_category(root: Path, size: int):
    train = [load(p, size) for p in sorted((root / "train" / "good").glob("*.png"))]
    test, labels, masks, kinds = [], [], [], []
    for kind_dir in sorted((root / "test").iterdir()):
        for p in sorted(kind_dir.glob("*.png")):
            test.append(load(p, size))
            kinds.append(kind_dir.name)
            if kind_dir.name == "good":
                labels.append(0)
                masks.append(np.zeros((size, size), np.uint8))
            else:
                labels.append(1)
                masks.append(load(root / "ground_truth" / kind_dir.name / f"{p.stem}_mask.png",
                                  size, mask=True))
    return train, test, np.array(labels), masks, kinds


def run_model(name: str, train, test, labels, masks, kinds, timing_runs: int) -> dict:
    torch.manual_seed(0)
    model = make(name)
    t0 = time.perf_counter()
    model.fit(train)
    fit_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    scores, maps = model.score_batch(test)
    batch_s = time.perf_counter() - t0

    model.score(test[0])                                   # warm-up
    lat = []
    for im in test[:timing_runs]:
        t = time.perf_counter()
        model.score(im)
        lat.append((time.perf_counter() - t) * 1000)

    per_kind = {}
    for kind in sorted(set(kinds) - {"good"}):
        sel = [i for i, k in enumerate(kinds) if k in (kind, "good")]
        per_kind[kind] = round(image_auroc(scores[sel], labels[sel]), 4)

    return {
        "image_auroc": round(image_auroc(scores, labels), 4),
        "pixel_auroc": round(pixel_auroc(maps, masks), 4),
        "aupro_0.3": round(aupro(maps, masks), 4),
        "image_auroc_by_defect": per_kind,
        "triage_two_fold": two_fold_triage(scores, labels),
        "memory_bank_mb": round(model.memory_bytes / 2**20, 2),
        "fit_seconds": round(fit_s, 1),
        "latency_ms_batch1_median": round(statistics.median(lat), 1),
        "throughput_img_per_s_batched": round(len(test) / batch_s, 1),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="one MVTec AD category folder")
    ap.add_argument("--models", nargs="+", default=["padim", "patchcore_lite", "patchcore"])
    ap.add_argument("--eval-size", type=int, default=256)
    ap.add_argument("--timing-runs", type=int, default=20)
    ap.add_argument("--quick", action="store_true", help="first 40 train images only")
    ap.add_argument("--out", default="results/anomaly.json")
    a = ap.parse_args(argv)

    root = Path(a.data)
    train, test, labels, masks, kinds = load_category(root, a.eval_size)
    if a.quick:
        train = train[:40]
    print(f"{root.name}: {len(train)} train, {len(test)} test "
          f"({int(labels.sum())} defective, {len(set(kinds)) - 1} defect types)")

    report = {
        "dataset": f"MVTec AD / {root.name}",
        "train_images": len(train), "test_images": len(test),
        "eval_size": a.eval_size,
        "machine": f"{platform.processor() or platform.machine()}, {torch.get_num_threads()} threads, CPU",
        "torch": torch.__version__,
        "models": {},
    }
    for name in a.models:
        r = run_model(name, train, test, labels, masks, kinds, a.timing_runs)
        report["models"][name] = r
        print(f"{name:15s} image AUROC {r['image_auroc']:.3f}  pixel AUROC {r['pixel_auroc']:.3f}  "
              f"AUPRO {r['aupro_0.3']:.3f}  bank {r['memory_bank_mb']} MB  "
              f"{r['latency_ms_batch1_median']} ms/img  fit {r['fit_seconds']} s  "
              f"triage {r['triage_two_fold']}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
