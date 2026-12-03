"""Anomaly-detection metrics as MVTec AD reports them.

* image AUROC  -- ROC area of image scores, defective vs good images.
* pixel AUROC  -- ROC area over every pixel of the test set.
* AUPRO@0.3    -- area under the per-region-overlap curve up to 30% false
  positive rate, divided by 0.3. Each connected defect region counts the
  same however large it is, so small defects matter as much as big ones
  (Bergmann et al., IJCV 2021). Pixel AUROC is dominated by large defects.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import ndimage
from sklearn.metrics import roc_auc_score


def image_auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    return float(roc_auc_score(np.asarray(labels), np.asarray(scores)))


def pixel_auroc(maps: Sequence[np.ndarray], masks: Sequence[np.ndarray]) -> float:
    y = np.concatenate([(m > 0).ravel() for m in masks])
    s = np.concatenate([a.ravel() for a in maps])
    return float(roc_auc_score(y, s))


def aupro(maps: Sequence[np.ndarray], masks: Sequence[np.ndarray],
          fpr_limit: float = 0.3, steps: int = 400) -> float:
    """Normalised area under the PRO curve for FPR in [0, fpr_limit]."""
    normal = np.concatenate([a[m == 0].ravel() for a, m in zip(maps, masks)])
    normal.sort()
    regions: list[np.ndarray] = []
    for a, m in zip(maps, masks):
        lab, n = ndimage.label(m > 0)
        for k in range(1, n + 1):
            regions.append(np.sort(a[lab == k]))
    if not regions:
        raise ValueError("no defect regions in the masks")

    lo = min(normal[0], min(r[0] for r in regions))
    hi = max(normal[-1], max(r[-1] for r in regions))
    th = np.linspace(hi, lo, steps)                         # high -> low: FPR rises

    def frac_at_or_above(sorted_vals: np.ndarray) -> np.ndarray:
        return 1.0 - np.searchsorted(sorted_vals, th, side="left") / len(sorted_vals)

    fpr = frac_at_or_above(normal)
    pro = np.mean([frac_at_or_above(r) for r in regions], axis=0)

    keep = fpr <= fpr_limit
    f, p = fpr[keep], pro[keep]
    # close the curve exactly at fpr_limit
    j = np.searchsorted(fpr, fpr_limit)
    if j < len(fpr) and fpr[j] > fpr_limit and j > 0:
        t = (fpr_limit - fpr[j - 1]) / (fpr[j] - fpr[j - 1])
        f = np.append(f, fpr_limit)
        p = np.append(p, pro[j - 1] + t * (pro[j] - pro[j - 1]))
    trapz = getattr(np, "trapezoid", None) or np.trapz          # numpy 1.x / 2.x
    return float(trapz(p, f) / fpr_limit)
