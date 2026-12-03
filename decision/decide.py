"""PASS / REVIEW / REJECT for one part, from its measurements and anomaly score.

A binary pass/fail hides the parts the system is not sure about. Three
outcomes put those in front of a person instead:

Dimensions (spec from decision/specs/*.json)
    deviation inside (1 - review_band) of the tolerance  -> PASS
    inside the tolerance but in the outer band           -> REVIEW
    outside the tolerance                                -> REJECT
    not measured                                         -> REVIEW (never a silent pass)

Anomaly score (thresholds from labelled validation images, see fit_thresholds)
    below t_pass   -> PASS    (lower than every defect seen in validation)
    above t_reject -> REJECT  (higher than every good part seen in validation)
    in between     -> REVIEW

The part's verdict is the worst of its checks, with every reason kept.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path

import numpy as np


class Verdict(IntEnum):
    PASS = 0
    REVIEW = 1
    REJECT = 2


@dataclass
class Decision:
    verdict: Verdict
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"verdict": self.verdict.name, "reasons": self.reasons}


def load_spec(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_dimension(name: str, value: float | None, tol: Mapping, review_band: float) -> Decision:
    if value is None or not np.isfinite(value):
        return Decision(Verdict.REVIEW, [f"{name}: not measured"])
    dev = value - tol["nominal"]
    limit = tol["tol_plus"] if dev >= 0 else tol["tol_minus"]
    if limit <= 0:
        frac = 0.0 if dev == 0 else float("inf")
    else:
        frac = abs(dev) / limit
    text = f"{name} {value:.3f} (nominal {tol['nominal']}, {dev:+.3f}, {frac:.0%} of tolerance)"
    if frac > 1:
        return Decision(Verdict.REJECT, [text + " -- out of tolerance"])
    if frac > 1 - review_band:
        return Decision(Verdict.REVIEW, [text + " -- near the limit"])
    return Decision(Verdict.PASS, [text])


@dataclass
class AnomalyThresholds:
    t_pass: float
    t_reject: float

    def check(self, score: float) -> Decision:
        if score >= self.t_reject:
            return Decision(Verdict.REJECT, [f"anomaly {score:.3f} >= {self.t_reject:.3f}"])
        if score > self.t_pass:
            return Decision(Verdict.REVIEW, [f"anomaly {score:.3f} between "
                                             f"{self.t_pass:.3f} and {self.t_reject:.3f}"])
        return Decision(Verdict.PASS, [f"anomaly {score:.3f} <= {self.t_pass:.3f}"])


def fit_thresholds(good: Sequence[float], defective: Sequence[float]) -> AnomalyThresholds:
    """t_pass just below the lowest defect, t_reject just above the highest good.

    If the two populations do not overlap the band collapses to one cut and
    nothing goes to review; the more they overlap, the wider the review band.
    """
    g, d = np.asarray(good, float), np.asarray(defective, float)
    if not len(g) or not len(d):
        raise ValueError("need both good and defective validation scores")
    lo, hi = float(d.min()), float(g.max())
    if lo > hi:                                          # separable: one cut between them
        cut = (lo + hi) / 2
        return AnomalyThresholds(cut, cut)
    eps = 1e-9 * max(1.0, abs(hi))
    return AnomalyThresholds(t_pass=lo - eps, t_reject=hi + eps)


def decide(spec: Mapping, measurements: Mapping[str, float | None],
           anomaly_score: float | None = None,
           thresholds: AnomalyThresholds | None = None) -> Decision:
    band = float(spec.get("review_band", 0.25))
    parts = [check_dimension(k, measurements.get(k), spec[k], band)
             for k in spec if isinstance(spec[k], Mapping) and "nominal" in spec[k]]
    if thresholds is not None:
        parts.append(thresholds.check(anomaly_score) if anomaly_score is not None
                     else Decision(Verdict.REVIEW, ["anomaly: not scored"]))
    verdict = max((p.verdict for p in parts), default=Verdict.REVIEW)
    return Decision(verdict, [r for p in parts for r in p.reasons])


def triage_rates(thr: AnomalyThresholds, good: Sequence[float], defective: Sequence[float]) -> dict:
    """What a threshold pair does on held-out parts."""
    g, d = np.asarray(good), np.asarray(defective)
    v = lambda s: np.where(s >= thr.t_reject, 2, np.where(s > thr.t_pass, 1, 0))  # noqa: E731
    vg, vd = v(g), v(d)
    return {
        "escaped_defects": int((vd == 0).sum()),          # defect -> PASS: the costly error
        "false_rejects": int((vg == 2).sum()),            # good -> REJECT: scrap
        "review_rate": round(float(np.mean(np.r_[vg, vd] == 1)), 3),
        "good": len(g), "defective": len(d),
    }
