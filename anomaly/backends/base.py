"""The anomaly-model contract and a name -> class registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

_REGISTRY: dict[str, type["AnomalyModel"]] = {}


def register(name: str):
    def deco(cls):
        _REGISTRY[name] = cls
        cls.name = name
        return cls
    return deco


def make(name: str, **kwargs) -> "AnomalyModel":
    # import for side effect: each backend registers itself
    from anomaly.backends import padim, patchcore  # noqa: F401
    if name not in _REGISTRY:
        raise KeyError(f"unknown anomaly model {name!r}; have {sorted(_REGISTRY)}")
    return _REGISTRY[name](**kwargs)


class AnomalyModel(ABC):
    """Trained on normal images only; scores how unlike them a new image is.

    ``score`` returns ``(image_score, anomaly_map)``: a scalar (higher = more
    anomalous) and a per-pixel map the size of the input image. Scores are
    not probabilities and are not comparable between models; thresholds are
    chosen per model on held-out normal images (decision/).
    """

    name: str = "base"

    @abstractmethod
    def fit(self, normal_images: Sequence[np.ndarray]) -> "AnomalyModel": ...

    @abstractmethod
    def score(self, image: np.ndarray) -> tuple[float, np.ndarray]: ...

    def score_batch(self, images: Sequence[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
        out = [self.score(im) for im in images]
        return np.array([s for s, _ in out], np.float32), [m for _, m in out]

    @property
    def memory_bytes(self) -> int:
        """Size of what fit() learned (the memory bank / statistics)."""
        return 0
