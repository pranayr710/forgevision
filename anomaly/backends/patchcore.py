"""PatchCore (Roth et al., CVPR 2022) and the lighter ResNet18 variant.

fit:   patch features of every normal image -> greedy k-center coreset
       (the "memory bank"), selected in a random 128-d projection.
score: each test patch's distance to its nearest bank patch is its anomaly;
       the image score is the largest, the map is those distances upsampled
       and smoothed.

``patchcore`` follows the paper: WideResNet50 layers 2+3, 3x3 local pooling,
1% coreset. ``patchcore_lite`` is the ResNet18 variant from
anomaly/patchcore_lite (layers 2+3, each L2-normalised before fusion), for
CPUs: a smaller backbone and a smaller bank.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
import torch

from anomaly.backends.base import AnomalyModel, register
from anomaly.backends.features import FeatureExtractor


def greedy_coreset(feats: torch.Tensor, n: int, proj_dim: int = 128, seed: int = 0) -> torch.Tensor:
    """Indices of n points chosen by greedy k-center (farthest point first).

    Distances are computed in a random Gaussian projection to proj_dim
    dimensions, as in the paper, which preserves them closely enough for
    selection at a fraction of the cost.
    """
    N = feats.shape[0]
    if n >= N:
        return torch.arange(N)
    g = torch.Generator().manual_seed(seed)
    if feats.shape[1] > proj_dim:
        P = torch.randn(feats.shape[1], proj_dim, generator=g) / proj_dim ** 0.5
        z = feats @ P
    else:
        z = feats
    idx = torch.empty(n, dtype=torch.long)
    idx[0] = int(torch.randint(N, (1,), generator=g))
    mind = torch.cdist(z, z[idx[:1]]).squeeze(1)
    for i in range(1, n):
        idx[i] = int(torch.argmax(mind))
        mind = torch.minimum(mind, torch.cdist(z, z[idx[i]:idx[i] + 1]).squeeze(1))
    return idx


class _PatchCoreBase(AnomalyModel):
    backbone = "wide_resnet50_2"
    layers: tuple[str, ...] = ("layer2", "layer3")
    l2norm = False
    pool = 3

    def __init__(self, coreset_ratio: float = 0.01, size: int = 224, batch: int = 8,
                 blur_sigma: float = 4.0, seed: int = 0):
        self.coreset_ratio, self.size, self.batch = coreset_ratio, size, batch
        self.blur_sigma, self.seed = blur_sigma, seed
        self.fx = FeatureExtractor(self.backbone, size, self.pool, self.layers, self.l2norm)
        self.bank: torch.Tensor | None = None
        self.fmap_hw: tuple[int, int] | None = None

    def _features(self, images: Sequence[np.ndarray]) -> torch.Tensor:
        out = []
        for i in range(0, len(images), self.batch):
            f = self.fx(images[i:i + self.batch])
            self.fmap_hw = tuple(f.shape[-2:])
            out.append(f.permute(0, 2, 3, 1).reshape(-1, f.shape[1]))
        return torch.cat(out)

    def fit(self, normal_images):
        feats = self._features(list(normal_images))
        n = max(1, int(round(len(feats) * self.coreset_ratio)))
        self.bank = feats[greedy_coreset(feats, n, seed=self.seed)].contiguous()
        return self

    @torch.no_grad()
    def score_batch(self, images):
        images = list(images)
        scores, maps = [], []
        for i in range(0, len(images), self.batch):
            chunk = images[i:i + self.batch]
            f = self.fx(chunk)
            B, C, h, w = f.shape
            q = f.permute(0, 2, 3, 1).reshape(-1, C)
            d = torch.cdist(q, self.bank).min(dim=1).values.reshape(B, h, w).numpy()
            for im, dm in zip(chunk, d):
                H, W = im.shape[:2]
                amap = cv2.resize(dm.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
                if self.blur_sigma > 0:
                    s = self.blur_sigma * W / self.size
                    amap = cv2.GaussianBlur(amap, (0, 0), s)
                scores.append(float(dm.max()))
                maps.append(amap)
        return np.array(scores, np.float32), maps

    def score(self, image):
        s, m = self.score_batch([image])
        return float(s[0]), m[0]

    @property
    def memory_bytes(self) -> int:
        return 0 if self.bank is None else self.bank.numel() * self.bank.element_size()


@register("patchcore")
class PatchCore(_PatchCoreBase):
    backbone = "wide_resnet50_2"
    layers = ("layer2", "layer3")


@register("patchcore_lite")
class PatchCoreLite(_PatchCoreBase):
    backbone = "resnet18"
    layers = ("layer2", "layer3")
    l2norm = True
    pool = 1
