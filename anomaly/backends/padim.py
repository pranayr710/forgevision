"""PaDiM (Defard et al., ICPR 2020): one Gaussian per patch position.

fit:   at every position of the feature map, the mean and covariance of the
       normal images' features (ResNet18 layers 1-3, 100 random dimensions
       of 448, as in the paper's R18-Rd100).
score: Mahalanobis distance of each test patch to its position's Gaussian.

Assumes the parts are roughly aligned (same position in the frame), which a
fixtured inspection station gives and MVTec's screw category, whose screws
lie at random angles, does not -- the benchmark shows what that costs.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch

from anomaly.backends.base import AnomalyModel, register
from anomaly.backends.features import FeatureExtractor


@register("padim")
class PaDiM(AnomalyModel):
    def __init__(self, d: int = 100, size: int = 224, batch: int = 16,
                 blur_sigma: float = 4.0, seed: int = 0, eps: float = 0.01):
        self.d, self.size, self.batch, self.blur_sigma, self.eps = d, size, batch, blur_sigma, eps
        self.fx = FeatureExtractor("resnet18", size, pool=1,
                                   layers=("layer1", "layer2", "layer3"))
        g = torch.Generator().manual_seed(seed)
        self.dims = torch.randperm(64 + 128 + 256, generator=g)[:d]
        self.mean = self.inv_cov = None

    def _feats(self, images):
        out = []
        for i in range(0, len(images), self.batch):
            out.append(self.fx(images[i:i + self.batch])[:, self.dims])
        return torch.cat(out)                           # N x d x h x w

    def fit(self, normal_images):
        f = self._feats(list(normal_images)).double()
        N, d, h, w = f.shape
        x = f.permute(2, 3, 0, 1).reshape(h * w, N, d)  # per position
        mean = x.mean(1)
        xc = x - mean[:, None]
        cov = xc.transpose(1, 2) @ xc / (N - 1) + self.eps * torch.eye(d, dtype=x.dtype)
        self.mean, self.inv_cov, self.hw = mean.float(), torch.linalg.inv(cov).float(), (h, w)
        return self

    @torch.no_grad()
    def score_batch(self, images):
        images = list(images)
        scores, maps = [], []
        h, w = self.hw
        for i in range(0, len(images), self.batch):
            chunk = images[i:i + self.batch]
            f = self._feats(chunk)
            B, d = f.shape[:2]
            x = f.permute(2, 3, 0, 1).reshape(h * w, B, d) - self.mean[:, None]
            m = torch.sqrt(torch.einsum("pbi,pij,pbj->pb", x, self.inv_cov, x).clamp_min(0))
            m = m.T.reshape(B, h, w).numpy()
            for im, dm in zip(chunk, m):
                H, W = im.shape[:2]
                amap = cv2.resize(dm.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
                if self.blur_sigma > 0:
                    amap = cv2.GaussianBlur(amap, (0, 0), self.blur_sigma * W / self.size)
                scores.append(float(amap.max()))
                maps.append(amap)
        return np.array(scores, np.float32), maps

    def score(self, image):
        s, m = self.score_batch([image])
        return float(s[0]), m[0]

    @property
    def memory_bytes(self) -> int:
        if self.mean is None:
            return 0
        return (self.mean.numel() + self.inv_cov.numel()) * 4
