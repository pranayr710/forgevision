"""Frozen ImageNet backbones -> multi-scale patch features."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models as tvm

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

BACKBONES = {
    # name: (constructor, weights, layers)
    "wide_resnet50_2": (tvm.wide_resnet50_2, tvm.Wide_ResNet50_2_Weights.IMAGENET1K_V1, ("layer2", "layer3")),
    "resnet18": (tvm.resnet18, tvm.ResNet18_Weights.IMAGENET1K_V1, ("layer1", "layer2", "layer3")),
}


def to_tensor(images: Sequence[np.ndarray], size: int) -> torch.Tensor:
    """uint8 HxW or HxWx3 (RGB) -> normalised Bx3xSxS float tensor."""
    import cv2

    batch = []
    for im in images:
        if im.ndim == 2:
            im = np.repeat(im[:, :, None], 3, axis=2)
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        batch.append((im - MEAN) / STD)
    return torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).contiguous()


class FeatureExtractor:
    """Concatenated, locally pooled features from the chosen layers,
    upsampled to the resolution of the first one."""

    def __init__(self, backbone: str, size: int = 224, pool: int = 3,
                 layers: Sequence[str] | None = None, l2norm: bool = False):
        ctor, weights, default_layers = BACKBONES[backbone]
        self.layers = tuple(layers or default_layers)
        self.l2norm = l2norm
        self.net = ctor(weights=weights).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.size, self.pool = size, pool
        self._out: dict[str, torch.Tensor] = {}
        for name in self.layers:
            getattr(self.net, name).register_forward_hook(
                lambda _m, _i, o, n=name: self._out.__setitem__(n, o))

    @torch.no_grad()
    def __call__(self, images: Sequence[np.ndarray]) -> torch.Tensor:
        """B x C x h x w patch features."""
        self._out.clear()
        x = to_tensor(images, self.size)
        # run only as far as the deepest layer we need
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        for name in ("layer1", "layer2", "layer3"):
            x = getattr(n, name)(x)
            if name == self.layers[-1]:
                break
        maps = [self._out[l] for l in self.layers]
        if self.l2norm:
            # each layer to unit length per patch before concatenation, so no
            # layer dominates the distance by scale (patchcore_lite's fusion)
            maps = [F.normalize(m, p=2, dim=1) for m in maps]
        if self.pool > 1:
            maps = [F.avg_pool2d(m, self.pool, 1, self.pool // 2) for m in maps]
        h, w = maps[0].shape[-2:]
        maps = [m if m.shape[-2:] == (h, w) else
                F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False) for m in maps]
        return torch.cat(maps, 1)
