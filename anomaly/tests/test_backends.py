"""Every backend honours the contract and finds an obvious defect.

Uses ResNet18 weights (downloaded once by torchvision); the WideResNet50
PatchCore is exercised by bench/anomaly.py instead, to keep this fast.
"""

import numpy as np
import pytest

from anomaly import make


def texture(seed, defect=False):
    rng = np.random.default_rng(seed)
    base = 120 + 20 * np.sin(np.arange(128)[None, :] / 3.0) + rng.normal(0, 4, (128, 128))
    img = np.clip(base, 0, 255).astype(np.uint8)
    if defect:
        img[70:90, 30:50] = 250                    # a bright scratch
    return np.repeat(img[:, :, None], 3, axis=2)


@pytest.mark.parametrize("name", ["padim", "patchcore_lite"])
def test_contract_and_obvious_defect(name):
    model = make(name).fit([texture(s) for s in range(12)])
    good_s, good_m = model.score(texture(100))
    bad_s, bad_m = model.score(texture(101, defect=True))
    assert good_m.shape == (128, 128) and good_m.dtype == np.float32
    assert bad_s > good_s
    peak = np.unravel_index(np.argmax(bad_m), bad_m.shape)
    assert 55 <= peak[0] <= 105 and 15 <= peak[1] <= 65     # the map points at it
    assert model.memory_bytes > 0
    s, maps = model.score_batch([texture(100), texture(101, defect=True)])
    assert s.shape == (2,) and s[1] > s[0] and len(maps) == 2


def test_unknown_model_name():
    with pytest.raises(KeyError):
        make("nope")


def test_greedy_coreset_covers_clusters():
    import torch

    from anomaly.backends.patchcore import greedy_coreset
    g = torch.Generator().manual_seed(0)
    centres = torch.tensor([[0.0, 0], [10, 0], [0, 10], [10, 10]])
    pts = torch.cat([c + 0.1 * torch.randn(250, 2, generator=g) for c in centres])
    idx = greedy_coreset(pts, 4)
    # 4 picks from 4 well-separated clusters: one in each (random sampling
    # would miss a cluster about 9 times in 10)
    assert len({int(i) // 250 for i in idx}) == 4
