import numpy as np
import pytest

from anomaly.metrics import aupro, image_auroc, pixel_auroc


def test_image_auroc_perfect_and_inverted():
    assert image_auroc([0.1, 0.2, 0.9, 0.8], [0, 0, 1, 1]) == 1.0
    assert image_auroc([0.9, 0.8, 0.1, 0.2], [0, 0, 1, 1]) == 0.0


def test_aupro_perfect_map_is_one_and_random_is_low():
    rng = np.random.default_rng(0)
    masks, perfect, noise = [], [], []
    for k in range(6):
        m = np.zeros((64, 64), np.uint8)
        m[10 + k:20 + k, 30:40] = 1            # one square defect per image
        masks.append(m)
        perfect.append(m.astype(np.float32) + 0.01 * rng.random((64, 64)))
        noise.append(rng.random((64, 64)).astype(np.float32))
    assert aupro(perfect, masks) == pytest.approx(1.0, abs=1e-3)
    # random maps: PRO ~= FPR, so the area under it to 0.3, /0.3, is ~0.15
    assert aupro(noise, masks) == pytest.approx(0.15, abs=0.03)
    assert pixel_auroc(perfect, masks) == pytest.approx(1.0)


def test_aupro_weights_small_regions_like_large_ones():
    # The map finds the big defect perfectly and the small one only at chance
    # (PRO = FPR, area 0.15). Each region is half the PRO, so (1 + 0.15) / 2.
    rng = np.random.default_rng(1)
    m = np.zeros((100, 100), np.uint8)
    m[10:60, 10:60] = 1                          # 2500 px
    m[80:83, 80:83] = 2                          # 9 px, separate region
    a = rng.random((100, 100)).astype(np.float32)
    a[10:60, 10:60] = 2.0
    assert aupro([a], [m > 0]) == pytest.approx(0.575, abs=0.05)
    assert pixel_auroc([a], [m > 0]) > 0.99      # pixel AUROC barely notices


def test_no_regions_is_an_error():
    with pytest.raises(ValueError):
        aupro([np.zeros((8, 8))], [np.zeros((8, 8))])
