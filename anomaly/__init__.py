"""One interface for every anomaly detector in ForgeVision.

    from anomaly import make
    model = make("patchcore")            # or "padim", "patchcore_lite"
    model.fit(normal_images)             # list of HxWx3 uint8 (or HxW) arrays
    score, amap = model.score(image)     # float, HxW float32 at input size

See anomaly/backends/ for the implementations and bench/anomaly.py for the
MVTec AD benchmark.
"""

from anomaly.backends.base import AnomalyModel, make, register  # noqa: F401
