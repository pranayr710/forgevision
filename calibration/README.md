# Calibration

There are two separate steps, and they answer different questions.

## 1. Lens: camera matrix and distortion

```bash
python -m calibration.calibrate "calib/*.png" --board 9x6 --square-mm 5 --out calibration/camera.yaml
```

This needs 10–20 views of a printed checkerboard filling different parts of
the frame at different tilts. The output reports the RMS reprojection error
and the three worst views. As a rule of thumb, below 0.3 px is a usable
calibration, and above 1 px usually means a blurred or bent board.

To undistort a frame:

```bash
python -m calibration.calibrate --undistort frame.bmp --camera calibration/camera.yaml -o frame_u.png
```

The tests (`pytest calibration`) calibrate a synthetic camera whose
intrinsics are known exactly:

* **Projected corners with 0.1 px noise:** fx and fy are recovered within
  0.5%, the principal point within 3 px, and k1 within 0.02.
* **Rendered checkerboard images:** the same is checked end to end through
  `findChessboardCorners`.

## 2. Scale: mm per pixel at the part

The lens calibration says nothing about mm per pixel, which depends on the
working distance. To get it:

1. Image a gauge block of known length on the back-light, where the part sits.
2. Measure it with the caliper (`caliper gauge.bmp --json` gives
   `length_px`).
3. `scale_from_gauge(length_px, gauge_mm)` gives mm/px. Set it as
   `calibScaleX` / `calibScaleY`.

The scales in `metrology/MetrologyEngine.cpp` were tuned by hand so the old
fixed-window engine read about 47.00 mm on the test bolt. They have **not**
been set from a gauge. With the located windows, that bolt reads
47.08 ± 0.004 mm (see `results/metrology_repeatability.json`). The spread is
small, but the offset is a calibration question, and only a gauge block can
settle it.
