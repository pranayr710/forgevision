# How the metrology engine measures a bolt

The C++ engine (`metrology/`) is what runs in production. The Python
`metrology/app.py` is the interactive reference: a recipe UI with thread
analysis. Every number below comes from a file in `results/` and a command
that regenerates it.

```
frame (any size) ─► grey, Lanczos resize to 1280×800 ─► locateCalipers ─┬─► vertical caliper   ─► shaft diameter (px)
                                                                         └─► horizontal caliper ─► overall length (px)
          px × mm/px (calibration) ─► Spec (decision/specs/*.json) ─► valid / reason
```

## 1. Where to look: `locateCalipers` (MetrologyEngine.cpp)

The part is dark on a back-light, so the steps are:

1. **Silhouette.** Run Otsu's threshold, open the result with a 5×5 kernel,
   and keep the largest external contour.
2. **Column heights.** The head is the tallest run of columns. To find where
   it starts, walk left from the tallest column until the height drops below
   80% of it.
3. **Diameter window.** Place it 150 px wide, ending 15 px left of the head.
   It must be *level*, meaning the silhouette height varies by less than 10%
   across it. Otherwise this is not plain shaft, and the engine falls back to
   the fixed windows.
4. **Length window.** Centre it on the shaft axis, ±40% of the shaft height,
   and span the whole part plus 60 px of light at each end.

Before this step, both windows were fixed rectangles tuned for one fixture
position. `bench/metrology_repeatability.py` runs 10 real frames of one bolt,
moved about 100 px along the belt between shots:

| build | accepted | length std | length spread | diameter std | diameter spread |
|---|---|---|---|---|---|
| original engine (fixed windows) | 10/10 | 0.0207 mm | 0.065 mm | 0.0167 mm | 0.055 mm |
| edge-pair fix only, fixed windows | 9/10 | 0.0243 mm | 0.080 mm | 2.77 mm | 9.26 mm |
| **located windows** | **10/10** | **0.0037 mm** | **0.011 mm** | **0.0047 mm** | **0.015 mm** |

The middle row is the instructive one. In frame 11 the bolt sits further
left, so the fixed diameter window covers mostly *head*. The original engine
still printed 15.94 mm only because its edge-pair search (§2) dropped the
head rays. Once that search was fixed, the window measured what it was
pointed at, which was the head (25.2 mm). The real fix was to point the
window at the shaft.

## 2. Along one ray: gradient profile → edge pair

Each caliper casts `nRays` (100) parallel rays across its window.

* **Profile.** Sample intensities along the ray (`MathUtils::extractProfile`,
  using `cv::LineIterator`), smooth them with the binomial kernel
  [1 4 6 4 1]/16, and take the central-difference gradient.
* **Edge pair.** The candidates are the local maxima of |gradient| above a
  threshold (`EdgePairDetector::findEdgePairs`). The first edge is the
  strongest peak. Its partner is the strongest peak of **opposite polarity**,
  at least 20 px away, on the side polarity requires. Entering a dark part is
  a falling edge, and leaving it is a rising edge.

  The earlier rule took "the strongest peak *after* the strongest one, any
  polarity". A ray whose far edge had more contrast therefore found nothing
  after it and was dropped. On a clean rendered shaft that happened to every
  vertical ray, and the engine reported a diameter of 0
  (`EdgePair.FindsBothEdgesWhenTheSecondIsStronger`,
  `Engine.MeasuresRenderedShaftToSubPixel`).

## 3. Sub-pixel position of one edge

There are two estimators (`Config::subpixelMethod`):

* **Parabolic peak** (`parabolicInterpolate`). Fit a parabola through the
  gradient at the peak and its two neighbours:
  δ = (g₋ − g₊) / (2(g₋ − 2g₀ + g₊)), and the edge is at peak + δ. If |δ| is
  larger than 0.5, the fit is rejected. This estimator is fast (0.6 µs per
  edge), but it is pulled toward pixel centres ("pixel locking").
* **ERF edge model** (`fitEdgeModelERF`). Fit the raw intensities within
  ±10 px of the peak to a blurred step,
  f(x) = B + A/2 · (1 + erf((x − μ)/(σ√2))). The fit runs 10 Gauss–Newton
  iterations on (μ, σ, A, B) with a 1e-4 damping term. The edge is at μ. The
  fit is accepted when μ stays inside the window, σ < 10 px and the RMSE is
  below 20 grey levels. It costs about 3 µs per edge.

`results/subpixel.json` (`tests/subpixel_bench`) uses 8-bit synthetic edges
with a contrast of 180 grey levels, 20 sub-pixel phases, and 25 noise seeds
per noisy row. Errors are in px:

| noise (grey) | blur σ | parabolic RMS / max | ERF RMS / max |
|---|---|---|---|
| 0 | 1.2 | 0.011 / 0.020 | 0.0025 / 0.006 |
| 1 | 1.2 | 0.024 / 0.065 | 0.015 / 0.047 |
| 2 | 1.2 | 0.043 / 0.099 | 0.029 / 0.079 |
| 4 | 2.0 | 0.201 / 0.447 | 0.077 / 0.219 |

ERF beats the parabolic estimator everywhere, and the gap widens with blur
and noise. That is why ERF is the default. The plan's acceptance test is an
8-bit edge at x = 50.37, which must be recovered within 0.05 px. ERF gives
50.3708 and parabolic gives 50.3564 (`SubPixel.EdgeAt50_37RecoveredWithin005px`).

## 4. From edge points to a dimension

* **Consistency filter** (`FilterUtils::applyConsistencyFilter`). Drop edge
  points far from the median.
* **RANSAC line** (`GeometryFit::fitLineRANSAC`). Run 500 iterations with a
  2 px inlier tolerance and a fixed seed, so the same image gives the same
  answer. Then refit with **PCA** on the inliers. This is an orthogonal
  regression, not y-on-x least squares, so a vertical edge is as well
  conditioned as a horizontal one (`GeometryFit.PcaIsOrthogonal…`).
* **Dimension.** The dimension is the orthogonal distance between the two
  fitted lines: top/bottom for the diameter, left/right for the length.

On rendered parts with exact geometry, the engine recovers both dimensions
within 0.05 px noise-free and within 0.1 px with 3 grey levels of noise. The
same rendered bolt shifted by −160 to +95 px measures the same within 0.1 px
(`Engine.LocatedWindowsMakeTheMeasurementTranslationInvariant`).

## 5. Verdict

Pixels are converted to mm with the camera's mm/px (see
`calibration/README.md`). The verdict is then checked against the part spec:

```json
// decision/specs/m16_banjo.json
"shaft_length":   { "nominal": 47.0,  "tol_plus": 0.20, "tol_minus": 0.20 },
"shaft_diameter": { "nominal": 15.92, "tol_plus": 0.20, "tol_minus": 0.20 },
"length_to_diameter_ratio": { "min": 2.5, "max": 3.2 }
```

`caliper image.bmp --spec decision/specs/m16_banjo.json --json`. The ratio
check catches "this is not a bolt" (a wrong part, or a window on the head)
before the tolerance check does. The tolerances used to be compiled into
`inspect()`.

## Thread analysis (Python reference, `metrology/app.py`)

Threads need a different rule, because the outline of a thread is a zigzag.
Per row:

1. **Edges.** Every Sobel-x peak above the strength floor is a candidate. The
   left boundary is the left-most falling edge, and the right boundary is the
   right-most rising edge.
2. **Profiles.** This gives x_left(y) and x_right(y) down the thread. Fill
   gaps by interpolation, then box-smooth.
3. **Crest selection.** Crests are the teeth tips. They are local extrema of
   the smoothed profile over ±2 rows: minima on the left side, maxima on the
   right. A continuity filter drops jumps.
4. **Major diameter.** This is the 90th-percentile right crest x minus the
   10th-percentile left crest x. The percentiles keep the outer envelope
   without letting one noisy crest set it.
5. **Thread length.** This is measured over the *common Y range* only: from
   the later of the two first crests to the earlier of the two last crests.
   Using the union instead would count an incomplete tooth on one side as
   thread.

## What is not verified

* **Absolute accuracy.** The mm/px scales were tuned by hand to read about
  47.00 mm under the old windows. They were never set from a gauge block.
  The repeatability above is real, but the absolute mean (47.08 mm) is only
  as good as that scale.
* **Real thread geometry.** No caliper ground truth was available for the
  thread analysis.
* **Lighting.** The 10 frames come from one session under one back-light.
