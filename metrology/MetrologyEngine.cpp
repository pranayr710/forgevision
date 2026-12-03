#include "MetrologyEngine.hpp"
#include "EdgePairDetector.h"
#include "FilterUtils.h"
#include "GeometryFit.h"
#include "HorizontalCaliper.h"
#include "MathUtils.h"
#include "VisualizationUtils.h"

#include <chrono>
#include <iostream>
#include <stdexcept>

namespace metrology {

Spec loadSpec(const std::string &path) {
  cv::FileStorage fs(path, cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
  if (!fs.isOpened())
    throw std::runtime_error("cannot open spec " + path);
  auto tol = [&](const char *key) {
    const cv::FileNode n = fs[key];
    if (n.empty() || n["nominal"].empty())
      throw std::runtime_error(path + ": missing \"" + key + ".nominal\"");
    return Tolerance{static_cast<double>(n["nominal"]),
                     static_cast<double>(n["tol_plus"]),
                     static_cast<double>(n["tol_minus"])};
  };
  Spec s;
  if (!fs["part"].empty())
    s.part = static_cast<std::string>(fs["part"]);
  s.shaftLength = tol("shaft_length");
  s.shaftDiameter = tol("shaft_diameter");
  const cv::FileNode r = fs["length_to_diameter_ratio"];
  if (!r.empty()) {
    s.minRatio = static_cast<double>(r["min"]);
    s.maxRatio = static_cast<double>(r["max"]);
  }
  return s;
}

struct CalibrationProfile {
  double scaleX; // mm per pixel (horizontal, for length)
  double scaleY; // mm per pixel (vertical, for diameter)
};

static CalibrationProfile detectCalibration(int origW, int origH) {
  // Industrial BMP camera: 5496x3672 (grayscale, wider FOV)
  if (origW >= 5000 && origH >= 3500) {
    return {0.069856, 0.063891};
  }
  // Reference JPEG camera: ~1600x1007 (default fallback)
  return {0.06684, 0.05763};
}

CaliperWindows locateCalipers(const cv::Mat &gray) {
  CaliperWindows w;
  if (gray.empty() || gray.type() != CV_8UC1)
    return w;

  // 1. Silhouette: Otsu on a back-lit frame separates part from light.
  cv::Mat dark;
  cv::threshold(gray, dark, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
  cv::morphologyEx(dark, dark, cv::MORPH_OPEN,
                   cv::getStructuringElement(cv::MORPH_RECT, {5, 5}));
  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(dark, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
  if (contours.empty())
    return w;
  const auto &part = *std::max_element(
      contours.begin(), contours.end(), [](const auto &a, const auto &b) {
        return cv::contourArea(a) < cv::contourArea(b);
      });
  const cv::Rect box = cv::boundingRect(part);
  if (box.area() < 0.02 * gray.total() || box.width < 200)
    return w; // nothing part-sized in view

  cv::Mat mask = cv::Mat::zeros(gray.size(), CV_8UC1);
  cv::drawContours(mask, std::vector<std::vector<cv::Point>>{part}, 0, 255, cv::FILLED);

  // 2. Silhouette height per column. The head is the tallest stretch at the
  //    right; the shaft is the level stretch just left of it.
  std::vector<int> height(gray.cols, 0), top(gray.cols, 0), bottom(gray.cols, 0);
  for (int x = box.x; x < box.x + box.width; ++x) {
    int t = -1, b = -1;
    for (int y = box.y; y < box.y + box.height; ++y)
      if (mask.at<uchar>(y, x)) {
        if (t < 0) t = y;
        b = y;
      }
    if (t >= 0) {
      height[x] = b - t + 1;
      top[x] = t;
      bottom[x] = b;
    }
  }
  const auto tallest = std::max_element(height.begin(), height.end());
  const int maxH = *tallest;
  // Walk left from the tallest column while still in the head; the first
  // column below 80% of the head's height is the last shaft column.
  int headStart = static_cast<int>(tallest - height.begin());
  while (headStart > box.x && height[headStart] > 0.8 * maxH)
    --headStart;

  const int margin = 15, vWidth = 150;
  const int vRight = headStart - margin, vLeft = vRight - vWidth;
  if (vLeft <= box.x)
    return w;
  // The shaft must be level across the window, or this is not the shaft.
  int hMin = maxH, hMax = 0;
  long cy = 0;
  for (int x = vLeft; x <= vRight; ++x) {
    hMin = std::min(hMin, height[x]);
    hMax = std::max(hMax, height[x]);
    cy += (top[x] + bottom[x]) / 2;
  }
  if (hMin <= 0 || hMax - hMin > 0.1 * hMax)
    return w;
  const int axisY = static_cast<int>(cy / (vRight - vLeft + 1));
  const int shaftH = (hMin + hMax) / 2;

  // 3. Windows. Vertical: the shaft plus a band of light either side.
  //    Horizontal: rows inside the shaft (+/- 40% of its height around the
  //    axis), spanning the whole part plus light at both ends.
  const cv::Rect frame(0, 0, gray.cols, gray.rows);
  const int vPad = shaftH; // as much light again as there is shaft
  w.vertical = cv::Rect(vLeft, axisY - shaftH / 2 - vPad, vWidth, shaftH + 2 * vPad) & frame;
  const int hHalf = static_cast<int>(0.4 * shaftH);
  const int ends = 60;
  w.horizontal = cv::Rect(box.x - ends, axisY - hHalf, box.width + 2 * ends, 2 * hHalf) & frame;
  w.located = w.vertical.area() > 0 && w.horizontal.area() > 0;
  if (!w.located)
    w = CaliperWindows{};
  return w;
}

MetrologyEngine::MetrologyEngine(const Config &config) : config_(config) {
  gaussianKernel_.assign(MathUtils::DEFAULT_KERNEL,
                         MathUtils::DEFAULT_KERNEL +
                             MathUtils::DEFAULT_KERNEL_SIZE);
}

MeasurementResult MetrologyEngine::inspect(const cv::Mat &inputImage) {
  MeasurementResult result;
  cv::Mat img;

  // Convert to Grayscale
  if (inputImage.channels() == 3) {
    cv::cvtColor(inputImage, img, cv::COLOR_BGR2GRAY);
  } else {
    img = inputImage;
  }

  // Store original dimensions for camera profile detection
  const int origW = img.cols;
  const int origH = img.rows;

  // NORMALIZATION: Resize to 1280x800 for consistent parameter behavior.
  // Use INTER_LANCZOS4 for maximum edge preservation during downsampling.
  if (img.cols != 1280 || img.rows != 800) {
    cv::resize(img, img, cv::Size(1280, 800), 0, 0, cv::INTER_LANCZOS4);
  }

  // Select calibration profile based on source resolution
  CalibrationProfile calib;
  if (config_.calibScaleX > 0 && config_.calibScaleY > 0) {
    // User-provided override
    calib = {config_.calibScaleX, config_.calibScaleY};
  } else {
    calib = detectCalibration(origW, origH);
  }

  // -- Pipeline 1: Vertical Caliper (Shaft Diameter) --
  const CaliperWindows windows =
      config_.autoLocate ? locateCalipers(img) : CaliperWindows{};
  result.windows = windows;
  const cv::Rect roiV = windows.vertical;
  std::vector<Eigen::Vector2d> topUnfiltered, bottomUnfiltered;

  double x_step = (double)roiV.width / (config_.nRays - 1);
  for (int i = 0; i < config_.nRays; ++i) {
    int x = static_cast<int>(std::round(roiV.x + i * x_step));
    cv::Point A(x, roiV.y);
    cv::Point B(x, roiV.y + roiV.height);

    auto profile = MathUtils::extractProfile(img, A, B);
    if (profile.size() < 40)
      continue;

    auto smoothed = MathUtils::gaussianSmooth1D(profile, gaussianKernel_);
    auto gradient = MathUtils::computeGradient(smoothed);
    auto pair =
        EdgePairDetector::findEdgePairs(gradient, 10.0, 20); // Strict Magnitude
    if (!pair.valid)
      continue;

    MathUtils::SubPixelResult resT, resB;
    if (config_.subpixelMethod == MathUtils::SubpixelMethod::ERF_MODEL) {
      resT = MathUtils::fitEdgeModelERF(profile, pair.firstIdx);
      resB = MathUtils::fitEdgeModelERF(profile, pair.secondIdx);
    } else {
      resT = MathUtils::parabolicInterpolate(gradient, pair.firstIdx);
      resB = MathUtils::parabolicInterpolate(gradient, pair.secondIdx);
    }

    if (!resT.valid || !resB.valid)
      continue;

    topUnfiltered.push_back({(double)x, roiV.y + resT.position});
    bottomUnfiltered.push_back({(double)x, roiV.y + resB.position});
  }

  auto topPoints = FilterUtils::applyConsistencyFilter(topUnfiltered);
  auto bottomPoints = FilterUtils::applyConsistencyFilter(bottomUnfiltered);

  double diameterPx = 0.0;
  bool vValid = false;
  if (topPoints.size() >= 20 && bottomPoints.size() >= 20) {
    GeometryFit::RANSACConfig cfg;
    cfg.inlierTol = 2.0;
    cfg.maxIterations = 500;
    auto resT = GeometryFit::fitLineRANSAC(topPoints, cfg);
    auto resB = GeometryFit::fitLineRANSAC(bottomPoints, cfg);
    if (resT.valid && resB.valid) {
      Eigen::Vector2d normalT(-resT.line.direction.y(),
                              resT.line.direction.x());
      diameterPx = std::abs(
          (resB.line.point - resT.line.point).dot(normalT.normalized()));
      vValid = true;
    }
  }

  // -- Pipeline 2: Horizontal Caliper (Shaft Length) --
  const cv::Rect roiH = windows.horizontal;
  auto hResult = HorizontalCaliper::run(img, roiH, config_.nRays, config_.subpixelMethod);

  // -- ZERO-TRUST CALCULATION (resolution-adaptive) --
  result.scaleX = calib.scaleX;
  result.scaleY = calib.scaleY;

  result.lengthMm = hResult.valid ? (hResult.diameter * calib.scaleX) : 0.0;
  result.diameterMm = vValid ? (diameterPx * calib.scaleY) : 0.0;

  result.lengthPx = hResult.valid ? hResult.diameter : 0.0;
  result.diameterPx = vValid ? diameterPx : 0.0;

  // Tolerances come from the part spec (decision/specs/*.json).
  const Spec &spec = config_.spec;
  bool lengthMatch = spec.shaftLength.within(result.lengthMm);
  bool diamMatch = spec.shaftDiameter.within(result.diameterMm);

  // Ratio Check (Bolt Geometric Signature)
  double ratio =
      (result.diameterMm > 0) ? (result.lengthMm / result.diameterMm) : 0;
  bool isBoltGeometry = (ratio > spec.minRatio && ratio < spec.maxRatio);

  result.valid =
      (hResult.valid && vValid && lengthMatch && diamMatch && isBoltGeometry);

  if (!result.valid) {
    if (!hResult.valid || !vValid) {
      result.errorMessage =
          "MEASUREMENT FAILURE: ROI detected insufficient edge pairs.";
    } else if (!isBoltGeometry) {
      result.errorMessage =
          "GEOMETRIC REJECT: Object ratio mismatch (Not a bolt profile).";
    } else {
      result.errorMessage = "METRIC REJECT: Dimensions out of tolerance.";
    }
  }

  return result;
}

} // namespace metrology
