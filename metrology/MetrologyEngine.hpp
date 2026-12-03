#pragma once

#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#if defined(_WIN32)
#if defined(bolt_metrology_EXPORTS)
#define METROLOGY_API __declspec(dllexport)
#else
#define METROLOGY_API __declspec(dllimport)
#endif
#else
#define METROLOGY_API
#endif

#include "MathUtils.h"

namespace metrology {

/// One toleranced dimension: within if nominal - minus <= value <= nominal + plus.
struct METROLOGY_API Tolerance {
  double nominal = 0.0;
  double plus = 0.0;
  double minus = 0.0;
  bool within(double v) const { return v >= nominal - minus && v <= nominal + plus; }
};

/// What a good part is: loaded from decision/specs/*.json, not compiled in.
struct METROLOGY_API Spec {
  std::string part = "M16 banjo bolt, shaft";
  Tolerance shaftLength{47.0, 0.20, 0.20};
  Tolerance shaftDiameter{15.92, 0.20, 0.20};
  double minRatio = 2.5; ///< length / diameter: is this a bolt at all?
  double maxRatio = 3.2;
};

/// Read a spec file (JSON, see decision/specs/m16_banjo.json).
/// @throws std::runtime_error if the file is missing or a field is absent.
METROLOGY_API Spec loadSpec(const std::string &path);

/// Where the two calipers look, in the 1280x800 working image.
struct METROLOGY_API CaliperWindows {
  cv::Rect vertical{800, 100, 150, 600};   ///< shaft diameter (top/bottom edges)
  cv::Rect horizontal{100, 350, 1080, 200}; ///< overall length (left/right ends)
  bool located = false;                     ///< false: fixed fixture windows
};

struct METROLOGY_API MeasurementResult {
  bool valid = false;
  double diameterMm = 0.0;
  double lengthMm = 0.0;
  double diameterPx = 0.0; ///< in the 1280x800 working image
  double lengthPx = 0.0;
  CaliperWindows windows;  ///< where the calipers looked
  double scaleX = 0.0;
  double scaleY = 0.0;
  double perspectiveBias = 0.0;
  std::string errorMessage;

  // Diagnostic images (optional, useful for overlay)
  cv::Mat verticalDiagnostic;
  cv::Mat horizontalDiagnostic;
};

struct METROLOGY_API Config {
  int nRays = 100;
  Spec spec;
  bool generateDiagnostics = true;
  MathUtils::SubpixelMethod subpixelMethod = MathUtils::SubpixelMethod::ERF_MODEL;

  // Calibration overrides (mm/px at 1280x800 processing resolution).
  // Set to 0.0 for auto-detection based on source image resolution.
  double calibScaleX = 0.0;
  double calibScaleY = 0.0;

  // Place the caliper windows on the part found in the frame (true), or use
  // the fixed windows tuned for one fixture position (false).
  bool autoLocate = true;
};

/// Find a dark back-lit part, head to the right, and place the calipers on it:
/// the diameter window on the plain shaft just left of the head, the length
/// window centred on the shaft axis across the whole part.
METROLOGY_API CaliperWindows locateCalipers(const cv::Mat &gray1280x800);

class METROLOGY_API MetrologyEngine {
public:
  MetrologyEngine(const Config &config = Config());

  /**
   * @brief Run the full inspection pipeline on an image.
   * @param image Input image (grayscale or BGR).
   * @return MeasurementResult containing metrics and status.
   */
  MeasurementResult inspect(const cv::Mat &image);

private:
  Config config_;
  std::vector<double> gaussianKernel_;
};

} // namespace metrology
