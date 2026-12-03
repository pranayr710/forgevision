#pragma once
// Edge-density part-presence check behind the "virtual trigger": a part in
// the detection window adds edges, an empty belt does not. Shared by the
// Pylon driver and the simulator so both trigger on exactly the same rule.

#include "CameraParameters.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace basler_driver {

/// The detection window: the configured ROI, or the centre 40% of the frame
/// when none is set, clamped to the frame.
inline cv::Rect detectionRect(const cv::Size &frame, const ROI &roi) {
  cv::Rect r;
  if (roi.width <= 0 || roi.height <= 0) {
    r.width = static_cast<int>(frame.width * 0.4);
    r.height = static_cast<int>(frame.height * 0.4);
    r.x = (frame.width - r.width) / 2;
    r.y = (frame.height - r.height) / 2;
  } else {
    r = cv::Rect(static_cast<int>(roi.offsetX), static_cast<int>(roi.offsetY),
                 static_cast<int>(roi.width), static_cast<int>(roi.height));
  }
  return r & cv::Rect(0, 0, frame.width, frame.height);
}

/// Percentage of Canny edge pixels inside the detection window (0..100).
inline double edgeDensityPercent(const cv::Mat &frame, const ROI &roi) {
  if (frame.empty())
    return 0.0;
  cv::Mat gray;
  if (frame.channels() == 3)
    cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
  else
    gray = frame;
  const cv::Rect r = detectionRect(gray.size(), roi);
  if (r.area() <= 0)
    return 0.0;
  cv::Mat edges;
  cv::Canny(gray(r), edges, 50, 150);
  return 100.0 * cv::countNonZero(edges) / static_cast<double>(r.area());
}

} // namespace basler_driver
