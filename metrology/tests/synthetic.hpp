// Synthetic edges and parts with exactly known geometry, for testing the
// sub-pixel and caliper code without a camera.
#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <random>
#include <vector>

namespace synth {

/// Intensity of an ideal blurred step at x: lo + (hi-lo) * Phi((x - edge)/sigma),
/// integrated over the pixel [x-0.5, x+0.5] the way a sensor integrates light.
inline double stepPixel(double x, double edge, double sigma, double lo, double hi) {
  auto cdfInt = [&](double u) { // integral of Phi((t-edge)/sigma) dt
    const double z = (u - edge) / sigma;
    const double Phi = 0.5 * std::erfc(-z / std::sqrt(2.0));
    const double phi = std::exp(-0.5 * z * z) / std::sqrt(2.0 * M_PI);
    return (u - edge) * Phi + sigma * phi;
  };
  const double frac = cdfInt(x + 0.5) - cdfInt(x - 0.5);
  return lo + (hi - lo) * frac;
}

/// A 1-D profile of n pixels with one edge at `edge` (pixel-centre coordinates),
/// optional Gaussian noise (grey levels, fixed seed) and 8-bit quantisation.
inline std::vector<double> edgeProfile(int n, double edge, double sigma = 1.2,
                                       double lo = 40, double hi = 220,
                                       double noise = 0.0, unsigned seed = 7,
                                       bool quantise = true) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> N(0.0, noise > 0 ? noise : 1.0);
  std::vector<double> p(n);
  for (int i = 0; i < n; ++i) {
    double v = stepPixel(i, edge, sigma, lo, hi);
    if (noise > 0)
      v += N(rng);
    if (quantise)
      v = std::round(std::clamp(v, 0.0, 255.0));
    p[i] = v;
  }
  return p;
}

/// A dark, back-lit rectangle ("shaft") on a bright field, 8-bit, with the
/// given sub-pixel edges. Each pixel is the product of two 1-D step
/// integrals, which is exact for an axis-aligned rectangle.
inline cv::Mat shaftImage(cv::Size size, double left, double right, double top,
                          double bottom, double sigma = 1.0, double bright = 225,
                          double dark = 30, double noise = 0.0, unsigned seed = 11) {
  std::vector<double> inX(size.width), inY(size.height);
  for (int x = 0; x < size.width; ++x)
    inX[x] = stepPixel(x, left, sigma, 0, 1) - stepPixel(x, right, sigma, 0, 1);
  for (int y = 0; y < size.height; ++y)
    inY[y] = stepPixel(y, top, sigma, 0, 1) - stepPixel(y, bottom, sigma, 0, 1);
  std::mt19937 rng(seed);
  std::normal_distribution<double> N(0.0, noise > 0 ? noise : 1.0);
  cv::Mat img(size, CV_8UC1);
  for (int y = 0; y < size.height; ++y)
    for (int x = 0; x < size.width; ++x) {
      double v = bright - (bright - dark) * inX[x] * inY[y];
      if (noise > 0)
        v += N(rng);
      img.at<uchar>(y, x) = cv::saturate_cast<uchar>(std::round(v));
    }
  return img;
}

/// A bolt silhouette: shaft [left, headLeft) x [top, bottom] plus a taller
/// head [headLeft, right] x [headTop, headBottom]. Overall length is
/// right - left; shaft diameter is bottom - top.
inline cv::Mat boltImage(cv::Size size, double left, double headLeft, double right,
                         double top, double bottom, double headTop, double headBottom,
                         double noise = 0.0, unsigned seed = 13) {
  cv::Mat shaft = shaftImage(size, left, headLeft + 2.0, top, bottom, 1.0, 225, 30, 0.0);
  cv::Mat head = shaftImage(size, headLeft, right, headTop, headBottom, 1.0, 225, 30, 0.0);
  cv::Mat img = cv::min(shaft, head);
  if (noise > 0) {
    cv::Mat n(size, CV_16SC1);
    cv::RNG rng(seed);
    rng.fill(n, cv::RNG::NORMAL, 0, noise);
    cv::Mat f;
    img.convertTo(f, CV_16SC1);
    f += n;
    f.convertTo(img, CV_8UC1);
  }
  return img;
}

} // namespace synth
