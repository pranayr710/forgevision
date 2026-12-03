// Sub-pixel edge location on synthetic edges whose position is known exactly.
#include "EdgePairDetector.h"
#include "GeometryFit.h"
#include "MathUtils.h"
#include "synthetic.hpp"

#include <gtest/gtest.h>

using namespace MathUtils;

namespace {

std::vector<double> kernel() {
  return {DEFAULT_KERNEL, DEFAULT_KERNEL + DEFAULT_KERNEL_SIZE};
}

struct Located {
  double parabolic, erf;
};

Located locate(const std::vector<double> &profile) {
  const auto g = computeGradient(gaussianSmooth1D(profile, kernel()));
  const int pk = findPeakGradientIndex(g);
  const auto p = parabolicInterpolate(g, pk);
  const auto e = fitEdgeModelERF(profile, pk);
  EXPECT_TRUE(p.valid) << p.reason;
  EXPECT_TRUE(e.valid) << e.reason;
  return {p.position, e.position};
}

} // namespace

// The plan's acceptance test: an 8-bit edge at x = 50.37 is recovered to
// within 0.05 px by both estimators.
TEST(SubPixel, EdgeAt50_37RecoveredWithin005px) {
  const auto r = locate(synth::edgeProfile(101, 50.37));
  EXPECT_NEAR(r.parabolic, 50.37, 0.05);
  EXPECT_NEAR(r.erf, 50.37, 0.05);
}

// Sweep the edge across a whole pixel. The parabolic peak has the known
// "pixel-locking" bias (pulled toward pixel centres); the ERF fit does not.
TEST(SubPixel, BiasAcrossOnePixelIsBounded) {
  for (double sigma : {0.8, 1.2, 2.0}) {
    double worstP = 0, worstE = 0;
    for (int k = 0; k < 20; ++k) {
      const double edge = 50.0 + 0.05 * k;
      const auto r = locate(synth::edgeProfile(101, edge, sigma));
      worstP = std::max(worstP, std::abs(r.parabolic - edge));
      worstE = std::max(worstE, std::abs(r.erf - edge));
    }
    EXPECT_LT(worstP, 0.03) << "sigma " << sigma;
    EXPECT_LT(worstE, 0.01) << "sigma " << sigma;
  }
}

TEST(SubPixel, FallingEdgeAndLowContrast) {
  // bright -> dark, 40 grey levels of contrast
  const auto r = locate(synth::edgeProfile(101, 37.81, 1.2, 200, 160));
  EXPECT_NEAR(r.parabolic, 37.81, 0.05);
  EXPECT_NEAR(r.erf, 37.81, 0.05);
}

TEST(SubPixel, NoiseRmsStaysSubTenthPixel) {
  // 2 grey levels of noise on 180 levels of contrast, 200 trials
  double sp = 0, se = 0;
  int n = 0;
  for (unsigned seed = 1; seed <= 10; ++seed)
    for (int k = 0; k < 20; ++k, ++n) {
      const double edge = 50.0 + 0.05 * k;
      const auto r = locate(synth::edgeProfile(101, edge, 1.2, 40, 220, 2.0, seed));
      sp += std::pow(r.parabolic - edge, 2);
      se += std::pow(r.erf - edge, 2);
    }
  EXPECT_LT(std::sqrt(sp / n), 0.06);
  EXPECT_LT(std::sqrt(se / n), 0.04);
}

TEST(SubPixel, ParabolicRejectsPeakAtBoundary) {
  std::vector<double> g = {9, 1, 1, 1, 1};
  EXPECT_FALSE(parabolicInterpolate(g, 0).valid);
}

// ---------------------------------------------------------------------------

std::vector<double> twoEdgeGradient(double c1, double c2) {
  // bright field, dark shaft from 30.4 to 80.7; edge contrasts c1 and c2
  std::vector<double> p(120);
  for (int i = 0; i < 120; ++i)
    p[i] = 220 - c1 * synth::stepPixel(i, 30.4, 1.2, 0, 1) +
           c2 * synth::stepPixel(i, 80.7, 1.2, 0, 1);
  return computeGradient(gaussianSmooth1D(p, kernel()));
}

TEST(EdgePair, FindsBothEdgesWhenTheFirstIsStronger) {
  const auto pr = EdgePairDetector::findEdgePairs(twoEdgeGradient(150, 100));
  ASSERT_TRUE(pr.valid);
  EXPECT_EQ(pr.firstIdx, 30);
  EXPECT_EQ(pr.secondIdx, 81);
}

// Regression: the second edge used to be searched for only AFTER the
// strongest one, so a shaft whose far edge had more contrast (uneven back
// light) lost that ray entirely.
TEST(EdgePair, FindsBothEdgesWhenTheSecondIsStronger) {
  const auto pr = EdgePairDetector::findEdgePairs(twoEdgeGradient(100, 150));
  ASSERT_TRUE(pr.valid);
  EXPECT_EQ(pr.firstIdx, 30);
  EXPECT_EQ(pr.secondIdx, 81);
}

TEST(EdgePair, SingleEdgeIsNotAPair) {
  std::vector<double> p(100);
  for (int i = 0; i < 100; ++i)
    p[i] = 220 - 150 * synth::stepPixel(i, 40.2, 1.2, 0, 1);
  EXPECT_FALSE(EdgePairDetector::findEdgePairs(
                   computeGradient(gaussianSmooth1D(p, kernel())))
                   .valid);
}

// ---------------------------------------------------------------------------

TEST(GeometryFit, RansacIgnoresOutliersAndRecoversTheLine) {
  std::vector<Eigen::Vector2d> pts;
  for (int i = 0; i < 80; ++i)
    pts.push_back({100.0 + i, 20.0 + 0.01 * i + ((i % 2) ? 0.05 : -0.05)});
  for (int i = 0; i < 20; ++i)
    pts.push_back({100.0 + 4 * i, 35.0 + i}); // 20% gross outliers
  const auto r = GeometryFit::fitLineRANSAC(pts, {500, 0.5, 42});
  ASSERT_TRUE(r.valid);
  EXPECT_NEAR(r.inlierRatio, 0.8, 0.02);
  EXPECT_NEAR(std::abs(r.line.direction.y() / r.line.direction.x()), 0.01, 1e-3);
  EXPECT_NEAR(r.line.orthogonalDistance({140.0, 20.4}), 0.0, 0.02);
}

TEST(GeometryFit, PcaIsOrthogonalNotOrdinaryLeastSquares) {
  // a near-vertical line: OLS y = a x + b would blow up, PCA does not
  std::vector<Eigen::Vector2d> pts;
  for (int i = 0; i < 50; ++i)
    pts.push_back({200.0 + 0.001 * i, 10.0 + i});
  const auto l = GeometryFit::fitLinePCA(pts);
  ASSERT_TRUE(l.valid);
  EXPECT_NEAR(std::abs(l.direction.y()), 1.0, 1e-6);
}
