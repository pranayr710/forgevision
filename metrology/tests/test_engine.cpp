// The whole engine on rendered parts whose dimensions are known exactly.
#include "MetrologyEngine.hpp"
#include "synthetic.hpp"

#include <gtest/gtest.h>

#include <fstream>

namespace {

// A 1280x800 frame: the working resolution, so no resize happens and the
// rendered pixel geometry is what the engine sees. The shaft spans both
// caliper ROIs (vertical x 800-950 / y 100-700, horizontal x 100-1180 / y 350-550).
constexpr double L = 200.30, R = 1050.62, T = 280.25, B = 619.81;

metrology::Config pixelConfig() {
  metrology::Config c;
  c.calibScaleX = 1.0; // 1 "mm" per pixel: results read directly in pixels
  c.calibScaleY = 1.0;
  c.generateDiagnostics = false;
  return c;
}

} // namespace

TEST(Engine, MeasuresRenderedShaftToSubPixel) {
  for (auto method : {MathUtils::SubpixelMethod::ERF_MODEL,
                      MathUtils::SubpixelMethod::PARABOLIC}) {
    auto cfg = pixelConfig();
    cfg.subpixelMethod = method;
    const auto r =
        metrology::MetrologyEngine(cfg).inspect(synth::shaftImage({1280, 800}, L, R, T, B));
    EXPECT_NEAR(r.lengthPx, R - L, 0.05);
    EXPECT_NEAR(r.diameterPx, B - T, 0.05);
  }
}

TEST(Engine, NoisyShaftStaysWithinATenthOfAPixel) {
  const auto r = metrology::MetrologyEngine(pixelConfig())
                     .inspect(synth::shaftImage({1280, 800}, L, R, T, B, 1.2, 225, 30, 3.0));
  EXPECT_NEAR(r.lengthPx, R - L, 0.1);
  EXPECT_NEAR(r.diameterPx, B - T, 0.1);
}

TEST(Engine, VerdictFollowsTheSpecNotHardCodedNumbers) {
  // Choose scales so the rendered shaft is exactly nominal, then move the
  // nominal away and watch the verdict change.
  auto cfg = pixelConfig();
  cfg.spec.shaftLength = {47.0, 0.2, 0.2};
  cfg.spec.shaftDiameter = {15.92, 0.2, 0.2};
  cfg.calibScaleX = 47.0 / (R - L);
  cfg.calibScaleY = 15.92 / (B - T);
  const auto img = synth::shaftImage({1280, 800}, L, R, T, B);
  auto good = metrology::MetrologyEngine(cfg).inspect(img);
  EXPECT_TRUE(good.valid) << good.errorMessage;
  EXPECT_NEAR(good.lengthMm, 47.0, 0.005);
  EXPECT_NEAR(good.diameterMm, 15.92, 0.005);

  cfg.spec.shaftLength = {46.5, 0.2, 0.2};
  auto bad = metrology::MetrologyEngine(cfg).inspect(img);
  EXPECT_FALSE(bad.valid);
  EXPECT_NE(bad.errorMessage.find("tolerance"), std::string::npos);
}

TEST(Engine, BlankFrameIsAMeasurementFailureNotAMeasurement) {
  const cv::Mat blank(800, 1280, CV_8UC1, cv::Scalar(200));
  const auto r = metrology::MetrologyEngine(pixelConfig()).inspect(blank);
  EXPECT_FALSE(r.valid);
  EXPECT_NE(r.errorMessage.find("MEASUREMENT FAILURE"), std::string::npos);
}

TEST(Spec, LoadsTheShippedSpec) {
  const auto s = metrology::loadSpec(FORGEVISION_SPEC_DIR "/m16_banjo.json");
  EXPECT_DOUBLE_EQ(s.shaftLength.nominal, 47.0);
  EXPECT_DOUBLE_EQ(s.shaftDiameter.nominal, 15.92);
  EXPECT_DOUBLE_EQ(s.shaftDiameter.plus, 0.20);
  EXPECT_TRUE(s.shaftLength.within(47.19));
  EXPECT_FALSE(s.shaftLength.within(47.21));
}

TEST(Spec, MissingFileOrFieldIsAnError) {
  EXPECT_THROW(metrology::loadSpec("/nonexistent/spec.json"), std::runtime_error);
  const std::string p = ::testing::TempDir() + "bad_spec.json";
  std::ofstream(p) << R"({"shaft_length": {"nominal": 47.0}})";
  EXPECT_THROW(metrology::loadSpec(p), std::runtime_error);
}

// The calipers follow the part: the same bolt measures the same wherever it
// sits on the belt. With fixed windows a shift moved the diameter window onto
// the head (bench/metrology_repeatability.py, frame 11).
TEST(Engine, LocatedWindowsMakeTheMeasurementTranslationInvariant) {
  const double len = 760.4, dia = 249.3;
  for (double dx : {-160.0, -40.0, 0.0, 95.0}) {
    const double l = 260.2 + dx, hl = l + 540.0, r = l + len;
    const double t = 400.0 - dia / 2, b = 400.0 + dia / 2;
    const cv::Mat img = synth::boltImage({1280, 800}, l, hl, r, t, b, 205.0, 595.0);
    const auto res = metrology::MetrologyEngine(pixelConfig()).inspect(img);
    ASSERT_TRUE(res.windows.located) << "dx " << dx;
    EXPECT_NEAR(res.lengthPx, len, 0.1) << "dx " << dx;
    EXPECT_NEAR(res.diameterPx, dia, 0.1) << "dx " << dx;
    // and the diameter window is on the shaft, left of the head
    EXPECT_LT(res.windows.vertical.br().x, hl) << "dx " << dx;
  }
}

TEST(Engine, NoPartInViewFallsBackToFixedWindows) {
  const cv::Mat blank(800, 1280, CV_8UC1, cv::Scalar(210));
  EXPECT_FALSE(metrology::locateCalipers(blank).located);
}
