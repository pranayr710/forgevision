// Camera simulator: the BaslerCamera interface without the Pylon SDK.
//
// Built when the SDK is not installed (or with -DSIMULATED_CAMERA=ON), so the
// runtime, the examples and CI run on any machine. Frames come from
//
//   * FORGEVISION_SIM_FRAMES=<dir>  -- every .png/.jpg/.jpeg/.bmp/.tif in the
//     directory, in name order, looped; or
//   * a generated frame otherwise -- a dark bolt silhouette on a bright
//     back-lit field, entering and leaving the view so the virtual trigger
//     has something to fire on.
//
// Parameters are stored and read back, so code that sets exposure and then
// reads it sees the value it set. Nothing here pretends to model sensor
// physics: exposure and gain do not change the pixels.

#include "BaslerCamera.hpp"
#include "PartPresence.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <thread>
#include <vector>

namespace basler_driver {

namespace {

std::vector<std::string> simFrameFiles() {
  std::vector<std::string> files;
  const char *dir = std::getenv("FORGEVISION_SIM_FRAMES");
  if (!dir || !*dir)
    return files;
  std::error_code ec;
  for (const auto &e : std::filesystem::directory_iterator(dir, ec)) {
    std::string ext = e.path().extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp" ||
        ext == ".tif" || ext == ".tiff")
      files.push_back(e.path().string());
  }
  std::sort(files.begin(), files.end());
  return files;
}

/// A back-lit bolt silhouette whose x position sweeps across the frame.
cv::Mat syntheticFrame(uint64_t frameNr, int width, int height) {
  cv::Mat img(height, width, CV_8UC3, cv::Scalar(235, 235, 235));
  const int period = 90; // frames per pass
  const double t = static_cast<double>(frameNr % period) / period;
  const int shaftLen = width / 3, shaftH = height / 6;
  const int x0 = static_cast<int>(-shaftLen + t * (width + 2 * shaftLen));
  const int yc = height / 2;
  cv::rectangle(img, {x0, yc - shaftH / 2, shaftLen, shaftH},
                cv::Scalar(25, 25, 25), cv::FILLED);
  cv::rectangle(img, {x0 - shaftH / 2, yc - shaftH, shaftH / 2, 2 * shaftH},
                cv::Scalar(25, 25, 25), cv::FILLED); // head
  cv::GaussianBlur(img, img, {5, 5}, 1.2);
  return img;
}

} // namespace

BaslerCamera::BaslerCamera() {
  m_deviceInfo.modelName = "ForgeVision simulated camera";
  m_deviceInfo.vendorName = "simulator";
  m_deviceInfo.serialNumber = "SIM-0001";
  m_deviceInfo.type = CameraType::GigE;
}

BaslerCamera::~BaslerCamera() { stopGrabbing(); }

bool BaslerCamera::open(const std::string &serialNumber) {
  if (!serialNumber.empty())
    m_deviceInfo.serialNumber = serialNumber;
  m_simOpen = true;
  return true;
}

bool BaslerCamera::open(const DeviceInfo &info) {
  m_deviceInfo = info;
  m_simOpen = true;
  return true;
}

void BaslerCamera::close() {
  stopGrabbing();
  m_simOpen = false;
}

bool BaslerCamera::isOpen() const { return m_simOpen; }

void BaslerCamera::startGrabbing() {
  if (m_grabRunning.load())
    return;
  m_stopRequested = false;
  m_grabRunning = true;
  m_grabThread = std::thread(&BaslerCamera::grabLoop, this);
}

void BaslerCamera::stopGrabbing() {
  m_stopRequested = true;
  if (m_grabThread.joinable())
    m_grabThread.join();
  m_grabRunning = false;
}

bool BaslerCamera::isGrabbing() const { return m_grabRunning.load(); }

void BaslerCamera::grabLoop() {
  const std::vector<std::string> files = simFrameFiles();
  uint64_t frameNr = 0;

  while (!m_stopRequested.load()) {
    const auto t0 = std::chrono::steady_clock::now();
    cv::Mat frame;
    if (!files.empty()) {
      frame = cv::imread(files[frameNr % files.size()], cv::IMREAD_COLOR);
      if (frame.empty()) {
        std::lock_guard<std::mutex> lk(m_cbMutex);
        if (m_errorCb)
          m_errorCb("[sim] could not read " + files[frameNr % files.size()]);
        ++frameNr;
        continue;
      }
    } else {
      frame = grabSingle();
    }

    bool isPartPresent = false;
    {
      std::lock_guard<std::mutex> lock(m_triggerMutex);
      if (m_triggerConfig.enabled &&
          edgeDensityPercent(frame, m_triggerConfig.detectionROI) >
              m_triggerConfig.threshold) {
        const auto now = std::chrono::steady_clock::now();
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            now - m_lastTriggerTime)
                            .count();
        if (ms > m_triggerConfig.cooldownMs) {
          isPartPresent = true;
          m_lastTriggerTime = now;
        }
      }
    }

    const uint64_t ts = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();
    {
      std::lock_guard<std::mutex> lk(m_cbMutex);
      if (m_frameCb)
        m_frameCb(frame, frameNr, ts, isPartPresent);
    }
    ++frameNr;

    // Pace to the configured frame rate (30 fps when none is set).
    const double fps = getFrameRate();
    const auto period = std::chrono::microseconds(
        static_cast<int64_t>(1e6 / (fps > 0 ? fps : 30.0)));
    std::this_thread::sleep_until(t0 + period);
  }
  m_grabRunning = false;
}

cv::Mat BaslerCamera::grabSingle() {
  static uint64_t n = 0;
  const ROI r = getROI();
  const int w = r.width > 0 ? static_cast<int>(r.width) : 1280;
  const int h = r.height > 0 ? static_cast<int>(r.height) : 800;
  return syntheticFrame(n++, w, h);
}

void BaslerCamera::setFrameCallback(FrameCallback cb) {
  std::lock_guard<std::mutex> lock(m_cbMutex);
  m_frameCb = std::move(cb);
}

void BaslerCamera::setErrorCallback(ErrorCallback cb) {
  std::lock_guard<std::mutex> lock(m_cbMutex);
  m_errorCb = std::move(cb);
}

void BaslerCamera::setReconnectCallback(ReconnectCallback cb) {
  std::lock_guard<std::mutex> lock(m_cbMutex);
  m_reconnectCb = std::move(cb);
}

void BaslerCamera::setVirtualTrigger(const VirtualTriggerConfig &config) {
  std::lock_guard<std::mutex> lock(m_triggerMutex);
  m_triggerConfig = config;
}

// -- Parameters: stored, read back ---------------------------------------
void BaslerCamera::setParameters(const CameraParameters &p) {
  std::lock_guard<std::mutex> lk(m_cameraMutex);
  auto keep = [](auto &dst, const auto &src) {
    if (src)
      dst = src;
  };
  keep(m_simParams.exposureTimeUs, p.exposureTimeUs);
  keep(m_simParams.gainDb, p.gainDb);
  keep(m_simParams.blackLevelRaw, p.blackLevelRaw);
  keep(m_simParams.frameRateFps, p.frameRateFps);
  keep(m_simParams.enableFrameRate, p.enableFrameRate);
  keep(m_simParams.autoExposure, p.autoExposure);
  keep(m_simParams.autoGain, p.autoGain);
  keep(m_simParams.pixelFormat, p.pixelFormat);
  keep(m_simParams.roi, p.roi);
  keep(m_simParams.binningH, p.binningH);
  keep(m_simParams.binningV, p.binningV);
  keep(m_simParams.reverseX, p.reverseX);
  keep(m_simParams.reverseY, p.reverseY);
  keep(m_simParams.triggerMode, p.triggerMode);
  keep(m_simParams.triggerActivation, p.triggerActivation);
  keep(m_simParams.triggerDelayUs, p.triggerDelayUs);
  keep(m_simParams.packetSize, p.packetSize);
  keep(m_simParams.interPacketDelay, p.interPacketDelay);
  if (p.virtualTrigger)
    setVirtualTrigger(*p.virtualTrigger);
}

CameraParameters BaslerCamera::getParameters() const {
  std::lock_guard<std::mutex> lk(m_cameraMutex);
  return m_simParams;
}

#define SIM_SET(name, field, type)                                             \
  void BaslerCamera::name(type v) {                                            \
    std::lock_guard<std::mutex> lk(m_cameraMutex);                             \
    m_simParams.field = v;                                                     \
  }
SIM_SET(setExposureTime, exposureTimeUs, double)
SIM_SET(setGain, gainDb, double)
SIM_SET(setBlackLevel, blackLevelRaw, double)
SIM_SET(setAutoExposure, autoExposure, AutoMode)
SIM_SET(setAutoGain, autoGain, AutoMode)
SIM_SET(setPixelFormat, pixelFormat, PixelFormat)
SIM_SET(setROI, roi, const ROI &)
SIM_SET(setReverseX, reverseX, bool)
SIM_SET(setReverseY, reverseY, bool)
SIM_SET(setTriggerMode, triggerMode, TriggerMode)
SIM_SET(setTriggerActivation, triggerActivation, TriggerActivation)
SIM_SET(setTriggerDelay, triggerDelayUs, double)
SIM_SET(setPacketSize, packetSize, int64_t)
SIM_SET(setInterPacketDelay, interPacketDelay, int64_t)
#undef SIM_SET

void BaslerCamera::setAutoWhiteBalance(AutoMode) {}
void BaslerCamera::optimizeGigEBandwidth() {}
void BaslerCamera::executeSoftwareTrigger() {}

void BaslerCamera::setFrameRate(double fps, bool enable) {
  std::lock_guard<std::mutex> lk(m_cameraMutex);
  m_simParams.frameRateFps = fps;
  m_simParams.enableFrameRate = enable;
}

void BaslerCamera::setBinning(int64_t h, int64_t v) {
  std::lock_guard<std::mutex> lk(m_cameraMutex);
  m_simParams.binningH = h;
  m_simParams.binningV = v;
}

double BaslerCamera::getExposureTime() const {
  std::lock_guard<std::mutex> lk(m_cameraMutex);
  return m_simParams.exposureTimeUs.value_or(10000.0);
}

double BaslerCamera::getGain() const {
  std::lock_guard<std::mutex> lk(m_cameraMutex);
  return m_simParams.gainDb.value_or(0.0);
}

double BaslerCamera::getFrameRate() const {
  std::lock_guard<std::mutex> lk(m_cameraMutex);
  if (m_simParams.enableFrameRate.value_or(true) && m_simParams.frameRateFps)
    return *m_simParams.frameRateFps;
  return 30.0;
}

ROI BaslerCamera::getROI() const {
  std::lock_guard<std::mutex> lk(m_cameraMutex);
  return m_simParams.roi.value_or(ROI{});
}

PixelFormat BaslerCamera::getPixelFormat() const {
  std::lock_guard<std::mutex> lk(m_cameraMutex);
  return m_simParams.pixelFormat.value_or(PixelFormat::BGR8Packed);
}

DeviceInfo BaslerCamera::getDeviceInfo() const { return m_deviceInfo; }

void BaslerCamera::setAutoReconnect(bool enable, int maxAttempts,
                                    double delayMs) {
  m_autoReconnect = enable;
  m_reconnectAttempts = maxAttempts;
  m_reconnectDelayMs = delayMs;
}

} // namespace basler_driver
