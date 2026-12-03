/// multi_camera.cpp
///
/// Opens ALL connected Basler cameras simultaneously (different parameters
/// per camera type), grabs from each in its own thread, and displays
/// a tiled OpenCV window.

#include "BaslerCamera.hpp"
#include "BaslerCameraManager.hpp"

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <atomic>
#include <csignal>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>

using namespace basler_driver;

static std::atomic<bool> g_stop{false};
static void sigHandler(int) { g_stop.store(true); }

// Shared display buffer
static std::mutex g_displayMutex;
static std::vector<cv::Mat> g_latestFrames;
static std::vector<std::string> g_cameraLabels;
static std::atomic<bool> g_displayDirty{false};

// ---------------------------------------------------------------------------
static cv::Mat tileCameras(const std::vector<cv::Mat> &frames,
                           const std::vector<std::string> &labels,
                           int tileW = 640, int tileH = 480) {
  if (frames.empty())
    return {};

  const int N = static_cast<int>(frames.size());
  const int cols = std::min(N, 4);
  const int rows = (N + cols - 1) / cols;

  cv::Mat canvas(rows * tileH, cols * tileW, CV_8UC3, cv::Scalar(20, 20, 20));

  for (int i = 0; i < N; ++i) {
    int r = i / cols, c = i % cols;
    cv::Rect roi(c * tileW, r * tileH, tileW, tileH);

    if (!frames[i].empty()) {
      cv::Mat resized;
      cv::resize(frames[i], resized, cv::Size(tileW, tileH));
      if (resized.channels() == 1)
        cv::cvtColor(resized, resized, cv::COLOR_GRAY2BGR);
      resized.copyTo(canvas(roi));
    }

    // Label overlay
    if (i < static_cast<int>(labels.size())) {
      cv::putText(canvas, labels[i], cv::Point(c * tileW + 8, r * tileH + 24),
                  cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 100), 1,
                  cv::LINE_AA);
    }
  }
  return canvas;
}

// ---------------------------------------------------------------------------
int main() {
  std::signal(SIGINT, sigHandler);
  std::signal(SIGTERM, sigHandler);

  BaslerCameraManager manager;
  manager.printDeviceList();

  auto devices = manager.enumerateDevices();
  if (devices.empty()) {
    std::cerr << "No cameras found.\n";
    return 1;
  }

  // Allocate display buffers
  g_latestFrames.resize(devices.size());
  g_cameraLabels.resize(devices.size());
  for (std::size_t i = 0; i < devices.size(); ++i)
    g_cameraLabels[i] =
        devices[i].modelName + " [" + devices[i].serialNumber + "]";

  // -----------------------------------------------------------------------
  // Open all cameras with type-specific parameters
  // -----------------------------------------------------------------------
  std::vector<std::shared_ptr<BaslerCamera>> cameras;
  cameras.reserve(devices.size());

  for (std::size_t i = 0; i < devices.size(); ++i) {
    CameraParameters params;
    params.triggerMode = TriggerMode::Off;
    params.autoExposure = AutoMode::Continuous;
    params.autoGain = AutoMode::Continuous;
    params.frameRateFps = 20.0;
    params.enableFrameRate = true;
    params.grabTimeoutMs = 5000;
    params.reconnectAttempts = 5;

    // GigE-specific tuning
    if (devices[i].type == CameraType::GigE) {
      params.packetSize = 9000; // jumbo frames
      params.interPacketDelay = 1000;
    }

    try {
      auto cam = manager.openCamera(devices[i], params);

      const std::size_t idx = i; // capture for lambda
      cam->setFrameCallback(
          [idx](const cv::Mat &frame, uint64_t /*n*/, uint64_t /*ts*/,
              bool /*isPartPresent*/) {
            std::lock_guard<std::mutex> lk(g_displayMutex);
            g_latestFrames[idx] = frame.clone();
            g_displayDirty.store(true);
          });

      cam->setErrorCallback([idx](const std::string &msg) {
        std::cerr << "[Cam " << idx << " ERROR] " << msg << '\n';
      });

      cam->setReconnectCallback([idx](const std::string &sn) {
        std::cout << "[Cam " << idx << " RECONNECTED] " << sn << '\n';
      });

      cam->setAutoReconnect(true, 5, 2000.0);
      cam->startGrabbing();
      cameras.push_back(cam);
    } catch (const std::exception &e) {
      std::cerr << "Could not open " << devices[i].serialNumber << ": "
                << e.what() << '\n';
    }
  }

  if (cameras.empty()) {
    std::cerr << "No cameras could be opened.\n";
    return 1;
  }

  std::cout << "Grabbing from " << cameras.size()
            << " camera(s). Press 'q' to quit.\n";

  // -----------------------------------------------------------------------
  // Display loop
  // -----------------------------------------------------------------------
  while (!g_stop.load()) {
    if (g_displayDirty.exchange(false)) {
      std::vector<cv::Mat> frames;
      std::vector<std::string> labels;
      {
        std::lock_guard<std::mutex> lk(g_displayMutex);
        frames = g_latestFrames;
        labels = g_cameraLabels;
      }
      cv::Mat tiled = tileCameras(frames, labels);
      if (!tiled.empty())
        cv::imshow("All Cameras", tiled);
    }

    int key = cv::waitKey(33);
    if ((key & 0xFF) == 'q' || (key & 0xFF) == 27)
      g_stop.store(true);
  }

  // -----------------------------------------------------------------------
  // Shutdown
  // -----------------------------------------------------------------------
  std::cout << "Stopping all cameras...\n";
  manager.closeAll();
  cv::destroyAllWindows();
  return 0;
}
