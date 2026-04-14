// main.cpp – minimal consumer application
// Demonstrates using the installed BaslerCameraDriver via find_package only.
// No mention of Pylon or OpenCV include paths needed here – they are
// all transitively inherited from BaslerCamera::basler_camera.

#include <basler_camera/BaslerCamera.hpp>
#include <basler_camera/BaslerCameraManager.hpp>

#include <opencv2/highgui.hpp>

#include <atomic>
#include <chrono>
#include <csignal>
#include <iostream>
#include <thread>

static std::atomic<bool> g_stop{false};
static void onSignal(int) { g_stop.store(true); }

int main() {
  std::signal(SIGINT, onSignal);
  std::signal(SIGTERM, onSignal);

  basler_driver::BaslerCameraManager manager;

  // List everything that is reachable
  manager.printDeviceList();

  auto devices = manager.enumerateDevices();
  if (devices.empty()) {
    std::cerr << "No Basler cameras found on this machine.\n";
    return 1;
  }

  // Build parameters
  basler_driver::CameraParameters params;
  params.exposureTimeUs = 8000.0; // 8 ms
  params.gainDb = 0.0;
  params.frameRateFps = 30.0;
  params.enableFrameRate = true;
  params.triggerMode = basler_driver::TriggerMode::Off;

  // Open the first available camera
  auto cam = manager.openFirstCamera(params);

  std::atomic<uint64_t> count{0};
  cam->setFrameCallback([&](const cv::Mat &frame, uint64_t n, uint64_t /*ts*/) {
    ++count;
    cv::imshow("BaslerCamera", frame);
    if ((cv::waitKey(1) & 0xFF) == 'q')
      g_stop.store(true);
  });

  cam->setErrorCallback(
      [](const std::string &msg) { std::cerr << "[ERROR] " << msg << '\n'; });

  cam->startGrabbing();
  std::cout << "Grabbing – press q or Ctrl-C to stop.\n";

  while (!g_stop.load())
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

  cam->stopGrabbing();
  cam->close();
  cv::destroyAllWindows();

  std::cout << "Frames received: " << count.load() << '\n';
  return 0;
}
