/// continuous_grab.cpp
///
/// Demonstrates:
///   - Automatic camera discovery
///   - Opening by serial number (or first available)
///   - Setting parameters dynamically (while grabbing!)
///   - Reconnection handling
///   - Frame callback delivering a cv::Mat
///   - Start / stop grabbing
///   - Single-frame grab (one-shot mode)

#include "BaslerCamera.hpp"
#include "BaslerCameraManager.hpp"

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <atomic>
#include <chrono>
#include <csignal>
#include <iostream>
#include <thread>

using namespace basler_driver;

// ---------------------------------------------------------------------------
// Global stop flag (set by Ctrl-C)
// ---------------------------------------------------------------------------
static std::atomic<bool> g_stop{false};

static void sigHandler(int) { g_stop.store(true); }

// ---------------------------------------------------------------------------
int main(int argc, char *argv[]) {
  std::signal(SIGINT, sigHandler);
  std::signal(SIGTERM, sigHandler);

  // -----------------------------------------------------------------------
  // 1. Create manager and enumerate devices
  // -----------------------------------------------------------------------
  BaslerCameraManager manager;
  manager.printDeviceList();

  auto devices = manager.enumerateDevices();
  if (devices.empty()) {
    std::cerr << "No Basler cameras found.\n";
    return 1;
  }

  // -----------------------------------------------------------------------
  // 2. Build initial parameters
  // -----------------------------------------------------------------------
  CameraParameters params;
  params.exposureTimeUs = 10000.0; // 10 ms
  params.gainDb = 0.0;
  params.frameRateFps = 30.0;
  params.enableFrameRate = true;
  params.autoExposure = AutoMode::Off;
  params.autoGain = AutoMode::Off;
  params.pixelFormat = PixelFormat::BayerRG8; // colour camera
  params.triggerMode = TriggerMode::Off;      // free-run
  params.reconnectAttempts = 10;
  params.reconnectDelayMs = 2000.0;
  params.grabTimeoutMs = 5000;

  // Optional: restrict ROI to centre 1280×1024
  // params.roi = ROI{320, 212, 1280, 1024};

  // -----------------------------------------------------------------------
  // 3. Open camera (by serial from argv[1], or first found)
  // -----------------------------------------------------------------------
  std::shared_ptr<BaslerCamera> cam;
  try {
    if (argc > 1)
      cam = manager.openBySerial(argv[1], params);
    else
      cam = manager.openFirstCamera(params);
  } catch (const std::exception &e) {
    std::cerr << "Failed to open camera: " << e.what() << '\n';
    return 1;
  }

  // -----------------------------------------------------------------------
  // 4. Register callbacks
  // -----------------------------------------------------------------------
  std::atomic<uint64_t> frameCount{0};
  auto lastFpsTime = std::chrono::steady_clock::now();

  cam->setFrameCallback([&](const cv::Mat &frame, uint64_t frameNr,
                            uint64_t /*ts*/, bool /*isPartPresent*/) {
    ++frameCount;

    // Display the frame
    cv::imshow("Basler Camera", frame);
    char key = static_cast<char>(cv::waitKey(1));
    if (key == 'q' || key == 27 /*ESC*/)
      g_stop.store(true);

    // Console FPS every 100 frames
    if (frameNr % 100 == 0) {
      auto now = std::chrono::steady_clock::now();
      double elapsed = std::chrono::duration<double>(now - lastFpsTime).count();
      if (elapsed > 0.0)
        std::cout << "[Frame " << frameNr << "] FPS: " << 100.0 / elapsed
                  << '\n';
      lastFpsTime = now;
    }
  });

  cam->setErrorCallback(
      [](const std::string &msg) { std::cerr << "[ERROR] " << msg << '\n'; });

  cam->setReconnectCallback([](const std::string &sn) {
    std::cout << "[RECONNECTED] Camera " << sn << " is back online.\n";
  });

  // -----------------------------------------------------------------------
  // 5. Start grabbing
  // -----------------------------------------------------------------------
  cam->startGrabbing();
  std::cout << "Grabbing started. Press 'q' / Ctrl-C to quit.\n";
  std::cout << "  'e' – increase exposure by 5 ms\n";
  std::cout << "  'g' – increase gain by 1 dB\n";
  std::cout << "  's' – stop and restart grabbing\n";
  std::cout << "  'S' – grab single frame (one-shot)\n";

  // -----------------------------------------------------------------------
  // 6. Main loop: dynamic parameter changes driven by keyboard
  // -----------------------------------------------------------------------
  while (!g_stop.load()) {
    // Non-blocking key processed inside the frame callback via cv::waitKey.
    // Also process here for parameters that don't need a frame to be showing.
    int key = cv::waitKey(33); // ~30 Hz polling

    switch (key & 0xFF) {
    case 'q':
    case 27:
      g_stop.store(true);
      break;

    case 'e': {
      // Dynamically raise exposure while running
      double cur = cam->getExposureTime();
      double next = cur + 5000.0;
      cam->setExposureTime(next);
      std::cout << "Exposure set to " << next << " µs\n";
      break;
    }
    case 'E': {
      double cur = cam->getExposureTime();
      double next = std::max(100.0, cur - 5000.0);
      cam->setExposureTime(next);
      std::cout << "Exposure set to " << next << " µs\n";
      break;
    }
    case 'g': {
      double cur = cam->getGain();
      cam->setGain(cur + 1.0);
      std::cout << "Gain set to " << (cur + 1.0) << " dB\n";
      break;
    }
    case 'G': {
      double cur = cam->getGain();
      cam->setGain(std::max(0.0, cur - 1.0));
      std::cout << "Gain set to " << std::max(0.0, cur - 1.0) << " dB\n";
      break;
    }
    case 'a':
      // Toggle auto-exposure
      cam->setAutoExposure(AutoMode::Continuous);
      std::cout << "Auto-exposure ON\n";
      break;
    case 'A':
      cam->setAutoExposure(AutoMode::Off);
      std::cout << "Auto-exposure OFF\n";
      break;
    case 'r': {
      // Reset ROI to full sensor
      ROI fullSensor{0, 0, 0, 0}; // 0 = use max
      cam->setROI(fullSensor);
      std::cout << "ROI reset to full sensor\n";
      break;
    }
    case 's': {
      // Stop and restart grab
      std::cout << "Stopping grab...\n";
      cam->stopGrabbing();
      std::this_thread::sleep_for(std::chrono::milliseconds(500));
      std::cout << "Restarting grab...\n";
      cam->startGrabbing();
      break;
    }
    case 'S': {
      // One-shot single frame (stops continuous grab temporarily)
      cam->stopGrabbing();
      cam->setTriggerMode(TriggerMode::Software);
      cv::Mat frame = cam->grabSingle();
      if (!frame.empty()) {
        cv::imwrite("single_frame.png", frame);
        std::cout << "Single frame saved to single_frame.png\n";
        cv::imshow("Single Grab", frame);
      }
      cam->setTriggerMode(TriggerMode::Off);
      cam->startGrabbing();
      break;
    }
    case 'i': {
      // Print current device info
      DeviceInfo info = cam->getDeviceInfo();
      std::cout << "\n--- Device Info ---\n"
                << "Model  : " << info.modelName << '\n'
                << "Serial : " << info.serialNumber << '\n'
                << "Type   : "
                << (info.type == CameraType::GigE ? "GigE" : "USB") << '\n';
      if (!info.ipAddress.empty())
        std::cout << "IP     : " << info.ipAddress << '\n';
      auto p = cam->getParameters();
      std::cout << "Exposure: " << *p.exposureTimeUs << " µs\n"
                << "Gain    : " << *p.gainDb << " dB\n"
                << "FPS     : " << *p.frameRateFps << '\n'
                << "ROI     : " << p.roi->offsetX << ',' << p.roi->offsetY
                << ' ' << p.roi->width << 'x' << p.roi->height << '\n';
      break;
    }
    default:
      break;
    }
  }

  // -----------------------------------------------------------------------
  // 7. Clean shutdown
  // -----------------------------------------------------------------------
  std::cout << "\nShutting down...\n";
  cam->stopGrabbing();
  cam->close();
  cv::destroyAllWindows();

  std::cout << "Total frames grabbed: " << frameCount.load() << '\n';
  return 0;
}
