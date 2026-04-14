/**
 * example_consumer/main.cpp
 *
 * Demonstrates using InspectionCameraDriver as an *installed* library via
 * find_package(InspectionCameraDriver REQUIRED).
 *
 * Build (from this directory, after installing the driver):
 *
 *   # 1. Install the driver (once)
 *   cd /path/to/inspection_camera
 *   cmake -B build -DCMAKE_INSTALL_PREFIX=/usr/local
 *   cmake --build build
 *   cmake --install build
 *
 *   # 2. Build this consumer
 *   cmake -B build -DInspectionCameraDriver_DIR=/usr/local/lib/cmake/InspectionCameraDriver
 *   cmake --build build
 *   ./build/my_inspection_app
 */

#include <InspectionCamera.hpp>
#include <InspectionCameraManager.hpp>

#include <atomic>
#include <csignal>
#include <iostream>
#include <opencv2/highgui.hpp>

// ---- graceful Ctrl-C ----
static std::atomic<bool> g_stop{false};
static void onSigint(int) { g_stop = true; }

int main()
{
    std::signal(SIGINT, onSigint);

    try {
        inspection::InspectionCameraManager manager;

        // List cameras
        auto devices = manager.enumerateDevices();
        if (devices.empty()) {
            std::cerr << "No MindVision cameras found.\n";
            return 1;
        }

        std::cout << "Available cameras:\n";
        for (const auto& d : devices)
            std::cout << "  [" << d.enumerationIndex << "] "
                      << d.modelName << " SN:" << d.serialNumber << '\n';

        // Configure
        inspection::CameraParameters params;
        params.exposureTimeUs    = 15000.0;   // 15 ms
        params.analogGainX       = 1.0f;
        params.autoExposure      = false;
        params.outputFormat      = inspection::OutputFormat::BGR8;
        params.reconnectAttempts = 5;
        params.reconnectDelayMs  = 1500;
        params.grabTimeoutMs     = 3000;

        // Open first camera
        auto cam = manager.openFirstCamera(params);
        std::cout << "Opened: " << devices.front().modelName
                  << " SN:" << devices.front().serialNumber << '\n';

        // Register frame callback
        std::atomic<int> fcount{0};
        cam->setFrameCallback([&](const cv::Mat& frame, uint64_t id, uint64_t ts) {
            ++fcount;
            cv::imshow("Consumer Preview", frame);
            if (cv::waitKey(1) == 'q') g_stop = true;
            (void)id; (void)ts;
        });

        cam->setErrorCallback([](const std::string& msg) {
            std::cerr << "[Error] " << msg << '\n';
        });

        cam->setReconnectCallback([](const std::string& sn) {
            std::cout << "[Reconnected] " << sn << '\n';
        });

        cam->setAutoReconnect(true);

        // Start streaming
        cam->startGrabbing();

        std::cout << "Streaming… Ctrl-C or 'q' in preview to stop.\n";
        while (!g_stop)
            std::this_thread::sleep_for(std::chrono::milliseconds(100));

        cam->stopGrabbing();
        cam->close();
        cv::destroyAllWindows();

        std::cout << "Done. Captured " << fcount << " frames.\n";

    } catch (const std::exception& e) {
        std::cerr << "Fatal: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
