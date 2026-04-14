/**
 * continuous_grab.cpp
 *
 * Opens the first available MindVision camera, streams frames continuously,
 * and displays a live preview using OpenCV highgui.
 *
 * Press 'q' or ESC to quit.
 *
 * Build / run the same way as enumerate_cameras.
 */

#include "InspectionCamera.hpp"
#include "InspectionCameraManager.hpp"

#include <atomic>
#include <csignal>
#include <iostream>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

static std::atomic<bool> g_quit{false};

static void onSigint(int) { g_quit = true; }

int main(int argc, char* argv[])
{
    std::signal(SIGINT, onSigint);

    try {
        inspection::InspectionCameraManager mgr;

        // ---- configure ----
        inspection::CameraParameters params;
        params.exposureTimeUs = 10000.0;   // 10 ms
        params.analogGainX    = 1.0f;
        params.frameRateHz    = 30;
        params.outputFormat   = inspection::OutputFormat::BGR8;
        params.reconnectAttempts = 5;
        params.grabTimeoutMs     = 3000;

        // Optional: pick by serial from argv
        std::shared_ptr<inspection::InspectionCamera> cam;
        if (argc > 1) {
            std::cout << "Opening camera with serial: " << argv[1] << '\n';
            cam = mgr.openBySerial(argv[1], params);
        } else {
            cam = mgr.openFirstCamera(params);
        }

        // ---- callbacks ----
        std::atomic<uint64_t> frameCount{0};

        cam->setFrameCallback(
            [&](const cv::Mat& img, uint64_t id, uint64_t /*tsMs*/) {
                ++frameCount;
                cv::imshow("InspectionCamera", img);
                if (cv::waitKey(1) == 'q' || cv::waitKey(1) == 27)
                    g_quit = true;
                (void)id;
            });

        cam->setErrorCallback([](const std::string& msg) {
            std::cerr << "[Camera Error] " << msg << '\n';
        });

        cam->setReconnectCallback([](const std::string& serial) {
            std::cout << "[Reconnected] serial=" << serial << '\n';
        });

        cam->setAutoReconnect(true);

        // ---- stream ----
        cam->startGrabbing();
        std::cout << "Streaming… press Ctrl+C or 'q' in the preview window to stop.\n";

        while (!g_quit) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }

        cam->stopGrabbing();
        cam->close();

        std::cout << "Total frames captured: " << frameCount << '\n';
        cv::destroyAllWindows();

    } catch (const std::exception& e) {
        std::cerr << "Fatal: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
