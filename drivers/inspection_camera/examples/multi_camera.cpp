/**
 * multi_camera.cpp
 *
 * Opens all connected MindVision cameras simultaneously and tiles their live
 * output into a single OpenCV window.
 *
 * Press 'q' or ESC to quit.
 */

#include "InspectionCamera.hpp"
#include "InspectionCameraManager.hpp"

#include <atomic>
#include <csignal>
#include <iostream>
#include <mutex>
#include <vector>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

static std::atomic<bool> g_quit{false};
static void onSigint(int) { g_quit = true; }

int main()
{
    std::signal(SIGINT, onSigint);

    try {
        inspection::InspectionCameraManager mgr;
        auto devices = mgr.enumerateDevices();

        if (devices.empty()) {
            std::cerr << "No cameras found.\n";
            return 1;
        }

        std::cout << "Opening " << devices.size() << " camera(s)…\n";

        // ---- shared frame store ----
        std::mutex                frameMtx;
        std::vector<cv::Mat>      lastFrames(devices.size());
        std::vector<uint64_t>     frameIds(devices.size(), 0);

        // ---- parameters ----
        inspection::CameraParameters params;
        params.exposureTimeUs    = 8000.0;
        params.analogGainX       = 1.0f;
        params.frameRateHz       = 25;
        params.outputFormat      = inspection::OutputFormat::BGR8;
        params.reconnectAttempts = 3;

        // ---- open all cameras ----
        std::vector<std::shared_ptr<inspection::InspectionCamera>> cameras;
        for (size_t i = 0; i < devices.size(); ++i) {
            auto cam = mgr.openCamera(devices[i], params);

            cam->setFrameCallback(
                [&frameMtx, &lastFrames, &frameIds, i]
                (const cv::Mat& img, uint64_t id, uint64_t /*ts*/) {
                    std::lock_guard<std::mutex> lk(frameMtx);
                    lastFrames[i] = img.clone();
                    frameIds[i]   = id;
                });

            cam->setReconnectCallback([i](const std::string& sn) {
                std::cout << "Camera " << i << " reconnected (" << sn << ")\n";
            });
            cam->setAutoReconnect(true);
            cam->startGrabbing();
            cameras.push_back(cam);
        }

        // ---- display loop ----
        const int THUMB_W = 640;
        const int THUMB_H = 480;

        while (!g_quit) {
            std::vector<cv::Mat> thumbs;
            {
                std::lock_guard<std::mutex> lk(frameMtx);
                for (size_t i = 0; i < devices.size(); ++i) {
                    cv::Mat thumb;
                    if (lastFrames[i].empty()) {
                        thumb = cv::Mat(THUMB_H, THUMB_W, CV_8UC3, cv::Scalar(30, 30, 30));
                        cv::putText(thumb, "Waiting…", {20, THUMB_H / 2},
                                    cv::FONT_HERSHEY_SIMPLEX, 1.0,
                                    cv::Scalar(200, 200, 200), 2);
                    } else {
                        cv::Mat src = lastFrames[i];
                        if (src.channels() == 1)
                            cv::cvtColor(src, src, cv::COLOR_GRAY2BGR);
                        cv::resize(src, thumb, {THUMB_W, THUMB_H});
                    }
                    // Annotate with camera index
                    cv::putText(thumb,
                                "cam" + std::to_string(i) +
                                " sn:" + devices[i].serialNumber,
                                {8, 24}, cv::FONT_HERSHEY_SIMPLEX, 0.6,
                                cv::Scalar(0, 255, 0), 2);
                    thumbs.push_back(thumb);
                }
            }

            // Tile horizontally (wrap after 4)
            cv::Mat row, canvas;
            for (size_t i = 0; i < thumbs.size(); ++i) {
                if (row.empty()) row = thumbs[i];
                else cv::hconcat(row, thumbs[i], row);
                if ((i + 1) % 4 == 0 || i + 1 == thumbs.size()) {
                    if (canvas.empty()) canvas = row;
                    else cv::vconcat(canvas, row, canvas);
                    row = cv::Mat();
                }
            }

            cv::imshow("MultiCamera – InspectionCamera", canvas);
            int key = cv::waitKey(30);
            if (key == 'q' || key == 27) g_quit = true;
        }

        // ---- shutdown ----
        mgr.closeAll();
        cv::destroyAllWindows();

    } catch (const std::exception& e) {
        std::cerr << "Fatal: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
