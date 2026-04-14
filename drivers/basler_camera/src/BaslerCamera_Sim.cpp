#include "BaslerCamera.hpp"
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <iostream>
#include <thread>

namespace basler_driver {

BaslerCamera::BaslerCamera() {
    m_deviceInfo.modelName = "VisionOS Simulated Camera";
    m_deviceInfo.serialNumber = "SIM-12345";
    m_deviceInfo.type = CameraType::GigE;
    std::cout << "[BaslerCamera] Mock instance created.\n";
}

BaslerCamera::~BaslerCamera() {
    stopGrabbing();
}

bool BaslerCamera::open(const std::string &serialNumber) {
    std::cout << "[BaslerCamera] Mock Open: " << (serialNumber.empty() ? "First available" : serialNumber) << "\n";
    return true;
}

bool BaslerCamera::open(const DeviceInfo &info) {
    m_deviceInfo = info;
    return true;
}

void BaslerCamera::close() {
    std::cout << "[BaslerCamera] Mock Close.\n";
}

bool BaslerCamera::isOpen() const { return true; }

void BaslerCamera::startGrabbing() {
    if (m_grabRunning) return;
    m_stopRequested = false;
    m_grabThread = std::thread(&BaslerCamera::grabLoop, this);
    std::cout << "[BaslerCamera] Mock Grab Started.\n";
}

void BaslerCamera::stopGrabbing() {
    m_stopRequested = true;
    if (m_grabThread.joinable()) {
        m_grabThread.join();
    }
    m_grabRunning = false;
}

bool BaslerCamera::isGrabbing() const { return m_grabRunning; }

void BaslerCamera::grabLoop() {
    m_grabRunning = true;
    uint64_t frameNr = 0;
    
    // Use the images found earlier
    std::vector<std::string> images = {
        "assignment1/testcase_1.jpeg",
        "assignment1/caliper_horizontal_perfect.png"
    };
    int imgIdx = 0;

    while (!m_stopRequested) {
        cv::Mat frame = cv::imread(images[imgIdx % images.size()]);
        if (frame.empty()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            continue;
        }

        uint64_t ts = std::chrono::steady_clock::now().time_since_epoch().count();
        bool isPartPresent = (frameNr % 50 == 0); // Simulate detection every 50 frames

        {
            std::lock_guard<std::mutex> lock(m_cbMutex);
            if (m_frameCb) {
                m_frameCb(frame, frameNr++, ts, isPartPresent);
            }
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(33)); // 30 FPS
        if (frameNr % 150 == 0) imgIdx++;
    }
    m_grabRunning = false;
}

cv::Mat BaslerCamera::grabSingle() {
    return cv::imread("assignment1/testcase_1.jpeg");
}

void BaslerCamera::setFrameCallback(FrameCallback cb) {
    std::lock_guard<std::mutex> lock(m_cbMutex);
    m_frameCb = cb;
}

void BaslerCamera::setErrorCallback(ErrorCallback cb) {
    std::lock_guard<std::mutex> lock(m_cbMutex);
    m_errorCb = cb;
}

void BaslerCamera::setReconnectCallback(ReconnectCallback cb) {
    std::lock_guard<std::mutex> lock(m_cbMutex);
    m_reconnectCb = cb;
}

void BaslerCamera::setVirtualTrigger(const VirtualTriggerConfig &config) {
    std::lock_guard<std::mutex> lock(m_triggerMutex);
    m_triggerConfig = config;
}

// Stubs for remaining methods
void BaslerCamera::setParameters(const CameraParameters &) {}
CameraParameters BaslerCamera::getParameters() const { return CameraParameters(); }
void BaslerCamera::setExposureTime(double) {}
void BaslerCamera::setGain(double) {}
void BaslerCamera::setROI(const ROI &) {}
void BaslerCamera::setTriggerMode(TriggerMode) {}
void BaslerCamera::executeSoftwareTrigger() {}
void BaslerCamera::setAutoReconnect(bool, int, double) {}

} // namespace basler_driver
