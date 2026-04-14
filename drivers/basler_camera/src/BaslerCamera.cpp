#include "BaslerCamera.hpp"

#ifndef SIMULATED_CAMERA
// Pylon SDK headers
#include <pylon/BaslerUniversalInstantCamera.h>
#include <pylon/GigETransportLayer.h>
#include <pylon/PylonIncludes.h>
#include <pylon/usb/BaslerUsbInstantCamera.h>
#endif

#include <opencv2/highgui.hpp>

// OpenCV
#include <opencv2/imgproc.hpp>

// Standard library
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <thread>

// ---------------------------------------------------------------------------
// Convenience macros for safe node-map access (log & continue on error).
// ---------------------------------------------------------------------------
#define PYLON_TRY_NODE(expr)                                                   \
  do {                                                                         \
    try {                                                                      \
      expr;                                                                    \
    } catch (const Pylon::GenericException &e) {                               \
      std::cerr << "[BaslerCamera] GenAPI error: " << e.GetDescription()       \
                << '\n';                                                       \
    }                                                                          \
  } while (false)

namespace basler_driver {

// ===========================================================================
// Static helpers – pixel format string conversion
// ===========================================================================

std::string BaslerCamera::pixelFormatToString(PixelFormat fmt) {
  switch (fmt) {
  case PixelFormat::Mono8:
    return "Mono8";
  case PixelFormat::Mono10:
    return "Mono10";
  case PixelFormat::Mono12:
    return "Mono12";
  case PixelFormat::Mono16:
    return "Mono16";
  case PixelFormat::BayerRG8:
    return "BayerRG8";
  case PixelFormat::BayerBG8:
    return "BayerBG8";
  case PixelFormat::BayerGB8:
    return "BayerGB8";
  case PixelFormat::BayerGR8:
    return "BayerGR8";
  case PixelFormat::RGB8Packed:
    return "RGB8Packed";
  case PixelFormat::BGR8Packed:
    return "BGR8Packed";
  case PixelFormat::YUV422Packed:
    return "YUV422Packed";
  case PixelFormat::YUV422_YUYV_Packed:
    return "YUV422_YUYV_Packed";
  default:
    return "Mono8";
  }
}

PixelFormat BaslerCamera::stringToPixelFormat(const std::string &s) {
  if (s == "Mono8")
    return PixelFormat::Mono8;
  if (s == "Mono10")
    return PixelFormat::Mono10;
  if (s == "Mono12")
    return PixelFormat::Mono12;
  if (s == "Mono16")
    return PixelFormat::Mono16;
  if (s == "BayerRG8")
    return PixelFormat::BayerRG8;
  if (s == "BayerBG8")
    return PixelFormat::BayerBG8;
  if (s == "BayerGB8")
    return PixelFormat::BayerGB8;
  if (s == "BayerGR8")
    return PixelFormat::BayerGR8;
  if (s == "RGB8Packed")
    return PixelFormat::RGB8Packed;
  if (s == "BGR8Packed")
    return PixelFormat::BGR8Packed;
  if (s == "YUV422Packed")
    return PixelFormat::YUV422Packed;
  if (s == "YUV422_YUYV_Packed")
    return PixelFormat::YUV422_YUYV_Packed;
  return PixelFormat::Mono8;
}

std::string BaslerCamera::autoModeToString(AutoMode m) {
  switch (m) {
  case AutoMode::Off:
    return "Off";
  case AutoMode::Once:
    return "Once";
  case AutoMode::Continuous:
    return "Continuous";
  default:
    return "Off";
  }
}

std::string BaslerCamera::triggerModeToString(TriggerMode m) {
  return (m == TriggerMode::Off) ? "Off" : "On";
}

std::string BaslerCamera::triggerActivationToString(TriggerActivation a) {
  switch (a) {
  case TriggerActivation::RisingEdge:
    return "RisingEdge";
  case TriggerActivation::FallingEdge:
    return "FallingEdge";
  case TriggerActivation::AnyEdge:
    return "AnyEdge";
  case TriggerActivation::LevelHigh:
    return "LevelHigh";
  case TriggerActivation::LevelLow:
    return "LevelLow";
  default:
    return "RisingEdge";
  }
}

#ifndef SIMULATED_CAMERA
CameraType BaslerCamera::detectCameraType(const Pylon::CDeviceInfo &info) {
  std::string tl = info.GetDeviceClass().c_str();
  if (tl.find("GigE") != std::string::npos ||
      tl.find("gige") != std::string::npos)
    return CameraType::GigE;
  if (tl.find("USB") != std::string::npos ||
      tl.find("usb") != std::string::npos)
    return CameraType::USB;
  return CameraType::Unknown;
}
#endif

// ===========================================================================
// Constructor / Destructor
// ===========================================================================

BaslerCamera::BaslerCamera() {
#ifdef SIMULATED_CAMERA
    m_deviceInfo.modelName = "Simulated Basler Camera";
    m_deviceInfo.serialNumber = "SIM-12345";
    std::cout << "[BaslerCamera] Initialized in SIMULATION MODE\n";
#endif
}

BaslerCamera::~BaslerCamera() {
  stopGrabbing();
  close();
}

void BaslerCamera::setVirtualTrigger(const VirtualTriggerConfig &config) {
  std::lock_guard<std::mutex> lock(m_triggerMutex);
  m_triggerConfig = config;
  std::cout << "[BaslerCamera] Virtual Trigger " << (config.enabled ? "Enabled" : "Disabled")
            << " (Threshold: " << config.threshold << "%)\n";
}

// ===========================================================================
// Lifecycle
// ===========================================================================

bool BaslerCamera::open(const std::string &serialNumber) {
  return openDevice(serialNumber);
}

bool BaslerCamera::open(const DeviceInfo &info) {
  m_deviceInfo = info;
  m_serialToReopen = info.serialNumber;

  Pylon::CTlFactory &tlFactory = Pylon::CTlFactory::GetInstance();
  Pylon::DeviceInfoList_t devices;
  tlFactory.EnumerateDevices(devices);

  for (const auto &d : devices) {
    if (std::string(d.GetSerialNumber().c_str()) == info.serialNumber) {
      return openDevice(d);
    }
  }
  throw std::runtime_error("[BaslerCamera] Device not found: " +
                           info.serialNumber);
}

bool BaslerCamera::openDevice(const std::string &serialNumber) {
#ifdef SIMULATED_CAMERA
    m_deviceInfo.serialNumber = "SIM_12345678";
    m_deviceInfo.modelName = "Simulated Industrial Camera";
    m_deviceInfo.vendorName = "VisionOS Mock";
    m_deviceInfo.type = CameraType::GigE;
    std::cout << "[BaslerCamera] Opened Simulated Camera (No Pylon Required)\n";
    return true;
#else
  Pylon::CTlFactory &tlFactory = Pylon::CTlFactory::GetInstance();

  Pylon::CDeviceInfo devInfo;
  if (!serialNumber.empty()) {
    devInfo.SetSerialNumber(serialNumber.c_str());
  }

  try {
    std::lock_guard<std::mutex> lock(m_cameraMutex);
    m_camera = std::make_unique<Pylon::CInstantCamera>(
        tlFactory.CreateFirstDevice(devInfo));

    m_camera->Open();

    // Populate device info
    auto &nodeMap = m_camera->GetNodeMap();
    auto &tlInfo = m_camera->GetDeviceInfo();

    m_deviceInfo.serialNumber = tlInfo.GetSerialNumber().c_str();
    m_deviceInfo.modelName = tlInfo.GetModelName().c_str();
    m_deviceInfo.vendorName = tlInfo.GetVendorName().c_str();
    m_deviceInfo.deviceVersion = tlInfo.GetDeviceVersion().c_str();
    m_deviceInfo.type = detectCameraType(tlInfo);

    if (m_deviceInfo.type == CameraType::GigE) {
      try {
        m_deviceInfo.ipAddress = tlInfo.GetAddress().c_str();
        m_deviceInfo.macAddress = tlInfo.GetMacAddress().c_str();
      } catch (...) {
      }
    }

    m_serialToReopen = m_deviceInfo.serialNumber;

    std::cout << "[BaslerCamera] Opened: " << m_deviceInfo.modelName
              << " s/n=" << m_deviceInfo.serialNumber << " ("
              << (m_deviceInfo.type == CameraType::GigE ? "GigE" : "USB")
              << ")\n";
    return true;
  } catch (const Pylon::GenericException &e) {
    throw std::runtime_error(std::string("[BaslerCamera] Failed to open: ") +
                             e.GetDescription());
  }
#endif
}

bool BaslerCamera::openDevice(const Pylon::CDeviceInfo &pylonInfo) {
  try {
    std::lock_guard<std::mutex> lock(m_cameraMutex);
    m_camera = std::make_unique<Pylon::CInstantCamera>(
        Pylon::CTlFactory::GetInstance().CreateDevice(pylonInfo));
    m_camera->Open();

    auto &tlInfo = m_camera->GetDeviceInfo();
    m_deviceInfo.serialNumber = tlInfo.GetSerialNumber().c_str();
    m_deviceInfo.modelName = tlInfo.GetModelName().c_str();
    m_deviceInfo.vendorName = tlInfo.GetVendorName().c_str();
    m_deviceInfo.deviceVersion = tlInfo.GetDeviceVersion().c_str();
    m_deviceInfo.type = detectCameraType(tlInfo);

    if (m_deviceInfo.type == CameraType::GigE) {
      try {
        m_deviceInfo.ipAddress = tlInfo.GetAddress().c_str();
        m_deviceInfo.macAddress = tlInfo.GetMacAddress().c_str();
      } catch (...) {
      }
    }

    m_serialToReopen = m_deviceInfo.serialNumber;
    return true;
  } catch (const Pylon::GenericException &e) {
    throw std::runtime_error(
        std::string("[BaslerCamera] Failed to open device: ") +
        e.GetDescription());
  }
}

void BaslerCamera::close() {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  if (m_camera && m_camera->IsOpen()) {
    try {
      m_camera->Close();
    } catch (...) {
    }
  }
  m_camera.reset();
}

bool BaslerCamera::isOpen() const {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  return m_camera && m_camera->IsOpen();
}

// ===========================================================================
// Grabbing
// ===========================================================================

void BaslerCamera::startGrabbing() {
  if (m_grabRunning.load())
    return;
  m_stopRequested.store(false);
  m_grabRunning.store(true);
  m_grabThread = std::thread(&BaslerCamera::grabLoop, this);
}

void BaslerCamera::stopGrabbing() {
  m_stopRequested.store(true);
  if (m_grabThread.joinable()) {
    m_grabThread.join();
  }
  m_grabRunning.store(false);

  std::lock_guard<std::mutex> lock(m_cameraMutex);
  if (m_camera && m_camera->IsGrabbing()) {
    try {
      m_camera->StopGrabbing();
    } catch (...) {
    }
  }
}

bool BaslerCamera::isGrabbing() const { return m_grabRunning.load(); }

// ---------------------------------------------------------------------------
// Internal grab loop (runs in m_grabThread)
// ---------------------------------------------------------------------------
void BaslerCamera::grabLoop() {
  m_grabRunning.store(true);

#ifdef SIMULATED_CAMERA
  uint64_t frameNr = 0;
  // Load sample images for simulation
  std::vector<std::string> simImages = {
      "assignment1/testcase_1.jpeg",
      "assignment1/caliper_horizontal_perfect.png"
  };
  int imgIdx = 0;

  while (!m_stopRequested.load()) {
    cv::Mat owned = cv::imread(simImages[imgIdx % simImages.size()], cv::IMREAD_COLOR);
    if (owned.empty()) {
        std::cerr << "[BaslerCamera] SIM ERROR: Could not load " << simImages[imgIdx % simImages.size()] << "\n";
        std::this_thread::sleep_for(std::chrono::seconds(1));
        imgIdx++;
        continue;
    }

    uint64_t ts = std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::system_clock::now().time_since_epoch())
                      .count();

    bool isPartPresent = false;
    {
      std::lock_guard<std::mutex> lock(m_triggerMutex);
      if (m_triggerConfig.enabled) {
          // Simulation: trigger every 100 frames
          if (frameNr % 100 == 0) {
              isPartPresent = true;
          }
      }
    }

    {
      std::lock_guard<std::mutex> cbLk(m_cbMutex);
      if (m_frameCb)
        m_frameCb(owned, frameNr++, ts, isPartPresent);
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(33)); // ~30 FPS
    if (frameNr % 200 == 0) imgIdx++; // Switch image occasionally
  }
#else
  // Pylon image format converter → always output BGR8 for OpenCV
  Pylon::CImageFormatConverter converter;
  converter.OutputPixelFormat = Pylon::PixelType_BGR8packed;

  Pylon::CPylonImage pylonImage;
  Pylon::CGrabResultPtr grabResult;

  {
    std::lock_guard<std::mutex> lock(m_cameraMutex);
    if (!m_camera || !m_camera->IsOpen()) {
      m_grabRunning.store(false);
      return;
    }
    try {
      m_camera->StartGrabbing(Pylon::GrabStrategy_LatestImageOnly,
                              Pylon::GrabLoop_ProvidedByUser);
    } catch (const Pylon::GenericException &e) {
      auto msg = std::string("[BaslerCamera] StartGrabbing failed: ") +
                 e.GetDescription();
      std::lock_guard<std::mutex> cbLk(m_cbMutex);
      if (m_errorCb)
        m_errorCb(msg);
      m_grabRunning.store(false);
      return;
    }
  }

  int consecutiveErrors = 0;

  while (!m_stopRequested.load()) {
    bool grabbed = false;
    std::string grabError;

    {
      std::lock_guard<std::mutex> lock(m_cameraMutex);
      if (!m_camera || !m_camera->IsOpen()) {
        grabError = "[BaslerCamera] Camera closed during grab";
      } else {
        try {
          grabbed = m_camera->RetrieveResult(m_grabTimeoutMs, grabResult,
                                             Pylon::TimeoutHandling_Return);
        } catch (const Pylon::GenericException &e) {
          grabError = std::string("[BaslerCamera] RetrieveResult: ") +
                      e.GetDescription();
        }
      }
    }

    // ---- Handle grab errors ----
    if (!grabError.empty()) {
      ++consecutiveErrors;
      {
        std::lock_guard<std::mutex> cbLk(m_cbMutex);
        if (m_errorCb)
          m_errorCb(grabError);
      }
      if (consecutiveErrors >= m_maxGrabRetries && m_autoReconnect.load()) {
        std::cerr
            << "[BaslerCamera] Too many errors, attempting reconnect...\n";
        attemptReconnect();
        consecutiveErrors = 0;
      }
      continue;
    }

    if (!grabbed)
      continue; // timeout, no frame ready

    if (!grabResult->GrabSucceeded()) {
      std::string msg = "[BaslerCamera] Grab failed: ";
      msg += grabResult->GetErrorDescription().c_str();
      ++consecutiveErrors;
      {
        std::lock_guard<std::mutex> cbLk(m_cbMutex);
        if (m_errorCb)
          m_errorCb(msg);
      }
      if (m_autoReconnect.load() && consecutiveErrors >= m_maxGrabRetries) {
        attemptReconnect();
        consecutiveErrors = 0;
      }
      continue;
    }

    consecutiveErrors = 0;

    // ---- Convert to cv::Mat ----
    try {
      converter.Convert(pylonImage, grabResult);

      const int rows = static_cast<int>(grabResult->GetHeight());
      const int cols = static_cast<int>(grabResult->GetWidth());
      const void *data = pylonImage.GetBuffer();

      // Wrap Pylon buffer without copying
      cv::Mat frame(rows, cols, CV_8UC3, const_cast<void *>(data),
                    pylonImage.GetStride());

      // Clone so the callback owns its data after this scope
      cv::Mat owned = frame.clone();

      uint64_t frameNr = grabResult->GetBlockID();
      uint64_t ts = grabResult->GetTimeStamp();

      // ---- Hybrid Virtual Trigger Detection ----
      bool isPartPresent = false;
      {
        std::lock_guard<std::mutex> lock(m_triggerMutex);
        if (m_triggerConfig.enabled) {
          // 1. Extract Detection ROI
          cv::Mat gray;
          cv::cvtColor(owned, gray, cv::COLOR_BGR2GRAY);
          
          ROI dRoi = m_triggerConfig.detectionROI;
          // Default to center 30% if ROI is not set
          if (dRoi.width <= 0 || dRoi.height <= 0) {
            dRoi.width = gray.cols * 0.4;
            dRoi.height = gray.rows * 0.4;
            dRoi.offsetX = (gray.cols - dRoi.width) / 2;
            dRoi.offsetY = (gray.rows - dRoi.height) / 2;
          }

          cv::Rect roiRect(dRoi.offsetX, dRoi.offsetY, dRoi.width, dRoi.height);
          // Safety clamp
          roiRect &= cv::Rect(0, 0, gray.cols, gray.rows);
          
          cv::Mat roiMat = gray(roiRect);
          
          // 2. Edge Detection
          cv::Mat edges;
          cv::Canny(roiMat, edges, 50, 150);
          
          // 3. Density Calculation
          double nonZeroCount = cv::countNonZero(edges);
          double density = (nonZeroCount / (roiRect.width * roiRect.height)) * 100.0;
          
          if (density > m_triggerConfig.threshold) {
             // Check cooldown
             auto now = std::chrono::steady_clock::now();
             auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - m_lastTriggerTime).count();
             if (elapsed > m_triggerConfig.cooldownMs) {
                isPartPresent = true;
                m_lastTriggerTime = now;
             }
          }
        }
      }

      std::lock_guard<std::mutex> cbLk(m_cbMutex);
      if (m_frameCb)
        m_frameCb(owned, frameNr, ts, isPartPresent);
    } catch (const std::exception &e) {
      std::lock_guard<std::mutex> cbLk(m_cbMutex);
      if (m_errorCb)
        m_errorCb(std::string("[BaslerCamera] Conversion error: ") + e.what());
    }
  }

  // Stop grabbing on the Pylon side
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  if (m_camera && m_camera->IsGrabbing()) {
    try {
      m_camera->StopGrabbing();
    } catch (...) {
    }
  }
#endif
  m_grabRunning.store(false);
}

// ---------------------------------------------------------------------------
// Reconnection
// ---------------------------------------------------------------------------
void BaslerCamera::attemptReconnect() {
  // Stop the Pylon grab loop first (without joining the grab thread since
  // we ARE the grab thread at this point).
  {
    std::lock_guard<std::mutex> lock(m_cameraMutex);
    if (m_camera) {
      try {
        m_camera->StopGrabbing();
      } catch (...) {
      }
      try {
        m_camera->Close();
      } catch (...) {
      }
    }
    m_camera.reset();
  }

  int maxAttempts = m_reconnectAttempts;
  int attempt = 0;
  bool reconnected = false;

  while (!m_stopRequested.load() &&
         (maxAttempts == 0 || attempt < maxAttempts)) {
    ++attempt;
    std::cout << "[BaslerCamera] Reconnect attempt " << attempt << "...\n";

    std::this_thread::sleep_for(
        std::chrono::milliseconds(static_cast<int>(m_reconnectDelayMs)));

    try {
      openDevice(m_serialToReopen);
      reconnected = true;
      break;
    } catch (const std::exception &e) {
      std::cerr << "[BaslerCamera] Reconnect failed: " << e.what() << '\n';
    }
  }

  if (reconnected) {
    std::lock_guard<std::mutex> lock(m_cameraMutex);
    try {
      m_camera->StartGrabbing(Pylon::GrabStrategy_LatestImageOnly,
                              Pylon::GrabLoop_ProvidedByUser);
    } catch (...) {
      reconnected = false;
    }

    if (reconnected) {
      std::string sn = m_deviceInfo.serialNumber;
      std::lock_guard<std::mutex> cbLk(m_cbMutex);
      if (m_reconnectCb)
        m_reconnectCb(sn);
      std::cout << "[BaslerCamera] Reconnected to " << sn << '\n';
    }
  } else {
    std::lock_guard<std::mutex> cbLk(m_cbMutex);
    if (m_errorCb)
      m_errorCb("[BaslerCamera] Could not reconnect after " +
                std::to_string(attempt) + " attempts. Stopping grab loop.");
    m_stopRequested.store(true);
  }
}

// ---------------------------------------------------------------------------
// Single-frame grab (blocking, synchronous)
// ---------------------------------------------------------------------------
cv::Mat BaslerCamera::grabSingle() {
  if (!isOpen())
    return {};

  Pylon::CGrabResultPtr grabResult;
  Pylon::CImageFormatConverter converter;
  converter.OutputPixelFormat = Pylon::PixelType_BGR8packed;
  Pylon::CPylonImage pylonImage;

  std::lock_guard<std::mutex> lock(m_cameraMutex);
  try {
    m_camera->StartGrabbing(1, Pylon::GrabStrategy_OneByOne,
                            Pylon::GrabLoop_ProvidedByUser);
    bool ok = m_camera->RetrieveResult(m_grabTimeoutMs, grabResult,
                                       Pylon::TimeoutHandling_ThrowException);
    if (!ok || !grabResult->GrabSucceeded()) {
      return {};
    }

    converter.Convert(pylonImage, grabResult);

    cv::Mat frame(static_cast<int>(grabResult->GetHeight()),
                  static_cast<int>(grabResult->GetWidth()), CV_8UC3,
                  const_cast<void *>(pylonImage.GetBuffer()),
                  pylonImage.GetStride());
    return frame.clone();
  } catch (const Pylon::GenericException &e) {
    std::cerr << "[BaslerCamera] grabSingle error: " << e.GetDescription()
              << '\n';
    return {};
  }
}

// ===========================================================================
// Node-map helpers
// ===========================================================================

bool BaslerCamera::applyNodeValue(const std::string &name, int64_t value) {
  if (!m_camera)
    return false;
  try {
    auto &nm = m_camera->GetNodeMap();
    GenApi::CIntegerPtr node(nm.GetNode(name.c_str()));
    if (!node.IsValid() || !GenApi::IsWritable(node)) {
      std::cerr << "[BaslerCamera] Int node not writable: " << name << '\n';
      return false;
    }
    // Clamp to valid range
    value = std::max(node->GetMin(), std::min(node->GetMax(), value));
    // Snap to increment
    int64_t inc = node->GetInc();
    if (inc > 1)
      value = (value / inc) * inc;
    node->SetValue(value);
    return true;
  } catch (const Pylon::GenericException &e) {
    std::cerr << "[BaslerCamera] applyIntNode(" << name
              << "): " << e.GetDescription() << '\n';
    return false;
  }
}

bool BaslerCamera::applyNodeValue(const std::string &name, double value) {
  if (!m_camera)
    return false;
  try {
    auto &nm = m_camera->GetNodeMap();
    GenApi::CFloatPtr node(nm.GetNode(name.c_str()));
    if (!node.IsValid() || !GenApi::IsWritable(node)) {
      std::cerr << "[BaslerCamera] Float node not writable: " << name << '\n';
      return false;
    }
    value = std::max(node->GetMin(), std::min(node->GetMax(), value));
    node->SetValue(value);
    return true;
  } catch (const Pylon::GenericException &e) {
    std::cerr << "[BaslerCamera] applyFloatNode(" << name
              << "): " << e.GetDescription() << '\n';
    return false;
  }
}

bool BaslerCamera::applyNodeValue(const std::string &name, bool value) {
  if (!m_camera)
    return false;
  try {
    auto &nm = m_camera->GetNodeMap();
    GenApi::CBooleanPtr node(nm.GetNode(name.c_str()));
    if (!node.IsValid() || !GenApi::IsWritable(node))
      return false;
    node->SetValue(value);
    return true;
  } catch (const Pylon::GenericException &e) {
    std::cerr << "[BaslerCamera] applyBoolNode(" << name
              << "): " << e.GetDescription() << '\n';
    return false;
  }
}

bool BaslerCamera::applyNodeEnum(const std::string &name,
                                 const std::string &value) {
  if (!m_camera)
    return false;
  try {
    auto &nm = m_camera->GetNodeMap();
    GenApi::CEnumerationPtr node(nm.GetNode(name.c_str()));
    if (!node.IsValid() || !GenApi::IsWritable(node)) {
      std::cerr << "[BaslerCamera] Enum node not writable: " << name << '\n';
      return false;
    }
    node->FromString(value.c_str());
    return true;
  } catch (const Pylon::GenericException &e) {
    std::cerr << "[BaslerCamera] applyEnumNode(" << name << "=" << value
              << "): " << e.GetDescription() << '\n';
    return false;
  }
}

int64_t BaslerCamera::readIntNode(const std::string &name) const {
  try {
    GenApi::CIntegerPtr node(m_camera->GetNodeMap().GetNode(name.c_str()));
    if (node.IsValid() && GenApi::IsReadable(node))
      return node->GetValue();
  } catch (...) {
  }
  return 0;
}

double BaslerCamera::readFloatNode(const std::string &name) const {
  try {
    GenApi::CFloatPtr node(m_camera->GetNodeMap().GetNode(name.c_str()));
    if (node.IsValid() && GenApi::IsReadable(node))
      return node->GetValue();
  } catch (...) {
  }
  return 0.0;
}

std::string BaslerCamera::readEnumNode(const std::string &name) const {
  try {
    GenApi::CEnumerationPtr node(m_camera->GetNodeMap().GetNode(name.c_str()));
    if (node.IsValid() && GenApi::IsReadable(node))
      return std::string(node->ToString().c_str());
  } catch (...) {
  }
  return {};
}

bool BaslerCamera::readBoolNode(const std::string &name) const {
  try {
    GenApi::CBooleanPtr node(m_camera->GetNodeMap().GetNode(name.c_str()));
    if (node.IsValid() && GenApi::IsReadable(node))
      return node->GetValue();
  } catch (...) {
  }
  return false;
}

// ===========================================================================
// setParameters / getParameters
// ===========================================================================

void BaslerCamera::setParameters(const CameraParameters &p) {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  if (!m_camera || !m_camera->IsOpen())
    return;

  // ---- Exposure ----
  if (p.autoExposure.has_value())
    applyNodeEnum("ExposureAuto", autoModeToString(*p.autoExposure));
  if (p.exposureTimeUs.has_value()) {
    // Try ExposureTime first (newer cameras), fall back to ExposureTimeRaw
    if (!applyNodeValue("ExposureTime", *p.exposureTimeUs))
      applyNodeValue("ExposureTimeAbs", *p.exposureTimeUs);
  }

  // ---- Gain ----
  if (p.autoGain.has_value())
    applyNodeEnum("GainAuto", autoModeToString(*p.autoGain));
  if (p.gainDb.has_value()) {
    if (!applyNodeValue("Gain", *p.gainDb))
      applyNodeValue("GainRaw", static_cast<int64_t>(*p.gainDb));
  }

  // ---- Black level ----
  if (p.blackLevelRaw.has_value())
    applyNodeValue("BlackLevel", *p.blackLevelRaw);

  // ---- Frame rate ----
  if (p.enableFrameRate.has_value()) {
    // Newer cameras use AcquisitionFrameRateEnable
    if (!applyNodeValue("AcquisitionFrameRateEnable", *p.enableFrameRate))
      applyNodeValue("AcquisitionFrameRateEnabled", *p.enableFrameRate);
  }
  if (p.frameRateFps.has_value()) {
    if (!applyNodeValue("AcquisitionFrameRate", *p.frameRateFps))
      applyNodeValue("AcquisitionFrameRateAbs", *p.frameRateFps);
  }

  // ---- White balance (colour cameras only) ----
  if (p.autoWhiteBalance.has_value())
    applyNodeEnum("BalanceWhiteAuto", autoModeToString(*p.autoWhiteBalance));

  // ---- Pixel format ----
  if (p.pixelFormat.has_value())
    applyNodeEnum("PixelFormat", pixelFormatToString(*p.pixelFormat));

  // ---- ROI ----
  if (p.roi.has_value()) {
    const ROI &r = *p.roi;
    // Order: reset offsets first, then set dims, then set offsets
    applyNodeValue("OffsetX", int64_t(0));
    applyNodeValue("OffsetY", int64_t(0));
    if (r.width > 0)
      applyNodeValue("Width", r.width);
    if (r.height > 0)
      applyNodeValue("Height", r.height);
    applyNodeValue("OffsetX", r.offsetX);
    applyNodeValue("OffsetY", r.offsetY);
  }

  // ---- Binning ----
  if (p.binningH.has_value())
    applyNodeValue("BinningHorizontal", *p.binningH);
  if (p.binningV.has_value())
    applyNodeValue("BinningVertical", *p.binningV);

  // ---- Reverse ----
  if (p.reverseX.has_value())
    applyNodeValue("ReverseX", *p.reverseX);
  if (p.reverseY.has_value())
    applyNodeValue("ReverseY", *p.reverseY);

  // ---- Trigger ----
  if (p.triggerMode.has_value()) {
    applyNodeEnum("TriggerSelector", "FrameStart");
    applyNodeEnum("TriggerMode", triggerModeToString(*p.triggerMode));
    if (*p.triggerMode == TriggerMode::Software) {
      applyNodeEnum("TriggerSource", "Software");
    } else if (*p.triggerMode == TriggerMode::Hardware) {
      applyNodeEnum("TriggerSource", "Line1");
    }
  }
  if (p.triggerActivation.has_value())
    applyNodeEnum("TriggerActivation",
                  triggerActivationToString(*p.triggerActivation));
  if (p.triggerDelayUs.has_value())
    applyNodeValue("TriggerDelayAbs", *p.triggerDelayUs);

  // ---- GigE-specific ----
  if (p.packetSize.has_value())
    applyNodeValue("GevSCPSPacketSize", *p.packetSize);
  if (p.interPacketDelay.has_value())
    applyNodeValue("GevSCPD", *p.interPacketDelay);
  if (p.frameTransmissionDelay.has_value())
    applyNodeValue("GevSCFTD", *p.frameTransmissionDelay);

  // ---- Connection parameters (stored locally, not on camera) ----
  m_reconnectAttempts = p.reconnectAttempts;
  m_reconnectDelayMs = p.reconnectDelayMs;
  m_grabTimeoutMs = p.grabTimeoutMs;
  m_maxGrabRetries = p.maxGrabRetries;
}

CameraParameters BaslerCamera::getParameters() const {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  CameraParameters p;
  if (!m_camera || !m_camera->IsOpen())
    return p;

  p.exposureTimeUs = readFloatNode("ExposureTime");
  if (*p.exposureTimeUs == 0.0)
    p.exposureTimeUs = readFloatNode("ExposureTimeAbs");

  p.gainDb = readFloatNode("Gain");
  p.frameRateFps = readFloatNode("AcquisitionFrameRate");
  if (*p.frameRateFps == 0.0)
    p.frameRateFps = readFloatNode("AcquisitionFrameRateAbs");

  p.pixelFormat = stringToPixelFormat(readEnumNode("PixelFormat"));

  ROI roi;
  roi.offsetX = readIntNode("OffsetX");
  roi.offsetY = readIntNode("OffsetY");
  roi.width = readIntNode("Width");
  roi.height = readIntNode("Height");
  p.roi = roi;

  p.binningH = readIntNode("BinningHorizontal");
  p.binningV = readIntNode("BinningVertical");

  p.reconnectAttempts = m_reconnectAttempts;
  p.reconnectDelayMs = m_reconnectDelayMs;
  p.grabTimeoutMs = m_grabTimeoutMs;
  p.maxGrabRetries = m_maxGrabRetries;

  return p;
}

// ===========================================================================
// Individual setters
// ===========================================================================

void BaslerCamera::setExposureTime(double us) {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  if (!applyNodeValue("ExposureTime", us))
    applyNodeValue("ExposureTimeAbs", us);
}

void BaslerCamera::setGain(double dB) {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  if (!applyNodeValue("Gain", dB))
    applyNodeValue("GainRaw", static_cast<int64_t>(dB));
}

void BaslerCamera::setBlackLevel(double raw) {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  applyNodeValue("BlackLevel", raw);
}

void BaslerCamera::setFrameRate(double fps, bool enable) {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  if (!applyNodeValue("AcquisitionFrameRateEnable", enable))
    applyNodeValue("AcquisitionFrameRateEnabled", enable);
  if (!applyNodeValue("AcquisitionFrameRate", fps))
    applyNodeValue("AcquisitionFrameRateAbs", fps);
}

void BaslerCamera::setAutoExposure(AutoMode mode) {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  applyNodeEnum("ExposureAuto", autoModeToString(mode));
}

void BaslerCamera::setAutoGain(AutoMode mode) {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  applyNodeEnum("GainAuto", autoModeToString(mode));
}

void BaslerCamera::setAutoWhiteBalance(AutoMode mode) {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  applyNodeEnum("BalanceWhiteAuto", autoModeToString(mode));
}

void BaslerCamera::setPixelFormat(PixelFormat fmt) {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  applyNodeEnum("PixelFormat", pixelFormatToString(fmt));
}

void BaslerCamera::setROI(const ROI &roi) {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  applyNodeValue("OffsetX", int64_t(0));
  applyNodeValue("OffsetY", int64_t(0));
  if (roi.width > 0)
    applyNodeValue("Width", roi.width);
  if (roi.height > 0)
    applyNodeValue("Height", roi.height);
  applyNodeValue("OffsetX", roi.offsetX);
  applyNodeValue("OffsetY", roi.offsetY);
}

void BaslerCamera::setBinning(int64_t h, int64_t v) {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  applyNodeValue("BinningHorizontal", h);
  applyNodeValue("BinningVertical", v);
}

void BaslerCamera::setReverseX(bool enable) {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  applyNodeValue("ReverseX", enable);
}

void BaslerCamera::setReverseY(bool enable) {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  applyNodeValue("ReverseY", enable);
}

void BaslerCamera::setTriggerMode(TriggerMode mode) {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  applyNodeEnum("TriggerSelector", "FrameStart");
  applyNodeEnum("TriggerMode", triggerModeToString(mode));
  if (mode == TriggerMode::Software)
    applyNodeEnum("TriggerSource", "Software");
  else if (mode == TriggerMode::Hardware)
    applyNodeEnum("TriggerSource", "Line1");
}

void BaslerCamera::setTriggerActivation(TriggerActivation activation) {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  applyNodeEnum("TriggerActivation", triggerActivationToString(activation));
}

void BaslerCamera::setTriggerDelay(double us) {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  applyNodeValue("TriggerDelayAbs", us);
}

void BaslerCamera::executeSoftwareTrigger() {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  if (!m_camera)
    return;
  try {
    GenApi::CCommandPtr cmd(m_camera->GetNodeMap().GetNode("TriggerSoftware"));
    if (cmd.IsValid() && GenApi::IsWritable(cmd))
      cmd->Execute();
  } catch (const Pylon::GenericException &e) {
    std::cerr << "[BaslerCamera] SoftwareTrigger: " << e.GetDescription()
              << '\n';
  }
}

void BaslerCamera::setPacketSize(int64_t bytes) {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  applyNodeValue("GevSCPSPacketSize", bytes);
}

void BaslerCamera::setInterPacketDelay(int64_t ticks) {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  applyNodeValue("GevSCPD", ticks);
}

void BaslerCamera::optimizeGigEBandwidth() {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  if (!m_camera || m_deviceInfo.type != CameraType::GigE)
    return;
  try {
    // Run the Pylon auto-negotiation command
    GenApi::CCommandPtr cmd(
        m_camera->GetNodeMap().GetNode("GevSCPSPacketSize"));
    // Use transport-layer auto packet size if available
    auto &tlNodeMap = m_camera->GetTLNodeMap();
    GenApi::CCommandPtr autoCmd(tlNodeMap.GetNode("AutoPacketSize"));
    if (autoCmd.IsValid() && GenApi::IsWritable(autoCmd)) {
      autoCmd->Execute();
      std::cout << "[BaslerCamera] Auto packet-size negotiation complete.\n";
    }
  } catch (...) {
  }
}

// ===========================================================================
// Individual getters
// ===========================================================================

double BaslerCamera::getExposureTime() const {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  double v = readFloatNode("ExposureTime");
  return v != 0.0 ? v : readFloatNode("ExposureTimeAbs");
}

double BaslerCamera::getGain() const {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  return readFloatNode("Gain");
}

double BaslerCamera::getFrameRate() const {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  double v = readFloatNode("AcquisitionFrameRate");
  return v != 0.0 ? v : readFloatNode("AcquisitionFrameRateAbs");
}

ROI BaslerCamera::getROI() const {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  return {readIntNode("OffsetX"), readIntNode("OffsetY"), readIntNode("Width"),
          readIntNode("Height")};
}

PixelFormat BaslerCamera::getPixelFormat() const {
  std::lock_guard<std::mutex> lock(m_cameraMutex);
  return stringToPixelFormat(readEnumNode("PixelFormat"));
}

DeviceInfo BaslerCamera::getDeviceInfo() const { return m_deviceInfo; }

// ===========================================================================
// Callbacks
// ===========================================================================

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

// ===========================================================================
// Reconnect settings
// ===========================================================================

void BaslerCamera::setAutoReconnect(bool enable, int maxAttempts,
                                    double delayMs) {
  m_autoReconnect.store(enable);
  m_reconnectAttempts = maxAttempts;
  m_reconnectDelayMs = delayMs;
}

} // namespace basler_driver
