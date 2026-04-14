#include "InspectionCamera.hpp"

// MindVision MVSDK C API
#include <CameraApi.h>

// OpenCV
#include <opencv2/imgproc.hpp>

// Standard library
#include <cassert>
#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <thread>

// ---------------------------------------------------------------------------
// Convenience: check SDK return code, log, and return bool.
// ---------------------------------------------------------------------------
#define MV_CHECK(call)                                                         \
  do {                                                                         \
    CameraSdkStatus _s = (call);                                               \
    if (_s != CAMERA_STATUS_SUCCESS) {                                         \
      std::cerr << "[InspectionCamera] " #call " -> "                          \
                << InspectionCamera::statusStr(_s) << '\n';                    \
    }                                                                          \
  } while (false)

#define MV_CHECK_RETBOOL(call)                                                 \
  do {                                                                         \
    CameraSdkStatus _s = (call);                                               \
    if (_s != CAMERA_STATUS_SUCCESS) {                                         \
      std::cerr << "[InspectionCamera] " #call " -> "                          \
                << InspectionCamera::statusStr(_s) << '\n';                    \
      return false;                                                            \
    }                                                                          \
  } while (false)

namespace inspection {

// ===========================================================================
// Static helpers
// ===========================================================================

std::string InspectionCamera::statusStr(int s) {
  switch (s) {
  case CAMERA_STATUS_SUCCESS:
    return "SUCCESS(0)";
  case CAMERA_STATUS_FAILED:
    return "FAILED(-1)";
  case CAMERA_STATUS_INTERNAL_ERROR:
    return "INTERNAL_ERROR(-2)";
  case CAMERA_STATUS_NOT_SUPPORTED:
    return "NOT_SUPPORTED(-4)";
  case CAMERA_STATUS_NOT_INITIALIZED:
    return "NOT_INITIALIZED(-5)";
  case CAMERA_STATUS_PARAMETER_INVALID:
    return "PARAMETER_INVALID(-6)";
  case CAMERA_STATUS_PARAMETER_OUT_OF_BOUND:
    return "PARAM_OUT_OF_BOUND(-7)";
  case CAMERA_STATUS_TIME_OUT:
    return "TIMEOUT(-12)";
  case CAMERA_STATUS_NO_DEVICE_FOUND:
    return "NO_DEVICE(-16)";
  case CAMERA_STATUS_DEVICE_IS_OPENED:
    return "ALREADY_OPEN(-18)";
  case CAMERA_STATUS_DEVICE_IS_CLOSED:
    return "ALREADY_CLOSED(-19)";
  case CAMERA_STATUS_NO_MEMORY:
    return "NO_MEMORY(-21)";
  case CAMERA_STATUS_GRAB_FAILED:
    return "GRAB_FAILED(-25)";
  case CAMERA_STATUS_DEVICE_LOST:
    return "DEVICE_LOST(-38)";
  case CAMERA_STATUS_ACCESS_DENY:
    return "ACCESS_DENY(-45)";
  default:
    return "UNKNOWN(" + std::to_string(s) + ")";
  }
}

// Static SDK connection-status callback – called by MVSDK on
// disconnect/reconnect.
void InspectionCamera::onConnectionStatus(CameraHandle /*hCamera*/,
                                          unsigned int msg,
                                          unsigned int /*uParam*/,
                                          void *pContext) {
  auto *self = static_cast<InspectionCamera *>(pContext);
  if (!self)
    return;

  if (msg == 0) {
    // 0 = disconnected
    self->m_deviceLost.store(true);
    std::cerr << "[InspectionCamera] Camera disconnected (s/n="
              << self->m_deviceInfo.serialNumber << ")\n";

    std::lock_guard<std::mutex> lk(self->m_cbMutex);
    if (self->m_errorCb)
      self->m_errorCb("[InspectionCamera] Camera disconnected: " +
                      self->m_deviceInfo.serialNumber);
  } else if (msg == 1) {
    // 1 = reconnected at SDK level (rarely fired – we handle it ourselves)
    std::cout << "[InspectionCamera] SDK reports reconnect for s/n="
              << self->m_deviceInfo.serialNumber << '\n';
  }
}

// Helper: detect CameraType from tSdkCameraDevInfo.acPortType
static CameraType detectType(const tSdkCameraDevInfo &d) {
  std::string pt(d.acPortType);
  if (pt.find("GigE") != std::string::npos ||
      pt.find("gige") != std::string::npos)
    return CameraType::GigE;
  if (pt.find("USB") != std::string::npos ||
      pt.find("usb") != std::string::npos)
    return CameraType::USB;
  return CameraType::Unknown;
}

// Helper: convert tSdkCameraDevInfo → our DeviceInfo (without opening)
static DeviceInfo fromSdkDevInfo(const tSdkCameraDevInfo &d, int idx) {
  DeviceInfo info;
  info.productSeries = d.acProductSeries;
  info.modelName = d.acProductName;
  info.friendlyName = d.acFriendlyName;
  info.serialNumber = d.acSn;
  info.driverVersion = d.acDriverVersion;
  info.sensorType = d.acSensorType;
  info.portType = d.acPortType;
  info.type = detectType(d);
  info.enumerationIndex = idx;
  return info;
}

// ===========================================================================
// Constructor / Destructor
// ===========================================================================

InspectionCamera::InspectionCamera() = default;

InspectionCamera::~InspectionCamera() {
  stopGrabbing();
  close();
}

// ===========================================================================
// Lifecycle
// ===========================================================================

bool InspectionCamera::open(int enumerationIndex) {
  // Enumerate first to build DeviceInfo
  INT n = CameraEnumerateDeviceEx();
  if (n <= 0 || enumerationIndex >= n) {
    std::cerr << "[InspectionCamera] Index " << enumerationIndex
              << " out of range (found " << n << " cameras)\n";
    return false;
  }

  std::vector<tSdkCameraDevInfo> list(static_cast<size_t>(n));
  MV_CHECK_RETBOOL(CameraEnumerateDevice(list.data(), &n));

  m_deviceInfo = fromSdkDevInfo(list[enumerationIndex], enumerationIndex);
  m_openIndex = enumerationIndex;
  return openByIndex(enumerationIndex);
}

bool InspectionCamera::open(const DeviceInfo &info) {
  m_deviceInfo = info;
  m_openIndex = info.enumerationIndex;

  if (m_openIndex >= 0)
    return openByIndex(m_openIndex);

  // Fall back: open by friendly name (CameraInitEx2)
  std::lock_guard<std::mutex> lock(m_handleMutex);
  char name[32]{};
  std::strncpy(name, info.friendlyName.c_str(), 31);
  CameraHandle h = -1;
  CameraSdkStatus s = CameraInitEx2(name, &h);
  if (s != CAMERA_STATUS_SUCCESS) {
    std::cerr << "[InspectionCamera] CameraInitEx2 failed: " << statusStr(s)
              << '\n';
    return false;
  }
  m_handle = h;
  postOpenInit();
  return true;
}

bool InspectionCamera::openByIndex(int idx) {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  CameraHandle h = -1;
  // -1 for param mode = use last-saved; -1 for team = last-saved
  CameraSdkStatus s = CameraInitEx(idx, -1, -1, &h);
  if (s != CAMERA_STATUS_SUCCESS) {
    std::cerr << "[InspectionCamera] CameraInitEx(" << idx
              << ") failed: " << statusStr(s) << '\n';
    return false;
  }
  m_handle = h;
  postOpenInit();
  return true;
}

// Called immediately after a successful CameraInitEx / CameraInitEx2.
// Must be called with m_handleMutex already held.
void InspectionCamera::postOpenInit() {
  // ── Query capability ──────────────────────────────────────────────
  tSdkCameraCapbility cap{};
  if (CameraGetCapability(m_handle, &cap) != CAMERA_STATUS_SUCCESS) {
    std::cerr << "[InspectionCamera] CameraGetCapability failed\n";
  }

  m_isMonoSensor = (cap.sIspCapacity.bMonoSensor == TRUE);
  m_deviceInfo.isMonoSensor = m_isMonoSensor;

  // ── Allocate output RGB/Mono buffer ───────────────────────────────
  const int maxW = cap.sResolutionRange.iWidthMax;
  const int maxH = cap.sResolutionRange.iHeightMax;
  m_rgbBufBytes = static_cast<size_t>(maxW) * static_cast<size_t>(maxH) * 3;
  m_rgbBuf = std::make_unique<uint8_t[]>(m_rgbBufBytes);

  // ── Set ISP output format ─────────────────────────────────────────
  m_outFmt = m_isMonoSensor ? OutputFormat::Mono8 : OutputFormat::BGR8;
  applyOutputFormat(m_outFmt);

  // ── Register connection-status callback ───────────────────────────
  CameraSetConnectionStatusCallback(m_handle, onConnectionStatus, this);

  // ── Start playing ─────────────────────────────────────────────────
  MV_CHECK(CameraPlay(m_handle));

  std::cout << "[InspectionCamera] Opened: " << m_deviceInfo.modelName
            << " s/n=" << m_deviceInfo.serialNumber << " ("
            << m_deviceInfo.portType << ")"
            << (m_isMonoSensor ? " [Mono]" : " [Color]") << '\n';
}

void InspectionCamera::close() {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  if (m_handle < 0)
    return;
  MV_CHECK(CameraStop(m_handle));
  MV_CHECK(CameraUnInit(m_handle));
  m_handle = -1;
  m_rgbBuf.reset();
  m_rgbBufBytes = 0;
}

bool InspectionCamera::isOpen() const {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  return m_handle >= 0;
}

// ===========================================================================
// Grabbing
// ===========================================================================

void InspectionCamera::startGrabbing() {
  if (m_grabRunning.load())
    return;
  m_stopRequested.store(false);
  m_deviceLost.store(false);
  m_grabRunning.store(true);
  m_grabThread = std::thread(&InspectionCamera::grabLoop, this);
}

void InspectionCamera::stopGrabbing() {
  m_stopRequested.store(true);
  if (m_grabThread.joinable())
    m_grabThread.join();
  m_grabRunning.store(false);
}

bool InspectionCamera::isGrabbing() const { return m_grabRunning.load(); }

// ---------------------------------------------------------------------------
// Internal grab loop – runs in m_grabThread
// ---------------------------------------------------------------------------
void InspectionCamera::grabLoop() {
  tSdkFrameHead frameHead{};
  BYTE *pRawBuf = nullptr;
  int errCount = 0;

  while (!m_stopRequested.load()) {

    // ── Check for device-lost signal from SDK callback ────────────
    if (m_deviceLost.load()) {
      if (m_autoReconnect.load()) {
        attemptReconnect();
        m_deviceLost.store(false);
        errCount = 0;
      } else {
        std::lock_guard<std::mutex> lk(m_cbMutex);
        if (m_errorCb)
          m_errorCb("[InspectionCamera] Device lost, reconnect disabled.");
        break;
      }
      continue;
    }

    // ── Grab one raw frame (zero-copy) ────────────────────────────
    CameraSdkStatus s;
    {
      std::lock_guard<std::mutex> lock(m_handleMutex);
      if (m_handle < 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        continue;
      }
      s = CameraGetImageBuffer(m_handle, &frameHead, &pRawBuf,
                               static_cast<UINT>(m_grabTimeoutMs));
    }

    if (s == CAMERA_STATUS_TIME_OUT) {
      // Normal on low frame-rate cameras or software-trigger mode
      continue;
    }

    if (s == CAMERA_STATUS_DEVICE_LOST || s == CAMERA_STATUS_FAILED) {
      ++errCount;
      {
        std::lock_guard<std::mutex> lk(m_cbMutex);
        if (m_errorCb)
          m_errorCb("[InspectionCamera] Grab error: " + statusStr(s));
      }
      if (m_autoReconnect.load() && errCount >= m_maxGrabRetries) {
        attemptReconnect();
        errCount = 0;
      }
      continue;
    }

    if (s != CAMERA_STATUS_SUCCESS) {
      ++errCount;
      std::cerr << "[InspectionCamera] CameraGetImageBuffer: " << statusStr(s)
                << '\n';
      continue;
    }

    errCount = 0;

    // ── ISP: raw Bayer / YUV → BGR8 or Mono8 ─────────────────────
    {
      std::lock_guard<std::mutex> lock(m_handleMutex);
      if (m_handle < 0 || !m_rgbBuf) {
        CameraReleaseImageBuffer(m_handle, pRawBuf);
        continue;
      }
      s = CameraImageProcess(m_handle, pRawBuf, m_rgbBuf.get(), &frameHead);
    }

    if (s != CAMERA_STATUS_SUCCESS) {
      std::lock_guard<std::mutex> lock(m_handleMutex);
      CameraReleaseImageBuffer(m_handle, pRawBuf);
      std::cerr << "[InspectionCamera] CameraImageProcess: " << statusStr(s)
                << '\n';
      continue;
    }

    // ── Wrap in cv::Mat, clone to give callback ownership ─────────
    try {
      const int rows = frameHead.iHeight;
      const int cols = frameHead.iWidth;
      const bool isMono = (m_outFmt == OutputFormat::Mono8);
      cv::Mat raw(rows, cols, isMono ? CV_8UC1 : CV_8UC3, m_rgbBuf.get());
      cv::Mat owned = raw.clone();

      uint64_t fid = static_cast<uint64_t>(frameHead.uiTimeStamp);
      uint64_t ts =
          static_cast<uint64_t>(frameHead.uiTimeStamp) / 10u; // 0.1ms → ms

      std::lock_guard<std::mutex> lk(m_cbMutex);
      if (m_frameCb)
        m_frameCb(owned, fid, ts);
    } catch (const std::exception &e) {
      std::lock_guard<std::mutex> lk(m_cbMutex);
      if (m_errorCb)
        m_errorCb(std::string("[InspectionCamera] Frame convert error: ") +
                  e.what());
    }

    // ── Release zero-copy buffer back to SDK ──────────────────────
    {
      std::lock_guard<std::mutex> lock(m_handleMutex);
      if (m_handle >= 0)
        CameraReleaseImageBuffer(m_handle, pRawBuf);
    }
  }

  m_grabRunning.store(false);
}

// ---------------------------------------------------------------------------
// Reconnection (called from grab thread – must NOT join itself)
// ---------------------------------------------------------------------------
void InspectionCamera::attemptReconnect() {
  // Tear down existing handle
  {
    std::lock_guard<std::mutex> lock(m_handleMutex);
    if (m_handle >= 0) {
      CameraStop(m_handle);
      CameraUnInit(m_handle);
      m_handle = -1;
    }
  }

  const int maxAttempts = m_reconnectAttempts;
  int attempt = 0;
  bool ok = false;

  while (!m_stopRequested.load() &&
         (maxAttempts == 0 || attempt < maxAttempts)) {
    ++attempt;
    std::cout << "[InspectionCamera] Reconnect attempt " << attempt
              << " for s/n=" << m_deviceInfo.serialNumber << " ...\n";

    std::this_thread::sleep_for(
        std::chrono::milliseconds(static_cast<int>(m_reconnectDelayMs)));

    if (m_openIndex >= 0) {
      // Re-open by enumeration index (most reliable)
      CameraHandle h = -1;
      CameraSdkStatus s = CameraInitEx(m_openIndex, -1, -1, &h);
      if (s == CAMERA_STATUS_SUCCESS) {
        std::lock_guard<std::mutex> lock(m_handleMutex);
        m_handle = h;
        postOpenInit(); // re-allocates buffer, sets ISP format, CameraPlay
        ok = true;
        break;
      }
      std::cerr << "[InspectionCamera] CameraInitEx failed: " << statusStr(s)
                << '\n';
    } else {
      // Fall back to friendly name
      char name[32]{};
      std::strncpy(name, m_deviceInfo.friendlyName.c_str(), 31);
      CameraHandle h = -1;
      CameraSdkStatus s = CameraInitEx2(name, &h);
      if (s == CAMERA_STATUS_SUCCESS) {
        std::lock_guard<std::mutex> lock(m_handleMutex);
        m_handle = h;
        postOpenInit();
        ok = true;
        break;
      }
      std::cerr << "[InspectionCamera] CameraInitEx2 failed: " << statusStr(s)
                << '\n';
    }
  }

  if (ok) {
    std::string sn = m_deviceInfo.serialNumber;
    std::lock_guard<std::mutex> lk(m_cbMutex);
    if (m_reconnectCb)
      m_reconnectCb(sn);
    std::cout << "[InspectionCamera] Reconnected to s/n=" << sn << '\n';
  } else {
    m_stopRequested.store(true);
    std::lock_guard<std::mutex> lk(m_cbMutex);
    if (m_errorCb)
      m_errorCb("[InspectionCamera] Reconnect failed after " +
                std::to_string(attempt) + " attempts. Stopping.");
  }
}

// ---------------------------------------------------------------------------
// Single-frame synchronous grab
// ---------------------------------------------------------------------------
cv::Mat InspectionCamera::grabSingle() {
  if (!isOpen())
    return {};

  tSdkFrameHead fh{};
  BYTE *pRaw = nullptr;
  cv::Mat result;

  std::lock_guard<std::mutex> lock(m_handleMutex);

  // Pause continuous grab, switch to software trigger
  MV_CHECK(CameraPause(m_handle));
  MV_CHECK(CameraSetTriggerMode(m_handle, 1)); // software trigger

  // Fire trigger and wait
  MV_CHECK(CameraSoftTrigger(m_handle));

  CameraSdkStatus s = CameraGetImageBuffer(m_handle, &fh, &pRaw,
                                           static_cast<UINT>(m_grabTimeoutMs));
  if (s == CAMERA_STATUS_SUCCESS && pRaw) {
    s = CameraImageProcess(m_handle, pRaw, m_rgbBuf.get(), &fh);
    if (s == CAMERA_STATUS_SUCCESS) {
      const bool isMono = (m_outFmt == OutputFormat::Mono8);
      cv::Mat raw(fh.iHeight, fh.iWidth, isMono ? CV_8UC1 : CV_8UC3,
                  m_rgbBuf.get());
      result = raw.clone();
    }
    CameraReleaseImageBuffer(m_handle, pRaw);
  } else {
    std::cerr << "[InspectionCamera] grabSingle: " << statusStr(s) << '\n';
  }

  // Restore continuous free-run
  MV_CHECK(CameraSetTriggerMode(m_handle, 0));
  MV_CHECK(CameraPlay(m_handle));

  return result;
}

// ===========================================================================
// Internal helpers – ISP format & ROI (caller holds m_handleMutex)
// ===========================================================================

void InspectionCamera::applyOutputFormat(OutputFormat fmt) {
  m_outFmt = fmt;
  UINT mtype = (fmt == OutputFormat::Mono8) ? CAMERA_MEDIA_TYPE_MONO8
                                            : CAMERA_MEDIA_TYPE_BGR8;
  MV_CHECK(CameraSetIspOutFormat(m_handle, mtype));
}

void InspectionCamera::applyROI(const ROI &roi) {
  // iIndex=0xFF means custom ROI, Mode=0 normal, ModeSize=0, ZoomW/H=0
  int x = roi.x, y = roi.y;
  int w = roi.width, h = roi.height;

  // width/height == 0 → query sensor max and use that
  if (w == 0 || h == 0) {
    tSdkCameraCapbility cap{};
    if (CameraGetCapability(m_handle, &cap) == CAMERA_STATUS_SUCCESS) {
      if (w == 0)
        w = cap.sResolutionRange.iWidthMax;
      if (h == 0)
        h = cap.sResolutionRange.iHeightMax;
    }
  }
  MV_CHECK(CameraSetImageResolutionEx(m_handle,
                                      0xFF, // custom
                                      0, 0, // mode, modeSize
                                      x, y, w, h, 0,
                                      0)); // ZoomWidth, ZoomHeight
}

// ===========================================================================
// setParameters / getParameters
// ===========================================================================

void InspectionCamera::setParameters(const CameraParameters &p) {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  if (m_handle < 0)
    return;

  // Exposure
  if (p.autoExposure.has_value())
    MV_CHECK(CameraSetAeState(m_handle, *p.autoExposure ? TRUE : FALSE));
  if (p.exposureTimeUs.has_value())
    MV_CHECK(CameraSetExposureTime(m_handle, *p.exposureTimeUs));
  if (p.aeTarget.has_value())
    MV_CHECK(CameraSetAeTarget(m_handle, *p.aeTarget));

  // Gain
  if (p.analogGainX.has_value())
    MV_CHECK(CameraSetAnalogGainX(m_handle, *p.analogGainX));

  // Frame rate
  if (p.frameRateHz.has_value())
    // GigE: explicit rate. Non-GigE cameras return NOT_SUPPORTED, which is
    // logged but harmless.
    CameraSetFrameRate(m_handle, *p.frameRateHz);
  if (p.frameSpeedIndex.has_value())
    CameraSetFrameSpeed(m_handle, *p.frameSpeedIndex);

  // Output format & ROI
  if (p.outputFormat.has_value())
    applyOutputFormat(*p.outputFormat);
  if (p.roi.has_value())
    applyROI(*p.roi);

  // White balance
  if (p.whiteBalance.has_value()) {
    switch (*p.whiteBalance) {
    case WhiteBalanceMode::Auto:
      MV_CHECK(CameraSetWbMode(m_handle, TRUE));
      break;
    case WhiteBalanceMode::Manual:
      MV_CHECK(CameraSetWbMode(m_handle, FALSE));
      break;
    case WhiteBalanceMode::Once:
      MV_CHECK(CameraSetWbMode(m_handle, FALSE));
      MV_CHECK(CameraSetOnceWB(m_handle));
      break;
    }
  }
  if (p.wbR.has_value() && p.wbG.has_value() && p.wbB.has_value())
    MV_CHECK(CameraSetGain(m_handle, *p.wbR, *p.wbG, *p.wbB));

  // ISP quality
  if (p.gamma.has_value())
    MV_CHECK(CameraSetGamma(m_handle, *p.gamma));
  if (p.contrast.has_value())
    MV_CHECK(CameraSetContrast(m_handle, *p.contrast));
  if (p.saturation.has_value())
    MV_CHECK(CameraSetSaturation(m_handle, *p.saturation));
  if (p.sharpness.has_value())
    MV_CHECK(CameraSetSharpness(m_handle, *p.sharpness));

  // Trigger
  if (p.triggerMode.has_value())
    MV_CHECK(CameraSetTriggerMode(m_handle, static_cast<int>(*p.triggerMode)));
  if (p.triggerEdge.has_value())
    MV_CHECK(
        CameraSetExtTrigSignalType(m_handle, static_cast<int>(*p.triggerEdge)));
  if (p.triggerDelayUs.has_value())
    MV_CHECK(CameraSetTriggerDelayTime(m_handle, *p.triggerDelayUs));
  if (p.triggerCount.has_value())
    MV_CHECK(CameraSetTriggerCount(m_handle, *p.triggerCount));

  // Mirror
  if (p.mirrorHorizontal.has_value())
    MV_CHECK(CameraSetMirror(m_handle, MIRROR_DIRECTION_HORIZONTAL,
                             *p.mirrorHorizontal ? TRUE : FALSE));
  if (p.mirrorVertical.has_value())
    MV_CHECK(CameraSetMirror(m_handle, MIRROR_DIRECTION_VERTICAL,
                             *p.mirrorVertical ? TRUE : FALSE));

  // Local grab settings
  m_reconnectAttempts = p.reconnectAttempts;
  m_reconnectDelayMs = p.reconnectDelayMs;
  m_grabTimeoutMs = p.grabTimeoutMs;
  m_maxGrabRetries = p.maxGrabRetries;
}

CameraParameters InspectionCamera::getParameters() const {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  CameraParameters p;
  if (m_handle < 0)
    return p;

  double expUs = 0.0;
  if (CameraGetExposureTime(m_handle, &expUs) == CAMERA_STATUS_SUCCESS)
    p.exposureTimeUs = expUs;

  float gainX = 0.0f;
  if (CameraGetAnalogGainX(m_handle, &gainX) == CAMERA_STATUS_SUCCESS)
    p.analogGainX = gainX;

  int rateHz = 0;
  if (CameraGetFrameRate(m_handle, &rateHz) == CAMERA_STATUS_SUCCESS)
    p.frameRateHz = rateHz;

  int speedIdx = 0;
  if (CameraGetFrameSpeed(m_handle, &speedIdx) == CAMERA_STATUS_SUCCESS)
    p.frameSpeedIndex = speedIdx;

  BOOL aeOn = FALSE;
  if (CameraGetAeState(m_handle, &aeOn) == CAMERA_STATUS_SUCCESS)
    p.autoExposure = (aeOn == TRUE);

  tSdkImageResolution res{};
  if (CameraGetImageResolution(m_handle, &res) == CAMERA_STATUS_SUCCESS) {
    ROI roi;
    roi.x = res.iHOffsetFOV;
    roi.y = res.iVOffsetFOV;
    roi.width = res.iWidthFOV;
    roi.height = res.iHeightFOV;
    p.roi = roi;
  }

  p.outputFormat = m_outFmt;

  int gamma = 0, contrast = 0, saturation = 0, sharpness = 0;
  if (CameraGetGamma(m_handle, &gamma) == CAMERA_STATUS_SUCCESS)
    p.gamma = gamma;
  if (CameraGetContrast(m_handle, &contrast) == CAMERA_STATUS_SUCCESS)
    p.contrast = contrast;
  if (CameraGetSaturation(m_handle, &saturation) == CAMERA_STATUS_SUCCESS)
    p.saturation = saturation;
  if (CameraGetSharpness(m_handle, &sharpness) == CAMERA_STATUS_SUCCESS)
    p.sharpness = sharpness;

  INT trigMode = 0;
  if (CameraGetTriggerMode(m_handle, &trigMode) == CAMERA_STATUS_SUCCESS)
    p.triggerMode = static_cast<TriggerMode>(trigMode);

  p.reconnectAttempts = m_reconnectAttempts;
  p.reconnectDelayMs = m_reconnectDelayMs;
  p.grabTimeoutMs = m_grabTimeoutMs;
  p.maxGrabRetries = m_maxGrabRetries;

  return p;
}

// ===========================================================================
// Individual setters
// ===========================================================================

void InspectionCamera::setExposureTime(double us) {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  MV_CHECK(CameraSetExposureTime(m_handle, us));
}

void InspectionCamera::setAutoExposure(bool enable) {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  MV_CHECK(CameraSetAeState(m_handle, enable ? TRUE : FALSE));
}

void InspectionCamera::setAeTarget(int target) {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  MV_CHECK(CameraSetAeTarget(m_handle, target));
}

void InspectionCamera::setAnalogGain(float multiplier) {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  MV_CHECK(CameraSetAnalogGainX(m_handle, multiplier));
}

void InspectionCamera::getAnalogGainRange(float &minG, float &maxG,
                                          float &step) const {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  if (m_handle >= 0)
    CameraGetAnalogGainXRange(m_handle, &minG, &maxG, &step);
}

void InspectionCamera::setFrameRate(int hz) {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  CameraSetFrameRate(m_handle, hz); // returns NOT_SUPPORTED on USB – ok
}

void InspectionCamera::setFrameSpeed(int index) {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  CameraSetFrameSpeed(m_handle, index);
}

void InspectionCamera::setOutputFormat(OutputFormat fmt) {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  applyOutputFormat(fmt);
}

void InspectionCamera::setROI(const ROI &roi) {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  applyROI(roi);
}

void InspectionCamera::resetROI() {
  setROI({0, 0, 0, 0}); // zeros → sensor max
}

void InspectionCamera::setWhiteBalance(WhiteBalanceMode mode) {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  switch (mode) {
  case WhiteBalanceMode::Auto:
    MV_CHECK(CameraSetWbMode(m_handle, TRUE));
    break;
  case WhiteBalanceMode::Manual:
    MV_CHECK(CameraSetWbMode(m_handle, FALSE));
    break;
  case WhiteBalanceMode::Once:
    MV_CHECK(CameraSetWbMode(m_handle, FALSE));
    MV_CHECK(CameraSetOnceWB(m_handle));
    break;
  }
}

void InspectionCamera::setWhiteBalanceGain(int r, int g, int b) {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  MV_CHECK(CameraSetGain(m_handle, r, g, b));
}

void InspectionCamera::doOnceWhiteBalance() {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  MV_CHECK(CameraSetOnceWB(m_handle));
}

void InspectionCamera::setGamma(int value) {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  MV_CHECK(CameraSetGamma(m_handle, value));
}

void InspectionCamera::setContrast(int value) {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  MV_CHECK(CameraSetContrast(m_handle, value));
}

void InspectionCamera::setSaturation(int value) {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  MV_CHECK(CameraSetSaturation(m_handle, value));
}

void InspectionCamera::setSharpness(int value) {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  MV_CHECK(CameraSetSharpness(m_handle, value));
}

void InspectionCamera::setTriggerMode(TriggerMode mode) {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  MV_CHECK(CameraSetTriggerMode(m_handle, static_cast<int>(mode)));
}

void InspectionCamera::setTriggerEdge(TriggerEdge edge) {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  MV_CHECK(CameraSetExtTrigSignalType(m_handle, static_cast<int>(edge)));
}

void InspectionCamera::setTriggerDelay(uint32_t us) {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  MV_CHECK(CameraSetTriggerDelayTime(m_handle, us));
}

void InspectionCamera::setTriggerCount(int count) {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  MV_CHECK(CameraSetTriggerCount(m_handle, count));
}

void InspectionCamera::executeSoftwareTrigger() {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  MV_CHECK(CameraSoftTrigger(m_handle));
}

void InspectionCamera::setMirrorHorizontal(bool enable) {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  MV_CHECK(CameraSetMirror(m_handle, MIRROR_DIRECTION_HORIZONTAL,
                           enable ? TRUE : FALSE));
}

void InspectionCamera::setMirrorVertical(bool enable) {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  MV_CHECK(CameraSetMirror(m_handle, MIRROR_DIRECTION_VERTICAL,
                           enable ? TRUE : FALSE));
}

// ===========================================================================
// Individual getters
// ===========================================================================

double InspectionCamera::getExposureTime() const {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  double v = 0.0;
  CameraGetExposureTime(m_handle, &v);
  return v;
}

float InspectionCamera::getAnalogGain() const {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  float v = 0.0f;
  CameraGetAnalogGainX(m_handle, &v);
  return v;
}

int InspectionCamera::getFrameRate() const {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  int v = 0;
  CameraGetFrameRate(m_handle, &v);
  return v;
}

ROI InspectionCamera::getROI() const {
  std::lock_guard<std::mutex> lock(m_handleMutex);
  tSdkImageResolution res{};
  ROI roi;
  if (CameraGetImageResolution(m_handle, &res) == CAMERA_STATUS_SUCCESS) {
    roi.x = res.iHOffsetFOV;
    roi.y = res.iVOffsetFOV;
    roi.width = res.iWidthFOV;
    roi.height = res.iHeightFOV;
  }
  return roi;
}

OutputFormat InspectionCamera::getOutputFormat() const { return m_outFmt; }

DeviceInfo InspectionCamera::getDeviceInfo() const { return m_deviceInfo; }

// ===========================================================================
// Callbacks
// ===========================================================================

void InspectionCamera::setFrameCallback(FrameCallback cb) {
  std::lock_guard<std::mutex> lk(m_cbMutex);
  m_frameCb = std::move(cb);
}

void InspectionCamera::setErrorCallback(ErrorCallback cb) {
  std::lock_guard<std::mutex> lk(m_cbMutex);
  m_errorCb = std::move(cb);
}

void InspectionCamera::setReconnectCallback(ReconnectCallback cb) {
  std::lock_guard<std::mutex> lk(m_cbMutex);
  m_reconnectCb = std::move(cb);
}

// ===========================================================================
// Reconnect control
// ===========================================================================

void InspectionCamera::setAutoReconnect(bool enable, int maxAttempts,
                                        double delayMs) {
  m_autoReconnect.store(enable);
  m_reconnectAttempts = maxAttempts;
  m_reconnectDelayMs = delayMs;
}

} // namespace inspection
