#pragma once

#include "CameraParameters.hpp"

#include <opencv2/core.hpp>

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

// Forward-declare MVSDK C types so this header stays SDK-free for consumers.
typedef int CameraHandle;

namespace inspection {

// ---------------------------------------------------------------------------
// Callback signatures
// ---------------------------------------------------------------------------

/// Invoked from the grab thread for every successfully decoded frame.
/// @param frame        BGR8 or Mono8 cv::Mat – caller owns its data.
/// @param frameId      SDK frame counter (uiTimeStamp / 0.1 ms cast to count).
/// @param timestampMs  Capture timestamp in milliseconds (uiTimeStamp × 0.1).
using FrameCallback = std::function<void(const cv::Mat &frame, uint64_t frameId,
                                         uint64_t timestampMs)>;

/// Invoked on grab errors or connection loss.
using ErrorCallback = std::function<void(const std::string &message)>;

/// Invoked after a successful automatic reconnection.
using ReconnectCallback = std::function<void(const std::string &serialNumber)>;

// ---------------------------------------------------------------------------
/// \class InspectionCamera
/// \brief Thread-safe C++ wrapper over one MindVision MVSDK camera (GigE /
/// USB).
///
/// Typical usage:
/// \code
///   InspectionCamera cam;
///   cam.setFrameCallback([](const cv::Mat& f, uint64_t id, uint64_t ts){ … });
///   cam.open(0);                  // by enumeration index
///   cam.setParameters(params);
///   cam.startGrabbing();
///   // … do work …
///   cam.stopGrabbing();
///   cam.close();
/// \endcode
// ---------------------------------------------------------------------------
class InspectionCamera {
public:
  InspectionCamera();
  ~InspectionCamera();

  // Non-copyable / non-movable (owns OS-level camera handle)
  InspectionCamera(const InspectionCamera &) = delete;
  InspectionCamera &operator=(const InspectionCamera &) = delete;
  InspectionCamera(InspectionCamera &&) = delete;
  InspectionCamera &operator=(InspectionCamera &&) = delete;

  // ------------------------------------------------------------------
  // Lifecycle
  // ------------------------------------------------------------------

  /// Open by 0-based enumeration index (from InspectionCameraManager).
  bool open(int enumerationIndex);

  /// Open using a pre-built DeviceInfo (returned by InspectionCameraManager).
  bool open(const DeviceInfo &info);

  /// Close the camera and release all MVSDK / system resources.
  void close();

  /// @return true if the camera handle is currently valid and open.
  bool isOpen() const;

  // ------------------------------------------------------------------
  // Grabbing
  // ------------------------------------------------------------------

  /// Start continuous frame acquisition in a background thread.
  /// The FrameCallback is called for every successfully decoded frame.
  void startGrabbing();

  /// Stop frame acquisition and join the grab thread.
  void stopGrabbing();

  /// @return true while the internal grab thread is running.
  bool isGrabbing() const;

  /// Grab one frame synchronously (blocking, safe to call without
  /// startGrabbing – temporarily puts camera into software-trigger mode).
  /// @return Decoded cv::Mat, or empty Mat on timeout / error.
  cv::Mat grabSingle();

  // ------------------------------------------------------------------
  // Parameters (all thread-safe; may be called while grabbing)
  // ------------------------------------------------------------------

  /// Apply a CameraParameters struct.  Only fields holding a value are written.
  void setParameters(const CameraParameters &params);

  /// Read current parameters back from the camera.
  CameraParameters getParameters() const;

  // Individual setters -------------------------------------------------
  void setExposureTime(double us);
  void setAutoExposure(bool enable);
  void setAeTarget(int target); ///< AE brightness target 0–255

  void setAnalogGain(float multiplier); ///< CameraSetAnalogGainX
  void getAnalogGainRange(float &minG, float &maxG, float &step) const;

  void setFrameRate(int hz);     ///< GigE: CameraSetFrameRate
  void setFrameSpeed(int index); ///< USB:  CameraSetFrameSpeed (0–3)

  void setOutputFormat(OutputFormat fmt);
  void setROI(const ROI &roi);
  void resetROI(); ///< Restore full-sensor ROI

  void setWhiteBalance(WhiteBalanceMode mode);
  void setWhiteBalanceGain(int r, int g, int b); ///< CameraSetGain
  void doOnceWhiteBalance();                     ///< CameraSetOnceWB

  void setGamma(int value);
  void setContrast(int value);
  void setSaturation(int value); ///< Colour cameras only
  void setSharpness(int value);

  void setTriggerMode(TriggerMode mode);
  void setTriggerEdge(TriggerEdge edge); ///< CameraSetExtTrigSignalType
  void setTriggerDelay(uint32_t us);     ///< CameraSetTriggerDelayTime
  void setTriggerCount(int count);       ///< Frames per trigger event
  void executeSoftwareTrigger();         ///< CameraSoftTrigger

  void setMirrorHorizontal(bool enable); ///< CameraSetMirror(0,…)
  void setMirrorVertical(bool enable);   ///< CameraSetMirror(1,…)

  // Individual getters -------------------------------------------------
  double getExposureTime() const;
  float getAnalogGain() const;
  int getFrameRate() const;
  ROI getROI() const;
  OutputFormat getOutputFormat() const;
  DeviceInfo getDeviceInfo() const;

  // ------------------------------------------------------------------
  // Callbacks
  // ------------------------------------------------------------------

  void setFrameCallback(FrameCallback cb);
  void setErrorCallback(ErrorCallback cb);
  void setReconnectCallback(ReconnectCallback cb);

  // ------------------------------------------------------------------
  // Reconnection
  // ------------------------------------------------------------------

  /// Enable / disable automatic reconnection on camera disconnect.
  void setAutoReconnect(bool enable, int maxAttempts = 5,
                        double delayMs = 1500.0);

private:
  // ── Internal helpers ──────────────────────────────────────────────
  bool openByIndex(int idx);
  void postOpenInit(); ///< Allocate buffer, set ISP format, CameraPlay
  void grabLoop();
  void attemptReconnect();

  // MVSDK status-to-string for log messages
  static std::string statusStr(int status);

  // Connection-status callback (called by MVSDK on cable pull / reconnect)
  static void onConnectionStatus(CameraHandle hCamera, unsigned int msg,
                                 unsigned int uParam, void *pContext);

  // Apply individual parameters (all called inside m_handleMutex)
  void applyOutputFormat(OutputFormat fmt);
  void applyROI(const ROI &roi);

  // ── State ────────────────────────────────────────────────────────
  CameraHandle m_handle{-1};
  DeviceInfo m_deviceInfo;
  int m_openIndex{-1}; ///< For reconnect by index
  OutputFormat m_outFmt{OutputFormat::BGR8};
  bool m_isMonoSensor{false};

  // RGB/mono output buffer (allocated once from capability max resolution)
  std::unique_ptr<uint8_t[]> m_rgbBuf;
  std::size_t m_rgbBufBytes{0};

  mutable std::mutex m_handleMutex; ///< Guards all CameraXxx(m_handle,…) calls

  // ── Grab thread ──────────────────────────────────────────────────
  std::thread m_grabThread;
  std::atomic<bool> m_grabRunning{false};
  std::atomic<bool> m_stopRequested{false};
  std::atomic<bool> m_deviceLost{false}; ///< Set by onConnectionStatus

  // ── Reconnection ─────────────────────────────────────────────────
  std::atomic<bool> m_autoReconnect{true};
  int m_reconnectAttempts{5};
  double m_reconnectDelayMs{1500.0};
  int m_grabTimeoutMs{5000};
  int m_maxGrabRetries{3};

  // ── Callbacks ─────────────────────────────────────────────────────
  FrameCallback m_frameCb;
  ErrorCallback m_errorCb;
  ReconnectCallback m_reconnectCb;
  mutable std::mutex m_cbMutex; ///< Guards callback function objects
};

} // namespace inspection
