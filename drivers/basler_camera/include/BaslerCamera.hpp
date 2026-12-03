#pragma once

#include "CameraParameters.hpp"

#include <opencv2/core.hpp>

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

// Forward-declare Pylon types to keep this header Pylon-free for consumers.
#ifndef SIMULATED_CAMERA
namespace Pylon {
class CInstantCamera;
class CDeviceInfo;
} // namespace Pylon
#endif

namespace basler_driver {

// ---------------------------------------------------------------------------
// Callback types
// ---------------------------------------------------------------------------

/// Called from the grab thread each time a new frame is available.
/// @param frame   Decoded OpenCV image (never empty on success).
/// @param frameNr Pylon block/frame counter.
/// @param timestampNs Camera timestamp in nanoseconds (Pylon ticks × 8 for
/// GigE).
using FrameCallback = std::function<void(const cv::Mat &frame, uint64_t frameNr,
                                         uint64_t timestampNs, bool isPartPresent)>;

/// Called when a grab error or connection error occurs.
using ErrorCallback = std::function<void(const std::string &message)>;

/// Called after a successful reconnection.
using ReconnectCallback = std::function<void(const std::string &serialNumber)>;

// ---------------------------------------------------------------------------
/// \class BaslerCamera
/// \brief Thread-safe wrapper around a single Basler camera (GigE or USB3).
///
/// Typical usage:
/// \code
///   BaslerCamera cam;
///   cam.setFrameCallback([](const cv::Mat& img, uint64_t n, uint64_t ts, bool part){ ...
///   }); cam.open("12345678");          // by serial number, or empty for first
///   found cam.setParameters(params); cam.startGrabbing();
///   // ... do work ...
///   cam.stopGrabbing();
///   cam.close();
/// \endcode
// ---------------------------------------------------------------------------
class BaslerCamera {
public:
  BaslerCamera();
  ~BaslerCamera();

  // Non-copyable, non-movable (owns OS resources)
  BaslerCamera(const BaslerCamera &) = delete;
  BaslerCamera &operator=(const BaslerCamera &) = delete;
  BaslerCamera(BaslerCamera &&) = delete;
  BaslerCamera &operator=(BaslerCamera &&) = delete;

  // ------------------------------------------------------------------
  // Lifecycle
  // ------------------------------------------------------------------

  /// Open camera by serial number.  Pass an empty string to open the
  /// first available camera (any transport layer).
  /// @throws std::runtime_error on failure.
  bool open(const std::string &serialNumber = "");

  /// Open camera from a pre-built DeviceInfo (returned by CameraManager).
  /// @throws std::runtime_error on failure.
  bool open(const DeviceInfo &info);

  /// Close the camera and release all resources.
  void close();

  /// @return true if the camera is currently open.
  bool isOpen() const;

  // ------------------------------------------------------------------
  // Grabbing
  // ------------------------------------------------------------------

  /// Start continuous frame acquisition in a background thread.
  /// The FrameCallback is invoked for every successfully decoded frame.
  void startGrabbing();

  /// Stop frame acquisition and join the grab thread.
  void stopGrabbing();

  /// @return true if the grab loop is running.
  bool isGrabbing() const;

  /// Grab a single frame synchronously (blocking).
  /// Useful for one-shot or software-triggered workflows.
  /// @return Decoded cv::Mat, or empty Mat on failure/timeout.
  cv::Mat grabSingle();

  // ------------------------------------------------------------------
  // Parameter access
  // ------------------------------------------------------------------

  /// Apply a full CameraParameters struct.  Only fields that hold a
  /// value are written; the rest are left unchanged.
  void setParameters(const CameraParameters &params);

  /// Retrieve current parameters from the camera node map.
  CameraParameters getParameters() const;

  // Individual setters – can be called while grabbing (thread-safe).
  void setExposureTime(double microseconds);
  void setGain(double dB);
  void setBlackLevel(double raw);
  void setFrameRate(double fps, bool enable = true);
  void setAutoExposure(AutoMode mode);
  void setAutoGain(AutoMode mode);
  void setAutoWhiteBalance(AutoMode mode);
  void setPixelFormat(PixelFormat fmt);
  void setROI(const ROI &roi);
  void setBinning(int64_t horizontal, int64_t vertical);
  void setReverseX(bool enable);
  void setReverseY(bool enable);
  void setTriggerMode(TriggerMode mode);
  void setTriggerActivation(TriggerActivation activation);
  void setTriggerDelay(double microseconds);
  void executeSoftwareTrigger();

  // GigE-specific
  void setPacketSize(int64_t bytes);
  void setInterPacketDelay(int64_t ticks);
  void optimizeGigEBandwidth(); ///< Runs Pylon auto packet-size negotiation

  // Individual getters
  double getExposureTime() const;
  double getGain() const;
  double getFrameRate() const;
  ROI getROI() const;
  PixelFormat getPixelFormat() const;
  DeviceInfo getDeviceInfo() const;

  // ------------------------------------------------------------------
  // Callbacks
  // ------------------------------------------------------------------

  void setFrameCallback(FrameCallback cb);
  void setErrorCallback(ErrorCallback cb);
  void setReconnectCallback(ReconnectCallback cb);

  /// Configure the virtual trigger for hybrid mode
  void setVirtualTrigger(const VirtualTriggerConfig &config);

  // ------------------------------------------------------------------
  // Reconnection
  // ------------------------------------------------------------------

  /// Enable / disable automatic reconnection on connection loss.
  void setAutoReconnect(bool enable, int maxAttempts = 5,
                        double delayMs = 1000.0);

private:
  // Internal helpers
#ifndef SIMULATED_CAMERA
  bool openDevice(const Pylon::CDeviceInfo &pylonInfo);
#endif
  void grabLoop();
  void attemptReconnect();
  bool applyNodeValue(const std::string &nodeName, int64_t value);
  bool applyNodeValue(const std::string &nodeName, double value);
  bool applyNodeValue(const std::string &nodeName, bool value);
  bool applyNodeEnum(const std::string &nodeName, const std::string &value);
  int64_t readIntNode(const std::string &nodeName) const;
  double readFloatNode(const std::string &nodeName) const;
  std::string readEnumNode(const std::string &nodeName) const;
  bool readBoolNode(const std::string &nodeName) const;

  static std::string pixelFormatToString(PixelFormat fmt);
  static PixelFormat stringToPixelFormat(const std::string &s);
  static std::string autoModeToString(AutoMode m);
  static std::string triggerModeToString(TriggerMode m);
  static std::string triggerActivationToString(TriggerActivation a);
#ifndef SIMULATED_CAMERA
  static CameraType detectCameraType(const Pylon::CDeviceInfo &info);

  // State
  std::unique_ptr<Pylon::CInstantCamera> m_camera;
#endif
  DeviceInfo m_deviceInfo;
  std::string m_serialToReopen;

  mutable std::mutex m_cameraMutex; ///< Guards m_camera node-map access

  // Grab thread
  std::thread m_grabThread;
  std::atomic<bool> m_grabRunning{false};
  std::atomic<bool> m_stopRequested{false};

  // Reconnection
  std::atomic<bool> m_autoReconnect{true};
  int m_reconnectAttempts{5};
  double m_reconnectDelayMs{1000.0};
  int m_grabTimeoutMs{5000};
  int m_maxGrabRetries{3};

  // Callbacks
  FrameCallback m_frameCb;
  ErrorCallback m_errorCb;
  ReconnectCallback m_reconnectCb;
  mutable std::mutex m_cbMutex; ///< Guards callback pointers

  // Hybrid Trigger State
  VirtualTriggerConfig m_triggerConfig;
  std::chrono::steady_clock::time_point m_lastTriggerTime;
  std::mutex m_triggerMutex;

#ifdef SIMULATED_CAMERA
  // Simulator state: the parameters last set, and where frames come from.
  CameraParameters m_simParams;
  bool m_simOpen{false};
#endif
};

} // namespace basler_driver
