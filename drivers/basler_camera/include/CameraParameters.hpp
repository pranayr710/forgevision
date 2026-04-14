#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace basler_driver {

/// Camera interface type
enum class CameraType { GigE, USB, Unknown };

/// Pixel format options mirroring common Pylon formats
enum class PixelFormat {
  Mono8,
  Mono10,
  Mono12,
  Mono16,
  BayerRG8,
  BayerBG8,
  BayerGB8,
  BayerGR8,
  RGB8Packed,
  BGR8Packed,
  YUV422Packed,
  YUV422_YUYV_Packed
};

/// Trigger mode settings
enum class TriggerMode {
  Off,      ///< Free-run (continuous) acquisition
  Software, ///< Triggered by software command
  Hardware  ///< Triggered by external hardware signal
};

/// Trigger activation edge
enum class TriggerActivation {
  RisingEdge,
  FallingEdge,
  AnyEdge,
  LevelHigh,
  LevelLow
};

/// Auto exposure / auto gain mode
enum class AutoMode { Off, Once, Continuous };

/// Region of interest
struct ROI {
  int64_t offsetX{0};
  int64_t offsetY{0};
  int64_t width{0};  ///< 0 means use max available
  int64_t height{0}; ///< 0 means use max available
};

/// Configuration for the "Virtual Trigger" (Hybrid Mode detection)
struct VirtualTriggerConfig {
  bool enabled{false};
  ROI detectionROI;      ///< Subset of the frame to monitor for presence
  double threshold{5.0}; ///< Edge density threshold (%) to trigger inspection
  int minArea{500};      ///< Minimum pixel area to consider as a valid part
  int cooldownMs{500};   ///< Ignore subsequent detections for this duration
};

/// Comprehensive camera parameter struct
/// All optional fields are only applied when they hold a value.
struct CameraParameters {
  // --- Acquisition ---
  std::optional<double> exposureTimeUs; ///< Exposure time in microseconds
  std::optional<double> gainDb;         ///< Gain in dB
  std::optional<double> blackLevelRaw;  ///< Black level (raw counts)
  std::optional<double> frameRateFps;   ///< Acquisition frame rate (fps)
  std::optional<bool> enableFrameRate;  ///< Enable/disable frame rate limit
  std::optional<AutoMode> autoExposure; ///< Auto exposure mode
  std::optional<AutoMode> autoGain;     ///< Auto gain mode
  std::optional<AutoMode>
      autoWhiteBalance; ///< Auto white balance (colour cameras)

  // --- Format & ROI ---
  std::optional<PixelFormat> pixelFormat;
  std::optional<ROI> roi;          ///< Region of interest
  std::optional<int64_t> binningH; ///< Horizontal binning
  std::optional<int64_t> binningV; ///< Vertical binning
  std::optional<bool> reverseX;
  std::optional<bool> reverseY;

  // --- Trigger ---
  std::optional<TriggerMode> triggerMode;
  std::optional<TriggerActivation> triggerActivation;
  std::optional<double> triggerDelayUs; ///< Delay after trigger (µs)

  // --- GigE specific ---
  std::optional<int64_t> packetSize;       ///< GigE packet size (bytes)
  std::optional<int64_t> interPacketDelay; ///< GigE inter-packet delay (ticks)
  std::optional<int64_t>
      frameTransmissionDelay; ///< GigE frame transmission delay

  // --- Connection / grab ---
  int reconnectAttempts{5}; ///< Max reconnection attempts (0 = unlimited)
  double reconnectDelayMs{1000.0}; ///< Delay between reconnect attempts (ms)
  int grabTimeoutMs{5000};         ///< Grab timeout per frame (ms)
  int maxGrabRetries{3}; ///< Per-frame grab retries before error callback

  // --- Hybrid Virtual Trigger ---
  std::optional<VirtualTriggerConfig> virtualTrigger;
};

/// Per-device information returned by enumeration
struct DeviceInfo {
  std::string serialNumber;
  std::string modelName;
  std::string vendorName;
  std::string deviceVersion;
  std::string userDefinedName;
  std::string ipAddress;  ///< Populated for GigE devices
  std::string macAddress; ///< Populated for GigE devices
  std::string deviceGuid; ///< USB GUID / GigE device GUID
  CameraType type{CameraType::Unknown};
  bool isAvailable{true};
};

} // namespace basler_driver
