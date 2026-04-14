#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace inspection {

/// Transport / interface type detected from tSdkCameraDevInfo.acPortType
enum class CameraType {
    GigE,
    USB,
    Unknown
};

/// Trigger acquisition mode (maps directly to MVSDK iModeSel)
enum class TriggerMode {
    Continuous = 0,  ///< Free-run continuous acquisition
    Software   = 1,  ///< Frame triggered by executeSoftwareTrigger()
    Hardware   = 2   ///< Frame triggered by external hardware signal
};

/// Hardware trigger signal type (maps to emExtTrigSignal)
enum class TriggerEdge {
    Leading,    ///< EXT_TRIG_LEADING_EDGE  (rising edge)
    Trailing,   ///< EXT_TRIG_TRAILING_EDGE (falling edge)
    HighLevel,  ///< EXT_TRIG_HIGH_LEVEL
    LowLevel    ///< EXT_TRIG_LOW_LEVEL
};

/// White-balance operating mode
enum class WhiteBalanceMode {
    Manual,  ///< Fixed R/G/B digital gain (set via wbR/wbG/wbB)
    Auto,    ///< Continuous auto white-balance
    Once     ///< One-shot scene-based manual WB (CameraSetOnceWB)
};

/// ISP output pixel format → determines the cv::Mat type delivered to callbacks
enum class OutputFormat {
    BGR8,  ///< CV_8UC3  (OpenCV native colour, CAMERA_MEDIA_TYPE_BGR8)
    Mono8  ///< CV_8UC1  (monochrome,            CAMERA_MEDIA_TYPE_MONO8)
};

/// Region of interest.  A zero width or height resets that axis to the sensor maximum.
struct ROI {
    int x{0};
    int y{0};
    int width{0};   ///< 0 → sensor maximum
    int height{0};  ///< 0 → sensor maximum
};

// ---------------------------------------------------------------------------
/// \struct CameraParameters
/// All std::optional fields are applied only when they hold a value.
// ---------------------------------------------------------------------------
struct CameraParameters {
    // ── Exposure ──────────────────────────────────────────────────────────────
    std::optional<double> exposureTimeUs;  ///< CameraSetExposureTime (µs)
    std::optional<bool>   autoExposure;    ///< CameraSetAeState
    std::optional<int>    aeTarget;        ///< AE brightness target 0–255

    // ── Gain ──────────────────────────────────────────────────────────────────
    /// Analog gain multiplier (1.0 = unity, 2.0 ≈ +6 dB).
    /// Valid range read from camera via getAnalogGainXRange().
    std::optional<float>  analogGainX;     ///< CameraSetAnalogGainX

    // ── Frame rate ────────────────────────────────────────────────────────────
    /// Explicit rate in Hz – effective for GigE cameras (CameraSetFrameRate).
    /// ≤0 means maximum. Ignored on USB cameras (use frameSpeedIndex instead).
    std::optional<int>    frameRateHz;
    /// Speed-mode index for USB cameras: 0=low, 1=normal, 2=high, 3=super.
    /// Ignored on GigE cameras (CameraSetFrameSpeed).
    std::optional<int>    frameSpeedIndex;

    // ── Format & ROI ──────────────────────────────────────────────────────────
    std::optional<OutputFormat> outputFormat;  ///< BGR8 or Mono8 ISP output
    std::optional<ROI>          roi;

    // ── White balance ─────────────────────────────────────────────────────────
    std::optional<WhiteBalanceMode> whiteBalance;
    /// Digital RGB gain 0–400 (100 = 1×).  Applied when mode is Manual.
    std::optional<int> wbR, wbG, wbB;  ///< CameraSetGain (R,G,B)

    // ── Image quality (ISP) ───────────────────────────────────────────────────
    std::optional<int> gamma;      ///< CameraSetGamma
    std::optional<int> contrast;   ///< CameraSetContrast
    std::optional<int> saturation; ///< CameraSetSaturation (colour cameras only)
    std::optional<int> sharpness;  ///< CameraSetSharpness

    // ── Trigger ───────────────────────────────────────────────────────────────
    std::optional<TriggerMode>  triggerMode;
    std::optional<TriggerEdge>  triggerEdge;       ///< CameraSetExtTrigSignalType
    std::optional<uint32_t>     triggerDelayUs;    ///< CameraSetTriggerDelayTime
    std::optional<int>          triggerCount;      ///< CameraSetTriggerCount (frames/trigger)

    // ── Mirror / flip ─────────────────────────────────────────────────────────
    std::optional<bool> mirrorHorizontal;  ///< CameraSetMirror(0, …)
    std::optional<bool> mirrorVertical;    ///< CameraSetMirror(1, …)

    // ── Connection / grab settings (stored locally, not written to camera) ────
    int    reconnectAttempts{5};       ///< 0 = unlimited
    double reconnectDelayMs{1500.0};
    int    grabTimeoutMs{5000};
    int    maxGrabRetries{3};
};

// ---------------------------------------------------------------------------
/// \struct DeviceInfo
/// Per-camera information returned by enumeration.
// ---------------------------------------------------------------------------
struct DeviceInfo {
    std::string productSeries;   ///< tSdkCameraDevInfo.acProductSeries
    std::string modelName;       ///< tSdkCameraDevInfo.acProductName
    std::string friendlyName;    ///< tSdkCameraDevInfo.acFriendlyName
    std::string serialNumber;    ///< tSdkCameraDevInfo.acSn  (unique per device)
    std::string driverVersion;   ///< tSdkCameraDevInfo.acDriverVersion
    std::string sensorType;      ///< tSdkCameraDevInfo.acSensorType
    std::string portType;        ///< "USB" or "GigE" (raw acPortType string)
    CameraType  type{CameraType::Unknown};
    bool        isMonoSensor{false};   ///< Populated after opening (capability query)
    int         enumerationIndex{-1};  ///< 0-based index from CameraEnumerateDevice
};

} // namespace inspection
