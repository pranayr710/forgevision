#pragma once

#include "CameraParameters.hpp"

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace inspection {

class InspectionCamera;

// ---------------------------------------------------------------------------
/// \class InspectionCameraManager
/// \brief Discovers and manages multiple MindVision MVSDK cameras (GigE + USB).
///
/// \code
///   InspectionCameraManager mgr;
///   auto devices = mgr.enumerateDevices();
///   mgr.printDeviceList();
///
///   CameraParameters p;
///   p.exposureTimeUs = 8000.0;
///   auto cam = mgr.openFirstCamera(p);
///   cam->startGrabbing();
/// \endcode
// ---------------------------------------------------------------------------
class InspectionCameraManager {
public:
    /// Calls CameraSdkInit(0) (English locale).
    InspectionCameraManager();

    /// Calls closeAll(), then no explicit SDK shutdown required.
    ~InspectionCameraManager();

    // ------------------------------------------------------------------
    // Discovery
    // ------------------------------------------------------------------

    /// Enumerate all reachable cameras (GigE + USB).
    std::vector<DeviceInfo> enumerateDevices() const;

    /// Only GigE cameras.
    std::vector<DeviceInfo> enumerateGigEDevices() const;

    /// Only USB cameras.
    std::vector<DeviceInfo> enumerateUSBDevices() const;

    /// Find by exact serial number.
    std::optional<DeviceInfo> findBySerial(const std::string& serial) const;

    /// Find all cameras whose model name contains the given substring.
    std::vector<DeviceInfo> findByModel(const std::string& modelSubstring) const;

    // ------------------------------------------------------------------
    // Camera factory
    // ------------------------------------------------------------------

    /// Open a camera from a DeviceInfo struct.
    std::shared_ptr<InspectionCamera> openCamera(
        const DeviceInfo&       info,
        const CameraParameters& params = {});

    /// Open the first available camera (any transport).
    std::shared_ptr<InspectionCamera> openFirstCamera(
        const CameraParameters& params = {});

    /// Open by serial number.
    std::shared_ptr<InspectionCamera> openBySerial(
        const std::string&      serial,
        const CameraParameters& params = {});

    /// Open by enumeration index (0-based).
    std::shared_ptr<InspectionCamera> openByIndex(
        int                     index,
        const CameraParameters& params = {});

    // ------------------------------------------------------------------
    // Registry
    // ------------------------------------------------------------------

    /// All cameras that are still alive (shared_ptr not expired).
    std::vector<std::shared_ptr<InspectionCamera>> activeCameras() const;

    /// Stop grabbing and close every managed camera.
    void closeAll();

    // ------------------------------------------------------------------
    // Utilities
    // ------------------------------------------------------------------

    /// Pretty-print all discovered cameras to stdout.
    void printDeviceList() const;

    /// MVSDK library version string (parsed from SDK header macros).
    static std::string sdkVersion();

private:
    std::vector<std::weak_ptr<InspectionCamera>> m_cameras;
};

} // namespace inspection
