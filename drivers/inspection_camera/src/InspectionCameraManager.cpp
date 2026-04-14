#include "InspectionCameraManager.hpp"
#include "InspectionCamera.hpp"

// MindVision MVSDK C API
#include <CameraApi.h>

#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace inspection {

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

static CameraType detectType(const tSdkCameraDevInfo& d)
{
    std::string pt(d.acPortType);
    if (pt.find("GigE") != std::string::npos ||
        pt.find("gige") != std::string::npos)
        return CameraType::GigE;
    if (pt.find("USB") != std::string::npos ||
        pt.find("usb")  != std::string::npos)
        return CameraType::USB;
    return CameraType::Unknown;
}

static DeviceInfo toDeviceInfo(const tSdkCameraDevInfo& d, int idx)
{
    DeviceInfo info;
    info.productSeries    = d.acProductSeries;
    info.modelName        = d.acProductName;
    info.friendlyName     = d.acFriendlyName;
    info.serialNumber     = d.acSn;
    info.driverVersion    = d.acDriverVersion;
    info.sensorType       = d.acSensorType;
    info.portType         = d.acPortType;
    info.type             = detectType(d);
    info.enumerationIndex = idx;
    return info;
}

// ---------------------------------------------------------------------------
// Constructor / Destructor
// ---------------------------------------------------------------------------

InspectionCameraManager::InspectionCameraManager()
{
    // 0 = English UI (avoids Chinese popups in headless environments)
    CameraSdkInit(0);
}

InspectionCameraManager::~InspectionCameraManager()
{
    closeAll();
}

// ---------------------------------------------------------------------------
// Enumeration
// ---------------------------------------------------------------------------

std::vector<DeviceInfo> InspectionCameraManager::enumerateDevices() const
{
    INT n = CameraEnumerateDeviceEx();
    if (n <= 0) return {};

    std::vector<tSdkCameraDevInfo> raw(static_cast<size_t>(n));
    INT count = n;
    if (CameraEnumerateDevice(raw.data(), &count) != CAMERA_STATUS_SUCCESS)
        return {};

    std::vector<DeviceInfo> result;
    result.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i)
        result.push_back(toDeviceInfo(raw[i], i));
    return result;
}

std::vector<DeviceInfo> InspectionCameraManager::enumerateGigEDevices() const
{
    auto all = enumerateDevices();
    std::vector<DeviceInfo> out;
    for (auto& d : all)
        if (d.type == CameraType::GigE)
            out.push_back(d);
    return out;
}

std::vector<DeviceInfo> InspectionCameraManager::enumerateUSBDevices() const
{
    auto all = enumerateDevices();
    std::vector<DeviceInfo> out;
    for (auto& d : all)
        if (d.type == CameraType::USB)
            out.push_back(d);
    return out;
}

std::optional<DeviceInfo>
InspectionCameraManager::findBySerial(const std::string& serial) const
{
    for (auto& d : enumerateDevices())
        if (d.serialNumber == serial)
            return d;
    return std::nullopt;
}

std::vector<DeviceInfo>
InspectionCameraManager::findByModel(const std::string& modelSubstring) const
{
    std::vector<DeviceInfo> out;
    for (auto& d : enumerateDevices())
        if (d.modelName.find(modelSubstring) != std::string::npos)
            out.push_back(d);
    return out;
}

// ---------------------------------------------------------------------------
// Camera factory
// ---------------------------------------------------------------------------

std::shared_ptr<InspectionCamera>
InspectionCameraManager::openCamera(const DeviceInfo&       info,
                                     const CameraParameters& params)
{
    auto cam = std::make_shared<InspectionCamera>();
    cam->open(info);
    cam->setParameters(params);
    m_cameras.emplace_back(cam);  // weak_ptr – does not extend lifetime
    return cam;
}

std::shared_ptr<InspectionCamera>
InspectionCameraManager::openFirstCamera(const CameraParameters& params)
{
    auto devices = enumerateDevices();
    if (devices.empty())
        throw std::runtime_error("[InspectionCameraManager] No cameras found.");
    return openCamera(devices.front(), params);
}

std::shared_ptr<InspectionCamera>
InspectionCameraManager::openBySerial(const std::string&      serial,
                                       const CameraParameters& params)
{
    auto info = findBySerial(serial);
    if (!info)
        throw std::runtime_error("[InspectionCameraManager] Serial not found: " + serial);
    return openCamera(*info, params);
}

std::shared_ptr<InspectionCamera>
InspectionCameraManager::openByIndex(int                     index,
                                      const CameraParameters& params)
{
    auto devices = enumerateDevices();
    if (index < 0 || index >= static_cast<int>(devices.size()))
        throw std::out_of_range("[InspectionCameraManager] Index out of range: " +
                                std::to_string(index));
    return openCamera(devices[index], params);
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

std::vector<std::shared_ptr<InspectionCamera>>
InspectionCameraManager::activeCameras() const
{
    std::vector<std::shared_ptr<InspectionCamera>> out;
    for (auto& wp : m_cameras)
        if (auto sp = wp.lock())
            out.push_back(sp);
    return out;
}

void InspectionCameraManager::closeAll()
{
    for (auto& wp : m_cameras) {
        if (auto sp = wp.lock()) {
            sp->stopGrabbing();
            sp->close();
        }
    }
    m_cameras.clear();
}

// ---------------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------------

void InspectionCameraManager::printDeviceList() const
{
    auto devices = enumerateDevices();
    std::cout << "\n=== Inspection Camera Enumeration (MVSDK) ===\n";
    std::cout << "Found " << devices.size() << " device(s).\n\n";

    for (const auto& d : devices) {
        std::cout << "[" << d.enumerationIndex << "] " << d.modelName << '\n'
                  << "    Series  : " << d.productSeries  << '\n'
                  << "    Serial  : " << d.serialNumber   << '\n'
                  << "    Driver  : " << d.driverVersion  << '\n'
                  << "    Sensor  : " << d.sensorType     << '\n'
                  << "    Port    : " << d.portType       << " ("
                  << (d.type == CameraType::GigE ? "GigE" :
                      d.type == CameraType::USB  ? "USB"  : "Unknown")
                  << ")\n";
        if (!d.friendlyName.empty())
            std::cout << "    Name    : " << d.friendlyName << '\n';
        std::cout << '\n';
    }
    std::cout << "=============================================\n\n";
}

std::string InspectionCameraManager::sdkVersion()
{
    // MVSDK defines MVSDK_VERSION_MAJOR / MINOR / REVISION in CameraApi.h
#if defined(MVSDK_VERSION_MAJOR)
    return std::to_string(MVSDK_VERSION_MAJOR) + "." +
           std::to_string(MVSDK_VERSION_MINOR) + "." +
           std::to_string(MVSDK_VERSION_REVISION);
#else
    return "unknown";
#endif
}

} // namespace inspection
