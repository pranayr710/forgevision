#include "BaslerCameraManager.hpp"
#include "BaslerCamera.hpp"

#ifndef SIMULATED_CAMERA
#include <pylon/GigETransportLayer.h>
#include <pylon/PylonIncludes.h>
#include <pylon/TlFactory.h>
#endif

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace basler_driver {

// ===========================================================================
// Simulation Support
// ===========================================================================

#ifdef SIMULATED_CAMERA
    // Simple mock device info
    static DeviceInfo getMockInfo() {
        DeviceInfo info;
        info.serialNumber = "SIM-12345";
        info.modelName = "Simulated Basler Camera";
        info.vendorName = "VisionOS Mock";
        info.deviceVersion = "1.0.0-mock";
        info.type = CameraType::GigE;
        info.ipAddress = "127.0.0.1";
        return info;
    }
#else
static CameraType detectType(const Pylon::CDeviceInfo &info) {
  std::string tl = info.GetDeviceClass().c_str();
  if (tl.find("GigE") != std::string::npos ||
      tl.find("gige") != std::string::npos)
    return CameraType::GigE;
  if (tl.find("USB") != std::string::npos ||
      tl.find("usb") != std::string::npos)
    return CameraType::USB;
  return CameraType::Unknown;
}

static DeviceInfo toDeviceInfo(const Pylon::CDeviceInfo &d) {
  DeviceInfo info;
  info.serialNumber = d.GetSerialNumber().c_str();
  info.modelName = d.GetModelName().c_str();
  info.vendorName = d.GetVendorName().c_str();
  info.deviceVersion = d.GetDeviceVersion().c_str();
  info.type = detectType(d);

  try {
    info.userDefinedName = d.GetUserDefinedName().c_str();
  } catch (...) {}

  if (info.type == CameraType::GigE) {
    try { info.ipAddress = d.GetAddress().c_str(); } catch (...) {}
    try { info.macAddress = d.GetMacAddress().c_str(); } catch (...) {}
  }
  return info;
}
#endif

// ===========================================================================
// Constructor / Destructor
// ===========================================================================

BaslerCameraManager::BaslerCameraManager() {
#ifndef SIMULATED_CAMERA
  Pylon::PylonInitialize();
#endif
}

BaslerCameraManager::~BaslerCameraManager() {
  closeAll();
#ifndef SIMULATED_CAMERA
  Pylon::PylonTerminate();
#endif
}

// ===========================================================================
// Enumeration
// ===========================================================================

std::vector<DeviceInfo> BaslerCameraManager::enumerateDevices() const {
#ifdef SIMULATED_CAMERA
    return { getMockInfo() };
#else
    return enumerate("");
#endif
}

std::vector<DeviceInfo> BaslerCameraManager::enumerateGigEDevices() const {
#ifdef SIMULATED_CAMERA
    return { getMockInfo() };
#else
    return enumerate("BaslerGigE");
#endif
}

std::vector<DeviceInfo> BaslerCameraManager::enumerateUSBDevices() const {
#ifdef SIMULATED_CAMERA
    return {}; // Mock doesn't simulate USB
#else
    return enumerate("BaslerUsb");
#endif
}

#ifndef SIMULATED_CAMERA
std::vector<DeviceInfo>
BaslerCameraManager::enumerate(const std::string &tlFilter) const {
  Pylon::DeviceInfoList_t pylonDevices;
  Pylon::CTlFactory &tlFactory = Pylon::CTlFactory::GetInstance();

  try {
    if (tlFilter.empty()) {
      tlFactory.EnumerateDevices(pylonDevices);
    } else {
      Pylon::DeviceInfoList_t filter;
      Pylon::CDeviceInfo di;
      di.SetDeviceClass(tlFilter.c_str());
      filter.push_back(di);
      tlFactory.EnumerateDevices(pylonDevices, filter);
    }
  } catch (const Pylon::GenericException &e) {
    std::cerr << "[BaslerCameraManager] Enumeration error: " << e.GetDescription() << '\n';
  }

  std::vector<DeviceInfo> result;
  result.reserve(pylonDevices.size());
  for (const auto &d : pylonDevices)
    result.push_back(toDeviceInfo(d));

  return result;
}
#endif

std::optional<DeviceInfo>
BaslerCameraManager::findBySerial(const std::string &serial) const {
  auto devices = enumerateDevices();
  for (auto &d : devices)
    if (d.serialNumber == serial)
      return d;
  return std::nullopt;
}

std::vector<DeviceInfo>
BaslerCameraManager::findByModel(const std::string &modelSubstring) const {
  auto devices = enumerateDevices();
  std::vector<DeviceInfo> result;
  for (auto &d : devices)
    if (d.modelName.find(modelSubstring) != std::string::npos)
      result.push_back(d);
  return result;
}

// ===========================================================================
// Camera factory
// ===========================================================================

std::shared_ptr<BaslerCamera>
BaslerCameraManager::openCamera(const DeviceInfo &info,
                                const CameraParameters &params) {
  auto cam = std::make_shared<BaslerCamera>();
  cam->open(info);
  cam->setParameters(params);
  m_cameras.push_back(cam);
  return cam;
}

std::shared_ptr<BaslerCamera>
BaslerCameraManager::openFirstCamera(const CameraParameters &params) {
  auto devices = enumerateDevices();
  if (devices.empty())
    throw std::runtime_error("[BaslerCameraManager] No cameras found.");
  return openCamera(devices.front(), params);
}

// ... remaining methods remain mostly the same as they use the openCamera abstraction ...

std::shared_ptr<BaslerCamera>
BaslerCameraManager::openBySerial(const std::string &serial,
                                  const CameraParameters &params) {
  auto info = findBySerial(serial);
  if (!info)
    throw std::runtime_error("[BaslerCameraManager] Serial not found: " + serial);
  return openCamera(*info, params);
}

std::shared_ptr<BaslerCamera>
BaslerCameraManager::openByIndex(std::size_t index,
                                 const CameraParameters &params) {
  auto devices = enumerateDevices();
  if (index >= devices.size())
    throw std::out_of_range("[BaslerCameraManager] Index out of range: " + std::to_string(index));
  return openCamera(devices[index], params);
}

// ===========================================================================
// Registry
// ===========================================================================

std::vector<std::shared_ptr<BaslerCamera>>
BaslerCameraManager::activeCameras() const {
  std::vector<std::shared_ptr<BaslerCamera>> result;
  for (auto &wp : m_cameras) {
    if (auto sp = wp.lock())
      result.push_back(sp);
  }
  return result;
}

void BaslerCameraManager::closeAll() {
  for (auto &wp : m_cameras) {
    if (auto sp = wp.lock()) {
      sp->stopGrabbing();
      sp->close();
    }
  }
  m_cameras.clear();
}

// ===========================================================================
// Utilities
// ===========================================================================

void BaslerCameraManager::printDeviceList() const {
  auto devices = enumerateDevices();
  std::cout << "\n=== Basler Camera Enumeration (SIMULATED) ===\n";
  std::cout << "Found " << devices.size() << " device(s).\n\n";
  for (const auto &d : devices) {
    std::cout << "[0] " << d.modelName << "\n    Serial: " << d.serialNumber << "\n";
  }
  std::cout << "=================================\n\n";
}

std::string BaslerCameraManager::pylonVersion() {
#ifdef SIMULATED_CAMERA
    return "1.0.0-simulation";
#else
  return PYLON_VERSION_MAJOR_STR "." PYLON_VERSION_MINOR_STR
                                 "." PYLON_VERSION_SUBMINOR_STR
                                 "." PYLON_VERSION_BUILD_STR;
#endif
}

} // namespace basler_driver
