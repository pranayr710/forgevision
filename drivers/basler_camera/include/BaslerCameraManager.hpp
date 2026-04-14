#pragma once

#include "CameraParameters.hpp"

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#ifndef SIMULATED_CAMERA
namespace Pylon {
class CDeviceInfo;
}
#endif

namespace basler_driver {

class BaslerCamera;

// ---------------------------------------------------------------------------
/// \class BaslerCameraManager
/// \brief Discovers and manages multiple Basler cameras (GigE + USB).
///
/// Enumerate all attached cameras, open specific ones by serial or index,
/// and keep a registry of managed BaslerCamera instances.
///
/// \code
///   BaslerCameraManager mgr;
///   auto devices = mgr.enumerateDevices();
///   for (auto& d : devices)
///       std::cout << d.serialNumber << " (" << d.modelName << ")\n";
///
///   auto cam = mgr.openCamera(devices[0]);
///   cam->startGrabbing();
/// \endcode
// ---------------------------------------------------------------------------
class BaslerCameraManager {
public:
  BaslerCameraManager();
  ~BaslerCameraManager();

  // ------------------------------------------------------------------
  // Discovery
  // ------------------------------------------------------------------

  /// Enumerate all reachable Basler cameras (GigE + USB3).
  /// Does NOT open them.
  std::vector<DeviceInfo> enumerateDevices() const;

  /// Enumerate only GigE cameras.
  std::vector<DeviceInfo> enumerateGigEDevices() const;

  /// Enumerate only USB cameras.
  std::vector<DeviceInfo> enumerateUSBDevices() const;

  /// Find a device by serial number.  Returns nullopt if not found.
  std::optional<DeviceInfo> findBySerial(const std::string &serial) const;

  /// Find all devices whose model name contains the given substring.
  std::vector<DeviceInfo> findByModel(const std::string &modelSubstring) const;

  // ------------------------------------------------------------------
  // Camera factory
  // ------------------------------------------------------------------

  /// Open a camera from a DeviceInfo.  Returns a shared_ptr so it can be
  /// shared across threads.  The manager keeps a weak reference for
  /// housekeeping.
  std::shared_ptr<BaslerCamera> openCamera(const DeviceInfo &info,
                                           const CameraParameters &params = {});

  /// Open the first available camera.
  std::shared_ptr<BaslerCamera>
  openFirstCamera(const CameraParameters &params = {});

  /// Open a camera by serial number.
  std::shared_ptr<BaslerCamera>
  openBySerial(const std::string &serial, const CameraParameters &params = {});

  /// Open a camera by its enumeration index (0-based).
  std::shared_ptr<BaslerCamera>
  openByIndex(std::size_t index, const CameraParameters &params = {});

  // ------------------------------------------------------------------
  // Registry
  // ------------------------------------------------------------------

  /// All cameras currently managed (alive shared_ptrs only).
  std::vector<std::shared_ptr<BaslerCamera>> activeCameras() const;

  /// Close all managed cameras.
  void closeAll();

  // ------------------------------------------------------------------
  // Utilities
  // ------------------------------------------------------------------

  /// Pretty-print all discovered devices to stdout.
  void printDeviceList() const;

  /// Return the Pylon version string.
  static std::string pylonVersion();

private:
  std::vector<DeviceInfo> enumerate(const std::string &tlFilter) const;

  // Weak references so the manager does not artificially extend lifetime
  struct ManagedCamera;
  std::vector<std::weak_ptr<BaslerCamera>> m_cameras;
};

} // namespace basler_driver
