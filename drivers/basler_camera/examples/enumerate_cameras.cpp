/// enumerate_cameras.cpp
/// Discover all attached Basler cameras (GigE + USB) and print their details.

#include "BaslerCameraManager.hpp"
#include <iostream>

int main() {
  basler_driver::BaslerCameraManager manager;

  std::cout << "Pylon version: "
            << basler_driver::BaslerCameraManager::pylonVersion() << '\n';

  // Pretty-print everything
  manager.printDeviceList();

  // Separately query GigE and USB
  auto gige = manager.enumerateGigEDevices();
  auto usb = manager.enumerateUSBDevices();

  std::cout << "GigE cameras : " << gige.size() << '\n';
  std::cout << "USB  cameras : " << usb.size() << '\n';

  return 0;
}
