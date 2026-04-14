/**
 * enumerate_cameras.cpp
 *
 * Lists all MindVision cameras connected to the host and prints their
 * properties (model, serial, port type, sensor, etc.)
 *
 * Build (as part of the CMake project):
 *   cmake -B build && cmake --build build --target enumerate_cameras
 * Run:
 *   ./build/examples/enumerate_cameras
 */

#include "InspectionCameraManager.hpp"
#include <iostream>

int main()
{
    try {
        inspection::InspectionCameraManager mgr;

        // Pretty-print the device table
        mgr.printDeviceList();

        // Programmatic access (e.g., for filtering)
        auto devices = mgr.enumerateDevices();
        if (devices.empty()) {
            std::cout << "No cameras detected. Check cable connections and SDK installation.\n";
            return 1;
        }

        const auto& gige = mgr.enumerateGigEDevices();
        const auto& usb  = mgr.enumerateUSBDevices();
        std::cout << "GigE cameras : " << gige.size() << '\n'
                  << "USB  cameras : " << usb.size()  << '\n';
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
