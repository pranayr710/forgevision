# inspection_camera

C++17 driver for **MindVision** cameras using the vendor-provided MVSDK (pure C API).
Mirrors the structure of `basler_camera` and exposes a matching `find_package`-installable library.

---

## Features

- Auto-detection of GigE and USB cameras  
- Dynamic parameter updates (exposure, gain, ROI, trigger, white balance, …)  
- Automatic reconnection on cable-pull / network failure  
- Frame callback delivering a `cv::Mat` (BGR8 or Mono8)  
- Soft-trigger / hardware-trigger support  
- Multi-camera management via `InspectionCameraManager`  
- Installable CMake package – consumers need only `find_package` + `target_link_libraries`

---

## Prerequisites

| Requirement | Notes |
|---|---|
| MindVision MVSDK | `linuxSDK_V2.1.0.49202602041120` or newer |
| OpenCV 4+ | `core`, `imgproc`, `highgui` |
| CMake ≥ 3.16 | |
| C++17 compiler | GCC 8+ / Clang 7+ |

---

## Build & Install

```bash
cd /path/to/inspection_camera

# Point CMake to the SDK if not in a standard location
export MVSDK_ROOT=/opt/MVSDK    # wherever the vendor installer put it

cmake -B build \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr/local

cmake --build build -j$(nproc)
sudo cmake --install build
```

---

## Using as a library (find_package)

```cmake
# Your project's CMakeLists.txt
cmake_minimum_required(VERSION 3.16)
project(MyApp LANGUAGES CXX)

find_package(InspectionCameraDriver REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui)

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE
    InspectionCamera::inspection_camera
    ${OpenCV_LIBS}
)
target_compile_features(my_app PRIVATE cxx_std_17)
```

See `example_consumer/` for a full working example.

---

## Quick-start code

```cpp
#include <InspectionCameraManager.hpp>
#include <InspectionCamera.hpp>

inspection::InspectionCameraManager mgr;

inspection::CameraParameters params;
params.exposureTimeUs = 10000.0;  // 10 ms
params.analogGainX    = 1.0f;
params.outputFormat   = inspection::OutputFormat::BGR8;
params.reconnectAttempts = 5;

auto cam = mgr.openFirstCamera(params);

cam->setFrameCallback([](const cv::Mat& img, uint64_t id, uint64_t ts) {
    cv::imshow("live", img);
    cv::waitKey(1);
});
cam->setAutoReconnect(true);
cam->startGrabbing();

// ... your application loop ...

cam->stopGrabbing();
cam->close();
```

---

## API overview

### `InspectionCameraManager`

| Method | Description |
|---|---|
| `enumerateDevices()` | All connected cameras |
| `enumerateGigEDevices()` / `enumerateUSBDevices()` | Filtered lists |
| `findBySerial(sn)` | Lookup by serial number |
| `openFirstCamera(params)` | Open first found |
| `openBySerial(sn, params)` | Open by serial |
| `openByIndex(i, params)` | Open by enumeration index |
| `openCamera(info, params)` | Open from `DeviceInfo` |
| `activeCameras()` | Live camera handles |
| `closeAll()` | Stop and close all |
| `printDeviceList()` | Formatted console output |
| `sdkVersion()` | MVSDK version string |

### `InspectionCamera`

| Method | Description |
|---|---|
| `open(idx)` / `open(DeviceInfo)` | Open camera |
| `close()` | Release camera |
| `startGrabbing()` | Begin continuous capture thread |
| `stopGrabbing()` | Stop capture thread |
| `grabSingle()` | Blocking single-frame software trigger |
| `setParameters(params)` | Apply full parameter struct |
| `getParameters()` | Read current parameters |
| `setExposureTime(µs)` | Direct exposure control |
| `setAnalogGain(x)` | Direct gain control |
| `setROI(roi)` | Set region of interest |
| `setTriggerMode(mode)` | Continuous / Software / Hardware |
| `setFrameCallback(fn)` | Called on every frame |
| `setErrorCallback(fn)` | Called on errors |
| `setReconnectCallback(fn)` | Called on successful reconnect |
| `setAutoReconnect(bool)` | Enable/disable auto-reconnect |

---

## Directory structure

```
inspection_camera/
├── CMakeLists.txt
├── cmake/
│   ├── FindMVSDK.cmake
│   └── InspectionCameraDriverConfig.cmake.in
├── include/
│   ├── CameraParameters.hpp
│   ├── InspectionCamera.hpp
│   └── InspectionCameraManager.hpp
├── src/
│   ├── CMakeLists.txt
│   ├── InspectionCamera.cpp
│   └── InspectionCameraManager.cpp
├── examples/
│   ├── CMakeLists.txt
│   ├── enumerate_cameras.cpp
│   ├── continuous_grab.cpp
│   └── multi_camera.cpp
└── example_consumer/
    ├── CMakeLists.txt
    └── main.cpp
```
