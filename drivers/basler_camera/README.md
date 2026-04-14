# Basler Camera Driver

A production-ready C++ driver for Basler cameras (GigE Vision + USB3 Vision) built on top of the **Pylon SDK** and **OpenCV**.

## Features

| Feature                    | Details                                                                                                               |
| -------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| **Camera types**           | GigE Vision, USB3 Vision – auto-detected                                                                              |
| **Auto-discovery**         | `BaslerCameraManager` enumerates all attached cameras                                                                 |
| **Live parameter changes** | Exposure, gain, frame-rate, ROI, binning, pixel format, auto-modes, white balance – all changeable **while grabbing** |
| **Reconnection**           | Background grab thread automatically reconnects on cable pull / network drop                                          |
| **Start / Stop**           | `startGrabbing()` / `stopGrabbing()` – thread-safe                                                                    |
| **Single-frame grab**      | Synchronous `grabSingle()` for one-shot / software-triggered workflows                                                |
| **Software trigger**       | `executeSoftwareTrigger()` for precise, deterministic captures                                                        |
| **Hardware trigger**       | Configurable edge / level trigger via `setTriggerMode()`                                                              |
| **OpenCV integration**     | Frame callback delivers a fully-owned `cv::Mat (BGR8)`                                                                |
| **Multi-camera**           | Open and grab from multiple cameras simultaneously                                                                    |
| **GigE tuning**            | Packet size, inter-packet delay, auto-negotiation                                                                     |

## Directory Layout

```
basler_camera/
├── cmake/
│   ├── FindPylon.cmake                     # Finds Pylon 5/6/7 (config + manual fallback)
│   └── BaslerCameraDriverConfig.cmake.in   # Template for the installed package config
├── include/
│   ├── CameraParameters.hpp                # ROI, PixelFormat, CameraParameters, DeviceInfo
│   ├── BaslerCamera.hpp                    # Single-camera driver class
│   └── BaslerCameraManager.hpp             # Multi-camera discovery & factory
├── src/
│   ├── CMakeLists.txt                      # Builds & installs the basler_camera library
│   ├── BaslerCamera.cpp
│   └── BaslerCameraManager.cpp
├── examples/                               # Built as part of this project (BUILD_EXAMPLES=ON)
│   ├── CMakeLists.txt
│   ├── enumerate_cameras.cpp
│   ├── continuous_grab.cpp
│   └── multi_camera.cpp
├── example_consumer/                       # Standalone consumer – build AFTER installing
│   ├── CMakeLists.txt
│   └── main.cpp
└── CMakeLists.txt                          # Top-level: finds deps, add_subdirectory(src/examples)
```

## Dependencies

| Dependency                                                                     | Version | Notes                                    |
| ------------------------------------------------------------------------------ | ------- | ---------------------------------------- |
| [Basler Pylon SDK](https://www.baslerweb.com/en/downloads/software-downloads/) | ≥ 5.2   | Install via `.deb` or official installer |
| [OpenCV](https://opencv.org/)                                                  | ≥ 4.0   | `core`, `imgproc`, `highgui`             |
| CMake                                                                          | ≥ 3.16  |                                          |
| C++ compiler                                                                   | C++17   | GCC ≥ 8, Clang ≥ 7                       |

### Install Pylon (Ubuntu/Debian)

```bash
# Download the .deb from baslerweb.com, then:
sudo apt install ./pylon_*.deb

# Verify
/opt/pylon/bin/PylonViewerApp &
```

### Install OpenCV

```bash
sudo apt install libopencv-dev
```

## Build

```bash
cd basler_camera && mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

If Pylon is installed to a non-standard prefix:

```bash
cmake .. -DCMAKE_PREFIX_PATH=/opt/pylon -DCMAKE_BUILD_TYPE=Release
```

## Install

```bash
# Default prefix is /usr/local
cmake --install . --prefix /usr/local

# Or a custom prefix
cmake --install . --prefix ~/my_install
```

Installed layout:

```
<prefix>/
├── include/basler_camera/        ← public headers
├── lib/libbasler_camera.a
└── lib/cmake/BaslerCameraDriver/
    ├── BaslerCameraDriverConfig.cmake
    ├── BaslerCameraDriverConfigVersion.cmake
    ├── BaslerCameraDriverTargets.cmake
    └── FindPylon.cmake           ← bundled so consumers don't need it separately
```

## Use in your own project (after install)

```cmake
# CMakeLists.txt – nothing more needed
cmake_minimum_required(VERSION 3.16)
project(MyApp LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)

find_package(BaslerCameraDriver REQUIRED)

add_executable(my_app main.cpp)
# Include dirs, Pylon, and OpenCV are all transitive – no extra lines required
target_link_libraries(my_app PRIVATE BaslerCamera::basler_camera)
```

```bash
mkdir build && cd build
cmake .. -DCMAKE_PREFIX_PATH=~/my_install   # only needed for non-default prefix
make
```

See [example_consumer/](example_consumer/) for a complete, ready-to-build consumer project.

## Quick Start

### 1. Enumerate cameras

```bash
./enumerate_cameras
```

### 2. Continuous grab (single camera)

```bash
./continuous_grab              # first available camera
./continuous_grab 12345678     # camera by serial number
```

Keyboard shortcuts in the window:

| Key       | Action                                        |
| --------- | --------------------------------------------- |
| `e` / `E` | Exposure +5ms / −5ms                          |
| `g` / `G` | Gain +1 dB / −1 dB                            |
| `a` / `A` | Auto-exposure on / off                        |
| `s`       | Stop + restart grab                           |
| `S`       | Grab single frame, save to `single_frame.png` |
| `i`       | Print current camera info & parameters        |
| `q` / Esc | Quit                                          |

### 3. Multi-camera tiled view

```bash
./multi_camera
```

## API Cheatsheet

```cpp
#include "BaslerCameraManager.hpp"
#include "BaslerCamera.hpp"

using namespace basler_driver;

// --- Discovery ---
BaslerCameraManager mgr;
auto devices = mgr.enumerateDevices();   // GigE + USB
mgr.printDeviceList();

// --- Open ---
auto cam = mgr.openFirstCamera();
// or:
auto cam = mgr.openBySerial("12345678");
// or:
auto cam = mgr.openByIndex(0);

// --- Parameters (applied at open, or any time) ---
CameraParameters p;
p.exposureTimeUs  = 8000.0;
p.gainDb          = 2.0;
p.frameRateFps    = 25.0;
p.enableFrameRate = true;
p.pixelFormat     = PixelFormat::BayerRG8;
p.roi             = ROI{0, 0, 1920, 1080};
p.triggerMode     = TriggerMode::Off;     // free-run
cam->setParameters(p);

// --- Individual live setters ---
cam->setExposureTime(12000.0);   // µs
cam->setGain(3.5);               // dB
cam->setFrameRate(30.0);
cam->setROI({320, 212, 1280, 1024});
cam->setAutoExposure(AutoMode::Continuous);
cam->setPixelFormat(PixelFormat::Mono8);
cam->setTriggerMode(TriggerMode::Software);
cam->executeSoftwareTrigger();

// --- GigE tuning ---
cam->setPacketSize(9000);
cam->optimizeGigEBandwidth();

// --- Callbacks ---
cam->setFrameCallback([](const cv::Mat& frame, uint64_t n, uint64_t ts) {
    cv::imshow("Feed", frame);
    cv::waitKey(1);
});
cam->setErrorCallback([](const std::string& msg) {
    std::cerr << "Camera error: " << msg << '\n';
});
cam->setReconnectCallback([](const std::string& sn) {
    std::cout << "Reconnected: " << sn << '\n';
});

// --- Start / Stop ---
cam->startGrabbing();
// ... do work ...
cam->stopGrabbing();

// --- One-shot grab ---
cv::Mat frame = cam->grabSingle();

// --- Cleanup ---
cam->close();
```

## Thread Safety

- The frame callback is invoked from the internal grab thread. Do not call `stopGrabbing()` from inside the callback.
- All setter methods (`setExposureTime`, `setROI`, …) are safe to call from any thread while grabbing.
- Callback pointers are protected by a separate mutex from the camera node-map mutex, so registering a new callback while grabbing is safe.

## Reconnection

Automatic reconnection is enabled by default. Tune it with:

```cpp
cam->setAutoReconnect(true,
    /*maxAttempts=*/ 10,
    /*delayMs=*/     2000.0);
```

Set `maxAttempts = 0` for unlimited retries.
