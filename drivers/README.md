# Camera drivers

| Driver | Camera | SDK | Without the SDK |
|---|---|---|---|
| `basler_camera/` | Basler GigE / USB3 | Basler pylon 5–7 | builds a **simulator** with the same API |
| `inspection_camera/` | MindVision | MindVision MVSDK | skipped with a warning |

Neither SDK is in this repository: vendor SDKs are licensed for
installation, not redistribution, so they are installed from the vendor and
found at configure time.

## Basler pylon

1. Download pylon for Linux from Basler's software downloads page and install
   it (`sudo apt install ./pylon_*.deb` puts it in `/opt/pylon`).
2. Configure with the SDK location, either way:

   ```bash
   export PYLON_ROOT=/opt/pylon
   cmake -S drivers/basler_camera -B build/basler
   ```

   ```bash
   cmake -S drivers/basler_camera -B build/basler -DPYLON_ROOT=/opt/pylon
   ```

`cmake/FindPylon.cmake` first tries pylon's own CMake config, then
`find_path(... pylon/PylonIncludes.h)` and `find_library(pylon / pylonbase ...)`
under `PYLON_ROOT`, `/opt/pylon*`, `/usr/local` and `/usr`.

### Simulator

If pylon is not found, or with `-DSIMULATED_CAMERA=ON`, `src/BaslerCamera_Sim.cpp`
is built instead of `src/BaslerCamera.cpp`. It implements the same
`BaslerCamera` class:

* frames from `FORGEVISION_SIM_FRAMES=<dir>` (images in name order, looped),
  or a generated back-lit bolt silhouette crossing the field of view;
* parameters are stored and read back;
* the virtual trigger uses the same edge-density rule as the real driver
  (`include/PartPresence.hpp`), so trigger behaviour can be tested without a
  camera.

## MindVision MVSDK

Install the vendor SDK, then `export MVSDK_ROOT=<install dir>` (or pass
`-DMVSDK_ROOT=...`). `cmake/FindMVSDK.cmake` looks for `CameraApi.h` and
`libMVSDK` under it and `/opt/MVSDK`.
