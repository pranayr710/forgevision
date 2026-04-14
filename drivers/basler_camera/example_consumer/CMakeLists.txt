# CMakeLists.txt – minimal consumer project
# -----------------------------------------
# This is an example of how to use the installed BaslerCameraDriver library.
#
# Build steps (after installing BaslerCameraDriver):
# mkdir build && cd build
# cmake .. -DCMAKE_PREFIX_PATH=<install_prefix>
# make
cmake_minimum_required ( VERSION 3.16 )
project ( MyBaslerApp LANGUAGES CXX )

set ( CMAKE_CXX_STANDARD 17 )
set ( CMAKE_CXX_STANDARD_REQUIRED ON )

# ── 1. Locate the installed library ────────────────────────────────────────
# BaslerCameraDriverConfig.cmake will automatically re-find Pylon & OpenCV.
find_package ( BaslerCameraDriver REQUIRED )

# ── 2. Your executable ─────────────────────────────────────────────────────
add_executable ( my_app main.cpp )

# ── 3. Link – include dirs, Pylon, and OpenCV are all transitive ───────────
target_link_libraries ( my_app PRIVATE BaslerCamera::basler_camera )
