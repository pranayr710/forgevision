cmake_minimum_required ( VERSION 3.16 )
project ( BaslerCameraDriver VERSION 1.0.0 LANGUAGES CXX )

# ---------------------------------------------------------------------------
# Language standard
# ---------------------------------------------------------------------------
set ( CMAKE_CXX_STANDARD 17 )
set ( CMAKE_CXX_STANDARD_REQUIRED ON )
set ( CMAKE_CXX_EXTENSIONS OFF )

# ---------------------------------------------------------------------------
# Build type default
# ---------------------------------------------------------------------------
if ( NOT CMAKE_BUILD_TYPE )
    set ( CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE )
endif ()

# ---------------------------------------------------------------------------
# User options
# ---------------------------------------------------------------------------
option ( BUILD_EXAMPLES "Build example executables" OFF )
option ( BUILD_SHARED "Build basler_camera as a shared library" OFF )

# ---------------------------------------------------------------------------
# Locate our custom Find modules (FindPylon.cmake, etc.)
# ---------------------------------------------------------------------------
list ( PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake" )

# ---------------------------------------------------------------------------
# Real camera when the Pylon SDK is installed, simulator otherwise.
#   -DPYLON_ROOT=/opt/pylon        where the SDK is (or export PYLON_ROOT)
#   -DSIMULATED_CAMERA=ON          force the simulator even if Pylon is found
# The simulator (src/BaslerCamera_Sim.cpp) serves frames through the same
# BaslerCamera interface, so everything downstream builds and runs in CI.
# ---------------------------------------------------------------------------
option ( SIMULATED_CAMERA "Build the camera simulator instead of the Pylon driver" OFF )
if ( NOT SIMULATED_CAMERA )
    find_package ( Pylon QUIET )
    if ( NOT Pylon_FOUND )
        message ( STATUS "Pylon SDK not found (set PYLON_ROOT) -- building the simulator" )
        set ( SIMULATED_CAMERA ON )
    endif ()
endif ()
if ( SIMULATED_CAMERA )
    add_compile_definitions ( SIMULATED_CAMERA )
    set ( Pylon_FOUND FALSE )
endif ()

# ---------------------------------------------------------------------------
# Find OpenCV
# ---------------------------------------------------------------------------
find_package ( OpenCV REQUIRED COMPONENTS core imgproc highgui )

# ---------------------------------------------------------------------------
# Library (built in src/)
# ---------------------------------------------------------------------------
add_subdirectory ( src )

# ---------------------------------------------------------------------------
# Examples
# ---------------------------------------------------------------------------
if ( BUILD_EXAMPLES )
    add_subdirectory ( examples )
endif ()

# ===========================================================================
# CMake package installation
# Consumers can do:  find_package(BaslerCameraDriver REQUIRED)
# after installing this project.
# ===========================================================================
include ( GNUInstallDirs )
include ( CMakePackageConfigHelpers )

# --- Generate the version file -----------------------------------------------
write_basic_package_version_file (
    "${CMAKE_CURRENT_BINARY_DIR}/cmake/BaslerCameraDriverConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

# --- Generate the config file from the .in template -------------------------
configure_package_config_file (
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/BaslerCameraDriverConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/cmake/BaslerCameraDriverConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/BaslerCameraDriver"
)

# --- Install the exported targets --------------------------------------------
install ( EXPORT BaslerCameraDriverTargets
    FILE BaslerCameraDriverTargets.cmake
    NAMESPACE BaslerCamera::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/BaslerCameraDriver"
)

# --- Install the config & version files --------------------------------------
install ( FILES
    "${CMAKE_CURRENT_BINARY_DIR}/cmake/BaslerCameraDriverConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/cmake/BaslerCameraDriverConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/BaslerCameraDriver"
)

# --- Install FindPylon alongside the config so it is available after install -
install ( FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/FindPylon.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/BaslerCameraDriver"
)
