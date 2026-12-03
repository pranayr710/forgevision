cmake_minimum_required(VERSION 3.16)

project(InspectionCameraDriver
    VERSION 1.0.0
    DESCRIPTION "MindVision MVSDK camera driver with OpenCV integration"
    LANGUAGES CXX
)

# -------------------------------------------------------------------------
# Module path – custom Find*.cmake files
# -------------------------------------------------------------------------
list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# -------------------------------------------------------------------------
# Dependencies
# -------------------------------------------------------------------------
find_package(MVSDK)
if(NOT MVSDK_FOUND)
    # The vendor SDK is not redistributable; without it there is nothing to build.
    message(WARNING "MindVision MVSDK not found -- skipping inspection_camera. "
                    "Install it and set MVSDK_ROOT (see drivers/README.md).")
    return()
endif()
find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui)

# -------------------------------------------------------------------------
# Library
# -------------------------------------------------------------------------
add_subdirectory(src)

# -------------------------------------------------------------------------
# Examples (skippable)
# -------------------------------------------------------------------------
option(BUILD_EXAMPLES "Build inspection_camera example programs" ON)
if(BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

# -------------------------------------------------------------------------
# Install / package config
# -------------------------------------------------------------------------
include(CMakePackageConfigHelpers)
include(GNUInstallDirs)

configure_package_config_file(
    cmake/InspectionCameraDriverConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/InspectionCameraDriverConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/InspectionCameraDriver"
)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/InspectionCameraDriverConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/InspectionCameraDriverConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/InspectionCameraDriverConfigVersion.cmake"
    # Also install FindMVSDK.cmake so consumers can locate the SDK
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/FindMVSDK.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/InspectionCameraDriver"
)

install(EXPORT InspectionCameraDriverTargets
    FILE InspectionCameraDriverTargets.cmake
    NAMESPACE InspectionCamera::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/InspectionCameraDriver"
)

# -------------------------------------------------------------------------
# Status summary
# -------------------------------------------------------------------------
message(STATUS "")
message(STATUS "=== InspectionCameraDriver configuration ===")
message(STATUS "  Version      : ${PROJECT_VERSION}")
message(STATUS "  MVSDK lib    : ${MVSDK_LIBRARY}")
message(STATUS "  MVSDK inc    : ${MVSDK_INCLUDE_DIR}")
message(STATUS "  OpenCV       : ${OpenCV_VERSION}")
message(STATUS "  Build examples: ${BUILD_EXAMPLES}")
message(STATUS "=============================================")
message(STATUS "")
