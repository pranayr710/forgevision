# FindMVSDK.cmake
# Locates the MindVision MVSDK for Linux.
#
# Searches (in order):
#   1. MVSDK_ROOT environment variable
#   2. /home/ansh/drivers/linuxSDK_V2.1.0.49202602041120  (known SDK path)
#   3. /opt/MVSDK
#   4. Standard system paths
#
# Provides:
#   MVSDK_FOUND
#   MVSDK_INCLUDE_DIRS
#   MVSDK_LIBRARIES
#   MVSDK::MVSDK  (imported target)

include(FindPackageHandleStandardArgs)

# --------------------------------------------------------------------------
# Architecture-to-subdirectory mapping
# --------------------------------------------------------------------------
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|amd64|AMD64")
    set(_MVSDK_ARCH "x64")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(_MVSDK_ARCH "arm64")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "armv7|arm")
    set(_MVSDK_ARCH "arm")
else()
    set(_MVSDK_ARCH "x64")
    message(WARNING "[FindMVSDK] Unknown processor '${CMAKE_SYSTEM_PROCESSOR}', defaulting to x64.")
endif()

# --------------------------------------------------------------------------
# Search roots
# --------------------------------------------------------------------------
set(_MVSDK_SEARCH_ROOTS
    "$ENV{MVSDK_ROOT}"
    "/home/ansh/drivers/linuxSDK_V2.1.0.49202602041120"
    "/opt/MVSDK"
)

# --------------------------------------------------------------------------
# Find headers
# --------------------------------------------------------------------------
find_path(MVSDK_INCLUDE_DIR
    NAMES CameraApi.h
    HINTS ${_MVSDK_SEARCH_ROOTS}
    PATH_SUFFIXES include
    DOC "MindVision MVSDK include directory"
)

# --------------------------------------------------------------------------
# Find library (architecture-specific subfolder first, then generic lib/)
# --------------------------------------------------------------------------
find_library(MVSDK_LIBRARY
    NAMES MVSDK libMVSDK
    HINTS ${_MVSDK_SEARCH_ROOTS}
    PATH_SUFFIXES
        "lib/${_MVSDK_ARCH}"
        "lib"
    DOC "MindVision MVSDK shared library"
)

# --------------------------------------------------------------------------
# Standard args check
# --------------------------------------------------------------------------
find_package_handle_standard_args(MVSDK
    REQUIRED_VARS MVSDK_LIBRARY MVSDK_INCLUDE_DIR
)

if(MVSDK_FOUND)
    set(MVSDK_INCLUDE_DIRS "${MVSDK_INCLUDE_DIR}")
    set(MVSDK_LIBRARIES    "${MVSDK_LIBRARY}")

    if(NOT TARGET MVSDK::MVSDK)
        add_library(MVSDK::MVSDK SHARED IMPORTED)
        set_target_properties(MVSDK::MVSDK PROPERTIES
            IMPORTED_LOCATION             "${MVSDK_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${MVSDK_INCLUDE_DIR}"
        )
    endif()
endif()

mark_as_advanced(MVSDK_INCLUDE_DIR MVSDK_LIBRARY)
