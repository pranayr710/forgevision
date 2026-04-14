# src/CMakeLists.txt
# ------------------
# Builds the basler_camera library target and defines its install rules.

# ---------------------------------------------------------------------------
# Library target
# ---------------------------------------------------------------------------
set ( LIB_TYPE STATIC )

if ( BUILD_SHARED )
    set ( LIB_TYPE SHARED )
endif ()

set(BASLER_SRCS BaslerCameraManager.cpp)
if (SIMULATED_CAMERA)
    list(APPEND BASLER_SRCS BaslerCamera_Sim.cpp)
else()
    list(APPEND BASLER_SRCS BaslerCamera.cpp)
endif()

add_library ( basler_camera ${LIB_TYPE} ${BASLER_SRCS} )

# Canonical namespaced alias – allows in-tree consumers to use the same
# target name they would use after installation.
add_library ( BaslerCamera::basler_camera ALIAS basler_camera )

# ---------------------------------------------------------------------------
# Public include directories
# ---------------------------------------------------------------------------
# BUILD_INTERFACE  → used when building inside this project tree
# INSTALL_INTERFACE → used by downstream projects after installation
target_include_directories ( basler_camera
    PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# ---------------------------------------------------------------------------
# Linked dependencies (propagated to consumers via PUBLIC)
# ---------------------------------------------------------------------------
set(BASLER_LIBS ${OpenCV_LIBS})
if (Pylon_FOUND)
    list(APPEND BASLER_LIBS Pylon::pylon)
endif()

target_link_libraries ( basler_camera
    PUBLIC
    ${BASLER_LIBS}
)

# Make OpenCV include dirs available to consumers
target_include_directories ( basler_camera
    PUBLIC
    $<BUILD_INTERFACE:${OpenCV_INCLUDE_DIRS}>
    $<INSTALL_INTERFACE:${OpenCV_INCLUDE_DIRS}>
)

# ---------------------------------------------------------------------------
# Compiler options (PRIVATE – not propagated to consumers)
# ---------------------------------------------------------------------------
target_compile_options ( basler_camera PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -Wpedantic>
)

target_compile_features ( basler_camera PUBLIC cxx_std_17 )

# ---------------------------------------------------------------------------
# Install: library binary + public headers
# ---------------------------------------------------------------------------
include ( GNUInstallDirs )

install ( TARGETS basler_camera
    EXPORT BaslerCameraDriverTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} # DLL on Windows
)

install ( DIRECTORY ${PROJECT_SOURCE_DIR}/include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/basler_camera
    FILES_MATCHING PATTERN "*.hpp" PATTERN "*.h"
)
