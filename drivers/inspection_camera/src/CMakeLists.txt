add_library(inspection_camera STATIC
    InspectionCamera.cpp
    InspectionCameraManager.cpp
)

add_library(InspectionCamera::inspection_camera ALIAS inspection_camera)

target_include_directories(inspection_camera
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(inspection_camera
    PUBLIC
        MVSDK::MVSDK
        ${OpenCV_LIBS}
)

target_compile_features(inspection_camera PUBLIC cxx_std_17)

# -------------------------------------------------------------------------
# Install rules for the library
# -------------------------------------------------------------------------
install(TARGETS inspection_camera
    EXPORT InspectionCameraDriverTargets
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)

install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../include/
    DESTINATION include
    FILES_MATCHING PATTERN "*.hpp"
)
