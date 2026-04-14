cmake_minimum_required(VERSION 3.16)
project(MyInspectionApp LANGUAGES CXX)

# Locate the installed InspectionCameraDriver package
find_package(InspectionCameraDriver REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui)

add_executable(my_inspection_app main.cpp)

target_link_libraries(my_inspection_app
    PRIVATE
        InspectionCamera::inspection_camera
        ${OpenCV_LIBS}
)

target_compile_features(my_inspection_app PRIVATE cxx_std_17)
