cmake_minimum_required(VERSION 3.16)

foreach(_example enumerate_cameras continuous_grab multi_camera)
    add_executable(${_example} ${_example}.cpp)
    target_link_libraries(${_example} PRIVATE InspectionCamera::inspection_camera)
    target_compile_features(${_example} PRIVATE cxx_std_17)
endforeach()
