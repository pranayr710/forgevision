cmake_minimum_required ( VERSION 3.16 )

# ---- Enumerate cameras example ----
add_executable ( enumerate_cameras enumerate_cameras.cpp )
target_link_libraries ( enumerate_cameras PRIVATE BaslerCamera::basler_camera )

# ---- Continuous grab example ----
add_executable ( continuous_grab continuous_grab.cpp )
target_link_libraries ( continuous_grab PRIVATE BaslerCamera::basler_camera )

# ---- Multi-camera example ----
add_executable ( multi_camera multi_camera.cpp )
target_link_libraries ( multi_camera PRIVATE BaslerCamera::basler_camera )
