find_package(GTest QUIET)
if(NOT GTest_FOUND)
  include(FetchContent)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.tar.gz)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
  add_library(GTest::gtest_main ALIAS gtest_main)
endif()

add_executable(metrology_tests test_subpixel.cpp test_engine.cpp)
target_include_directories(metrology_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(metrology_tests PRIVATE bolt_metrology GTest::gtest_main)
target_compile_definitions(metrology_tests PRIVATE
  FORGEVISION_SPEC_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../../decision/specs")
include(GoogleTest)
gtest_discover_tests(metrology_tests)

add_executable(subpixel_bench subpixel_bench.cpp)
target_include_directories(subpixel_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(subpixel_bench PRIVATE bolt_metrology)
