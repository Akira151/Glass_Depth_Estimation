cmake_minimum_required(VERSION 3.16)

project(glass_plane_official LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(GLASS_PLANE_BUILD_APP "Build the interactive depth viewer and dataset runner" ON)

set(glass_plane_opencv_components core imgproc)
if(GLASS_PLANE_BUILD_APP)
    list(APPEND glass_plane_opencv_components imgcodecs highgui)
endif()
find_package(OpenCV REQUIRED COMPONENTS ${glass_plane_opencv_components})
find_package(OpenMP QUIET COMPONENTS CXX)

add_library(glass_depth_estimator src/glass_depth_estimator.cpp)
target_include_directories(glass_depth_estimator PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(glass_depth_estimator PUBLIC opencv_core opencv_imgproc)
if(OpenMP_CXX_FOUND)
    target_link_libraries(glass_depth_estimator PUBLIC OpenMP::OpenMP_CXX)
    message(STATUS "OpenMP enabled")
else()
    message(STATUS "OpenMP unavailable; RANSAC runs without OpenMP threads")
endif()

if(GLASS_PLANE_BUILD_APP)
    add_library(glass_depth_viewer src/glass_depth_viewer.cpp)
    target_link_libraries(glass_depth_viewer PUBLIC glass_depth_estimator PRIVATE opencv_highgui)

    add_executable(depth_glass_fit_saver src/depth_glass_fit_saver.cpp)
    target_link_libraries(depth_glass_fit_saver PRIVATE glass_depth_viewer opencv_imgcodecs)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(test_glass_depth_estimator test/test_glass_depth_estimator.cpp)
    target_link_libraries(test_glass_depth_estimator PRIVATE glass_depth_estimator)
    add_test(NAME glass_depth_estimator COMMAND test_glass_depth_estimator)
    set_tests_properties(glass_depth_estimator PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
endif()
