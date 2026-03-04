cmake_minimum_required(VERSION 3.10)
project(opencv_demo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

add_executable(opencv_demo main.cpp)
target_link_libraries(opencv_demo PRIVATE ${OpenCV_LIBS})

add_executable(opencv_undistort_demo undistort_demo.cpp)
target_link_libraries(opencv_undistort_demo PRIVATE ${OpenCV_LIBS})

add_executable(opencv_undistort_video undistort_video.cpp)
target_link_libraries(opencv_undistort_video PRIVATE ${OpenCV_LIBS})

add_executable(opencv_undistort_tuner undistort_tuner.cpp)
target_link_libraries(opencv_undistort_tuner PRIVATE ${OpenCV_LIBS})

message(STATUS "OpenCV version: ${OpenCV_VERSION}")
