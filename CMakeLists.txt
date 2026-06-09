cmake_minimum_required(VERSION 3.16)
project(absolute_depth_generator)

# =========================
# C++17 & Optimization
# =========================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

# ABI compatibility with Ubuntu 22.04 system OpenCV 4.5.4
add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=1)

# Maximum performance
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native -ffast-math")
else()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -ffast-math")
endif()
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 -use_fast_math")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# =========================
# Platform Detection
# =========================
message(STATUS "===============================")
message(STATUS "Absolute Depth Generator - Platform Detection")
message(STATUS "CMAKE_SYSTEM_NAME: ${CMAKE_SYSTEM_NAME}")
message(STATUS "CMAKE_SYSTEM_PROCESSOR: ${CMAKE_SYSTEM_PROCESSOR}")

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "This project supports Linux x86_64 only.")
endif()

if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|amd64")
    message(FATAL_ERROR "This project supports Linux x86_64 only.")
endif()

message(STATUS "Detected Linux x86_64 platform")

# =========================
# CUDA Architecture
# =========================
enable_language(CUDA)

set(CMAKE_CUDA_ARCHITECTURES "70;75;80;86;89")
message(STATUS "CUDA arch: sm_70;75;80;86;89 (x86_64 desktop GPU)")

message(STATUS "===============================")

# =========================
# Dependencies
# =========================
find_package(CUDA REQUIRED)
find_package(OpenMP REQUIRED)

# OpenCV (manual paths to avoid CMake module ordering issues)
set(OpenCV_INCLUDE_DIRS /usr/include/opencv4)
set(OpenCV_LIBS opencv_core opencv_imgproc opencv_imgcodecs opencv_highgui opencv_videoio)

# CUDA 11.7 path
set(CUDA_TOOLKIT_ROOT "/usr/local/cuda-11.7" CACHE PATH "CUDA Toolkit root directory")
set(CUDA_INCLUDE_DIR "${CUDA_TOOLKIT_ROOT}/include" CACHE PATH "CUDA include directory")
set(CUDA_LIBRARY_DIR "${CUDA_TOOLKIT_ROOT}/lib64" CACHE PATH "CUDA library directory")

# =========================
# Include Paths
# =========================
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OpenCV_INCLUDE_DIRS}
    ${CUDA_INCLUDE_DIR}
)

include_directories(/usr/include/x86_64-linux-gnu)

# TensorRT 8.6.1.6
set(TENSORRT_ROOT "/data/opt/TensorRT-8.6.1.6" CACHE PATH "TensorRT root directory")
set(TENSORRT_INCLUDE_DIR "${TENSORRT_ROOT}/include" CACHE PATH "TensorRT include directory")
set(TENSORRT_LIBRARY_DIR "${TENSORRT_ROOT}/targets/x86_64-linux-gnu/lib" CACHE PATH "TensorRT library directory")

include_directories(${TENSORRT_INCLUDE_DIR})
message(STATUS "Using TensorRT: ${TENSORRT_ROOT}")
message(STATUS "TensorRT include: ${TENSORRT_INCLUDE_DIR}")
message(STATUS "TensorRT lib: ${TENSORRT_LIBRARY_DIR}")

# =========================
# Library Paths
# =========================
link_directories(
    ${CUDA_LIBRARY_DIR}
    ${TENSORRT_LIBRARY_DIR}
)

link_directories(/usr/lib/x86_64-linux-gnu)

# ==============================================
# Shared Library (depth model + absolute depth generator)
# ==============================================
add_library(abs_depth_gen SHARED
    src/depth_model.cpp
    src/abs_depth_generator.cpp
)

target_link_libraries(abs_depth_gen
    ${OpenCV_LIBS}
    cudart
    cublas
    nvinfer
    nvinfer_plugin
    nvonnxparser
    pthread
    dl
    ${OpenMP_LIBRARIES}
    gomp
)

# ==============================================
# Main Executable
# ==============================================
add_executable(depth_gen src/main.cpp)
target_link_libraries(depth_gen
    abs_depth_gen
    opencv_core
    opencv_imgproc
    opencv_imgcodecs
    opencv_highgui
    opencv_videoio
    ${OpenMP_LIBRARIES}
    gomp
)

# =========================
# Output Paths
# =========================
set(LIBRARY_OUTPUT_PATH ${PROJECT_SOURCE_DIR}/lib)
set(EXECUTABLE_OUTPUT_PATH ${PROJECT_SOURCE_DIR}/bin2)