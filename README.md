# Absolute Depth Image Generator

A high-performance absolute depth image generation system based on Depth Anything V2 + TensorRT.

## Overview

This project converts RGB images into **absolute depth maps** (in meters) using the Depth Anything V2 monocular depth estimation model accelerated by NVIDIA TensorRT. The output is a 16-bit PNG image with depth values in millimeters.

**Pipeline:**
```
RGB Image -> Relative Depth (Depth Anything V2 / TensorRT)
          -> Absolute Depth Map (meters)
          -> 16-bit PNG (millimeters)
```

## Features

- **High-performance depth inference** via TensorRT C++ API (Depth Anything V2)
- **Absolute depth conversion** from relative depth to physical Z values (meters)
- **16-bit PNG output** with millimeter precision (CV_16UC1)
- **Multi-platform support**: NVIDIA Jetson Orin / x86_64 + NVIDIA GPU
- **Performance monitoring**: per-stage timing statistics

## Requirements

### Supported Platforms

| Platform | OS | CUDA Arch | Recommended Hardware |
|----------|-----|-----------|---------------------|
| **NVIDIA Jetson Orin** | Ubuntu 20.04/22.04 (JetPack 5.x/6.x) | sm_87 | Jetson AGX Orin 64GB |
| **x86_64 + NVIDIA GPU** | Ubuntu 18.04/20.04/22.04 | sm_70/75/80/86/89 | RTX 3060/4070/A5000/A100 |

### Minimum Hardware

- **CPU**: 4+ cores (8+ recommended)
- **RAM**: 8GB (16GB+ recommended)
- **GPU**: NVIDIA GPU with compute capability >= 7.0
- **Storage**: 10GB free space

## Dependencies

- CUDA Toolkit 11.7+
- TensorRT 8.6+
- OpenCV 4.5+
- OpenMP

### Install Dependencies (Ubuntu 22.04)

```bash
# CUDA Toolkit
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get -y install cuda-toolkit-11-8

# TensorRT
sudo apt-get install tensorrt

# OpenCV
sudo apt-get install libopencv-dev

# OpenMP
sudo apt-get install libomp-dev
```

## Build

```bash
mkdir build && cd build
cmake ..
make -j$(nproc)
```

CMake auto-detects the platform and sets the correct CUDA architecture:
- Jetson Orin -> `sm_87`
- x86_64 + NVIDIA GPU -> auto-detect (native) or `sm_70;75;80;86;89`

### Verify Build

```bash
ls -lh ../bin/
# Should see: depth_gen (executable)

ls -lh ../lib/
# Should see: libabs_depth_gen.so (shared library)
```

## Prepare Model Files

Place the following files in the `resources/` directory [googlerdrive](https://drive.google.com/drive/folders/1KEDqw9Nz_Bxycj2cmYBz1NDKQS-s-mEE?usp=drive_link):

- `depth_anything_v2_vits.engine` — TensorRT engine file (small model)
- `depth_anything_v2_vitb.engine` — TensorRT engine file (base model, optional)
- `depth_anything_v2_vitl.engine` — TensorRT engine file (large model, optional)

## Run

```bash
cd build
../bin/depth_gen
```

## Output

All outputs are saved to the `output/` directory:

| File | Description |
|------|-------------|
| `relative_depth_*.png` | 8-bit grayscale visualization of relative depth |
| `abs_depth_*.png` | 16-bit PNG, depth values in **millimeters** |

### Reading the 16-bit Absolute Depth Map

```python
import cv2
import numpy as np

# Read 16-bit depth image
depth_mm = cv2.imread('output/abs_depth_1.png', cv2.IMREAD_UNCHANGED)

# Convert to meters
depth_meters = depth_mm.astype(np.float32) / 1000.0

# Valid pixels are > 0 (0 = no depth)
valid_mask = depth_meters > 0
print(f"Mean depth: {depth_meters[valid_mask].mean():.3f} m")
```

## Project Structure

```
depthChange/
├── CMakeLists.txt          # CMake build configuration
├── README.md               # This file
├── doc.md                  # Detailed documentation
├── src/
│   ├── depth_model.h       # Depth Anything V2 TensorRT inference header
│   ├── depth_model.cpp     # Depth Anything V2 TensorRT inference implementation
│   └── main.cpp            # Main pipeline: RGB -> relative depth -> absolute depth
├── resources/
│   ├── depth_anything_v2_vits.engine
│   ├── depth_anything_v2_vitb.engine
│   ├── depth_anything_v2_vitl.engine
│   └── KJ_test_*.jpg       # Test images
├── lib/                    # Built shared library
├── bin/                    # Built executable
├── build/                  # CMake build directory
└── output/                 # Generated depth maps
```

## License

This project is for research and educational purposes.
