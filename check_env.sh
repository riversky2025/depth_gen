#!/bin/bash

# KJ 异常检测系统 - 环境检测脚本
# 用于快速验证依赖是否正确安装

echo "======================================"
echo "KJ 异常检测系统 - 环境检测"
echo "======================================"
echo ""

# 颜色定义
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 检测函数
check_command() {
    if command -v "$1" &> /dev/null; then
        echo -e "${GREEN}✓${NC} $2: $($1 --version 2>&1 | head -n1)"
        return 0
    else
        echo -e "${RED}✗${NC} $2: 未安装"
        return 1
    fi
}

check_library() {
    if ldconfig -p | grep -i "$1" &> /dev/null; then
        echo -e "${GREEN}✓${NC} $2: 已安装"
        return 0
    else
        echo -e "${RED}✗${NC} $2: 未安装"
        return 1
    fi
}

check_file() {
    if [ -f "$1" ]; then
        echo -e "${GREEN}✓${NC} $2: $1"
        return 0
    else
        echo -e "${RED}✗${NC} $2: $1 (未找到)"
        return 1
    fi
}

check_include() {
    if [ -f "$1" ]; then
        echo -e "${GREEN}✓${NC} $2: $1"
        return 0
    else
        echo -e "${YELLOW}?${NC} $2: $1 (未找到，可能影响编译)"
        return 1
    fi
}

# 1. 平台检测
echo "1. 平台检测"
echo "   - OS: $(uname -s) $(uname -r)"
echo "   - 架构: $(uname -m)"

if [ -f "/etc/nv_tegra_release" ]; then
    echo -e "   - 平台: ${GREEN}Jetson Orin${NC}"
    IS_JETSON=true
else
    echo -e "   - 平台: ${YELLOW}x86_64 + NVIDIA GPU${NC}"
    IS_JETSON=false
fi
echo ""

# 2. CUDA 检测
echo "2. CUDA Toolkit"
check_command nvcc "   - NVCC 版本"
if [ $? -eq 0 ]; then
    CUDA_VERSION=$(nvcc --version | grep "release" | awk '{print $5}' | sed 's/,//')
    echo "   - CUDA 版本: $CUDA_VERSION"
    
    # 检查 CUDA 库
    if [ -d "/usr/local/cuda/lib64" ]; then
        echo -e "${GREEN}   ✓${NC} CUDA 库路径: /usr/local/cuda/lib64"
    fi
fi
echo ""

# 3. NVIDIA GPU 检测
echo "3. NVIDIA GPU"
if command -v nvidia-smi &> /dev/null; then
    echo -e "${GREEN}✓${NC} nvidia-smi: 已安装"
    nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
else
    echo -e "${RED}✗${NC} nvidia-smi: 未安装 (NVIDIA 驱动未安装?)"
fi
echo ""

# 4. cuDNN 检测
echo "4. cuDNN"
if $IS_JETSON; then
    if dpkg -l | grep -i cudnn &> /dev/null; then
        CUDNN_VERSION=$(dpkg -l | grep libcudnn8 | awk '{print $3}' | head -n1)
        echo -e "${GREEN}✓${NC} cuDNN 版本: $CUDNN_VERSION"
    fi
else
    if [ -f "/usr/include/cudnn_version.h" ]; then
        CUDNN_MAJOR=$(grep "CUDNN_MAJOR" /usr/include/cudnn_version.h | head -n1 | awk '{print $3}')
        CUDNN_MINOR=$(grep "CUDNN_MINOR" /usr/include/cudnn_version.h | head -n1 | awk '{print $3}')
        echo -e "${GREEN}✓${NC} cuDNN 版本: $CUDNN_MAJOR.$CUDNN_MINOR"
    elif [ -f "/usr/local/cuda/include/cudnn_version.h" ]; then
        CUDNN_MAJOR=$(grep "CUDNN_MAJOR" /usr/local/cuda/include/cudnn_version.h | head -n1 | awk '{print $3}')
        CUDNN_MINOR=$(grep "CUDNN_MINOR" /usr/local/cuda/include/cudnn_version.h | head -n1 | awk '{print $3}')
        echo -e "${GREEN}✓${NC} cuDNN 版本: $CUDNN_MAJOR.$CUDNN_MINOR"
    else
        echo -e "${YELLOW}?${NC} cuDNN: 未找到头文件 (可能未安装或路径不正确)"
    fi
fi
echo ""

# 5. TensorRT 检测
echo "5. TensorRT"
if $IS_JETSON; then
    if dpkg -l | grep -i tensorrt &> /dev/null; then
        TRT_VERSION=$(dpkg -l | grep tensorrt | awk '{print $3}' | head -n1)
        echo -e "${GREEN}✓${NC} TensorRT 版本: $TRT_VERSION"
    fi
else
    # x86: 尝试查找 TensorRT
    TRT_HEADER=$(find /usr /opt -name NvInfer.h 2>/dev/null | head -n1)
    if [ -n "$TRT_HEADER" ]; then
        echo -e "${GREEN}✓${NC} TensorRT 头文件: $TRT_HEADER"
        
        # 尝试获取版本
        if [ -f "$(dirname $TRT_HEADER)/NvInferVersion.h" ]; then
            TRT_MAJOR=$(grep "NV_TENSORRT_MAJOR" "$(dirname $TRT_HEADER)/NvInferVersion.h" | head -n1 | awk '{print $3}')
            TRT_MINOR=$(grep "NV_TENSORRT_MINOR" "$(dirname $TRT_HEADER)/NvInferVersion.h" | head -n1 | awk '{print $3}')
            echo "   - TensorRT 版本: $TRT_MAJOR.$TRT_MINOR"
        fi
    else
        echo -e "${YELLOW}?${NC} TensorRT: 未找到头文件 (可能需要安装)"
    fi
    
    # 检查 TensorRT 库
    TRT_LIB=$(find /usr/lib /opt -name libnvinfer.so 2>/dev/null | head -n1)
    if [ -n "$TRT_LIB" ]; then
        echo -e "${GREEN}✓${NC} TensorRT 库: $TRT_LIB"
    fi
fi
echo ""

# 6. OpenCV 检测
echo "6. OpenCV"
if command -v opencv_version &> /dev/null; then
    echo -e "${GREEN}✓${NC} OpenCV 版本: $(opencv_version)"
elif pkg-config --modversion opencv4 &> /dev/null; then
    echo -e "${GREEN}✓${NC} OpenCV 版本: $(pkg-config --modversion opencv4)"
else
    echo -e "${YELLOW}?${NC} OpenCV: 未找到 (可能需要安装 libopencv-dev)"
fi

# 检查 OpenCV 头文件
check_include "/usr/include/opencv4/opencv2/core.hpp" "   - OpenCV 头文件"
echo ""

# 7. Open3D 检测
echo "7. Open3D"
OPEN3D_CONFIG=$(find /usr /opt -name open3d-config.cmake 2>/dev/null | head -n1)
if [ -n "$OPEN3D_CONFIG" ]; then
    echo -e "${GREEN}✓${NC} Open3D 配置文件: $OPEN3D_CONFIG"
else
    echo -e "${YELLOW}?${NC} Open3D: 未找到 open3d-config.cmake (可能需要编译安装)"
fi

# 检查 Open3D 头文件
check_include "/usr/local/include/open3d/Open3D.h" "   - Open3D 头文件"
echo ""

# 8. OpenMP 检测
echo "8. OpenMP"
if command -v omp_version &> /dev/null; then
    echo -e "${GREEN}✓${NC} OpenMP: 已安装"
else
    # 尝试编译测试程序
    echo "#include <omp.h>" > /tmp/test_omp.c
    echo "int main() { return 0; }" >> /tmp/test_omp.c
    if gcc -fopenmp /tmp/test_omp.c -o /tmp/test_omp 2>/dev/null; then
        echo -e "${GREEN}✓${NC} OpenMP: 已安装"
        rm -f /tmp/test_omp /tmp/test_omp.c
    else
        echo -e "${RED}✗${NC} OpenMP: 未安装 (可能需要安装 libomp-dev)"
        rm -f /tmp/test_omp.c
    fi
fi
echo ""

# 9. 项目文件检测
echo "9. 项目资源文件"
if [ -d "resources" ]; then
    check_file "resources/camera_KJ.yml" "   - 相机内参"
    check_file "resources/depth_anything_v2_vitb.engine" "   - TensorRT 引擎文件"
    if [ -f "resources/KJ_test.json" ]; then
        echo -e "${GREEN}✓${NC} 测试配置: resources/KJ_test.json"
    fi
else
    echo -e "${YELLOW}?${NC} resources/ 目录不存在 (可能需要创建)"
fi
echo ""

# 10. 编译环境检测
echo "10. 编译环境"
check_command cmake "   - CMake"
check_command make "   - Make"
check_command gcc "   - GCC"
check_command g++ "   - G++"

if command -v nvcc &> /dev/null; then
    echo -e "${GREEN}✓${NC} CUDA 编译器: nvcc"
fi
echo ""

# 总结
echo "======================================"
echo "环境检测完成"
echo "======================================"
echo ""
echo "下一步："
echo "  1. 如果上述有红叉 (✗)，请先安装对应依赖"
echo "  2. 如果有黄问号 (?)，可能需要手动指定路径"
echo "  3. 运行编译："
echo "     mkdir build && cd build"
echo "     cmake .."
echo "     make -j\$(nproc)"
echo ""
