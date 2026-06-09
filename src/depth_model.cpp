
#include "depth_model.h"
#include <cuda_runtime.h>
#include <fstream>
#include <vector>
#include <stdexcept>
#include <iostream>

using namespace nvinfer1;

class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity >= Severity::kERROR) {
            std::cerr << "[TRT] " << msg << std::endl;
        }
    }
} gLogger;

DepthAnythingTRT::DepthAnythingTRT(const std::string& engine_path) {
    std::ifstream f(engine_path, std::ios::binary);
    if (!f.is_open()) {
        throw std::runtime_error("Cannot open engine file: " + engine_path);
    }
    std::vector<char> data(std::istreambuf_iterator<char>(f), {});

    runtime_ = createInferRuntime(gLogger);
    engine_ = runtime_->deserializeCudaEngine(data.data(), data.size());
    if (!engine_) throw std::runtime_error("Failed to deserialize engine");

    context_ = engine_->createExecutionContext();
    if (!context_) throw std::runtime_error("Failed to create execution context");

    input_idx_ = engine_->getBindingIndex("input");
    output_idx_ = engine_->getBindingIndex("depth");
    if (output_idx_ == -1) {
        output_idx_ = engine_->getBindingIndex("output");
    }
    if (input_idx_ == -1 || output_idx_ == -1) {
        throw std::runtime_error("Binding name error: input / output");
    }

    Dims input_dims = engine_->getBindingDimensions(input_idx_);
    input_bytes_ = 1;
    for (int i = 0; i < input_dims.nbDims; i++) input_bytes_ *= input_dims.d[i];
    input_bytes_ *= sizeof(float);

    Dims output_dims = engine_->getBindingDimensions(output_idx_);
    output_bytes_ = 1;
    for (int i = 0; i < output_dims.nbDims; i++) output_bytes_ *= output_dims.d[i];
    output_bytes_ *= sizeof(float);

    cudaMalloc(&buffers_[input_idx_], input_bytes_);
    cudaMalloc(&buffers_[output_idx_], output_bytes_);

    output_buf_ = new float[output_bytes_ / sizeof(float)];
}

DepthAnythingTRT::~DepthAnythingTRT() {
    cudaFree(buffers_[input_idx_]);
    cudaFree(buffers_[output_idx_]);
    delete[] output_buf_;

    context_->destroy();
    engine_->destroy();
    runtime_->destroy();
}

cv::Mat DepthAnythingTRT::preprocess(const cv::Mat& bgr) {
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    cv::resize(rgb, rgb, cv::Size(518, 518));
    rgb.convertTo(rgb, CV_32F, 1.0 / 255.0);

    std::vector<cv::Mat> channels(3);
    cv::split(rgb, channels);

    cv::Mat blob(3 * 518 * 518, 1, CV_32F);
    float* ptr = (float*)blob.data;
    memcpy(ptr, channels[0].data, 518 * 518 * sizeof(float));
    memcpy(ptr + 518 * 518, channels[1].data, 518 * 518 * sizeof(float));
    memcpy(ptr + 2 * 518 * 518, channels[2].data, 518 * 518 * sizeof(float));

    return blob;
}

cv::Mat DepthAnythingTRT::postprocess(float* output, const cv::Size& ori_size) {
    cv::Mat depth_raw(518, 518, CV_32F, output);
    cv::Mat depth_resized;
    cv::resize(depth_raw, depth_resized, ori_size, 0, 0, cv::INTER_LINEAR);

    double depth_max;
    cv::minMaxLoc(depth_resized, nullptr, &depth_max);
    if (depth_max <= 0) throw std::runtime_error("Depth map is all zeros");

    cv::Mat depth_norm;
    depth_resized.convertTo(depth_norm, CV_8S, 127.0 / depth_max);
    return depth_norm;
}

cv::Mat DepthAnythingTRT::infer(const cv::Mat& bgr_img) {
    cv::Mat blob = preprocess(bgr_img);
    cudaMemcpy(buffers_[input_idx_], blob.data, input_bytes_, cudaMemcpyHostToDevice);
    context_->executeV2(buffers_);
    cudaMemcpy(output_buf_, buffers_[output_idx_], output_bytes_, cudaMemcpyDeviceToHost);

    return postprocess(output_buf_, bgr_img.size());
}