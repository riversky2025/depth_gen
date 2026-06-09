#ifndef DEPTH_MODEL_H
#define DEPTH_MODEL_H

#include <opencv2/opencv.hpp>
#include <string>
#include <NvInfer.h>

class DepthAnythingTRT {
public:
    /// Load a TensorRT engine file and initialize
    DepthAnythingTRT(const std::string& engine_path);
    /// Destructor: release all GPU/TRT resources
    ~DepthAnythingTRT();

    /// Run inference: input BGR image, return relative depth map (CV_8S, int8)
    cv::Mat infer(const cv::Mat& bgr_img);

private:
    cudaStream_t stream_;
    void warmup();

    nvinfer1::IRuntime* runtime_ = nullptr;
    nvinfer1::ICudaEngine* engine_ = nullptr;
    nvinfer1::IExecutionContext* context_ = nullptr;

    void* buffers_[2] = {nullptr, nullptr};
    int input_idx_ = -1;
    int output_idx_ = -1;
    size_t input_bytes_ = 0;
    size_t output_bytes_ = 0;

    float* output_buf_ = nullptr;

    cv::Mat preprocess(const cv::Mat& bgr);
    cv::Mat postprocess(float* output, const cv::Size& ori_size);
};

#endif


