#ifndef ABS_DEPTH_GENERATOR_H
#define ABS_DEPTH_GENERATOR_H

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

// ============================================================
//  Configuration struct — all tunable parameters in one place
// ============================================================
struct AbsDepthConfig {
    // ---- Model ----
    std::string engine_path;          // Path to TensorRT engine file

    // ---- Depth conversion ----
    float scaling_factor = 80.0f;     // Z = scaling_factor / (d + depth_offset)
    float depth_offset   = 10.0f;     // Stabilization offset
    float min_valid_depth = 5.0f;     // Pixels with relative depth <= this are set to 0

    // ---- I/O ----
    std::string input_dir;            // Input image directory (recursive)
    std::string relative_depth_dir;   // Output: relative depth visualization
    std::string absolute_depth_dir;   // Output: absolute depth 16-bit PNG (mm)

    // ---- Convenience constructor ----
    AbsDepthConfig() = default;
    AbsDepthConfig(const std::string& engine)
        : engine_path(engine) {}
};

/**
 * @brief Load configuration from a simple YAML file.
 *
 * Supported keys:
 *   engine_path:
 *   scaling_factor:
 *   depth_offset:
 *   min_valid_depth:
 *   input_dir:
 *   relative_depth_dir:
 *   absolute_depth_dir:
 */
AbsDepthConfig loadAbsDepthConfig(const std::string& config_path);

/**
 * @brief Save current configuration to a YAML file.
 */
void saveAbsDepthConfig(const AbsDepthConfig& config, const std::string& config_path);

// ============================================================
//  AbsoluteDepthGenerator — OOP pipeline
// ============================================================
class AbsoluteDepthGenerator {
public:
    /**
     * @brief Construct the pipeline with a configuration
     * @param config  All tunable parameters
     */
    explicit AbsoluteDepthGenerator(const AbsDepthConfig& config);
    ~AbsoluteDepthGenerator();

    // Non-copyable (owns GPU resources)
    AbsoluteDepthGenerator(const AbsoluteDepthGenerator&) = delete;
    AbsoluteDepthGenerator& operator=(const AbsoluteDepthGenerator&) = delete;

    // Movable
    AbsoluteDepthGenerator(AbsoluteDepthGenerator&&) = default;
    AbsoluteDepthGenerator& operator=(AbsoluteDepthGenerator&&) = default;

    // ---- Core API ----

    /**
     * @brief Process a single BGR image and save outputs
     * @param bgr   Input BGR image (CV_8UC3)
     * @param name  Relative path + base name for output files (e.g. "subdir/frame_001")
     *
     * Produces:
     *   {relative_depth_dir}/{name}_relative.png   — 8-bit relative depth visualization
     *   {absolute_depth_dir}/{name}_abs.png        — 16-bit absolute depth (mm)
     */
    void process(const cv::Mat& bgr, const std::string& name);

    /**
     * @brief Run inference only, return relative depth map (CV_8S)
     */
    cv::Mat inferRelativeDepth(const cv::Mat& bgr);

    /**
     * @brief Convert relative depth (CV_8S) to absolute depth in meters (CV_32FC1)
     */
    cv::Mat convertToAbsoluteDepth(const cv::Mat& relative_depth);

    /**
     * @brief Save absolute depth map as 16-bit PNG (millimeters)
     */
    void saveAbsoluteDepthMap(const cv::Mat& abs_depth_meters, const std::string& path);

    /**
     * @brief Save relative depth as 8-bit grayscale visualization
     */
    void saveRelativeDepthVis(const cv::Mat& relative_depth, const std::string& path);

    // ---- Accessors ----
    const AbsDepthConfig& config() const { return config_; }

private:
    AbsDepthConfig config_;

    // PIMPL: hide TensorRT internals from public header
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif // ABS_DEPTH_GENERATOR_H
