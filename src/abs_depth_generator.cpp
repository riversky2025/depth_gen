#include "abs_depth_generator.h"
#include "depth_model.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace {

std::string trim(const std::string& text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return "";
    }
    const auto last = text.find_last_not_of(" \t\r\n");
    return text.substr(first, last - first + 1);
}

bool startsWith(const std::string& text, const std::string& prefix) {
    return text.rfind(prefix, 0) == 0;
}

std::string stripInlineComment(const std::string& line) {
    bool in_single_quote = false;
    bool in_double_quote = false;

    for (size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (c == '\'' && !in_double_quote) {
            in_single_quote = !in_single_quote;
        } else if (c == '"' && !in_single_quote) {
            in_double_quote = !in_double_quote;
        } else if (c == '#' && !in_single_quote && !in_double_quote) {
            return line.substr(0, i);
        }
    }
    return line;
}

float parseFloat(const std::string& value, const std::string& key) {
    try {
        return std::stof(value);
    } catch (const std::exception&) {
        throw std::runtime_error("Invalid float value for key '" + key + "': " + value);
    }
}

}  // namespace

// ============================================================
//  YAML config helpers
// ============================================================

AbsDepthConfig loadAbsDepthConfig(const std::string& config_path) {
    std::ifstream input(config_path);
    if (!input) {
        throw std::runtime_error("Cannot open config file: " + config_path);
    }

    AbsDepthConfig config;
    std::string line;
    int line_no = 0;

    while (std::getline(input, line)) {
        ++line_no;
        const std::string raw = stripInlineComment(line);
        const std::string stripped = trim(raw);

        // Ignore empty lines and top-level section headers.
        if (stripped.empty() || stripped == "absolute_depth:" ||
            stripped == "depth_conversion:" || stripped == "output:") {
            continue;
        }

        const auto pos = stripped.find(':');
        if (pos == std::string::npos) {
            throw std::runtime_error("Invalid YAML line " + std::to_string(line_no) +
                                     ": " + line);
        }

        const std::string key = trim(stripped.substr(0, pos));
        const std::string value = trim(stripped.substr(pos + 1));

        if (key == "engine_path") {
            config.engine_path = value;
        } else if (key == "scaling_factor") {
            config.scaling_factor = parseFloat(value, key);
        } else if (key == "depth_offset") {
            config.depth_offset = parseFloat(value, key);
        } else if (key == "min_valid_depth") {
            config.min_valid_depth = parseFloat(value, key);
        } else if (key == "input_dir") {
            config.input_dir = value;
        } else if (key == "relative_depth_dir") {
            config.relative_depth_dir = value;
        } else if (key == "absolute_depth_dir") {
            config.absolute_depth_dir = value;
        }
    }

    if (config.engine_path.empty()) {
        throw std::runtime_error("Config file must define 'engine_path': " + config_path);
    }

    return config;
}

void saveAbsDepthConfig(const AbsDepthConfig& config, const std::string& config_path) {
    const fs::path path(config_path);
    if (!path.parent_path().empty()) {
        fs::create_directories(path.parent_path());
    }

    std::ofstream output(config_path);
    if (!output) {
        throw std::runtime_error("Cannot write config file: " + config_path);
    }

    output << "absolute_depth:\n";
    output << "  engine_path: " << config.engine_path << "\n";
    output << "  scaling_factor: " << config.scaling_factor << "\n";
    output << "  depth_offset: " << config.depth_offset << "\n";
    output << "  min_valid_depth: " << config.min_valid_depth << "\n";
    output << "  input_dir: " << config.input_dir << "\n";
    output << "  relative_depth_dir: " << config.relative_depth_dir << "\n";
    output << "  absolute_depth_dir: " << config.absolute_depth_dir << "\n";
}

// ============================================================
//  PIMPL: hide TensorRT / CUDA internals
// ============================================================
struct AbsoluteDepthGenerator::Impl {
    DepthAnythingTRT depth_model;

    explicit Impl(const std::string& engine_path)
        : depth_model(engine_path) {}
};

// ============================================================
//  Constructor / Destructor
// ============================================================

AbsoluteDepthGenerator::AbsoluteDepthGenerator(const AbsDepthConfig& config)
    : config_(config)
    , impl_(std::make_unique<Impl>(config.engine_path))
{
    if (!config_.relative_depth_dir.empty()) {
        fs::create_directories(config_.relative_depth_dir);
    }
    if (!config_.absolute_depth_dir.empty()) {
        fs::create_directories(config_.absolute_depth_dir);
    }
    std::cout << "[AbsoluteDepthGenerator] Initialized." << std::endl;
    std::cout << "  Engine:       " << config_.engine_path << std::endl;
    std::cout << "  Scaling:      " << config_.scaling_factor << std::endl;
    std::cout << "  Offset:       " << config_.depth_offset << std::endl;
    std::cout << "  Min valid:    " << config_.min_valid_depth << std::endl;
    std::cout << "  Input dir:    " << config_.input_dir << std::endl;
    std::cout << "  Rel depth dir: " << config_.relative_depth_dir << std::endl;
    std::cout << "  Abs depth dir: " << config_.absolute_depth_dir << std::endl;
}

AbsoluteDepthGenerator::~AbsoluteDepthGenerator() = default;

// ============================================================
//  Core API
// ============================================================

cv::Mat AbsoluteDepthGenerator::inferRelativeDepth(const cv::Mat& bgr) {
    return impl_->depth_model.infer(bgr);
}

cv::Mat AbsoluteDepthGenerator::convertToAbsoluteDepth(const cv::Mat& relative_depth) {
    if (relative_depth.type() != CV_8S) {
        throw std::runtime_error("Relative depth must be CV_8S (int8) type");
    }

    cv::Mat depth_float;
    relative_depth.convertTo(depth_float, CV_32F);

    cv::Mat abs_depth(relative_depth.size(), CV_32FC1);

    const float scale = config_.scaling_factor;
    const float offset = config_.depth_offset;
    const float min_d = config_.min_valid_depth;

    for (int y = 0; y < relative_depth.rows; ++y) {
        const float* src = depth_float.ptr<float>(y);
        float*       dst = abs_depth.ptr<float>(y);
        for (int x = 0; x < relative_depth.cols; ++x) {
            float d = src[x];
            if (d > min_d) {
                dst[x] = scale / (d + offset);
            } else {
                dst[x] = 0.0f;
            }
        }
    }

    return abs_depth;
}

void AbsoluteDepthGenerator::saveAbsoluteDepthMap(const cv::Mat& abs_depth_meters,
                                                   const std::string& path) {
    // Ensure parent directory exists
    fs::path p(path);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path());
    }

    cv::Mat abs_depth_mm;
    abs_depth_meters.convertTo(abs_depth_mm, CV_16UC1, 1000.0);

    if (!cv::imwrite(path, abs_depth_mm)) {
        std::cerr << "  [ERROR] Failed to save: " << path << std::endl;
    } else {
        std::cout << "  [Save] Absolute depth (16-bit PNG, mm): " << path << std::endl;
    }
}

void AbsoluteDepthGenerator::saveRelativeDepthVis(const cv::Mat& relative_depth,
                                                   const std::string& path) {
    // Ensure parent directory exists
    fs::path p(path);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path());
    }

    double min_val, max_val;
    cv::minMaxLoc(relative_depth, &min_val, &max_val);
    cv::Mat vis;
    relative_depth.convertTo(vis, CV_32F);
    vis = (vis - min_val) / (max_val - min_val) * 255.0;
    vis.convertTo(vis, CV_8U);
    cv::imwrite(path, vis);
    std::cout << "  [Save] Relative depth visualization: " << path << std::endl;
}

void AbsoluteDepthGenerator::process(const cv::Mat& bgr, const std::string& name) {
    // Step 1: Relative depth inference
    cv::Mat relative_depth = inferRelativeDepth(bgr);

    // Step 2: Convert to absolute depth (meters)
    cv::Mat abs_depth = convertToAbsoluteDepth(relative_depth);

    // Step 3: Save outputs to separate directories
    if (!config_.relative_depth_dir.empty()) {
        saveRelativeDepthVis(relative_depth,
            config_.relative_depth_dir + "/" + name + "_relative.png");
    }
    if (!config_.absolute_depth_dir.empty()) {
        saveAbsoluteDepthMap(abs_depth,
            config_.absolute_depth_dir + "/" + name + "_abs.png");
    }
}
