#include <iostream>
#include <opencv2/opencv.hpp>
#include "abs_depth_generator.h"
#include <chrono>
#include <vector>
#include <iomanip>
#include <filesystem>

using namespace std;
namespace fs = std::filesystem;

// Supported image extensions
static const vector<string> IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"
};

static bool isImageFile(const fs::path& path) {
    string ext = path.extension().string();
    for (auto& c : ext) c = tolower(c);
    for (const auto& valid : IMAGE_EXTENSIONS) {
        if (ext == valid) return true;
    }
    return false;
}

static void collectImages(const fs::path& root, vector<fs::path>& images) {
    for (const auto& entry : fs::recursive_directory_iterator(root)) {
        if (entry.is_regular_file() && isImageFile(entry.path())) {
            images.push_back(entry.path());
        }
    }
}

int main(int argc, char** argv) {
    // ===================== Configuration =====================
    const std::string config_path =
        (argc >= 2) ? argv[1] : "../resources/config.yml";

    AbsDepthConfig config;
    try {
        config = loadAbsDepthConfig(config_path);
        cout << "[Config] Loaded from: " << config_path << endl;
    } catch (const std::exception& e) {
        cerr << "[ERROR] Failed to load config: " << e.what() << endl;
        return 1;
    }

    // Validate required fields
    if (config.input_dir.empty()) {
        cerr << "[ERROR] Config must specify 'input_dir'" << endl;
        return 1;
    }
    if (config.relative_depth_dir.empty() && config.absolute_depth_dir.empty()) {
        cerr << "[ERROR] At least one of 'relative_depth_dir' or 'absolute_depth_dir' must be set" << endl;
        return 1;
    }

    // ===================== Initialize Pipeline =====================
    AbsoluteDepthGenerator generator(config);

    cout << "\n============================================================" << endl;
    cout << "  Absolute Depth Image Generator" << endl;
    cout << "  Pipeline: RGB -> Relative Depth (Depth Anything V2)" << endl;
    cout << "            -> Absolute Depth Map (meters)" << endl;
    cout << "            -> 16-bit PNG (millimeters)" << endl;
    cout << "============================================================\n" << endl;

    // ===================== Collect Images =====================
    fs::path input_root(config.input_dir);
    if (!fs::exists(input_root) || !fs::is_directory(input_root)) {
        cerr << "[ERROR] Input directory not found: " << config.input_dir << endl;
        return 1;
    }

    vector<fs::path> images;
    collectImages(input_root, images);

    if (images.empty()) {
        cerr << "[ERROR] No image files found in: " << config.input_dir << endl;
        return 1;
    }

    cout << "[Info] Found " << images.size() << " image(s) in " << config.input_dir << endl;

    // ===================== Process =====================
    using FP = chrono::duration<double>;
    auto total_start = chrono::high_resolution_clock::now();

    int count = 0;
    int success = 0;
    for (const auto& img_path : images) {
        count++;

        // Compute relative path from input_dir
        fs::path rel_path = fs::relative(img_path, input_root);
        fs::path rel_stem = rel_path.parent_path() / rel_path.stem();  // e.g. "subdir/image"
        string name = rel_stem.string();

        cv::Mat rgb = cv::imread(img_path.string());
        if (rgb.empty()) {
            cerr << "[Warning] Cannot read image: " << img_path << endl;
            continue;
        }

        cout << "\n------------------------------------------------------------" << endl;
        cout << "[" << count << "/" << images.size() << "] " << name
             << " (" << rgb.cols << "x" << rgb.rows << ")" << endl;
        cout << "------------------------------------------------------------" << endl;

        auto t0 = chrono::high_resolution_clock::now();

        // Step 1: Relative depth inference
        cv::Mat relative_depth = generator.inferRelativeDepth(rgb);
        auto t1 = chrono::high_resolution_clock::now();
        double t_depth = FP(t1 - t0).count();

        // Step 2: Convert to absolute depth (meters)
        cv::Mat abs_depth = generator.convertToAbsoluteDepth(relative_depth);
        auto t2 = chrono::high_resolution_clock::now();
        double t_abs = FP(t2 - t1).count();

        // Statistics
        cv::Scalar mean, stddev;
        cv::meanStdDev(abs_depth, mean, stddev, abs_depth > 0);
        cout << "  Depth: " << t_depth << "s | Abs: " << t_abs << "s" << endl;
        cout << "  Mean depth: " << fixed << setprecision(3)
             << mean[0] << " +/- " << stddev[0] << " m" << endl;

        // Step 3: Save outputs to separate directories
        if (!config.relative_depth_dir.empty()) {
            generator.saveRelativeDepthVis(relative_depth,
                config.relative_depth_dir + "/" + name + ".png");
        }
        if (!config.absolute_depth_dir.empty()) {
            generator.saveAbsoluteDepthMap(abs_depth,
                config.absolute_depth_dir + "/" + name + ".png");
        }

        success++;
    }

    double total = FP(chrono::high_resolution_clock::now() - total_start).count();

    cout << "\n============================================================" << endl;
    cout << "  Done! " << success << "/" << images.size() << " images processed in "
         << fixed << setprecision(1) << total << " s" << endl;
    if (!config.relative_depth_dir.empty()) {
        cout << "  Relative depth -> " << config.relative_depth_dir << "/" << endl;
    }
    if (!config.absolute_depth_dir.empty()) {
        cout << "  Absolute depth -> " << config.absolute_depth_dir << "/" << endl;
    }
    cout << "============================================================" << endl;

    return 0;
}
