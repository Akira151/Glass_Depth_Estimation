#include "glass_depth_estimator.hpp"
#include "glass_depth_viewer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>

namespace fs = std::filesystem;

namespace {

using glass_depth::CameraIntrinsics;
using glass_depth::EstimatorOptions;
using glass_depth::GlassDepthResult;
using glass_depth::makeJetDepthVis;

constexpr bool kEnableWrite = false;
constexpr int kPlayDelayMs = 1;
constexpr double kReportThresholdMs = 10.0;
const CameraIntrinsics kCamera;
const EstimatorOptions kEstimatorOptions;

struct DatasetFiles {
    std::vector<cv::String> rgb_files;
    std::vector<cv::String> depth_files;
    std::vector<cv::String> depthvis_files;
    std::vector<cv::String> mask_files;
    std::vector<double> rgb_timestamps;
};

struct FrameTiming {
    double load_images_ms = 0.0;
    double build_winframe_mask_ms = 0.0;
    double extract_winframe_depth_ms = 0.0;
    double ransac_filter_ms = 0.0;
    double glass_fit_ms = 0.0;
    double fuse_depth_ms = 0.0;
    double save_outputs_ms = 0.0;
    double show_frame_views_ms = 0.0;
    double wait_key_ms = 0.0;

    double totalNoWaitMs() const {
        return load_images_ms + build_winframe_mask_ms + extract_winframe_depth_ms +
               ransac_filter_ms + glass_fit_ms + fuse_depth_ms + save_outputs_ms + show_frame_views_ms;
    }

    double totalWithWaitMs() const {
        return totalNoWaitMs() + wait_key_ms;
    }
};

struct TimingSummary {
    FrameTiming total;
    size_t frame_count = 0;
};

enum class ProcessStatus {
    kOk,
    kSkipFrame,
    kFatal,
};

// 导航结果：步进方向、是否退出、等待按键耗时。
struct NavigationResult {
    int step = 0;  // -1: prev, +1: next
    bool quit = false;
    double wait_ms = 0.0;
};

struct RuntimeOptions {
    std::string start_timestamp;
    bool show_help = false;
};

template <typename Func>
double measureMs(Func&& func) {
    const auto t0 = std::chrono::steady_clock::now();
    func();
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void accumulateTiming(FrameTiming& dst, const FrameTiming& src) {
    dst.load_images_ms += src.load_images_ms;
    dst.build_winframe_mask_ms += src.build_winframe_mask_ms;
    dst.extract_winframe_depth_ms += src.extract_winframe_depth_ms;
    dst.ransac_filter_ms += src.ransac_filter_ms;
    dst.glass_fit_ms += src.glass_fit_ms;
    dst.fuse_depth_ms += src.fuse_depth_ms;
    dst.save_outputs_ms += src.save_outputs_ms;
    dst.show_frame_views_ms += src.show_frame_views_ms;
    dst.wait_key_ms += src.wait_key_ms;
}

void addTiming(TimingSummary& summary, const FrameTiming& frame_timing) {
    accumulateTiming(summary.total, frame_timing);
    ++summary.frame_count;
}

// 打印单帧计时：仅展示超过阈值的耗时项（并保留关键项）。
void printFrameTiming(size_t index, size_t total, const FrameTiming& t) {
    std::vector<std::pair<std::string, double>> items;

    const auto pushIfNeeded = [&](const std::string& name, double value, bool force = false) {
        if (force || value >= kReportThresholdMs) {
            items.emplace_back(name, value);
        }
    };

    pushIfNeeded("load", t.load_images_ms);
    pushIfNeeded("winmask", t.build_winframe_mask_ms);
    pushIfNeeded("extract_win", t.extract_winframe_depth_ms);
    pushIfNeeded("ransac", t.ransac_filter_ms, true);
    pushIfNeeded("glass_fit", t.glass_fit_ms);
    pushIfNeeded("fuse", t.fuse_depth_ms);
    pushIfNeeded("save", t.save_outputs_ms);
    pushIfNeeded("show", t.show_frame_views_ms);
    pushIfNeeded("wait_key", t.wait_key_ms);
    pushIfNeeded("total_no_wait", t.totalNoWaitMs(), true);
    pushIfNeeded("total", t.totalWithWaitMs(), true);

    std::cout << std::fixed << std::setprecision(3)
              << "[TIMING][frame " << (index + 1) << "/" << total << "]" << std::endl;
    for (const auto& item : items) {
        std::cout << "  " << std::left << std::setw(14) << item.first
                  << " : " << std::right << std::setw(9) << item.second << " ms" << std::endl;
    }
    std::cout << "========================" << std::endl;
}

// 打印数据集/全局计时汇总。
void printTimingSummary(const std::string& tag, const TimingSummary& summary) {
    if (summary.frame_count == 0) {
        std::cout << "[TIMING][" << tag << "] no frame processed." << std::endl;
        return;
    }

    const FrameTiming& t = summary.total;
    const double count = static_cast<double>(summary.frame_count);

    std::cout << std::fixed << std::setprecision(3)
              << "[TIMING_SUMMARY][" << tag << "] frames=" << summary.frame_count
              << " total_no_wait=" << t.totalNoWaitMs()
              << " total=" << t.totalWithWaitMs()
              << " ms"
              << std::endl;

    std::cout << std::fixed << std::setprecision(3)
              << "[TIMING_SUMMARY][" << tag << "][avg/frame]"
              << " load=" << t.load_images_ms / count
              << " winmask=" << t.build_winframe_mask_ms / count
              << " extract_win=" << t.extract_winframe_depth_ms / count
              << " ransac=" << t.ransac_filter_ms / count
              << " glass_fit=" << t.glass_fit_ms / count
              << " fuse=" << t.fuse_depth_ms / count
              << " save=" << t.save_outputs_ms / count
              << " show=" << t.show_frame_views_ms / count
              << " wait_key=" << t.wait_key_ms / count
              << " total_no_wait=" << t.totalNoWaitMs() / count
              << " total=" << t.totalWithWaitMs() / count
              << " ms"
              << std::endl;
}

std::string fileNameOnly(const cv::String& file_path) {
    return fs::path(std::string(file_path)).filename().string();
}

std::string formatTimestamp(double timestamp) {
    std::ostringstream oss;
    oss << std::setprecision(17) << timestamp;
    return oss.str();
}

bool parseTimestampValue(const std::string& text, double& value) {
    std::istringstream iss(text);
    iss >> value;
    if (!iss) {
        return false;
    }
    iss >> std::ws;
    return iss.eof();
}

bool parseStartTimestampValue(const std::string& text, double& value) {
    if (parseTimestampValue(text, value)) {
        return true;
    }

    const fs::path path(text);
    if (path.has_extension()) {
        return parseTimestampValue(path.stem().string(), value);
    }

    return false;
}

std::string timestampTextAt(const DatasetFiles& files, size_t index) {
    if (index < files.rgb_timestamps.size()) {
        return formatTimestamp(files.rgb_timestamps[index]);
    }

    if (index < files.rgb_files.size()) {
        return fs::path(std::string(files.rgb_files[index])).stem().string();
    }

    return "";
}

size_t findStartFrameIndex(const DatasetFiles& files, double start_timestamp) {
    if (files.rgb_timestamps.size() == files.rgb_files.size()) {
        for (size_t i = 0; i < files.rgb_timestamps.size(); ++i) {
            if (files.rgb_timestamps[i] >= start_timestamp) {
                return i;
            }
        }
        return files.rgb_files.size();
    }

    for (size_t i = 0; i < files.rgb_files.size(); ++i) {
        const std::string stem = fs::path(std::string(files.rgb_files[i])).stem().string();
        double timestamp = 0.0;
        if (parseTimestampValue(stem, timestamp) && timestamp >= start_timestamp) {
            return i;
        }
    }

    return files.rgb_files.size();
}

void printUsage(const char* program_name) {
    std::cout << "Usage: " << program_name << " [--start-timestamp <timestamp>]\n"
              << "       " << program_name << " [-s <timestamp>]\n"
              << "If omitted, processing starts from the first frame." << std::endl;
}

bool parseRuntimeOptions(int argc, char** argv, RuntimeOptions& options) {
    const std::string start_timestamp_prefix = "--start-timestamp=";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];

        if (arg == "-h" || arg == "--help") {
            options.show_help = true;
            return true;
        }

        if (arg == "-s" || arg == "--start-timestamp") {
            if (i + 1 >= argc) {
                std::cerr << "[ERROR] Missing timestamp after " << arg << std::endl;
                return false;
            }
            options.start_timestamp = argv[++i];
            if (options.start_timestamp.empty()) {
                std::cerr << "[ERROR] Empty start timestamp." << std::endl;
                return false;
            }
            continue;
        }

        if (arg.rfind(start_timestamp_prefix, 0) == 0) {
            options.start_timestamp = arg.substr(start_timestamp_prefix.size());
            if (options.start_timestamp.empty()) {
                std::cerr << "[ERROR] Empty start timestamp." << std::endl;
                return false;
            }
            continue;
        }

        if (options.start_timestamp.empty()) {
            options.start_timestamp = arg;
            continue;
        }

        std::cerr << "[ERROR] Unknown argument: " << arg << std::endl;
        return false;
    }

    return true;
}

bool saveFrameOutputs(const std::string& dataset_root_path,
                      const std::string& dataset,
                      const std::string& png_filename,
                      const GlassDepthResult& result,
                      size_t index,
                      size_t total) {
    const fs::path dataset_path = fs::path(dataset_root_path) / dataset;
    const fs::path blocks_dir = dataset_path / "depth_fitted" / fs::path(png_filename).stem();
    fs::create_directories(blocks_dir);

    std::vector<cv::Mat> glass_depths;
    int count = 0;
    for (const auto& group : result.fitted_groups) {
        if (!group.has_plane) {
            continue;
        }
        glass_depths.push_back(group.glass_depth_filled_mm);
        if (cv::countNonZero(group.glass_depth_filled_mm) == 0) {
            continue;
        }
        const fs::path output = blocks_dir / (std::to_string(count++) + ".png");
        if (!cv::imwrite(output.string(), group.glass_depth_filled_mm)) {
            std::cerr << "[ERROR] Failed to write depth image: " << output << std::endl;
            return false;
        }
    }

    const std::vector<std::pair<fs::path, cv::Mat>> outputs = {
        {dataset_path / "depth_fitted_fused" / png_filename, result.depth_mm},
        {dataset_path / "depth_fitted_vis" / png_filename, makeJetDepthVis(glass_depths)},
        {dataset_path / "depth_fitted_fused_vis" / png_filename, makeJetDepthVis(result.depth_mm)},
    };
    for (const auto& output : outputs) {
        fs::create_directories(output.first.parent_path());
        if (!cv::imwrite(output.first.string(), output.second)) {
            std::cerr << "[ERROR] Failed to write depth image: " << output.first << std::endl;
            return false;
        }
        std::cout << "wrote img " << (index + 1) << "/" << total
                  << " into: " << output.first << std::endl;
    }
    return true;
}

void loadDepthVisFiles(const std::string& depthvis_dir, std::vector<cv::String>& depthvis_files) {
    if (!fs::exists(depthvis_dir)) {
        depthvis_files.clear();
        return;
    }

    try {
        cv::glob(depthvis_dir + "*.png", depthvis_files);
    } catch (const cv::Exception& e) {
        std::cerr << "[WARN] glob depth_vis failed: " << e.what() << std::endl;
        depthvis_files.clear();
    }
}

// 若 depth_vis 目录下的文件总数和 rgb 数量不一致，则删除整个目录，后续重新生成。
void resetDepthVisDirIfCountMismatch(const std::string& depthvis_dir,
                                     size_t expected_rgb_count,
                                     std::vector<cv::String>& depthvis_files) {
    if (!fs::exists(depthvis_dir)) {
        return;
    }

    try {
        size_t depthvis_file_count = 0;
        for (const auto& entry : fs::directory_iterator(depthvis_dir)) {
            if (entry.is_regular_file()) {
                ++depthvis_file_count;
            }
        }

        if (depthvis_file_count == expected_rgb_count) {
            return;
        }

        fs::remove_all(depthvis_dir);
        depthvis_files.clear();
    } catch (const fs::filesystem_error& e) {
        depthvis_files.clear();
    }
}

// 若 depth_vis 缺失，则由原始深度图生成可视化并回填到目录。
void generateDepthVisIfNeeded(const std::vector<cv::String>& depth_files,
                              const std::string& depthvis_dir,
                              std::vector<cv::String>& depthvis_files) {
    if (!depthvis_files.empty()) {
        return;
    }

    std::cout << "[INFO] depth_vis is empty, generating from depth images..." << std::endl;
    fs::create_directories(depthvis_dir);

    for (const auto& depth_path : depth_files) {
        const cv::Mat depth_src = cv::imread(depth_path, cv::IMREAD_UNCHANGED);
        if (depth_src.empty()) {
            std::cerr << "[WARN] Failed to load depth for depth_vis: " << depth_path << std::endl;
            continue;
        }

        const cv::Mat depth_vis = makeJetDepthVis(depth_src);
        const fs::path out_path = fs::path(depthvis_dir) / fs::path(std::string(depth_path)).filename();
        if (!cv::imwrite(out_path.string(), depth_vis)) {
            std::cerr << "[WARN] Failed to write depth_vis: " << out_path << std::endl;
        }
    }

    depthvis_files.clear();
    cv::glob(depthvis_dir + "*.png", depthvis_files);
}

bool loadDatasetFiles(const std::string& dataset_root_path,
                      const std::string& dataset,
                      DatasetFiles& files,
                      size_t& frame_count) {
    const fs::path dataset_path = fs::path(dataset_root_path) / dataset;
    std::ifstream associations(dataset_path / "associations.txt");
    std::ifstream masks(dataset_path / "mask.txt");
    if (!associations || !masks) {
        std::cerr << "[ERROR] Cannot open associations.txt or mask.txt in "
                  << dataset_path << std::endl;
        return false;
    }

    std::string line;
    while (std::getline(associations, line)) {
        std::istringstream row(line);
        row >> std::ws;
        if (row.eof() || row.peek() == '#') {
            continue;
        }
        double rgb_timestamp = 0.0;
        double depth_timestamp = 0.0;
        std::string rgb_file, depth_file;
        if (!(row >> rgb_timestamp >> rgb_file >> depth_timestamp >> depth_file)) {
            std::cerr << "[WARN] Bad association line, skip: " << line << std::endl;
            continue;
        }
        files.rgb_timestamps.push_back(rgb_timestamp);
        files.rgb_files.push_back((dataset_path / rgb_file).string());
        files.depth_files.push_back((dataset_path / depth_file).string());
    }

    while (std::getline(masks, line)) {
        std::istringstream row(line);
        row >> std::ws;
        if (row.eof() || row.peek() == '#') {
            continue;
        }
        double timestamp = 0.0;
        std::string mask_file;
        if (!(row >> timestamp >> mask_file)) {
            std::cerr << "[WARN] Bad mask line, skip: " << line << std::endl;
            continue;
        }
        files.mask_files.push_back((dataset_path / mask_file).string());
    }

    const std::string depthvis_dir = (dataset_path / "depth_vis").string() + "/";
    resetDepthVisDirIfCountMismatch(depthvis_dir, files.rgb_files.size(), files.depthvis_files);
    loadDepthVisFiles(depthvis_dir, files.depthvis_files);
    generateDepthVisIfNeeded(files.depth_files, depthvis_dir, files.depthvis_files);

    frame_count = files.rgb_files.size();
    if (frame_count == 0) {
        std::cerr << "No images found!" << std::endl;
        return false;
    }
    if (frame_count != files.depth_files.size() ||
        frame_count != files.depthvis_files.size() ||
        frame_count != files.mask_files.size()) {
        std::cerr << "[ERROR] File count mismatch in dataset " << dataset << std::endl;
        return false;
    }
    return true;
}

ProcessStatus processFrame(const std::string& dataset_root_path,
                           const std::string& dataset,
                           const DatasetFiles& files,
                           size_t index,
                           size_t total,
                           FrameTiming& timing) {
    cv::Mat rgb, depth, depth_vis, mask;
    timing.load_images_ms = measureMs([&] {
        rgb = cv::imread(files.rgb_files[index], cv::IMREAD_UNCHANGED);
        depth = cv::imread(files.depth_files[index], cv::IMREAD_UNCHANGED);
        depth_vis = cv::imread(files.depthvis_files[index], cv::IMREAD_UNCHANGED);
        mask = cv::imread(files.mask_files[index], cv::IMREAD_UNCHANGED);
    });
    if (rgb.empty() || depth.empty() || mask.empty()) {
        std::cerr << "Failed to load image at index " << index << std::endl;
        return ProcessStatus::kSkipFrame;
    }

    const GlassDepthResult result =
        glass_depth::estimateGlassDepth(depth, mask, kCamera, kEstimatorOptions);
    timing.build_winframe_mask_ms = result.timing.build_masks_ms;
    timing.extract_winframe_depth_ms = result.timing.extract_depth_ms;
    timing.ransac_filter_ms = result.timing.filter_and_merge_ms;
    timing.glass_fit_ms = result.timing.refit_ms;
    timing.fuse_depth_ms = result.timing.fuse_ms;

    std::cout << "[PLANE_GROUP] windows=" << result.windows.size()
              << " groups=" << result.groups.size() << std::endl;
    for (size_t i = 0; i < result.groups.size(); ++i) {
        std::cout << "  group " << i << ":";
        for (const int member : result.groups[i].member_indices) {
            std::cout << " " << member;
        }
        std::cout << std::endl;
    }

    bool save_ok = true;
    if (kEnableWrite) {
        timing.save_outputs_ms = measureMs([&] {
            save_ok = saveFrameOutputs(dataset_root_path, dataset,
                                       fileNameOnly(files.rgb_files[index]), result, index, total);
        });
    }
    if (!save_ok) {
        return ProcessStatus::kFatal;
    }
    timing.show_frame_views_ms = measureMs([&] {
        glass_depth::showFrameViews(rgb, depth, depth_vis, mask, result);
    });
    return ProcessStatus::kOk;
}

NavigationResult waitForNavigation(bool& is_playing) {
    NavigationResult nav;

    while (true) {
        const int delay = is_playing ? kPlayDelayMs : 0;

        int key = -1;
        nav.wait_ms += measureMs([&] {
            key = cv::waitKey(delay);
        });

        if (key < 0) {
            if (is_playing) {
                nav.step = 1;
                return nav;
            }
            continue;
        }

        key &= 0xFF;

        if (key == 'q' || key == 'Q' || key == 27) {
            nav.quit = true;
            return nav;
        }

        if (key == 'k' || key == 'K') {
            is_playing = !is_playing;
            std::cout << "[PLAYBACK] " << (is_playing ? "playing" : "paused") << std::endl;
            if (is_playing) {
                nav.step = 1;
                return nav;
            }
            continue;
        }

        if (key == 'n' || key == 'N') {
            is_playing = false;
            nav.step = 1;
            return nav;
        }

        if (key == 'p' || key == 'P') {
            is_playing = false;
            nav.step = -1;
            return nav;
        }

        if (is_playing) {
            nav.step = 1;
            return nav;
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    RuntimeOptions options;
    if (!parseRuntimeOptions(argc, argv, options)) {
        printUsage(argv[0]);
        return -1;
    }

    if (options.show_help) {
        printUsage(argv[0]);
        return 0;
    }

    double start_timestamp = 0.0;
    const bool has_start_timestamp = !options.start_timestamp.empty();
    if (has_start_timestamp &&
        !parseStartTimestampValue(options.start_timestamp, start_timestamp)) {
        std::cerr << "[ERROR] Invalid start timestamp: " << options.start_timestamp << std::endl;
        return -1;
    }

    // 数据集根目录与待处理数据集列表（按顺序处理）。
    const std::string dataset_root_path = "/media/wzq/c02ce62b-e1fc-4903-8cf8-118ced742b2b/FAST_LIVO2_DATASET/self/DATASET/";
    const std::vector<std::string> datasets = {"day1_sports_room_in_1"};
    glass_depth::createViewerWindows();

    std::cout << "[KEY] p: previous frame, n: next frame, k: play/pause, q(or ESC): quit" << std::endl;
    std::cout << "[WRITE] " << (kEnableWrite ? "enabled" : "disabled") << std::endl;
    std::cout << "[PARALLEL_RANSAC] " << (kEstimatorOptions.parallel_ransac ? "enabled" : "disabled")
              << std::endl;
    if (has_start_timestamp) {
        std::cout << "[START_TIMESTAMP] " << options.start_timestamp << std::endl;
    }

    TimingSummary global_summary;
    bool quit_all = false;

    for (const auto& dataset : datasets) {
        std::cout << "==============start processing dataset: " << dataset
                  << "====================" << std::endl;

        DatasetFiles files;
        size_t frame_count = 0;
        if (!loadDatasetFiles(dataset_root_path, dataset, files, frame_count)) {
            return -1;
        }

        TimingSummary dataset_summary;

        bool is_playing = true;
        size_t frame_index = has_start_timestamp ? findStartFrameIndex(files, start_timestamp) : 0;
        if (has_start_timestamp) {
            if (frame_index >= frame_count) {
                std::cout << "[START] No frame in dataset " << dataset
                          << " has timestamp >= " << options.start_timestamp
                          << ", skip dataset." << std::endl;
                printTimingSummary(dataset, dataset_summary);
                continue;
            }

            std::cout << "[START] dataset " << dataset << " starts at frame "
                      << (frame_index + 1) << "/" << frame_count
                      << ", timestamp " << timestampTextAt(files, frame_index) << std::endl;
        }

        while (frame_index < frame_count) {
            FrameTiming timing;
            const ProcessStatus status = processFrame(
                dataset_root_path, dataset, files, frame_index, frame_count, timing);

            if (status == ProcessStatus::kFatal) {
                return -1;
            }

            if (status == ProcessStatus::kSkipFrame) {
                std::cerr << "[WARN] Skip frame " << (frame_index + 1) << std::endl;
                ++frame_index;
                continue;
            }

            NavigationResult nav = waitForNavigation(is_playing);
            timing.wait_key_ms = nav.wait_ms;

            printFrameTiming(frame_index, frame_count, timing);
            addTiming(dataset_summary, timing);
            addTiming(global_summary, timing);

            if (nav.quit) {
                quit_all = true;
                break;
            }

            if (nav.step < 0) {
                if (frame_index == 0) {
                    std::cout << "[NAV] Already at first frame." << std::endl;
                } else {
                    --frame_index;
                }
                continue;
            }

            if (nav.step > 0) {
                if (frame_index + 1 >= frame_count) {
                    if (is_playing) {
                        is_playing = false;
                        std::cout << "[PLAYBACK] Reached last frame, paused." << std::endl;
                    }
                    break;
                }
                ++frame_index;
            }
        }

        printTimingSummary(dataset, dataset_summary);

        if (quit_all) {
            break;
        }
    }

    printTimingSummary("ALL_DATASETS", global_summary);
    return 0;
}
