#include "glass_depth_viewer.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

namespace glass_depth {
namespace {

constexpr double kDepthVisScale = 0.03;

struct MouseState {
    cv::Point pos{0, 0};
    bool has_mouse = false;
};

MouseState g_mouse_state;

struct WindowSpec {
    const char* name;
    int x;
    int y;
};

const std::array<WindowSpec, 19> kWindowSpecs = {{
    {"RGB Viewer", 1400, 100},
    {"Depth Viewer", 100, 100},
    {"depth_fitted Viewer", 750, 100},
    {"depth_vis Viewer", 100, 650},
    {"depth_fit_vis Viewer", 750, 650},
    {"mask Viewer", 1400, 650},
    {"contours Viewer", 750, 650},
    {"winframe_mask Viewer", 100, 100},
    {"original_winframe_depth_one_image_vis Viewer", 1400, 650},
    {"filled_winframe_depth_one_image_vis Viewer", 1400, 950},
    {"original_winframe_depth_vis Viewer", 100, 650},
    {"winframe_depth_vis Viewer", 750, 100},
    {"winframe_depth Viewer", 750, 100},
    {"first_ransac_glass_blocks Viewer", 1400, 100},
    {"first_ransac_winframe_depth_vis Viewer", 750, 650},
    {"clustered_winframe_depth_one_image_vis Viewer", 750, 950},
    {"winframe_depth_fit_ransac_display Viewer", 100, 650},
    {"glass_depth_fitted_vis_display Viewer", 100, 650},
    {"glass_depth_final_vis_display Viewer", 750, 650},
}};

void onMouse(int event, int x, int y, int, void*) {
    if (event == cv::EVENT_MOUSEMOVE) {
        g_mouse_state.pos = cv::Point(x, y);
        g_mouse_state.has_mouse = true;
    }
}

std::string pixelText(const cv::Mat& frame, const cv::Point& p) {
    if (frame.channels() == 3) {
        const cv::Vec3b color = frame.at<cv::Vec3b>(p);
        const int b = color[0];
        const int g = color[1];
        const int r = color[2];
        return "R: " + std::to_string(r) + " G: " + std::to_string(g) + " B: " + std::to_string(b);
    }

    if (frame.channels() != 1) {
        return "";
    }

    if (frame.type() == CV_8UC1) {
        const auto value = frame.at<uint8_t>(p);
        return "mask_value: " + std::to_string(value);
    }

    if (frame.type() == CV_16UC1) {
        const auto value = frame.at<uint16_t>(p);
        const float depth_m = value * 0.001f;
        return "Depth: " + std::to_string(depth_m);
    }

    if (frame.type() == CV_32FC1) {
        const float value = frame.at<float>(p);
        return "value: " + std::to_string(value);
    }

    return "";
}

// 在显示图上叠加鼠标指针对应的像素信息。
void drawMouseInfo(cv::Mat& display, const cv::Mat& sample) {
    if (!g_mouse_state.has_mouse) {
        return;
    }

    const cv::Point p = g_mouse_state.pos;
    if (p.x < 0 || p.x >= sample.cols || p.y < 0 || p.y >= sample.rows) {
        return;
    }

    const std::string text = pixelText(sample, p);
    if (text.empty()) {
        return;
    }

    std::cout << "\r" << text << std::flush;

    constexpr int kRadius = 5;
    cv::circle(display, p, kRadius, cv::Scalar(255, 255, 255), -1);
    cv::circle(display, p, kRadius, cv::Scalar(0, 0, 0), 2);
    cv::putText(display,
                text,
                cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX,
                0.5,
                cv::Scalar(0, 255, 0),
                2);
}

// 通用窗口显示入口（统一叠加像素文字）。
void showWindow(const std::string& name, cv::Mat display, const cv::Mat& sample) {
    drawMouseInfo(display, sample);
    cv::imshow(name, display);
}

cv::Mat concatHorizontal(const std::vector<cv::Mat>& imgs)
{
    if (imgs.empty()) {
        return cv::Mat::zeros(1, 1, CV_8U);
    }

    constexpr int kSeparatorWidth = 2;
    cv::Mat result = imgs[0].clone();
    for (size_t i = 1; i < imgs.size(); ++i)
    {
        cv::Mat separator(result.rows, kSeparatorWidth, result.type(), cv::Scalar::all(255));
        cv::hconcat(result, separator, result);
        cv::hconcat(result, imgs[i], result);
    }
    return result;
}

cv::Mat mergeMasks(const std::vector<cv::Mat>& masks) {
    if (masks.empty()) {
        return cv::Mat::zeros(1, 1, CV_8U);
    }

    cv::Mat merged = cv::Mat::zeros(masks.front().size(), masks.front().type());
    for (const auto& mask : masks) {
        if (mask.empty()) {
            continue;
        }
        CV_Assert(mask.size() == merged.size() && mask.type() == merged.type());
        cv::bitwise_or(merged, mask, merged);
    }
    return merged;
}

cv::Mat extractMaskedDepth(const cv::Mat& depth, const cv::Mat& mask) {
    if (depth.empty()) {
        return cv::Mat::zeros(1, 1, CV_16U);
    }

    cv::Mat masked_depth = cv::Mat::zeros(depth.size(), depth.type());
    if (mask.empty()) {
        return masked_depth;
    }

    CV_Assert(mask.size() == depth.size() && mask.type() == CV_8U);
    depth.copyTo(masked_depth, mask);
    return masked_depth;
}

cv::Mat mergeDepths(const std::vector<cv::Mat>& depths) {
    if (depths.empty()) {
        return cv::Mat::zeros(1, 1, CV_32F);
    }

    cv::Mat merged = cv::Mat::zeros(depths.front().size(), depths.front().type());
    for (const auto& depth : depths) {
        if (depth.empty()) {
            continue;
        }
        CV_Assert(depth.size() == merged.size() && depth.type() == merged.type());

        cv::Mat valid_mask;
        if (depth.type() == CV_32F) {
            cv::compare(depth, 0.0f, valid_mask, cv::CMP_GT);
        } else if (depth.type() == CV_16U) {
            cv::compare(depth, 0, valid_mask, cv::CMP_GT);
        } else {
            CV_Assert(false && "Unsupported depth type.");
        }

        depth.copyTo(merged, valid_mask);
    }

    return merged;
}

cv::Mat normalizeDepthToBgr(const cv::Mat& depth, double min_val, double max_val) {
    cv::Mat depth_8u;
    const double range = max_val - min_val;
    if (std::abs(range) < std::numeric_limits<double>::epsilon()) {
        depth_8u = cv::Mat::zeros(depth.size(), CV_8U);
    } else {
        depth.convertTo(depth_8u, CV_8U, 255.0 / range, -min_val * 255.0 / range);
    }

    cv::Mat depth_bgr;
    cv::cvtColor(depth_8u, depth_bgr, cv::COLOR_GRAY2BGR);
    return depth_bgr;
}

}  // namespace

cv::Mat makeJetDepthVis(const cv::Mat& depth) {
    if (depth.empty()) {
        return cv::Mat::zeros(1, 1, CV_8UC3);
    }
    cv::Mat depth_8u;
    cv::Mat depth_vis;
    depth.convertTo(depth_8u, CV_8U, kDepthVisScale);
    cv::applyColorMap(depth_8u, depth_vis, cv::COLORMAP_JET);
    return depth_vis;
}

cv::Mat makeJetDepthVis(const std::vector<cv::Mat>& depths) {
    std::vector<cv::Mat> images;
    images.reserve(depths.size());
    for (const auto& depth : depths) {
        images.push_back(makeJetDepthVis(depth));
    }
    return images.empty() ? cv::Mat::zeros(1, 1, CV_8UC3) : concatHorizontal(images);
}

void createViewerWindows() {
    for (const auto& spec : kWindowSpecs) {
        cv::namedWindow(spec.name, cv::WINDOW_AUTOSIZE);
        cv::setMouseCallback(spec.name, onMouse);
        cv::moveWindow(spec.name, spec.x, spec.y);
    }
}

void showFrameViews(const cv::Mat& rgb,
                    const cv::Mat& depth,
                    const cv::Mat& depth_vis,
                    const cv::Mat& mask,
                    const GlassDepthResult& result) {
    const cv::Mat& depth_fitted = depth;
    const cv::Mat depth_fit_vis = makeJetDepthVis(depth);
    const cv::Mat& contours_vis = result.contours_vis;
    std::vector<cv::Mat> winframe_masks;
    std::vector<cv::Mat> original_winframe_depths;
    std::vector<cv::Mat> first_ransac_glass_masks;
    std::vector<cv::Mat> first_ransac_winframe_depths;
    for (const auto& window : result.windows) {
        winframe_masks.push_back(window.winframe_mask_raw);
        original_winframe_depths.push_back(window.winframe_depth_mm);
        const bool accepted = window.has_plane && cv::countNonZero(window.winframe_mask_filtered) > 0;
        first_ransac_glass_masks.push_back(
            accepted ? window.glass_mask : cv::Mat::zeros(mask.size(), CV_8U));
        first_ransac_winframe_depths.push_back(
            accepted ? window.winframe_depth_filtered_mm : cv::Mat::zeros(mask.size(), CV_32F));
    }
    const auto& precluster_winframe_depths = original_winframe_depths;
    const cv::Mat precluster_winframe_depth_vis = makeJetDepthVis(precluster_winframe_depths);

    std::vector<cv::Mat> clustered_depths;
    for (const auto& group : result.groups) {
        clustered_depths.push_back(group.winframe_depth_filtered_mm);
    }
    const cv::Mat clustered_winframe_depth = mergeDepths(clustered_depths);

    std::vector<cv::Mat> refit_depths;
    std::vector<cv::Mat> glass_depths;
    for (const auto& group : result.fitted_groups) {
        refit_depths.push_back(group.winframe_depth_refit_mm);
        if (group.has_plane) {
            glass_depths.push_back(group.glass_depth_filled_mm);
        }
    }
    const cv::Mat winframe_depth_fit_ransac_vis = makeJetDepthVis(refit_depths);
    const cv::Mat glass_depth_fitted_vis = makeJetDepthVis(glass_depths);
    const cv::Mat glass_depth_final_vis = makeJetDepthVis(result.depth_mm);

    showWindow("RGB Viewer", rgb.clone(), rgb);

    cv::Mat mask_display;
    cv::cvtColor(mask, mask_display, cv::COLOR_GRAY2BGR);
    showWindow("mask Viewer", mask_display, mask);

    double min_val = 0.0;
    double max_val = 0.0;
    cv::minMaxLoc(depth, &min_val, &max_val);

    showWindow("Depth Viewer", normalizeDepthToBgr(depth, min_val, max_val), depth);
    showWindow("depth_fitted Viewer",
               normalizeDepthToBgr(depth_fitted, min_val, max_val),
               depth_fitted);

    if (!depth_vis.empty()) {
        showWindow("depth_vis Viewer", depth_vis.clone(), depth_vis);
    }

    showWindow("depth_fit_vis Viewer", depth_fit_vis.clone(), depth_fit_vis);
    showWindow("contours Viewer", contours_vis.clone(), contours_vis);
    const cv::Mat winframe_mask_merged = winframe_masks.empty()
                                             ? cv::Mat::zeros(depth.size(), CV_8U)
                                             : mergeMasks(winframe_masks);
    showWindow("winframe_mask Viewer", winframe_mask_merged.clone(), winframe_mask_merged);

    const cv::Mat original_winframe_depth_merged =
        extractMaskedDepth(depth, winframe_mask_merged);
    showWindow("original_winframe_depth_one_image_vis Viewer",
               makeJetDepthVis(original_winframe_depth_merged),
               original_winframe_depth_merged);

    const cv::Mat filled_winframe_depth_merged =
        extractMaskedDepth(depth_fitted, winframe_mask_merged);
    showWindow("filled_winframe_depth_one_image_vis Viewer",
               makeJetDepthVis(filled_winframe_depth_merged),
               filled_winframe_depth_merged);

    const cv::Mat original_winframe_depth_blocks = concatHorizontal(original_winframe_depths);
    showWindow("original_winframe_depth_vis Viewer",
               makeJetDepthVis(original_winframe_depths),
               original_winframe_depth_blocks);

    const cv::Mat precluster_winframe_depth_blocks = concatHorizontal(precluster_winframe_depths);
    showWindow("winframe_depth_vis Viewer",
               precluster_winframe_depth_vis.clone(),
               precluster_winframe_depth_blocks);

    const cv::Mat first_ransac_glass_blocks = concatHorizontal(first_ransac_glass_masks);
    showWindow("first_ransac_glass_blocks Viewer",
               first_ransac_glass_blocks.clone(),
               first_ransac_glass_blocks);

    const cv::Mat first_ransac_winframe_depth_blocks = concatHorizontal(first_ransac_winframe_depths);
    showWindow("first_ransac_winframe_depth_vis Viewer",
               makeJetDepthVis(first_ransac_winframe_depths),
               first_ransac_winframe_depth_blocks);

    showWindow("clustered_winframe_depth_one_image_vis Viewer",
               makeJetDepthVis(clustered_winframe_depth),
               clustered_winframe_depth);

    showWindow("glass_depth_fitted_vis_display Viewer",
               glass_depth_fitted_vis.clone(),
               glass_depth_fitted_vis);
    showWindow("winframe_depth_fit_ransac_display Viewer",
               winframe_depth_fit_ransac_vis.clone(),
               winframe_depth_fit_ransac_vis);
    showWindow("glass_depth_final_vis_display Viewer",
               glass_depth_final_vis.clone(),
               glass_depth_final_vis);
}

}  // namespace glass_depth
