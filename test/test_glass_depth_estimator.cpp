#include "glass_depth_estimator.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

#include <opencv2/imgproc.hpp>

namespace {

using glass_depth::estimateGlassDepth;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

cv::Mat singleWindowMask() {
    cv::Mat mask = cv::Mat::zeros(240, 320, CV_8U);
    mask(cv::Rect(70, 55, 160, 120)).setTo(255);
    return mask;
}

void testNoUsableGlass() {
    const cv::Mat depth(240, 320, CV_16U, cv::Scalar(2400));
    const cv::Mat empty_mask = cv::Mat::zeros(depth.size(), CV_8U);
    auto result = estimateGlassDepth(depth, empty_mask);
    require(result.windows.empty() && result.groups.empty(), "empty mask produced a plane");
    require(cv::norm(depth, result.depth_mm, cv::NORM_INF) == 0, "empty mask changed depth");
    result.depth_mm.setTo(0);
    require(depth.at<uint16_t>(0, 0) == 2400, "result aliases the input depth");

    const cv::Mat zero_depth = cv::Mat::zeros(depth.size(), CV_16U);
    result = estimateGlassDepth(zero_depth, singleWindowMask());
    require(result.groups.empty(), "missing frame depth produced a plane");
    require(cv::countNonZero(result.depth_mm) == 0, "missing depth produced a fill");
}

void testFlatPlaneWithOutliers() {
    const cv::Mat mask = singleWindowMask();
    cv::Mat depth(mask.size(), CV_16U, cv::Scalar(2400));
    depth.setTo(0, mask);
    for (int y = 0; y < depth.rows; ++y) {
        for (int x = 0; x < depth.cols; ++x) {
            if (!mask.at<uchar>(y, x) && (x * 7 + y * 11) % 13 == 0) {
                depth.at<uint16_t>(y, x) = 6000;
            }
        }
    }
    const cv::Mat input = depth.clone();
    const auto result = estimateGlassDepth(depth, mask);
    require(result.fitted_groups.size() == 1 && result.fitted_groups[0].has_plane,
            "flat window was not fitted");
    cv::Mat wrong_depth;
    cv::compare(result.depth_mm, 2400, wrong_depth, cv::CMP_NE);
    cv::bitwise_and(wrong_depth, mask, wrong_depth);
    require(cv::countNonZero(wrong_depth) == 0, "flat glass depth differs from 2400 mm");
    cv::Mat outside;
    cv::bitwise_not(mask, outside);
    cv::Mat changed;
    cv::compare(result.depth_mm, input, changed, cv::CMP_NE);
    cv::bitwise_and(changed, outside, changed);
    require(cv::countNonZero(changed) == 0, "fusion changed pixels outside glass");
    require(cv::norm(depth, input, cv::NORM_INF) == 0, "estimation modified the input");

    glass_depth::EstimatorOptions serial_options;
    serial_options.parallel_ransac = false;
    const auto serial_result = estimateGlassDepth(depth, mask, {}, serial_options);
    require(cv::norm(serial_result.depth_mm, result.depth_mm, cv::NORM_INF) == 0,
            "serial RANSAC did not recover the flat plane");
}

void testPlaneGrouping() {
    cv::Mat mask = cv::Mat::zeros(240, 320, CV_8U);
    mask(cv::Rect(45, 55, 80, 120)).setTo(255);
    mask(cv::Rect(195, 55, 80, 120)).setTo(255);
    cv::Mat depth(mask.size(), CV_16U, cv::Scalar(2400));
    auto result = estimateGlassDepth(depth, mask);
    require(result.windows.size() == 2 && result.groups.size() == 1,
            "coplanar windows did not merge");
    require(result.groups[0].member_indices.size() == 2, "merged group lost a window");

    depth(cv::Rect(160, 0, 160, 240)).setTo(4100);
    depth.setTo(0, mask);
    result = estimateGlassDepth(depth, mask);
    require(result.groups.size() == 2 && result.fitted_groups.size() == 2,
            "separate planes were merged");
    require(result.depth_mm.at<uint16_t>(100, 80) == 2400 &&
            result.depth_mm.at<uint16_t>(100, 230) == 4100,
            "separate planes filled incorrect depths");
}

void testInsufficientFrameDirections() {
    const cv::Mat mask = singleWindowMask();
    cv::Mat depth = cv::Mat::zeros(mask.size(), CV_16U);
    depth(cv::Rect(62, 80, 8, 70)).setTo(2400);
    glass_depth::EstimatorOptions options;
    options.min_observation_inlier_ratio = 0.01f;
    const auto result = estimateGlassDepth(depth, mask, {}, options);
    require(result.windows.size() == 1 && result.windows[0].has_plane,
            "single side did not reach group validation");
    require(result.groups.empty(), "one frame direction passed group validation");
    require(cv::norm(depth, result.depth_mm, cv::NORM_INF) == 0,
            "rejected group modified depth");
}

void testTiltedPlaneAndCamera() {
    const glass_depth::CameraIntrinsics camera{280.0f, 290.0f, 160.0f, 120.0f};
    const cv::Mat mask = singleWindowMask();
    cv::Mat expected(mask.size(), CV_16U);
    for (int y = 0; y < expected.rows; ++y) {
        for (int x = 0; x < expected.cols; ++x) {
            const float inverse_depth = 1.0f + 0.3f * (x - camera.cx) / camera.fx +
                                        0.1f * (y - camera.cy) / camera.fy;
            expected.at<uint16_t>(y, x) = static_cast<uint16_t>(std::lround(2500.0f / inverse_depth));
        }
    }
    cv::Mat depth = expected.clone();
    depth.setTo(0, mask);
    const auto result = estimateGlassDepth(depth, mask, camera);
    require(result.fitted_groups.size() == 1 && result.fitted_groups[0].has_plane,
            "tilted plane was not fitted");
    require(cv::norm(expected, result.depth_mm, cv::NORM_INF) <= 5.0,
            "tilted plane fill error exceeds 5 mm");

    const auto point = glass_depth::backProjectPixelToCamera(300, 265, 2.0f, camera);
    require(std::abs(point.x - 1.0f) < 1e-6f && std::abs(point.y - 1.0f) < 1e-6f,
            "back projection ignored the supplied camera");
    const glass_depth::PlaneModel plane{0.3f, 0.1f, 1.0f, -2.5f};
    require(std::abs(glass_depth::planeDepthAt(plane, 300, 265, camera) - 2.5f / 1.2f) < 1e-6f,
            "ray-plane intersection ignored the supplied camera");
}

void testInputValidation() {
    const cv::Mat depth(240, 320, CV_16U, cv::Scalar(2400));
    const cv::Mat mask = singleWindowMask();
    int rejected = 0;
    try { estimateGlassDepth(cv::Mat(), mask); }
    catch (const cv::Exception&) { ++rejected; }
    try { estimateGlassDepth(cv::Mat::zeros(depth.size(), CV_32F), mask); }
    catch (const cv::Exception&) { ++rejected; }
    try { estimateGlassDepth(depth, cv::Mat::zeros(1, 1, CV_8U)); }
    catch (const cv::Exception&) { ++rejected; }
    try { estimateGlassDepth(depth, mask, {0.0f, 1.0f, 0.0f, 0.0f}); }
    catch (const cv::Exception&) { ++rejected; }
    require(rejected == 4, "invalid depth, mask, or camera was accepted");
}

}  // namespace

int main() {
    try {
        testNoUsableGlass();
        testFlatPlaneWithOutliers();
        testPlaneGrouping();
        testInsufficientFrameDirections();
        testTiltedPlaneAndCamera();
        testInputValidation();
        std::cout << "Glass depth estimator: 6 tests passed.\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
