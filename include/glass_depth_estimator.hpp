#pragma once

#include <opencv2/core.hpp>

#include <vector>

namespace glass_depth {

struct CameraIntrinsics {
    float fx = 390.38f;
    float fy = 390.38f;
    float cx = 324.15f;
    float cy = 243.98f;
};

// 相机坐标系下 ax + by + cz + d = 0，坐标和 d 的单位为米。
struct PlaneModel {
    float a = 0.0f;
    float b = 0.0f;
    float c = 0.0f;
    float d = 0.0f;
};

struct EstimatorOptions {
    int glass_mask_threshold = 150;
    int frame_expand_radius_px = 30;
    int ransac_iterations = 80;
    float ransac_distance_threshold_m = 0.1f;
    float min_observation_inlier_ratio = 0.3f;
    float min_group_glass_ratio = 0.25f;
    float min_plane_normal_dot = 0.99f;
    float max_plane_depth_difference_m = 0.15f;
    int support_band_px = 8;
    int min_support_pixels = 30;
    float min_support_span_ratio = 0.25f;
    int image_border_margin_px = 2;
    int min_observation_supported_sides = 1;
    float long_frame_min_span_ratio = 0.75f;
    bool parallel_ransac = true;
};

// 每个轮廓对应一块玻璃；深度以毫米保存，拟合时再转换成米。
struct WindowObservation {
    cv::Mat winframe_mask_raw;              // CV_8U
    cv::Mat glass_mask;                     // CV_8U
    cv::Mat winframe_depth_mm;              // CV_16U
    cv::Mat winframe_mask_filtered;         // CV_8U
    cv::Mat winframe_depth_filtered_mm;     // CV_32F
    PlaneModel plane;
    cv::Point2f center{0.0f, 0.0f};
    bool has_plane = false;
};

struct MergedPlaneGroup {
    std::vector<int> member_indices;
    cv::Mat winframe_mask_merged;           // CV_8U
    cv::Mat glass_mask;                     // CV_8U
    cv::Mat winframe_depth_filtered_mm;     // CV_32F
    int supported_frame_sides = 0;
    int supported_frame_side_mask = 0;
};

struct PlaneGroupFitResult {
    std::vector<int> member_indices;
    cv::Mat winframe_mask_refit;            // CV_8U
    cv::Mat glass_mask;                     // CV_8U
    cv::Mat winframe_depth_refit_mm;        // CV_32F
    cv::Mat glass_depth_filled_mm;          // CV_16U
    PlaneModel plane;
    bool has_plane = false;
};

struct EstimationTiming {
    double build_masks_ms = 0.0;
    double extract_depth_ms = 0.0;
    double filter_and_merge_ms = 0.0;
    double refit_ms = 0.0;
    double fuse_ms = 0.0;
};

struct GlassDepthResult {
    cv::Mat depth_mm;                       // CV_16U，原始深度与成功拟合的玻璃深度融合
    cv::Mat contours_vis;
    std::vector<WindowObservation> windows;
    std::vector<MergedPlaneGroup> groups;
    std::vector<PlaneGroupFitResult> fitted_groups;
    EstimationTiming timing;
};

// depth_mm: CV_16U 毫米深度；glass_mask: 同尺寸的 CV_8U。输
GlassDepthResult estimateGlassDepth(const cv::Mat& depth_mm,
                                   const cv::Mat& glass_mask,
                                   const CameraIntrinsics& camera = CameraIntrinsics{},
                                   const EstimatorOptions& options = EstimatorOptions{});


cv::Mat buildValidDepthMask(const cv::Mat& depth, const cv::Mat& limit_mask = cv::Mat());
PlaneModel canonicalizePlane(PlaneModel plane);
float planeDepthAt(const PlaneModel& plane, float x, float y, const CameraIntrinsics& camera);
cv::Point3f backProjectPixelToCamera(float x, float y, float z, const CameraIntrinsics& camera);
cv::Mat fillMaskDepthFromPlane(const cv::Mat& mask,
                               const PlaneModel& plane,
                               const CameraIntrinsics& camera);
PlaneModel fitPlaneRansac(const std::vector<cv::Point3f>& points,
                          int iterations,
                          float distance_threshold_m,
                          bool parallel = true);
void buildWindowMasks(const cv::Mat& mask,
                      int glass_threshold,
                      int expand_radius_px,
                      std::vector<cv::Mat>& winframe_masks,
                      std::vector<cv::Mat>& glass_masks,
                      cv::Mat& contours_vis);

}  // namespace glass_depth
