#include "glass_depth_estimator.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <utility>

#include <opencv2/imgproc.hpp>

namespace glass_depth {
namespace {

constexpr double kDepthScaleMm = 1000.0;

struct BlockFilterResult {
    cv::Mat depth_filtered_m;
    cv::Mat winframe_mask;
    PlaneModel plane{0, 0, 0, 0};
    bool has_plane = false;
};

struct UnionFind {
    explicit UnionFind(int n) : parent(n) {
        std::iota(parent.begin(), parent.end(), 0);
    }

    int find(int x) {
        if (parent[x] == x) {
            return x;
        }
        parent[x] = find(parent[x]);
        return parent[x];
    }

    void unite(int a, int b) {
        a = find(a);
        b = find(b);
        if (a != b) {
            parent[b] = a;
        }
    }

    std::vector<std::vector<int>> collectGroups(const std::vector<int>& active_indices) {
        std::vector<std::vector<int>> member_index_groups;
        std::vector<int> root_to_group(parent.size(), -1);

        for (const int idx : active_indices) {
            const int root = find(idx);
            int& group_index = root_to_group[root];

            if (group_index < 0) {
                group_index = static_cast<int>(member_index_groups.size());
                member_index_groups.emplace_back();
            }
            member_index_groups[group_index].push_back(idx);
        }

        return member_index_groups;
    }

    std::vector<int> parent;
};

template <typename Func>
double measureMs(Func&& func) {
    const auto t0 = std::chrono::steady_clock::now();
    func();
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

int deterministicSampleIndex(int iter, uint32_t salt, int size) {
    uint64_t x = static_cast<uint64_t>(iter + 1);
    x ^= (static_cast<uint64_t>(salt) << 32);
    x ^= static_cast<uint64_t>(size) * 0x9E3779B97F4A7C15ULL;
    x ^= (x >> 30);
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= (x >> 27);
    x *= 0x94D049BB133111EBULL;
    x ^= (x >> 31);
    return static_cast<int>(x % static_cast<uint64_t>(size));
}

bool planeFromSamples(const cv::Point3f& p1,
                      const cv::Point3f& p2,
                      const cv::Point3f& p3,
                      PlaneModel& plane) {
    const cv::Vec3f v1 = p2 - p1;
    const cv::Vec3f v2 = p3 - p1;
    cv::Vec3f normal = v1.cross(v2);
    if (cv::norm(normal) < 1e-6) {
        return false;
    }
    normal = cv::normalize(normal);
    const float d = -normal.dot(cv::Vec3f(p1));
    plane = PlaneModel{normal[0], normal[1], normal[2], d};
    return true;
}

int countPlaneInliers(const std::vector<cv::Point3f>& points,
                      const PlaneModel& plane,
                      float threshold_m) {
    int count = 0;
    for (const auto& point : points) {
        const float distance = std::fabs(plane.a * point.x + plane.b * point.y +
                                         plane.c * point.z + plane.d);
        if (distance < threshold_m) {
            ++count;
        }
    }
    return count;
}

}  // namespace

cv::Mat buildValidDepthMask(const cv::Mat& depth, const cv::Mat& limit_mask) {
    CV_Assert(limit_mask.empty() || (limit_mask.type() == CV_8U && limit_mask.size() == depth.size()));

    cv::Mat valid_mask = cv::Mat::zeros(depth.size(), CV_8U);
    for (int y = 0; y < depth.rows; ++y) {
        for (int x = 0; x < depth.cols; ++x) {
            if (!limit_mask.empty() && limit_mask.at<uchar>(y, x) == 0) {
                continue;
            }

            bool valid = false;
            if (depth.type() == CV_32F) {
                const float z = depth.at<float>(y, x);
                valid = z > 0.0f && std::isfinite(z);
            } else if (depth.type() == CV_16U) {
                valid = depth.at<uint16_t>(y, x) > 0;
            }

            if (valid) {
                valid_mask.at<uchar>(y, x) = 255;
            }
        }
    }
    return valid_mask;
}

PlaneModel canonicalizePlane(PlaneModel plane) {
    if (plane.c > 0.0f ||
        (std::abs(plane.c) < 1e-6f && plane.b > 0.0f) ||
        (std::abs(plane.c) < 1e-6f && std::abs(plane.b) < 1e-6f && plane.a > 0.0f)) {
        plane.a = -plane.a;
        plane.b = -plane.b;
        plane.c = -plane.c;
        plane.d = -plane.d;
    }
    return plane;
}

float planeDepthAt(const PlaneModel& plane, float x, float y, const CameraIntrinsics& camera) {
    const float ray_x = (x - camera.cx) / camera.fx;
    const float ray_y = (y - camera.cy) / camera.fy;
    const float denom = plane.a * ray_x + plane.b * ray_y + plane.c;
    if (std::abs(denom) < 1e-6f) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return -plane.d / denom;
}

cv::Point3f backProjectPixelToCamera(float x, float y, float z, const CameraIntrinsics& camera) {
    return cv::Point3f((x - camera.cx) * z / camera.fx,
                       (y - camera.cy) * z / camera.fy,
                       z);
}

cv::Mat fillMaskDepthFromPlane(const cv::Mat& mask, const PlaneModel& plane,
                               const CameraIntrinsics& camera) {
    CV_Assert(mask.type() == CV_8U);

    cv::Mat depth_filled_mm = cv::Mat::zeros(mask.size(), CV_16U);
    for (int y = 0; y < mask.rows; ++y) {
        for (int x = 0; x < mask.cols; ++x) {
            if (mask.at<uchar>(y, x) == 0) {
                continue;
            }

            const float z_m = planeDepthAt(plane, static_cast<float>(x), static_cast<float>(y), camera);
            const float z_mm = z_m * static_cast<float>(kDepthScaleMm);
            if (!std::isfinite(z_mm) || z_mm <= 0.0f ||
                z_mm > static_cast<float>(std::numeric_limits<uint16_t>::max())) {
                continue;
            }

            depth_filled_mm.at<uint16_t>(y, x) = static_cast<uint16_t>(std::lround(z_mm));
        }
    }
    return depth_filled_mm;
}

PlaneModel fitPlaneRansac(const std::vector<cv::Point3f>& pts,
                          int max_iter,
                          float thresh,
                          bool parallel) {
    const int n = static_cast<int>(pts.size());
    int best_inlier_count = -1;
    PlaneModel best_plane{0, 0, 0, 0};

    if (n < 3) {
        return best_plane;
    }

    if (!parallel) {
        std::mt19937 rng(12345);
        std::uniform_int_distribution<int> dist(0, n - 1);
        for (int iter = 0; iter < max_iter; ++iter) {
            const cv::Point3f p1 = pts[dist(rng)];
            const cv::Point3f p2 = pts[dist(rng)];
            const cv::Point3f p3 = pts[dist(rng)];

            PlaneModel plane;
            if (!planeFromSamples(p1, p2, p3, plane)) {
                continue;
            }
            const int inlier_count = countPlaneInliers(pts, plane, thresh);

            if (inlier_count > best_inlier_count) {
                best_inlier_count = inlier_count;
                best_plane = plane;
            }
        }
        return best_plane;
    }

#pragma omp parallel
    {
        int local_best_inlier_count = -1;
        PlaneModel local_best_plane{0, 0, 0, 0};

#pragma omp for schedule(static)
        for (int iter = 0; iter < max_iter; ++iter) {
            const int i1 = deterministicSampleIndex(iter, 0xA341316C, n);
            const int i2 = deterministicSampleIndex(iter, 0xC8013EA4, n);
            const int i3 = deterministicSampleIndex(iter, 0xAD90777D, n);

            const cv::Point3f p1 = pts[i1];
            const cv::Point3f p2 = pts[i2];
            const cv::Point3f p3 = pts[i3];

            PlaneModel plane;
            if (!planeFromSamples(p1, p2, p3, plane)) {
                continue;
            }
            const int inlier_count = countPlaneInliers(pts, plane, thresh);

            if (inlier_count > local_best_inlier_count) {
                local_best_inlier_count = inlier_count;
                local_best_plane = plane;
            }
        }

#pragma omp critical
        {
            if (local_best_inlier_count > best_inlier_count) {
                best_inlier_count = local_best_inlier_count;
                best_plane = local_best_plane;
            }
        }
    }

    return best_plane;
}

void buildWindowMasks(const cv::Mat& mask,
                      int glass_thresh,
                      int winframe_thresh,
                      std::vector<cv::Mat>& winframe_masks,
                      std::vector<cv::Mat>& glass_masks,
                      cv::Mat& contours_vis) {
    cv::Mat binary;
    cv::threshold(mask, binary, glass_thresh, 255, cv::THRESH_BINARY);

    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierarchy;
    cv::findContours(binary, contours, hierarchy, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);

    contours_vis = cv::Mat::zeros(mask.size(), CV_8UC3);
    for (size_t i = 0; i < contours.size(); ++i) {
        cv::drawContours(contours_vis,
                         contours,
                         static_cast<int>(i),
                         cv::Scalar(0, 255, 0),
                         2,
                         8,
                         hierarchy,
                         0);
    }

    // 轮廓外侧的非玻璃像素作为候选窗框。
    cv::Mat mask_inv;
    cv::threshold(mask, mask_inv, glass_thresh, 255, cv::THRESH_BINARY_INV);

    winframe_masks.clear();
    glass_masks.clear();

    for (size_t contour_idx = 0; contour_idx < contours.size(); ++contour_idx) {
        const auto& contour = contours[contour_idx];
        cv::Mat winframe_mask = cv::Mat::zeros(mask.size(), CV_8U);
        for (const auto& p : contour) {
            const int x = p.x;
            const int y = p.y;
            if (x < 3 || y < 3 || x >= mask.cols - 3 || y >= mask.rows - 3) {
                continue;
            }
            // 保留原来的 2r × 2r 邻域和边界裁剪方式。
            cv::Rect region(x - winframe_thresh,
                            y - winframe_thresh,
                            2 * winframe_thresh,
                            2 * winframe_thresh);
            region &= cv::Rect(0, 0, mask.cols, mask.rows);
            const cv::Mat mask_roi = mask_inv(region);
            cv::Mat frame_roi = winframe_mask(region);
            mask_roi.copyTo(frame_roi, mask_roi);
        }
        winframe_masks.push_back(winframe_mask);

        cv::Mat contour_filled = cv::Mat::zeros(mask.size(), CV_8U);
        cv::drawContours(contour_filled,
                         contours,
                         static_cast<int>(contour_idx),
                         cv::Scalar(255),
                         cv::FILLED);
        cv::Mat glass_mask;
        cv::bitwise_and(binary, contour_filled, glass_mask);
        glass_masks.push_back(glass_mask);
    }
}

namespace {

struct SideSupportStats {
    int count = 0;
    int min_pos = std::numeric_limits<int>::max();
    int max_pos = std::numeric_limits<int>::lowest();

    void add(int pos) {
        ++count;
        min_pos = std::min(min_pos, pos);
        max_pos = std::max(max_pos, pos);
    }
};

enum FrameSideBit {
    kFrameSideLeft = 1 << 0,
    kFrameSideRight = 1 << 1,
    kFrameSideTop = 1 << 2,
    kFrameSideBottom = 1 << 3,
};

constexpr int kAllFrameSideBits =
    kFrameSideLeft | kFrameSideRight | kFrameSideTop | kFrameSideBottom;

bool isSupportedSideValid(const SideSupportStats& side, int expected_len, const EstimatorOptions& options) {
    if (side.count < options.min_support_pixels || expected_len <= 0) {
        return false;
    }

    const int span = side.max_pos >= side.min_pos ? (side.max_pos - side.min_pos + 1) : 0;
    return span >= static_cast<int>(std::ceil(expected_len * options.min_support_span_ratio));
}

int countBits(int value) {
    int count = 0;
    while (value != 0) {
        count += value & 1;
        value >>= 1;
    }
    return count;
}

std::string frameSideMaskText(int mask) {
    std::string text;
    if (mask & kFrameSideLeft) {
        text += "L";
    }
    if (mask & kFrameSideRight) {
        text += "R";
    }
    if (mask & kFrameSideTop) {
        text += "T";
    }
    if (mask & kFrameSideBottom) {
        text += "B";
    }
    return text.empty() ? "-" : text;
}

int computeSupportedFrameSideMask(const cv::Mat& glass_mask,
                                  const cv::Mat& winframe_mask,
                                  const cv::Mat& depth_valid_mask,
                                  const EstimatorOptions& options) {
    CV_Assert(glass_mask.type() == CV_8U && winframe_mask.type() == CV_8U &&
              depth_valid_mask.type() == CV_8U);
    CV_Assert(glass_mask.size() == winframe_mask.size() &&
              glass_mask.size() == depth_valid_mask.size());

    if (cv::countNonZero(glass_mask) == 0) {
        return 0;
    }

    cv::Mat support;
    cv::bitwise_and(winframe_mask, depth_valid_mask, support);
    if (cv::countNonZero(support) == 0) {
        return 0;
    }

    const cv::Rect box = cv::boundingRect(glass_mask);
    const int left_x = box.x;
    const int right_x = box.x + box.width - 1;
    const int top_y = box.y;
    const int bottom_y = box.y + box.height - 1;
    const bool left_touches_image_border = left_x <= options.image_border_margin_px;
    const bool right_touches_image_border =
        right_x >= glass_mask.cols - 1 - options.image_border_margin_px;
    const bool top_touches_image_border = top_y <= options.image_border_margin_px;
    const bool bottom_touches_image_border =
        bottom_y >= glass_mask.rows - 1 - options.image_border_margin_px;

    SideSupportStats left;
    SideSupportStats right;
    SideSupportStats top;
    SideSupportStats bottom;
    std::vector<cv::Point> support_points;
    cv::findNonZero(support, support_points);
    for (const auto& p : support_points) {
        const int dist_left = std::abs(p.x - left_x);
        const int dist_right = std::abs(p.x - right_x);
        const int dist_top = std::abs(p.y - top_y);
        const int dist_bottom = std::abs(p.y - bottom_y);
        const int min_dist = std::min({dist_left, dist_right, dist_top, dist_bottom});
        if (min_dist > options.support_band_px) {
            continue;
        }

        if (min_dist == dist_left) {
            left.add(p.y);
        } else if (min_dist == dist_right) {
            right.add(p.y);
        } else if (min_dist == dist_top) {
            top.add(p.x);
        } else {
            bottom.add(p.x);
        }
    }

    int side_mask = 0;
    if (!left_touches_image_border && isSupportedSideValid(left, box.height, options)) {
        side_mask |= kFrameSideLeft;
    }
    if (!right_touches_image_border && isSupportedSideValid(right, box.height, options)) {
        side_mask |= kFrameSideRight;
    }
    if (!top_touches_image_border && isSupportedSideValid(top, box.width, options)) {
        side_mask |= kFrameSideTop;
    }
    if (!bottom_touches_image_border && isSupportedSideValid(bottom, box.width, options)) {
        side_mask |= kFrameSideBottom;
    }
    return side_mask;
}

int countSupportedFrameSides(const cv::Mat& glass_mask,
                             const cv::Mat& winframe_mask,
                             const cv::Mat& depth_valid_mask,
                             const EstimatorOptions& options) {
    return countBits(computeSupportedFrameSideMask(glass_mask, winframe_mask, depth_valid_mask, options));
}

struct GroupFrameSideSupport {
    int total_supported_frame_sides = 0;
    int covered_side_mask = 0;
};

GroupFrameSideSupport collectGroupFrameSideSupport(const std::vector<WindowObservation>& observations,
                                                   const std::vector<int>& member_indices,
                                                   const cv::Mat& merged_winframe_mask,
                                                   const cv::Mat& merged_depth_valid_mask,
                                                   const EstimatorOptions& options) {
    GroupFrameSideSupport support;
    for (const int idx : member_indices) {
        const WindowObservation& observation = observations[idx];
        const int member_side_mask = computeSupportedFrameSideMask(
            observation.glass_mask, merged_winframe_mask, merged_depth_valid_mask, options);
        support.total_supported_frame_sides += countBits(member_side_mask);
        support.covered_side_mask |= member_side_mask;
    }
    return support;
}

cv::Point2f maskCenter(const cv::Mat& mask) {
    CV_Assert(mask.type() == CV_8U);

    const cv::Moments moments = cv::moments(mask, true);
    if (moments.m00 > 0.0) {
        return cv::Point2f(static_cast<float>(moments.m10 / moments.m00),
                           static_cast<float>(moments.m01 / moments.m00));
    }

    const cv::Rect bbox = cv::boundingRect(mask);
    return cv::Point2f(bbox.x + bbox.width * 0.5f, bbox.y + bbox.height * 0.5f);
}

bool arePlanesSimilar(const WindowObservation& lhs, const WindowObservation& rhs,
                      const CameraIntrinsics& camera, const EstimatorOptions& options) {
    if (!lhs.has_plane || !rhs.has_plane) {
        return false;
    }

    const PlaneModel p1 = canonicalizePlane(lhs.plane);
    const PlaneModel p2 = canonicalizePlane(rhs.plane);
    const cv::Vec3f n1(p1.a, p1.b, p1.c);
    const cv::Vec3f n2(p2.a, p2.b, p2.c);
    const float normal_dot = std::fabs(n1.dot(n2));
    if (!std::isfinite(normal_dot) || normal_dot < options.min_plane_normal_dot) {
        return false;
    }

    const float z11 = planeDepthAt(p1, lhs.center.x, lhs.center.y, camera);
    const float z21 = planeDepthAt(p2, lhs.center.x, lhs.center.y, camera);
    const float z12 = planeDepthAt(p1, rhs.center.x, rhs.center.y, camera);
    const float z22 = planeDepthAt(p2, rhs.center.x, rhs.center.y, camera);
    if (!std::isfinite(z11) || !std::isfinite(z21) || !std::isfinite(z12) || !std::isfinite(z22)) {
        return false;
    }

    return std::fabs(z11 - z21) <= options.max_plane_depth_difference_m &&
           std::fabs(z12 - z22) <= options.max_plane_depth_difference_m;
}

MergedPlaneGroup buildMergedPlaneGroup(const std::vector<WindowObservation>& observations,
                                       const std::vector<int>& member_indices,
                                       const EstimatorOptions& options) {
    MergedPlaneGroup group;
    group.member_indices = member_indices;
    if (member_indices.empty()) {
        return group;
    }

    const cv::Size size = observations[member_indices.front()].glass_mask.size();
    group.glass_mask = cv::Mat::zeros(size, CV_8U);
    group.winframe_depth_filtered_mm = cv::Mat::zeros(size, CV_32F);
    group.winframe_mask_merged = cv::Mat::zeros(size, CV_8U);

    for (const int idx : member_indices) {
        const WindowObservation& observation = observations[idx];
        cv::bitwise_or(group.glass_mask, observation.glass_mask, group.glass_mask);

        for (int y = 0; y < size.height; ++y) {
            for (int x = 0; x < size.width; ++x) {
                const float z = observation.winframe_depth_filtered_mm.at<float>(y, x);
                if (z <= 0.0f || !std::isfinite(z)) {
                    continue;
                }
                if (group.winframe_mask_merged.at<uchar>(y, x) == 0) {
                    group.winframe_depth_filtered_mm.at<float>(y, x) = z;
                    group.winframe_mask_merged.at<uchar>(y, x) = 255;
                }
            }
        }
    }

    const cv::Mat valid_depth_mask =
        buildValidDepthMask(group.winframe_depth_filtered_mm, group.winframe_mask_merged);
    const GroupFrameSideSupport frame_side_support = collectGroupFrameSideSupport(
        observations, member_indices, group.winframe_mask_merged, valid_depth_mask, options);
    group.supported_frame_sides = frame_side_support.total_supported_frame_sides;
    group.supported_frame_side_mask = frame_side_support.covered_side_mask;
    return group;
}

float mergedPlaneGroupGlassRatio(const MergedPlaneGroup& group,
                                 const cv::Mat& detected_glass_mask,
                                 const EstimatorOptions& options) {
    cv::Mat detected_glass_binary;
    cv::threshold(detected_glass_mask,
                  detected_glass_binary,
                  options.glass_mask_threshold - 1,
                  255,
                  cv::THRESH_BINARY);
    const int detected_glass_white = cv::countNonZero(detected_glass_binary);
    if (detected_glass_white == 0) {
        return 0.0f;
    }

    const int glass_white = cv::countNonZero(group.glass_mask);
    return static_cast<float>(glass_white) / static_cast<float>(detected_glass_white);
}

bool isMergedPlaneGroupFrameExtentLongEnough(const MergedPlaneGroup& group,
                                             float& width_ratio,
                                             float& height_ratio,
                                             const EstimatorOptions& options) {
    const cv::Mat& reference_mask =
        cv::countNonZero(group.winframe_mask_merged) > 0 ? group.winframe_mask_merged
                                                         : group.glass_mask;
    if (reference_mask.empty() || cv::countNonZero(reference_mask) == 0) {
        width_ratio = 0.0f;
        height_ratio = 0.0f;
        return false;
    }

    const cv::Rect bbox = cv::boundingRect(reference_mask);
    width_ratio = static_cast<float>(bbox.width) / static_cast<float>(reference_mask.cols);
    height_ratio = static_cast<float>(bbox.height) / static_cast<float>(reference_mask.rows);
    const bool has_top_bottom_pair =
        (group.supported_frame_side_mask & kFrameSideTop) != 0 &&
        (group.supported_frame_side_mask & kFrameSideBottom) != 0 &&
        width_ratio >= options.long_frame_min_span_ratio;
    const bool has_left_right_pair =
        (group.supported_frame_side_mask & kFrameSideLeft) != 0 &&
        (group.supported_frame_side_mask & kFrameSideRight) != 0 &&
        height_ratio >= options.long_frame_min_span_ratio;
    return has_top_bottom_pair || has_left_right_pair;
}

// 法向和中心射线深度均接近的窗框归为同一组。
std::vector<MergedPlaneGroup> mergeSimilarPlaneObservations(
    const std::vector<WindowObservation>& observations,
    const cv::Mat& detected_glass_mask,
    const CameraIntrinsics& camera,
    const EstimatorOptions& options) {
    const int n = static_cast<int>(observations.size());
    UnionFind uf(n);
    std::vector<int> active_indices;
    active_indices.reserve(n);

    for (int i = 0; i < n; ++i) {
        if (!observations[i].has_plane || cv::countNonZero(observations[i].winframe_mask_filtered) == 0) {
            continue;
        }
        active_indices.push_back(i);
    }

    for (int ii = 0; ii < static_cast<int>(active_indices.size()); ++ii) {
        const int i = active_indices[ii];
        for (int jj = ii + 1; jj < static_cast<int>(active_indices.size()); ++jj) {
            const int j = active_indices[jj];
            if (arePlanesSimilar(observations[i], observations[j], camera, options)) {
                uf.unite(i, j);
            }
        }
    }

    const auto member_index_groups = uf.collectGroups(active_indices);
    std::vector<MergedPlaneGroup> groups;
    groups.reserve(member_index_groups.size());
    for (const auto& member_indices : member_index_groups) {
        MergedPlaneGroup merged_plane_group = buildMergedPlaneGroup(observations, member_indices, options);
        const float glass_ratio = mergedPlaneGroupGlassRatio(merged_plane_group, detected_glass_mask, options);
        if (glass_ratio < options.min_group_glass_ratio) {
            std::cerr << "[WARN] Merged plane group rejected: glass ratio = " << glass_ratio
                      << " < " << options.min_group_glass_ratio << std::endl;
            continue;
        }
        const bool has_all_frame_sides =
            merged_plane_group.supported_frame_side_mask == kAllFrameSideBits;
        float width_ratio = 0.0f;
        float height_ratio = 0.0f;
        const bool has_long_frame_extent = isMergedPlaneGroupFrameExtentLongEnough(
            merged_plane_group, width_ratio, height_ratio, options);
        if (!(has_all_frame_sides || has_long_frame_extent)) {
            std::cerr << "[WARN] Merged plane group rejected: missing frame side directions, mask = "
                      << frameSideMaskText(merged_plane_group.supported_frame_side_mask)
                      << " total_sides = " << merged_plane_group.supported_frame_sides
                      << " width_ratio = " << width_ratio
                      << " height_ratio = " << height_ratio
                      << " long_extent_thresh = " << options.long_frame_min_span_ratio
                      << std::endl;
            continue;
        }

        groups.push_back(std::move(merged_plane_group));
    }

    return groups;
}

BlockFilterResult filterWindowDepth(const cv::Mat& depth,
                                    const cv::Mat& mask,
                                    const CameraIntrinsics& camera,
                                    const EstimatorOptions& options) {
    CV_Assert(depth.type() == CV_32F && mask.type() == CV_8U);

    BlockFilterResult result;
    std::vector<cv::Point3f> pts;
    for (int y = 0; y < depth.rows; ++y) {
        for (int x = 0; x < depth.cols; ++x) {
            if (mask.at<uchar>(y, x) == 0) {
                continue;
            }

            const float z = depth.at<float>(y, x);
            if (z <= 0 || z > 10000) {
                continue;
            }
            pts.push_back(backProjectPixelToCamera(static_cast<float>(x),
                                                   static_cast<float>(y),
                                                   z, camera));
        }
    }

    if (pts.size() < 10) {
        std::cerr << "Not enough points in mask for plane fitting." << std::endl;
        result.depth_filtered_m = cv::Mat::zeros(depth.size(), CV_32F);
        result.winframe_mask = cv::Mat::zeros(depth.size(), CV_8U);
        return result;
    }

    const PlaneModel plane = fitPlaneRansac(
        pts, options.ransac_iterations, options.ransac_distance_threshold_m, options.parallel_ransac);
    result.plane = plane;

    if (std::abs(plane.c) < 1e-6f) {
        std::cerr << "[WARN] Plane normal is unstable, skip plane filter." << std::endl;
        result.depth_filtered_m = depth.clone();
        result.winframe_mask = buildValidDepthMask(result.depth_filtered_m, mask);
        return result;
    }

    cv::Mat depth_filtered = depth.clone();
    cv::Mat mask_fitted = cv::Mat::zeros(depth.size(), CV_8U);
#pragma omp parallel for collapse(2)
    for (int y = 0; y < depth.rows; ++y) {
        for (int x = 0; x < depth.cols; ++x) {
            if (mask.at<uchar>(y, x) == 0) {
                continue;
            }

            const float z = depth.at<float>(y, x);
            if (z <= 0) {
                continue;
            }

            const cv::Point3f p_cam = backProjectPixelToCamera(
                static_cast<float>(x), static_cast<float>(y), z, camera);
            const float dist = std::fabs(plane.a * p_cam.x +
                                         plane.b * p_cam.y +
                                         plane.c * p_cam.z +
                                         plane.d);
            if (dist > options.ransac_distance_threshold_m) {
                depth_filtered.at<float>(y, x) = 0;
                continue;
            }
            mask_fitted.at<uchar>(y, x) = 255;
        }
    }

    const int winframe_white = cv::countNonZero(mask);
    const int fitted_white = cv::countNonZero(mask_fitted);
    const float fitted_ratio = winframe_white > 0
                                   ? static_cast<float>(fitted_white) /
                                         static_cast<float>(winframe_white)
                                   : 1.0f;
    if (fitted_ratio < options.min_observation_inlier_ratio) {
        std::cerr << "[WARN] Glass observation rejected: keep/mask ratio = " << fitted_ratio
                  << " < " << options.min_observation_inlier_ratio << std::endl;
        result.depth_filtered_m = cv::Mat::zeros(depth.size(), CV_32F);
        result.winframe_mask = cv::Mat::zeros(depth.size(), CV_8U);
        return result;
    }

    result.depth_filtered_m = depth_filtered;
    result.winframe_mask = mask_fitted;
    result.has_plane = true;
    return result;
}

PlaneGroupFitResult refitPlaneGroup(const MergedPlaneGroup& plane_group,
                                    const CameraIntrinsics& camera,
                                    const EstimatorOptions& options) {
    PlaneGroupFitResult result;
    result.member_indices = plane_group.member_indices;
    result.glass_mask = plane_group.glass_mask.clone();

    if (plane_group.glass_mask.empty()) {
        return result;
    }

    result.winframe_mask_refit = cv::Mat::zeros(plane_group.glass_mask.size(), CV_8U);
    result.winframe_depth_refit_mm = cv::Mat::zeros(plane_group.glass_mask.size(), CV_32F);
    result.glass_depth_filled_mm = cv::Mat::zeros(plane_group.glass_mask.size(), CV_16U);

    cv::Mat winframe_depth_filtered_m;
    plane_group.winframe_depth_filtered_mm.convertTo(
        winframe_depth_filtered_m, CV_32F, 1.0 / kDepthScaleMm);
    const BlockFilterResult filter_result = filterWindowDepth(
        winframe_depth_filtered_m,
        plane_group.winframe_mask_merged,
        camera,
        options);

    filter_result.depth_filtered_m.convertTo(
        result.winframe_depth_refit_mm, CV_32F, kDepthScaleMm);
    result.winframe_mask_refit = filter_result.winframe_mask;
    result.plane = filter_result.plane;
    result.has_plane = filter_result.has_plane;
    if (!result.has_plane) {
        return result;
    }

    result.glass_depth_filled_mm = fillMaskDepthFromPlane(result.glass_mask, result.plane, camera);
    return result;
}

void fitWindowObservation(WindowObservation& observation,
                          size_t index,
                          const CameraIntrinsics& camera,
                          const EstimatorOptions& options) {
    observation.center = maskCenter(observation.glass_mask);
    const cv::Mat valid_depth =
        buildValidDepthMask(observation.winframe_depth_mm, observation.winframe_mask_raw);
    const int supported_sides = countSupportedFrameSides(
        observation.glass_mask, observation.winframe_mask_raw, valid_depth, options);
    if (supported_sides < options.min_observation_supported_sides) {
        std::cerr << "[WARN] Block " << index
                  << " rejected before plane fit: supported frame sides = "
                  << supported_sides << " < " << options.min_observation_supported_sides
                  << std::endl;
        return;
    }

    cv::Mat depth_m;
    observation.winframe_depth_mm.convertTo(depth_m, CV_32F, 0.001);
    const BlockFilterResult filtered =
        filterWindowDepth(depth_m, observation.winframe_mask_raw, camera, options);
    filtered.depth_filtered_m.convertTo(
        observation.winframe_depth_filtered_mm, CV_32F, kDepthScaleMm);
    observation.winframe_mask_filtered = filtered.winframe_mask;
    observation.plane = filtered.plane;
    observation.has_plane = filtered.has_plane;
}

std::vector<PlaneGroupFitResult> refitPlaneGroups(
    const std::vector<MergedPlaneGroup>& groups,
    const CameraIntrinsics& camera,
    const EstimatorOptions& options) {
    std::vector<PlaneGroupFitResult> fitted_groups;
    fitted_groups.reserve(groups.size());
    for (const auto& group : groups) {
        if (cv::countNonZero(group.winframe_mask_merged) == 0 ||
            cv::countNonZero(group.glass_mask) == 0) {
            continue;
        }

        PlaneGroupFitResult fitted = refitPlaneGroup(group, camera, options);
        if (!fitted.has_plane) {
            std::cerr << "[WARN] Group refit failed, skip plane fill for members:";
            for (const int index : fitted.member_indices) {
                std::cerr << " " << index;
            }
            std::cerr << std::endl;
        }
        fitted_groups.push_back(std::move(fitted));
    }
    return fitted_groups;
}

}  // namespace

GlassDepthResult estimateGlassDepth(const cv::Mat& depth_mm,
                                    const cv::Mat& glass_mask,
                                    const CameraIntrinsics& camera,
                                    const EstimatorOptions& options) {
    CV_Assert(!depth_mm.empty() && depth_mm.type() == CV_16U);
    CV_Assert(glass_mask.type() == CV_8U && glass_mask.size() == depth_mm.size());
    CV_Assert(std::isfinite(camera.fx) && camera.fx > 0.0f &&
              std::isfinite(camera.fy) && camera.fy > 0.0f &&
              std::isfinite(camera.cx) && std::isfinite(camera.cy));
    CV_Assert(options.ransac_iterations > 0 &&
              std::isfinite(options.ransac_distance_threshold_m) &&
              options.ransac_distance_threshold_m > 0.0f && options.frame_expand_radius_px > 0);

    GlassDepthResult result;
    std::vector<cv::Mat> winframe_masks;
    std::vector<cv::Mat> glass_masks;
    result.timing.build_masks_ms = measureMs([&] {
        buildWindowMasks(glass_mask, options.glass_mask_threshold, options.frame_expand_radius_px,
                         winframe_masks, glass_masks, result.contours_vis);
    });

    // 使用原始窗框深度。全图填洞会把错误深度引入后续平面拟合。
    result.timing.extract_depth_ms = measureMs([&] {
        result.windows.resize(winframe_masks.size());
        for (size_t i = 0; i < result.windows.size(); ++i) {
            auto& window = result.windows[i];
            window.winframe_mask_raw = winframe_masks[i];
            window.glass_mask = glass_masks[i];
            depth_mm.copyTo(window.winframe_depth_mm, window.winframe_mask_raw);
        }
    });

    result.timing.filter_and_merge_ms = measureMs([&] {
        for (size_t i = 0; i < result.windows.size(); ++i) {
            fitWindowObservation(result.windows[i], i, camera, options);
        }
        result.groups = mergeSimilarPlaneObservations(result.windows, glass_mask, camera, options);
    });

    result.timing.refit_ms = measureMs([&] {
        result.fitted_groups = refitPlaneGroups(result.groups, camera, options);
    });

    result.timing.fuse_ms = measureMs([&] {
        result.depth_mm = depth_mm.clone();
        for (const auto& group : result.fitted_groups) {
            if (group.has_plane) {
                group.glass_depth_filled_mm.copyTo(result.depth_mm, group.glass_mask);
            }
        }
    });
    return result;
}

}  // namespace glass_depth
