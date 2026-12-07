#pragma once

#include "glass_depth_estimator.hpp"

namespace glass_depth {

cv::Mat makeJetDepthVis(const cv::Mat& depth_mm);
cv::Mat makeJetDepthVis(const std::vector<cv::Mat>& depths_mm);

void createViewerWindows();
void showFrameViews(const cv::Mat& rgb,
                    const cv::Mat& depth_mm,
                    const cv::Mat& depth_vis,
                    const cv::Mat& mask,
                    const GlassDepthResult& result);

}  // namespace glass_depth
