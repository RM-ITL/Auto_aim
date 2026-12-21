#ifndef PNP_SOLVER_HPP
#define PNP_SOLVER_HPP

#include <opencv2/opencv.hpp>
#include <Eigen/Dense>
#include <vector>
#include <array>
#include "app_config/app_config.hpp"
#include "solver.hpp"
#include "math_tools.hpp"
#include "logger.hpp"

namespace solver {

using ArmorType = armor_auto_aim::ArmorType;

class PnPSolver {
public:
    explicit PnPSolver(const app_config::CameraIntriConfig & config);
    PnPSolver();

    void setCameraMatrix(const cv::Mat& camera_matrix);
    void setDistortionCoeffs(const cv::Mat& dist_coeffs);

    solver::PnPResult solvePnP(
        const std::vector<cv::Point2f>& corners,
        ArmorType armor_type,
        double timestamp = 0.0,
        const Eigen::Matrix3d* R_camera_to_world = nullptr,
        armor_auto_aim::ArmorName armor_name = armor_auto_aim::ArmorName::not_armor);

    bool isInitialized() const {
        return !camera_matrix_.empty() && !dist_coeffs_.empty();
    }
    const cv::Mat& getCameraMatrix() const { return camera_matrix_; }

private:
    std::vector<cv::Point2f> undistortPoints(const std::vector<cv::Point2f>& distorted_points);
    bool validatePnPResult(const solver::PnPResult& result) const;
    double calculateReprojectionError(
        const std::vector<cv::Point3f>& world_points,
        const std::vector<cv::Point2f>& image_points,
        const Eigen::Matrix3d& R_a2c,
        const Eigen::Vector3d& t_cam) const;

private:
    cv::Mat camera_matrix_;
    cv::Mat camera_matrix_f_;
    cv::Mat dist_coeffs_;
    
    const double max_distance_ = 10000.0;      // mm
    const double min_distance_ = 100.0;        // mm  
    const double max_reprojection_error_ = 200.0; // pixels
};

} // namespace solver

#endif
