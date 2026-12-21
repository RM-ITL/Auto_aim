#ifndef YAW_OPTIMIZER_HPP
#define YAW_OPTIMIZER_HPP

#include <array>
#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include "app_config/app_config.hpp"
#include "solver.hpp"
#include "coord_converter.hpp"
#include "armor.hpp"
#include "math_tools.hpp"
#include "logger.hpp"


namespace solver {

using ArmorName = armor_auto_aim::ArmorName;
using ArmorType = armor_auto_aim::ArmorType;

class YawOptimizer {
public:
    explicit YawOptimizer(const app_config::CameraIntriConfig & config,
                          CoordConverter* CoordConverter_);

            YawOptimizer(const cv::Mat& camera_matrix,
                    const cv::Mat& dist_coeffs,
                    CoordConverter* CoordConverter_);

    Eigen::Matrix3d optimize_yaw(
        const Eigen::Vector3d& world_position,
        const Eigen::Matrix3d& R_armor_to_world,
        ArmorType armor_type,
        ArmorName armor_name,
        const std::vector<cv::Point2f>& detected_corners,
        const CoordConverter& converter);
    
    void setSearchRange(double range_degrees) { search_range_ = range_degrees; }
    void setSearchStep(double step_degrees) { search_step_ = step_degrees; }
    
    double getLastOptimizationError() const { return last_optimization_error_; }
    double getLastOptimizedYaw() const { return last_optimized_yaw_; }
    
    bool isInitialized() const { 
        return !camera_matrix_.empty() && !dist_coeffs_.empty(); 
    }

    std::vector<cv::Point2f> reproject_armor(const Eigen::Vector3d & xyz_in_world, 
                                        const Eigen::Matrix3d& R, ArmorType type) const;
    
    std::vector<cv::Point2f> reproject_armor_out(const Eigen::Vector3d & xyz_in_world,
                                        double yaw, ArmorType type, ArmorName name) const;

    // 去畸变角点至理想针孔像素系（与 project_armor_pinhole / pixel_jacobian 严格同口径）
    std::vector<cv::Point2f> undistort_corners(const std::vector<cv::Point2f> & corners) const;

    // 无畸变纯 Eigen 针孔重投影 4 角点（零堆分配重载；任一角点在相机背面返回 false）
    bool project_armor_pinhole(
        const Eigen::Vector3d & xyz_in_world, double yaw, ArmorType type, ArmorName name,
        std::array<cv::Point2f, 4> & out) const;

    // 无畸变纯 Eigen 针孔重投影 4 角点（单位：px；任一角点在相机背面返回空向量）
    std::vector<cv::Point2f> project_armor_pinhole(
        const Eigen::Vector3d & xyz_in_world, double yaw, ArmorType type, ArmorName name) const;

    // uv 观测解析雅可比用：∂像素/∂世界点 (2×3) = 针孔投影(2×3) × world→camera 旋转(3×3)。
    // 与 project_armor_pinhole() 严格解析一致，消除广角边缘畸变失配。world_point 单位 m。
    // 若深度过小返回全 0（该行由调用方跳过）。
    Eigen::Matrix<double, 2, 3> pixel_jacobian(const Eigen::Vector3d & world_point) const;
     
private:
    void extractWorldEulerAngles(const Eigen::Matrix3d& R_armor_to_camera,
                                 double& yaw, double& pitch, double& roll) const; 
    
    double ReprojectionError(
        const Eigen::Vector3d& world_position,
        const Eigen::Matrix3d& R_armor_to_world,
        ArmorType armor_type,
        const std::vector<cv::Point2f>& detected_corners) const;
    
    
private:

    CoordConverter* CoordConverter_;

    cv::Mat camera_matrix_;
    cv::Mat dist_coeffs_;
    double search_range_;
    double search_step_;
    mutable double last_optimization_error_;
    mutable double last_optimized_yaw_;
};

} // namespace solver

#endif
