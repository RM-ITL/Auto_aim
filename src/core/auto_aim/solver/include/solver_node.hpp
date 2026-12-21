#ifndef SOLVER_NODE_HPP
#define SOLVER_NODE_HPP

#include "app_config/app_config.hpp"
#include "module/pnp_solver.hpp"
#include "module/coord_converter.hpp"
#include "module/optimize_yaw.hpp"
#include "module/solver.hpp"
#include "math_tools.hpp"
#include "armor.hpp"
#include <memory>
#include "logger.hpp"

namespace solver {

using ArmorType = armor_auto_aim::ArmorType;
using ArmorName = armor_auto_aim::ArmorName;
using Armors = armor_auto_aim::Armor;

class Solver {
public:
    explicit Solver(const app_config::SolverConfig & config);
    
    void updateIMU(const Eigen::Quaterniond& q_absolute, double timestamp);
    void updateIMU(double yaw, double pitch, double timestamp);
    
    Armor_pose processArmor(Armors armor, double timestamp);
    // 无副作用只读解算：不改写 last_armor_pose_ / last_pnp_result_，供 Tracker 候选门控筛查使用
    Armor_pose solveArmorPoseReadOnly(Armors armor, double timestamp, PnPResult & out_pnp);
    // 将已通过门控筛查的只读解算结果提交为最近状态，避免重复执行 PnP 与 YawOptimizer 搜索
    void commitArmorPose(const Armor_pose & pose, const PnPResult & pnp);
    
    // Gimbal getCurrentGimbal() const;
    
    bool isInitialized() const { return coord_converter_->isInitialized(); }
    Orientation getCurrentAngles() const { return coord_converter_->getCurrentAngles(); }
    
    PnPResult getLastPnPResult() const { return last_pnp_result_; }
    Armor_pose getLastpose() const { return last_armor_pose_; }
    CoordConverter* getCoordConverter() { return coord_converter_.get(); }
    YawOptimizer* getYawOptimizer() { return yaw_optimizer_.get(); }
    const cv::Mat& getCameraMatrix() const { return pnp_solver_->getCameraMatrix(); }
    int getImageWidth() const { return img_width_; }
    int getImageHeight() const { return img_height_; }
    
private:
    ArmorName parseArmorNumber(int number) const;
    ArmorType parseArmorType(const std::string& type_str) const;
    std::vector<cv::Point2f> extractCorners(Armors& armor) const;
    
private:
    std::unique_ptr<PnPSolver> pnp_solver_;
    std::unique_ptr<CoordConverter> coord_converter_;
    std::unique_ptr<YawOptimizer> yaw_optimizer_;
    
    Armor_pose last_armor_pose_;
    PnPResult last_pnp_result_;
    int img_width_{0};
    int img_height_{0};
};

}

#endif