#ifndef AUTO_AIM__SINGLE_ARMOR_MODEL_HPP
#define AUTO_AIM__SINGLE_ARMOR_MODEL_HPP

#include <Eigen/Dense>
#include <vector>

#include "scalar_cv_kf.hpp"

namespace solver
{
struct Armor_pose;
}  // namespace solver

namespace motion_model
{

class SingleArmorModel
{
public:
  void init(const solver::Armor_pose & armor_pose, int observed_id, double timestamp);
  void init_from_vehicle(
    const Eigen::VectorXd & vehicle_x,
    const std::vector<Eigen::Vector4d> & vehicle_xyza,
    int observed_id,
    double timestamp);

  void predict(double dt);
  void update(const solver::Armor_pose & armor_pose, int observed_id);

  Eigen::Vector4d xyza() const;
  Eigen::VectorXd synthetic_vehicle_x(
    int armor_num,
    int observed_id,
    double r,
    double l,
    double h) const;

  bool initialized() const;
  bool healthy() const;
  double confidence() const;
  double recent_nis_failure_rate() const;
  double yaw_rate() const;
  int observed_id() const;
  int stale_frames() const;

private:
  void init_from_xyza(
    const Eigen::Vector4d & xyza,
    const Eigen::Vector3d & armor_velocity,
    double yaw_rate,
    int observed_id,
    double timestamp);
  bool finite_state() const;
  double max_position_variance() const;

  ScalarCVKalmanFilter x_filter_;
  ScalarCVKalmanFilter y_filter_;
  ScalarCVKalmanFilter z_filter_;
  ScalarCVKalmanFilter yaw_filter_;

  int observed_id_ = 0;
  int stale_frames_ = 0;
  double last_timestamp_ = 0.0;
  bool initialized_ = false;
};

}  // namespace motion_model

#endif  // AUTO_AIM__SINGLE_ARMOR_MODEL_HPP
