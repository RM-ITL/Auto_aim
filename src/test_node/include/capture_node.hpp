#ifndef CAPTURE_NODE_HPP_
#define CAPTURE_NODE_HPP_

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <opencv2/opencv.hpp>
#include <rclcpp/rclcpp.hpp>

#include "app_config/app_config.hpp"
#include "autoaim_msgs/msg/gimbal_state.hpp"
#include "camera.hpp"
#include "gimbal.hpp"
#include "imu_driver.h"
#include "imu_snapshot_buffer.hpp"

namespace Application
{

class CaptureApp
{
public:
  explicit CaptureApp(const app_config::AppConfig & app_config, const std::string & output_folder);
  ~CaptureApp();

  int run();
  void request_stop();

private:
  void write_q(const std::string & q_path, const Eigen::Quaterniond & q);
  void write_timestamp(
    const std::string & timestamp_path, std::chrono::steady_clock::time_point timestamp);
  std::optional<Eigen::Quaterniond> pose_at(std::chrono::steady_clock::time_point timestamp);
  void gimbal_state_callback(const autoaim_msgs::msg::GimbalState::SharedPtr msg);
  bool has_bridge_state() const;
  io::GimbalState current_bridge_state() const;
  void start_bridge_spinner();
  void stop_bridge_spinner();

  int run_diag();
  void write_diag_header(const std::string & csv_path);
  void append_diag_row(
    const std::string & csv_path,
    int idx,
    std::chrono::steady_clock::time_point t,
    const Eigen::Quaterniond & q,
    const Eigen::Vector3d & q_ypr_deg,
    const io::GimbalState & state,
    const Eigen::Vector3d & g2w_ypr_deg);

  std::string output_folder_;

  std::unique_ptr<camera::Camera> camera_;
  std::unique_ptr<io::Gimbal> gimbal_;
  std::unique_ptr<io::DmImu> dm_imu_;
  rclcpp::Node::SharedPtr ros_node_;
  std::unique_ptr<rclcpp::executors::SingleThreadedExecutor> bridge_executor_;
  bool bridge_executor_has_node_{false};
  std::thread spin_thread_;
  rclcpp::Subscription<autoaim_msgs::msg::GimbalState>::SharedPtr gimbal_state_sub_;

  std::unique_ptr<tools::ImuSnapshotBuffer> bridge_imu_buffer_;
  mutable std::mutex bridge_state_mutex_;
  bool bridge_has_state_{false};
  std::chrono::steady_clock::time_point bridge_last_state_time_{};
  std::chrono::steady_clock::duration bridge_state_timeout_{std::chrono::milliseconds(300)};
  io::GimbalState bridge_state_{};
  Eigen::Quaterniond bridge_q_calib_{Eigen::Quaterniond::Identity()};
  std::chrono::steady_clock::duration bridge_image_imu_offset_{0};
  std::chrono::steady_clock::time_point bridge_last_invalid_warn_{};

  std::string pose_source_;
  std::atomic<bool> quit_{false};

  bool diag_mode_{false};
  bool headless_{false};
  Eigen::Matrix3d r_gimbal_to_imu_{Eigen::Matrix3d::Identity()};

  // 棋盘格内角点 (列, 行) 与单格边长(mm)：默认 9x12 个方格 → 8x11 个内角点，15mm。
  cv::Size pattern_size_{8, 11};
  double square_size_mm_{15.0};
  cv::Size board_size_mm_{135, 180};  // 仅日志参考
  const double preview_scale_{0.5};
  const std::string window_name_{"Press s to save, q to quit"};
};

}  // namespace Application

#endif  // CAPTURE_NODE_HPP_
