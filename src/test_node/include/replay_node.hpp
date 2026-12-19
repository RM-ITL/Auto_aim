#ifndef REPLAY_NODE_HPP_
#define REPLAY_NODE_HPP_

#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <memory>
#include <optional>
#include <string>

#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <rclcpp/rclcpp.hpp>

#include "app_config/app_config.hpp"
#include "detect_node.hpp"
#include "planner.hpp"
#include "shooter.hpp"
#include "solver_node.hpp"
#include "tracker.hpp"

#include "autoaim_msgs/msg/debug.hpp"
#include "autoaim_msgs/msg/orienta.hpp"
#include "sensor_msgs/msg/image.hpp"

namespace Application
{

// 回放节点：订阅 `ros2 bag play` 重播出来的 /image_raw + /imu/quaternion，
// 喂进 Detector -> Solver（仅检测+解算，不含 tracker/planner），
// 弹可视化窗口显示检测框与解算后重投影的装甲板四边形。
//
// 数据来源与 record_node 对应：
//   - /image_raw       sensor_msgs/msg/Image      (bgr8, header.stamp = 采集时刻 steady 纳秒)
//   - /imu/quaternion  autoaim_msgs/msg/Orienta   (w/x/y/z 绝对姿态，无 header/stamp)
//
// 配对约定：record 端每帧「先发 image_N 再发 imu_N」严格 1:1。故本节点在 image 回调
// 缓存最新帧，在 imu 回调取缓存帧一起处理，使 image_N 与 orienta_N 对齐。
class ReplayApp
{
public:
  explicit ReplayApp(const app_config::AppConfig & app_config);
  ~ReplayApp();

  int run();
  void request_stop();

private:
  int run_direct_bag();
  void image_callback(const sensor_msgs::msg::Image::ConstSharedPtr & msg);
  void imu_callback(const autoaim_msgs::msg::Orienta::ConstSharedPtr & msg);

  // 组件（全链路：Detector -> Solver -> Tracker -> Planner -> Shooter）
  std::unique_ptr<armor_auto_aim::Detector> detector_;
  std::unique_ptr<solver::Solver> solver_;
  solver::YawOptimizer * yaw_optimizer_{nullptr};
  std::unique_ptr<tracker::Tracker> tracker_;
  std::unique_ptr<plan::Planner> planner_;
  std::unique_ptr<shooter::Shooter> shooter_;

  rclcpp::Node::SharedPtr ros_node_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
  rclcpp::Subscription<autoaim_msgs::msg::Orienta>::SharedPtr imu_sub_;
  rclcpp::Publisher<autoaim_msgs::msg::Orienta>::SharedPtr orientation_pub_;
  rclcpp::Publisher<autoaim_msgs::msg::Debug>::SharedPtr debug_pub_;

  std::string image_topic_{"/image_raw"};
  std::string imu_topic_{"/imu/quaternion"};
  std::string bag_path_;  // 非空时直读 rosbag2 零丢帧离线回放（不创建 DDS 订阅，避免同域串扰）
  bool use_dynamic_roi_{true};
  bool legacy_rgb_bag_{false};
  double replay_bullet_speed_{23.0};

  // EKF 重投影动态 ROI 缓存（与实车 sentry_node / DirectAutoAimApp 同源）
  std::optional<tracker::TargetVariant> latest_roi_target_;
  std::chrono::steady_clock::time_point latest_roi_target_time_{};
  std::optional<cv::Point2f> last_matched_center_;
  int roi_temp_lost_frames_{0};

  // 缓存最新一帧（image 回调写，imu 回调读；单线程 spin，回调串行，无需锁）。
  cv::Mat last_bgr_;
  double last_ts_sec_{0.0};
  bool has_image_{false};
  std::uint64_t unpaired_imu_{0};  // 无新图像可配对而丢弃的 IMU 帧数

  // 用首帧 stamp 作零点，得到相对、单调递增的秒时间戳喂给 solver。
  std::int64_t first_stamp_ns_{0};
  std::int64_t last_stamp_ns_{0};
  bool first_stamp_set_{false};

  // 可视化
  std::string visualization_window_name_{"armor_detection"};
  bool window_created_{false};
  int frame_index_{0};

  // 统计（每秒一次）
  std::chrono::steady_clock::time_point last_log_time_;
  std::uint64_t frame_count_window_{0};
  std::uint64_t armor_count_window_{0};
  std::uint64_t pnp_success_window_{0};

  // NIS 一致性统计（每秒聚合一次，用于修改前后对比）
  std::uint64_t nis_frames_window_{0};      // 本窗口内有 target 输出的帧数
  double nis_sum_window_{0.0};              // NIS 求和 -> 均值
  double nis_max_window_{0.0};              // 本窗口 NIS 峰值
  std::uint64_t nis_over_window_{0};        // NIS > 9.488（χ²(4) 95% 上分位）的帧数
  double nres_sq_sum_[4]{0, 0, 0, 0};       // 各维归一化残差平方和 -> RMS
  bool uv_mode_{false};                     // uv 观测模式：决定 [NIS-STAT] 逐维残差标签语义

  // 逐帧诊断 CSV（ROS 参数 diag_csv，空=关闭）：tracker 状态、双模型、单板影子模型、几何与 Planner/Shooter 控火。
  std::ofstream diag_csv_;
  void write_diag_row(
    const std::list<tracker::TargetVariant> & targets,
    const plan::Plan & plan_result, bool shooter_fire);

  std::atomic<bool> quit_{false};
};

}  // namespace Application

#endif  // REPLAY_NODE_HPP_
