#ifndef SENTRY_NODE_HPP_
#define SENTRY_NODE_HPP_

#include <array>
#include <atomic>
#include <chrono>
#include <deque>
#include <list>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <optional>

#include <rclcpp/rclcpp.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/image.hpp>

#include "app_config/app_config.hpp"
#include "bridge_time_sync.hpp"
#include "camera.hpp"
#include "debug_stream.hpp"
#include "detect_node.hpp"
#include "imu_snapshot_buffer.hpp"
#include "ring_bag_recorder.hpp"
#include "self_velocity_estimator.hpp"
#include "solver_node.hpp"
#include "thread_safe_queue.hpp"
#include "tracker.hpp"
#include "armor.hpp"
#include "planner.hpp"
#include "autoaim_msgs/msg/debug.hpp"
#include "autoaim_msgs/msg/gimbal_cmd.hpp"
#include "autoaim_msgs/msg/gimbal_state.hpp"
#include "autoaim_msgs/msg/orienta.hpp"
#include "autoaim_msgs/msg/target.hpp"
#include "lower_sentry.hpp"
#include "shooter.hpp"

namespace Application
{

using Armors = armor_auto_aim::Armor;
using Visualization = armor_auto_aim::Visualization;

struct DebugPacket
{
  cv::Mat bgr_image;
  std::vector<Visualization> reprojected_armors;
  std::string tracker_state;
  std::string model_label{"-"};
  std::string enemy_color{"-"};
  bool has_state{false};
  float bullet_speed{0.0f};
  double target_dist_m{0.0};
  double target_omega_rad_s{0.0};
  bool valid{false};
};

struct RecordPacket
{
  cv::Mat raw_image;
  std::chrono::steady_clock::time_point timestamp{};
  Eigen::Quaterniond orientation{Eigen::Quaterniond::Identity()};
  bool engaged{false};
  bool valid{false};
};

enum class SentryRunMode
{
  Direct,
  Bridge,
};

class PipelineApp
{
public:
  explicit PipelineApp(const app_config::AppConfig & app_config);
  ~PipelineApp();

  int run();
  void request_stop();

private:
  void start_threads();
  void join_threads();
  void visualization_loop();
  void record_loop();
  void planner_loop();
  void gimbal_state_callback(const autoaim_msgs::msg::GimbalState::SharedPtr msg);
  void odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg);
  bool has_runtime_state() const;
  io::GimbalState runtime_state() const;
  // Direct 与 Bridge 模式均通过 ImuSnapshotBuffer 按图像曝光时刻插值，无有效样本时返回 nullopt（上层丢帧）。
  std::optional<Eigen::Quaterniond> runtime_orientation(std::chrono::steady_clock::time_point timestamp) const;
  void output_control(const plan::Plan & plan_result, const io::GimbalState & gs);

  // 组件与配置
  std::unique_ptr<camera::Camera> camera_;
  std::unique_ptr<armor_auto_aim::Detector> detector_;
  std::unique_ptr<solver::Solver> solver_;
  solver::YawOptimizer* yaw_optimizer_;
  std::unique_ptr<tracker::Tracker> tracker_;
  std::unique_ptr<plan::Planner> planner_;
  std::unique_ptr<io::Sentry> sentry_;
  std::unique_ptr<shooter::Shooter> shooter_;
  rclcpp::Node::SharedPtr ros_node_;
  std::unique_ptr<rclcpp::executors::SingleThreadedExecutor> bridge_executor_;
  bool bridge_executor_has_node_{false};

  // Debug所用的Topic
  rclcpp::Publisher<autoaim_msgs::msg::Debug>::SharedPtr debug_pub_;
  rclcpp::Publisher<autoaim_msgs::msg::Orienta>::SharedPtr orientation_pub_;
  rclcpp::Publisher<autoaim_msgs::msg::Target>::SharedPtr target_pub_;
  rclcpp::Publisher<autoaim_msgs::msg::GimbalCmd>::SharedPtr gimbal_cmd_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr record_image_pub_;
  rclcpp::Publisher<autoaim_msgs::msg::Orienta>::SharedPtr record_imu_pub_;
  rclcpp::Subscription<autoaim_msgs::msg::GimbalState>::SharedPtr gimbal_state_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  // 声明在 ros_node_ 之后，保证析构先释放 publisher 再释放 node
  std::unique_ptr<DebugStreamPublisher> debug_stream_;
  std::unique_ptr<RingBagRecorder> ring_bag_;

  tools::ThreadSafeQueue<DebugPacket, true> visualization_queue{2};
  tools::ThreadSafeQueue<RecordPacket, true> record_queue_{2};
  tools::ThreadSafeQueue<std::optional<tracker::TargetVariant>, true> target_queue{1};
  // tools::ThreadSafeQueue<TargetPacket, true> target_queue{1};

  std::atomic<bool> quit_{false};
  std::thread visualization_thread_;
  std::thread record_thread_;
  std::thread planner_thread_;
  std::thread spin_thread_;

  bool enable_visualization_{true};
  std::string visualization_window_name_{"armor_detection"};
  std::atomic<int> visualization_frame_counter_{0};

  // 在线闭环同步录包发布流（默认关闭，零开销；开启后异步按 record_fps 抽帧发布
  // 严格 1:1 对齐的原始 BGR8 图像 + 曝光时刻同步四元数，与 test_pipeline/replay_node 100% 兼容）
  bool enable_record_stream_{false};
  bool record_trigger_on_engage_{false};
  double record_pre_buffer_sec_{3.0};
  double record_post_hold_sec_{3.0};
  double record_fps_{60.0};
  std::string record_image_topic_{"/image_raw"};
  std::string record_imu_topic_{"/imu/quaternion"};
  std::string record_frame_id_{"camera_optical_frame"};
  bool has_record_published_{false};
  std::chrono::steady_clock::time_point last_record_stamp_{};
  std::atomic<std::uint64_t> record_published_frames_{0};
  std::atomic<bool> last_cmd_control_{false};
  std::atomic<bool> last_cmd_fire_{false};
  std::atomic<double> detect_fps_{0.0};
  std::atomic<double> plan_fps_{0.0};

  // 图像<->IMU 偏移标定缓存：检测线程写入同帧 (raw_armor_yaw, raw_gimbal_yaw) 与单调帧序号，
  // planner_loop 按帧序号消费，保证每个真实视觉帧仅在首次下发 /debug 时置 raw_armor_valid=true。
  mutable std::mutex raw_calib_mutex_;
  uint64_t raw_calib_seq_{0};
  uint64_t last_published_raw_seq_{0};
  float raw_calib_armor_yaw_{0.0f};
  float raw_calib_gimbal_yaw_{0.0f};

  std::chrono::steady_clock::time_point start_time_;
  const double bullet_speed_{20.0};

  // 系统延迟统计
  std::deque<double> delay_window_;
  const size_t delay_window_size_{100};
  std::chrono::steady_clock::time_point last_delay_log_time_;
  std::chrono::steady_clock::time_point last_state_wait_log_time_;

  // fire占比统计（滑动时间窗口）
  std::deque<std::pair<std::chrono::steady_clock::time_point, bool>> fire_window_;
  double fire_window_sec_{10.0};

  float last_gs_yaw_vel_{0.0f};
  float last_gs_pitch_vel_{0.0f};
  std::chrono::steady_clock::time_point last_gs_time_;
  bool gs_initialized_{false};

  SentryRunMode run_mode_{SentryRunMode::Bridge};
  std::string run_mode_name_{"bridge"};
  bool camera_uncalibrated_{false};

  mutable std::mutex bridge_state_mutex_;
  bool bridge_has_state_{false};
  std::chrono::steady_clock::time_point bridge_last_state_time_{};
  std::chrono::steady_clock::duration bridge_state_timeout_{std::chrono::milliseconds(300)};
  io::GimbalState bridge_state_{};
  Eigen::Quaterniond bridge_q_calib_{Eigen::Quaterniond::Identity()};
  std::chrono::steady_clock::duration bridge_image_imu_offset_{0};
  std::unique_ptr<tools::ImuSnapshotBuffer> bridge_imu_buffer_;
  mutable std::atomic<uint64_t> bridge_interp_fail_count_{0};
  mutable std::mutex bridge_warn_mutex_;
  mutable std::chrono::steady_clock::time_point bridge_last_interp_warn_{};
  std::chrono::steady_clock::time_point bridge_last_invalid_warn_{};
  std::chrono::steady_clock::time_point odom_last_invalid_warn_{};
  std::chrono::steady_clock::time_point last_stale_target_warn_time_{};

  // 自车速度前馈补偿（边走边打）：默认关闭，显式开启后订阅 /odom 并经安全门控注入 Tracker/Planner
  bool enable_self_vel_comp_{false};
  double muzzle_lever_arm_m_{0.0};
  std::unique_ptr<utils::SelfVelocityEstimator> self_vel_estimator_;
};

}  // namespace Application

#endif  // SENTRY_NODE_HPP_
