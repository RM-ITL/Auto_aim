#ifndef DIRECT_APP_HPP_
#define DIRECT_APP_HPP_

#include <atomic>
#include <chrono>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <rclcpp/rclcpp.hpp>

#include "app_config/app_config.hpp"
#include "armor.hpp"
#include "autoaim_msgs/msg/debug.hpp"
#include "autoaim_msgs/msg/orienta.hpp"
#include "autoaim_msgs/msg/target.hpp"
#include "camera.hpp"
#include "debug_stream.hpp"
#include "detect_node.hpp"
#include "gimbal.hpp"
#include "planner.hpp"
#include "ring_bag_recorder.hpp"
#include "shooter.hpp"
#include "solver_node.hpp"
#include "thread_safe_queue.hpp"
#include "tracker.hpp"

namespace Application
{

struct DirectDebugPacket
{
  cv::Mat bgr_image;
  std::vector<armor_auto_aim::Visualization> reprojected_armors;
  std::string tracker_state;
  std::string model_label{"-"};
  std::string enemy_color{"-"};
  bool has_state{false};
  float bullet_speed{0.0f};
  double target_dist_m{0.0};
  double target_omega_rad_s{0.0};
  bool valid{false};
};

// 直连云台串口的多兵种统一自瞄应用（供 standard3_node / hero_node 共享，消灭拷贝断层）
class DirectAutoAimApp
{
public:
  DirectAutoAimApp(
    const app_config::AppConfig & app_config,
    std::string app_tag,
    std::string ros_node_name);
  ~DirectAutoAimApp();

  int run();
  void request_stop();

private:
  void start_threads();
  void join_threads();
  void visualization_loop();
  void planner_loop();

  std::string app_tag_;
  std::string ros_node_name_;

  // 核心组件
  std::unique_ptr<camera::Camera> camera_;
  std::unique_ptr<armor_auto_aim::Detector> detector_;
  std::unique_ptr<solver::Solver> solver_;
  solver::YawOptimizer * yaw_optimizer_{nullptr};
  std::unique_ptr<tracker::Tracker> tracker_;
  std::unique_ptr<plan::Planner> planner_;
  std::unique_ptr<io::Gimbal> gimbal_;
  std::unique_ptr<shooter::Shooter> shooter_;

  // ROS 2 诊断发布（与 sentry_node 保持同一话题契约）
  rclcpp::Node::SharedPtr ros_node_;
  rclcpp::Publisher<autoaim_msgs::msg::Debug>::SharedPtr debug_pub_;
  rclcpp::Publisher<autoaim_msgs::msg::Orienta>::SharedPtr orientation_pub_;
  rclcpp::Publisher<autoaim_msgs::msg::Target>::SharedPtr target_pub_;
  // 声明在 ros_node_ 之后，保证析构顺序先释放 publisher 再释放 node
  std::unique_ptr<DebugStreamPublisher> debug_stream_;
  std::unique_ptr<RingBagRecorder> ring_bag_;

  tools::ThreadSafeQueue<DirectDebugPacket, true> visualization_queue_{2};
  tools::ThreadSafeQueue<std::optional<tracker::TargetVariant>, true> target_queue_{1};

  std::atomic<bool> quit_{false};
  std::thread visualization_thread_;
  std::thread planner_thread_;

  bool enable_visualization_{false};
  bool respect_gimbal_mode_{false};
  double state_timeout_sec_{0.3};
  std::string visualization_window_name_;
  std::atomic<int> visualization_frame_counter_{0};
  std::atomic<bool> last_cmd_control_{false};
  std::atomic<bool> last_cmd_fire_{false};
  std::atomic<double> detect_fps_{0.0};
  std::atomic<double> plan_fps_{0.0};

  // 同帧去重图像<->IMU 偏移标定缓存
  mutable std::mutex raw_calib_mutex_;
  uint64_t raw_calib_seq_{0};
  uint64_t last_published_raw_seq_{0};
  float raw_calib_armor_yaw_{0.0f};
  float raw_calib_gimbal_yaw_{0.0f};

  // 滑动窗口 fire_rate 与云台角加速度诊断状态
  std::deque<std::pair<std::chrono::steady_clock::time_point, bool>> fire_window_;
  double fire_window_sec_{1.0};
  bool gs_initialized_{false};
  float last_gs_yaw_vel_{0.0f};
  float last_gs_pitch_vel_{0.0f};
  std::chrono::steady_clock::time_point last_gs_time_{};

  std::chrono::steady_clock::time_point start_time_;
  std::chrono::steady_clock::time_point last_state_wait_log_time_{};
  std::chrono::steady_clock::time_point last_stale_target_warn_time_{};
  bool camera_uncalibrated_{false};
};

// 统一命令行入口，供 standard3_node / hero_node 薄壳调用
int run_direct_autoaim_main(
  int argc, char ** argv,
  const std::string & app_tag,
  const std::string & ros_node_name,
  const std::string & default_config_relpath);

}  // namespace Application

#endif  // DIRECT_APP_HPP_
