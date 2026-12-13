#ifndef TEST_NODE_HPP_
#define TEST_NODE_HPP_

#include <array>
#include <atomic>
#include <chrono>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Geometry>
#include <opencv2/core.hpp>

#include <rclcpp/rclcpp.hpp>

#include "app_config/app_config.hpp"
#include "camera.hpp"
#include "imu_driver.h"
#include "detect_node.hpp"
#include "solver_node.hpp"
#include "thread_safe_queue.hpp"
#include "tracker.hpp"
#include "armor.hpp"
#include "planner.hpp"
#include "autoaim_msgs/msg/debug.hpp"
#include "autoaim_msgs/msg/orienta.hpp"
#include "autoaim_msgs/msg/target.hpp"
#include "autoaim_msgs/msg/sentry_cmd.hpp"
#include "gimbal.hpp"
#include "shooter.hpp"

namespace Application
{

using Armors = armor_auto_aim::Armor;
using Visualization = armor_auto_aim::Visualization;

struct DebugPacket
{
  cv::Mat rgb_image;
  std::vector<Visualization> reprojected_armors;
  std::string tracker_state;
  bool valid{false};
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
  void planner_loop();
  void sender_loop();
  void update_latest_plan(const plan::Plan & plan);

  struct LatestPlanSnapshot
  {
    plan::Plan plan;
    bool valid{false};
    std::chrono::steady_clock::time_point time{};
  };
  LatestPlanSnapshot latest_plan_snapshot();


  // 组件与配置
  enum class ImuSource { Gimbal, DmImu };
  ImuSource imu_source_{ImuSource::Gimbal};
  std::string imu_source_name_;
  std::unique_ptr<camera::Camera> camera_;
  std::unique_ptr<io::DmImu> dm_imu_;
  std::unique_ptr<armor_auto_aim::Detector> detector_;
  std::unique_ptr<solver::Solver> solver_;
  solver::YawOptimizer* yaw_optimizer_;
  std::unique_ptr<tracker::Tracker> tracker_;
  std::unique_ptr<plan::Planner> planner_;
  std::unique_ptr<io::Gimbal> gimbal_;
  std::unique_ptr<shooter::Shooter> shooter_;
  rclcpp::Node::SharedPtr ros_node_;

  // Debug所用的Topic
  rclcpp::Publisher<autoaim_msgs::msg::Debug>::SharedPtr debug_pub_;
  rclcpp::Publisher<autoaim_msgs::msg::Orienta>::SharedPtr orientation_pub_;
  rclcpp::Publisher<autoaim_msgs::msg::Target>::SharedPtr target_pub_;
  tools::ThreadSafeQueue<DebugPacket, true> visualization_queue{2};
  tools::ThreadSafeQueue<std::optional<tracker::TargetVariant>, true> target_queue{1};
  std::mutex latest_plan_mutex_;
  plan::Plan latest_plan_;
  bool latest_plan_valid_{false};
  std::chrono::steady_clock::time_point latest_plan_time_;

  std::atomic<bool> quit_{false};
  std::thread visualization_thread_;
  std::thread planner_thread_;
  std::thread sender_thread_;

  bool enable_visualization_{true};
  std::string visualization_window_name_{"armor_detection"};
  cv::Point visualization_center_point_{640, 384};
  std::atomic<int> visualization_frame_counter_{0};

  std::chrono::steady_clock::time_point start_time_;
  const double bullet_speed_{20.0};
  bool camera_uncalibrated_{false};

  // 系统延迟统计
  std::deque<double> delay_window_;
  const size_t delay_window_size_{100};
  std::chrono::steady_clock::time_point last_delay_log_time_;

  // fire占比统计（滑动时间窗口）
  std::deque<std::pair<std::chrono::steady_clock::time_point, bool>> fire_window_;
  double fire_window_sec_{10.0};  // 统计窗口大小（秒）

  // offset 统计（滑动时间窗口，用于计算 RMS 和 mean）
  struct OffsetSample {
    std::chrono::steady_clock::time_point time;
    double yaw_offset;
    double pitch_offset;
  };
  std::deque<OffsetSample> offset_window_;

  // 从上一帧 GimbalState 速度和时间戳差分估算云台实际加速度。
  float last_gs_yaw_vel_{0.0f};
  float last_gs_pitch_vel_{0.0f};
  std::chrono::steady_clock::time_point last_gs_time_;
  bool gs_initialized_{false};

  // 图像<->IMU 偏移标定：检测线程写、planner 线程读的同帧样本对。
  std::mutex raw_calib_mutex_;
  float raw_calib_armor_yaw_{0.0f};   // 原始视觉世界方位角(未经 EKF)
  float raw_calib_gimbal_yaw_{0.0f};  // 同帧曝光时刻云台 yaw
  bool raw_calib_valid_{false};
};

}  // namespace pipeline

#endif  // TEST_NODE_HPP_
