#include "record_node.hpp"

#include <cmath>
#include <csignal>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/imgproc.hpp>

#include "app_config/app_config.hpp"
#include "logger.hpp"

namespace Application
{

namespace
{
std::atomic<bool> g_stop_requested{false};
RecordApp * g_app_instance{nullptr};

void handle_signal(int)
{
  g_stop_requested.store(true);
  if (g_app_instance) {
    g_app_instance->request_stop();
  }
}

bool is_valid_quaternion(const Eigen::Quaterniond & q)
{
  const double norm = q.norm();
  return std::isfinite(q.w()) && std::isfinite(q.x()) &&
         std::isfinite(q.y()) && std::isfinite(q.z()) &&
         std::isfinite(norm) && norm >= 1e-6;
}
}  // namespace

RecordApp::RecordApp(const app_config::AppConfig & app_config)
: last_state_wait_log_time_(std::chrono::steady_clock::now()),
  last_pose_drop_warn_time_(std::chrono::steady_clock::now()),
  last_log_time_(std::chrono::steady_clock::now())
{
  ros_node_ = std::make_shared<rclcpp::Node>("record_node");

  imu_source_name_ = ros_node_->declare_parameter<std::string>("imu_source", "gimbal");
  if (imu_source_name_ == "gimbal") {
    imu_source_ = ImuSource::Gimbal;
  } else if (imu_source_name_ == "dm_imu") {
    imu_source_ = ImuSource::DmImu;
  } else if (imu_source_name_ == "bridge") {
    imu_source_ = ImuSource::Bridge;
  } else {
    throw std::invalid_argument("imu_source 只能是 gimbal、dm_imu 或 bridge");
  }

  image_topic_ = ros_node_->declare_parameter<std::string>("image_topic", image_topic_);
  imu_topic_ = ros_node_->declare_parameter<std::string>("imu_topic", imu_topic_);
  frame_id_ = ros_node_->declare_parameter<std::string>("frame_id", frame_id_);
  publish_fps_ = ros_node_->declare_parameter<double>("publish_fps", publish_fps_);
  if (!std::isfinite(publish_fps_)) {
    throw std::invalid_argument("publish_fps 必须是有限实数（<=0 表示不抽帧全发）");
  }

  const double bridge_state_timeout_s =
    ros_node_->declare_parameter<double>("bridge_state_timeout_s", 0.3);
  const double bridge_imu_clamp_tolerance_s =
    ros_node_->declare_parameter<double>("bridge_imu_clamp_tolerance_s", 0.02);
  if (!std::isfinite(bridge_state_timeout_s) || bridge_state_timeout_s <= 0.0) {
    throw std::invalid_argument("bridge_state_timeout_s 必须是有限正数");
  }
  if (!std::isfinite(bridge_imu_clamp_tolerance_s) || bridge_imu_clamp_tolerance_s < 0.0) {
    throw std::invalid_argument("bridge_imu_clamp_tolerance_s 必须是有限非负数");
  }
  bridge_state_timeout_ = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
    std::chrono::duration<double>(bridge_state_timeout_s));

  // 录制用可靠 QoS + 深队列，避免 bag record 偶发丢帧。
  auto qos = rclcpp::QoS(rclcpp::KeepLast(50)).reliable();
  image_pub_ = ros_node_->create_publisher<sensor_msgs::msg::Image>(image_topic_, qos);
  imu_pub_ = ros_node_->create_publisher<autoaim_msgs::msg::Orienta>(imu_topic_, qos);

  camera_ = std::make_unique<camera::Camera>(app_config.camera);
  if (imu_source_ == ImuSource::Gimbal) {
    gimbal_ = std::make_unique<io::Gimbal>(app_config.gimbal);
  } else if (imu_source_ == ImuSource::DmImu) {
    dm_imu_ = std::make_unique<io::DmImu>(app_config.dm_imu);
  } else {
    if (app_config.sentry.q_calib) {
      bridge_q_calib_ = app_config.sentry.q_calib->normalized();
      utils::logger()->info(
        "[Record/Bridge] q_calib = ({:.6f}, {:.6f}, {:.6f}, {:.6f})",
        bridge_q_calib_.w(), bridge_q_calib_.x(), bridge_q_calib_.y(), bridge_q_calib_.z());
    } else {
      bridge_q_calib_ = Eigen::Quaterniond::Identity();
      utils::logger()->info("[Record/Bridge] q_calib = identity (未配置 q_calib)");
    }
    bridge_image_imu_offset_ = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(app_config.sentry.image_imu_offset));
    bridge_imu_buffer_ = std::make_unique<tools::ImuSnapshotBuffer>(
      1000, bridge_imu_clamp_tolerance_s);
    gimbal_state_sub_ = ros_node_->create_subscription<autoaim_msgs::msg::GimbalState>(
      "/gimbal/state", rclcpp::SensorDataQoS(),
      [this](const autoaim_msgs::msg::GimbalState::SharedPtr msg) {
        gimbal_state_callback(msg);
      });
    start_bridge_spinner();
    utils::logger()->info(
      "[Record/Bridge] 订阅 /gimbal/state，image_imu_offset = {:.6f} s, state_timeout = {:.3f} s, imu_clamp = {:.3f} s",
      app_config.sentry.image_imu_offset, bridge_state_timeout_s, bridge_imu_clamp_tolerance_s);
  }

  utils::logger()->info("[Record] 模块初始化完成");
  utils::logger()->info("[Record] 姿态来源: {}", imu_source_name_);
  utils::logger()->info("[Record] 图像话题: {}", image_topic_);
  utils::logger()->info("[Record] 四元数话题: {}", imu_topic_);
  utils::logger()->info(
    "[Record] 发布帧率: {}",
    publish_fps_ > 0.0 ? std::to_string(static_cast<int>(publish_fps_)) + " fps (抽帧)"
                       : std::string("全发 (不抽帧)"));
  utils::logger()->info(
    "[Record] 相机类型: {} (统一 BGR8 发布)", camera_->camera_type());
  g_app_instance = this;
}

RecordApp::~RecordApp()
{
  g_app_instance = nullptr;
  request_stop();
  stop_bridge_spinner();
}

void RecordApp::start_bridge_spinner()
{
  if (bridge_executor_) {
    return;
  }
  bridge_executor_ = std::make_unique<rclcpp::executors::SingleThreadedExecutor>();
  bridge_executor_->add_node(ros_node_);
  bridge_executor_has_node_ = true;
  spin_thread_ = std::thread([this]() {
    bridge_executor_->spin();
  });
}

void RecordApp::stop_bridge_spinner()
{
  if (bridge_executor_) {
    bridge_executor_->cancel();
  }
  if (spin_thread_.joinable()) {
    spin_thread_.join();
  }
  if (bridge_executor_) {
    if (bridge_executor_has_node_ && ros_node_) {
      bridge_executor_->remove_node(ros_node_);
      bridge_executor_has_node_ = false;
    }
    bridge_executor_.reset();
  }
}

void RecordApp::gimbal_state_callback(const autoaim_msgs::msg::GimbalState::SharedPtr msg)
{
  const auto rx_steady = std::chrono::steady_clock::now();
  const auto rx_sys = std::chrono::system_clock::now();
  const int64_t msg_stamp_ns =
    static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL +
    static_cast<int64_t>(msg->header.stamp.nanosec);
  const auto sample_time = tools::resolve_bridge_sample_time(rx_steady, rx_sys, msg_stamp_ns);

  const Eigen::Quaterniond q_raw(
    msg->orientation.w,
    msg->orientation.x,
    msg->orientation.y,
    msg->orientation.z);
  if (!is_valid_quaternion(q_raw)) {
    if (rx_steady - bridge_last_invalid_warn_ > std::chrono::seconds(1)) {
      utils::logger()->warn("[Record/Bridge] 丢弃非有限或零四元数的 /gimbal/state 样本");
      bridge_last_invalid_warn_ = rx_steady;
    }
    return;
  }

  const Eigen::Quaterniond q_corrected = (bridge_q_calib_ * q_raw.normalized()).normalized();
  bool clear_stale_imu = false;
  {
    std::lock_guard<std::mutex> lock(bridge_state_mutex_);
    if (bridge_has_state_ && (rx_steady - bridge_last_state_time_) > bridge_state_timeout_) {
      clear_stale_imu = true;
    }
    bridge_last_state_time_ = rx_steady;
    bridge_has_state_ = true;
  }
  if (bridge_imu_buffer_) {
    if (clear_stale_imu) {
      bridge_imu_buffer_->clear();
    }
    bridge_imu_buffer_->push(q_corrected, sample_time);
  }
}

bool RecordApp::has_bridge_state() const
{
  std::lock_guard<std::mutex> lock(bridge_state_mutex_);
  if (!bridge_has_state_) {
    return false;
  }
  return (std::chrono::steady_clock::now() - bridge_last_state_time_) <= bridge_state_timeout_;
}

std::optional<Eigen::Quaterniond> RecordApp::pose_at(std::chrono::steady_clock::time_point timestamp)
{
  if (imu_source_ == ImuSource::Bridge) {
    if (!bridge_imu_buffer_ || !has_bridge_state()) {
      return std::nullopt;
    }
    return bridge_imu_buffer_->interpolate(timestamp - bridge_image_imu_offset_);
  }
  if (imu_source_ == ImuSource::DmImu) {
    const Eigen::Quaterniond q = dm_imu_->imu_at(timestamp - std::chrono::milliseconds(1));
    if (!is_valid_quaternion(q)) {
      return std::nullopt;
    }
    return q.normalized();
  }
  return gimbal_->q_for_image(timestamp);
}

rclcpp::Time RecordApp::to_ros_time(std::chrono::steady_clock::time_point timestamp)
{
  // 用相机采集时刻的 steady_clock 纳秒作为 header.stamp。
  // 图像与四元数共用同一个值，回放侧按 stamp 对齐；单调时钟保证严格递增。
  const auto ns =
    std::chrono::duration_cast<std::chrono::nanoseconds>(timestamp.time_since_epoch()).count();
  return rclcpp::Time(ns, RCL_STEADY_TIME);
}

int RecordApp::run()
{
  utils::logger()->info("[Record] 开始录制发布，Ctrl-C 停止");

  while (!quit_.load()) {
    if (g_stop_requested.load()) {
      break;
    }

    cv::Mat img;
    std::chrono::steady_clock::time_point timestamp;

    if (!camera_->read(img, timestamp, std::chrono::milliseconds(100))) {
      continue;
    }

    // camera stop 后 read() 返回空帧，退出。
    if (quit_.load() || g_stop_requested.load() || img.empty()) {
      break;
    }

    if (imu_source_ == ImuSource::Bridge && !has_bridge_state()) {
      const auto now = std::chrono::steady_clock::now();
      if (now - last_state_wait_log_time_ >= std::chrono::seconds(1)) {
        utils::logger()->warn("[Record/Bridge] 尚未收到有效 /gimbal/state（或已超时），等待中...");
        last_state_wait_log_time_ = now;
      }
      continue;
    }

    // 按 publish_fps 均匀抽帧：距上次发布不足 1/publish_fps 则跳过（图像+IMU 一起跳，
    // 保持严格 1:1 与均匀间隔）。publish_fps<=0 表示不抽帧全发。
    if (publish_fps_ > 0.0 && has_published_) {
      const double min_interval_s = 1.0 / publish_fps_;
      const double since_last =
        std::chrono::duration<double>(timestamp - last_pub_stamp_).count();
      if (since_last < min_interval_s) {
        continue;
      }
    }

    const auto q_opt = pose_at(timestamp);
    if (!q_opt.has_value() || !is_valid_quaternion(*q_opt)) {
      ++dropped_pose_frames_;
      const auto now = std::chrono::steady_clock::now();
      if (now - last_pose_drop_warn_time_ >= std::chrono::seconds(1)) {
        utils::logger()->warn(
          "[Record] 曝光时刻无有效同步姿态（imu_source={}），拒发该帧(累计丢弃 {} 帧)",
          imu_source_name_, dropped_pose_frames_);
        last_pose_drop_warn_time_ = now;
      }
      continue;
    }
    const Eigen::Quaterniond q = q_opt->normalized();

    const rclcpp::Time stamp = to_ros_time(timestamp);

    // 相机输出统一为 BGR8：hik 已是 BGR，mindvision 为 RGB，需转一次。
    cv::Mat bgr;
    if (camera_->camera_type() == "mindvision") {
      cv::cvtColor(img, bgr, cv::COLOR_RGB2BGR);
    } else {
      bgr = img;
    }

    std_msgs::msg::Header header;
    header.stamp = stamp;
    header.frame_id = frame_id_;

    auto image_msg = cv_bridge::CvImage(header, "bgr8", bgr).toImageMsg();
    image_pub_->publish(*image_msg);

    autoaim_msgs::msg::Orienta imu_msg;
    imu_msg.w = static_cast<float>(q.w());
    imu_msg.x = static_cast<float>(q.x());
    imu_msg.y = static_cast<float>(q.y());
    imu_msg.z = static_cast<float>(q.z());
    imu_msg.dm_w = 0.0f;
    imu_msg.dm_x = 0.0f;
    imu_msg.dm_y = 0.0f;
    imu_msg.dm_z = 0.0f;
    imu_pub_->publish(imu_msg);

    has_published_ = true;
    last_pub_stamp_ = timestamp;

    frame_count_++;
    frame_count_window_++;

    const auto now = std::chrono::steady_clock::now();
    if (now - last_log_time_ >= std::chrono::seconds(1)) {
      const double elapsed = std::chrono::duration<double>(now - last_log_time_).count();
      const double fps = elapsed > 0.0 ? frame_count_window_ / elapsed : 0.0;
      utils::logger()->info(
        "[Record] 已发布 {} 帧，当前 {:.1f} fps（姿态缺口丢弃 {} 帧）",
        frame_count_, fps, dropped_pose_frames_);
      last_log_time_ = now;
      frame_count_window_ = 0;
    }
  }

  request_stop();
  stop_bridge_spinner();
  utils::logger()->info(
    "[Record] 录制结束，共发布 {} 帧（姿态缺口丢弃 {} 帧）", frame_count_, dropped_pose_frames_);
  utils::logger()->warn("[Record] 注意四元数顺序为 wxyz");
  return 0;
}

void RecordApp::request_stop()
{
  if (!quit_.exchange(true)) {
    if (gimbal_) {
      gimbal_->stop();
    }
    if (camera_) {
      camera_->stop();
    }
    if (bridge_executor_) {
      bridge_executor_->cancel();
    }
    utils::logger()->info("[Record] 正在停止...");
  }
}

}  // namespace Application

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  const std::vector<std::string> clean_args = rclcpp::remove_ros_arguments(argc, argv);

  bool show_help = false;
  bool config_set = false;
  std::string config_path =
    std::filesystem::current_path().string() + "/src/config/standard3.yaml";

  for (std::size_t i = 1; i < clean_args.size(); ++i) {
    const std::string & arg = clean_args[i];
    if (arg == "-h" || arg == "--help" || arg == "help") {
      show_help = true;
      break;
    }
    if (!arg.empty() && arg[0] != '-' && !config_set) {
      config_path = arg;
      config_set = true;
      continue;
    }
    utils::logger()->warn("[Record] 忽略未识别参数: {}", arg);
  }

  if (show_help) {
    std::cout
      << "用法: ros2 run test_pipeline record_node [config-path] [--ros-args -p key:=val ...]\n"
      << "默认 config-path: src/config/standard3.yaml\n\n"
      << "ROS 参数（通过 --ros-args -p key:=val 传入）:\n"
      << "  imu_source                   : gimbal | dm_imu | bridge (默认 gimbal；哨兵传 bridge)\n"
      << "  publish_fps                  : 抽帧发布帧率 Hz (默认 60.0，<=0 表示全发)\n"
      << "  image_topic                  : 图像话题 (默认 /image_raw)\n"
      << "  imu_topic                    : 四元数话题 (默认 /imu/quaternion)\n"
      << "  frame_id                     : 图像 frame_id (默认 camera_optical_frame)\n"
      << "  bridge_state_timeout_s       : bridge 姿态超时秒数 (默认 0.3)\n"
      << "  bridge_imu_clamp_tolerance_s : bridge 插值夹紧容差秒数 (默认 0.02)\n";
    rclcpp::shutdown();
    return 0;
  }

  std::signal(SIGINT, Application::handle_signal);
  std::signal(SIGTERM, Application::handle_signal);

  int ret = 1;
  try {
    Application::RecordApp app(app_config::AppConfig::load(config_path));
    ret = app.run();
  } catch (const std::exception & e) {
    utils::logger()->error("[Record] 程序异常终止: {}", e.what());
    ret = 1;
  }

  if (rclcpp::ok()) {
    rclcpp::shutdown();
  }
  return ret;
}
