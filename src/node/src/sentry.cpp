#include "sentry.hpp"

#include <csignal>
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <exception>
#include <filesystem>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/core/utility.hpp>

#include "app_config/app_config.hpp"
#include "logger.hpp"
#include "draw_tools.hpp"

namespace Application
{
namespace
{
std::atomic<bool> g_stop_requested{false};

SentryRunMode parse_run_mode(const std::string & value)
{
  if (value == "direct") {
    return SentryRunMode::Direct;
  }
  if (value == "bridge") {
    return SentryRunMode::Bridge;
  }
  throw std::invalid_argument("run_mode 只能是 direct 或 bridge");
}

void handle_signal(int)
{
  g_stop_requested.store(true);
}

bool has_usable_display()
{
  const char * disp = std::getenv("DISPLAY");
  return disp != nullptr && disp[0] != '\0';
}

void log_app_config(const std::string & prefix, const app_config::AppConfig & app_config)
{
  utils::logger()->info("[{}] config.absolute_path = {}", prefix, app_config.source_path);
  utils::logger()->info("[{}] config.file_size     = {} bytes", prefix, app_config.source_file_size);
  utils::logger()->info(
    "[{}] config.last_write_time_raw = {}", prefix, app_config.source_last_write_raw);
}

}  // namespace

PipelineApp::PipelineApp(const app_config::AppConfig & app_config)
: start_time_(std::chrono::steady_clock::now()),
  last_delay_log_time_(std::chrono::steady_clock::now()),
  last_state_wait_log_time_(std::chrono::steady_clock::now())
{
  ros_node_ = std::make_shared<rclcpp::Node>("sentry_node");
  // 哨兵默认走 bridge 模式（由 sentry_bridge 独占 /dev/gimbal，兼容单调自瞄与导航共机）；
  // legacy direct 模式保留显式参数回退并打印弃用告警。
  run_mode_name_ = ros_node_->declare_parameter<std::string>("run_mode", "bridge");
  run_mode_ = parse_run_mode(run_mode_name_);
  enable_visualization_ = ros_node_->declare_parameter<bool>(
    "enable_visualization", false);
  if (enable_visualization_ && !has_usable_display()) {
    utils::logger()->warn(
      "[Pipeline] 未检测到 DISPLAY 环境变量，已自动降级无头模式 (enable_visualization=false)");
    enable_visualization_ = false;
  }
  enable_record_stream_ = ros_node_->declare_parameter<bool>(
    "enable_record_stream", false);
  record_trigger_on_engage_ = ros_node_->declare_parameter<bool>(
    "record_trigger_on_engage", false);
  record_pre_buffer_sec_ = ros_node_->declare_parameter<double>(
    "record_pre_buffer_sec", record_pre_buffer_sec_);
  record_post_hold_sec_ = ros_node_->declare_parameter<double>(
    "record_post_hold_sec", record_post_hold_sec_);
  record_fps_ = ros_node_->declare_parameter<double>("record_fps", record_fps_);
  record_image_topic_ = ros_node_->declare_parameter<std::string>(
    "record_image_topic", record_image_topic_);
  record_imu_topic_ = ros_node_->declare_parameter<std::string>(
    "record_imu_topic", record_imu_topic_);
  record_frame_id_ = ros_node_->declare_parameter<std::string>(
    "record_frame_id", record_frame_id_);
  if (!std::isfinite(record_fps_)) {
    throw std::invalid_argument("record_fps 必须是有限实数（<=0 表示不抽帧全发）");
  }
  if (!std::isfinite(record_pre_buffer_sec_) || record_pre_buffer_sec_ < 0.0 || record_pre_buffer_sec_ > 15.0) {
    throw std::invalid_argument("record_pre_buffer_sec 必须在 [0.0, 15.0] s 内");
  }
  if (!std::isfinite(record_post_hold_sec_) || record_post_hold_sec_ < 0.0 || record_post_hold_sec_ > 15.0) {
    throw std::invalid_argument("record_post_hold_sec 必须在 [0.0, 15.0] s 内");
  }
  const double bridge_state_timeout_s =
    ros_node_->declare_parameter<double>("bridge_state_timeout_s", 0.3);
  const double bridge_imu_clamp_tolerance_s =
    ros_node_->declare_parameter<double>("bridge_imu_clamp_tolerance_s", 0.02);
  enable_self_vel_comp_ =
    ros_node_->declare_parameter<bool>("enable_self_vel_comp", false);
  const std::string odom_topic =
    ros_node_->declare_parameter<std::string>("odom_topic", "/odom");
  const double odom_timeout_s =
    ros_node_->declare_parameter<double>("odom_timeout_s", 0.35);
  const double max_self_speed_mps =
    ros_node_->declare_parameter<double>("max_self_speed_mps", 5.0);
  const double odom_yaw_offset_rad =
    ros_node_->declare_parameter<double>("odom_yaw_offset_rad", 0.0);
  const double odom_lpf_alpha =
    ros_node_->declare_parameter<double>("odom_lpf_alpha", 0.6);
  const auto odom_gimbal_lever_arm_vec =
    ros_node_->declare_parameter<std::vector<double>>("odom_gimbal_lever_arm", {0.0, 0.0, 0.0});
  muzzle_lever_arm_m_ =
    ros_node_->declare_parameter<double>("muzzle_lever_arm_m", 0.0);
  if (
    odom_gimbal_lever_arm_vec.size() != 3 ||
    !std::isfinite(odom_gimbal_lever_arm_vec[0]) ||
    !std::isfinite(odom_gimbal_lever_arm_vec[1]) ||
    !std::isfinite(odom_gimbal_lever_arm_vec[2])) {
    throw std::invalid_argument("odom_gimbal_lever_arm 必须是长度为 3 的有限实数数组 [x, y, z]");
  }
  if (!std::isfinite(muzzle_lever_arm_m_) || muzzle_lever_arm_m_ < 0.0 || muzzle_lever_arm_m_ > 1.0) {
    throw std::invalid_argument("muzzle_lever_arm_m 必须在 [0.0, 1.0] m 内");
  }
  if (!std::isfinite(bridge_state_timeout_s) || bridge_state_timeout_s <= 0.0) {
    throw std::invalid_argument("bridge_state_timeout_s 必须是有限正数");
  }
  if (!std::isfinite(bridge_imu_clamp_tolerance_s) || bridge_imu_clamp_tolerance_s < 0.0) {
    throw std::invalid_argument("bridge_imu_clamp_tolerance_s 必须是有限非负数");
  }
  if (!std::isfinite(odom_timeout_s) || odom_timeout_s <= 0.0) {
    throw std::invalid_argument("odom_timeout_s 必须是有限正数");
  }
  if (!std::isfinite(max_self_speed_mps) || max_self_speed_mps <= 0.0) {
    throw std::invalid_argument("max_self_speed_mps 必须是有限正数");
  }
  if (!std::isfinite(odom_yaw_offset_rad)) {
    throw std::invalid_argument("odom_yaw_offset_rad 必须是有限实数");
  }
  if (!std::isfinite(odom_lpf_alpha) || odom_lpf_alpha < 0.05 || odom_lpf_alpha > 1.0) {
    throw std::invalid_argument("odom_lpf_alpha 必须在 [0.05, 1.0] 内");
  }
  bridge_state_timeout_ = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
    std::chrono::duration<double>(bridge_state_timeout_s));
  log_app_config("Pipeline", app_config);

  camera_uncalibrated_ = app_config.solver.camera_intri.uncalibrated;
  if (camera_uncalibrated_) {
    utils::logger()->error(
      "[Pipeline] 警告：当前相机内参 profile='{}' 标记为 uncalibrated: true（理论占位初值）！"
      "已进入只读安全模式（硬锁 control=false, fire=false，仅保留感知、可视化与 /debug /target 诊断输出）；"
      "请先完成内参标定并删除 uncalibrated: true 后再启用云台控制与火控",
      app_config.camera.lens);
  }

  // Debug Topics
  debug_pub_ = ros_node_->create_publisher<autoaim_msgs::msg::Debug>(
    "debug", rclcpp::QoS(10));
  orientation_pub_ = ros_node_->create_publisher<autoaim_msgs::msg::Orienta>(
    "orientation", rclcpp::QoS(10));
  target_pub_ = ros_node_->create_publisher<autoaim_msgs::msg::Target>(
    "target", rclcpp::QoS(10));

  DebugStreamConfig dbg_cfg;
  dbg_cfg.enabled = ros_node_->declare_parameter<bool>("enable_debug_stream", true);
  dbg_cfg.image_topic =
    ros_node_->declare_parameter<std::string>("debug_image_topic", "/debug/image/compressed");
  dbg_cfg.health_topic =
    ros_node_->declare_parameter<std::string>("health_topic", "/autoaim/health");
  dbg_cfg.fps = ros_node_->declare_parameter<double>("debug_stream_fps", 15.0);
  dbg_cfg.scale = ros_node_->declare_parameter<double>("debug_stream_scale", 0.5);
  dbg_cfg.jpeg_quality = ros_node_->declare_parameter<int>("debug_stream_jpeg_quality", 75);
  debug_stream_ = std::make_unique<DebugStreamPublisher>(ros_node_, dbg_cfg);

  RingBagConfig rb_cfg;
  rb_cfg.enabled = ros_node_->declare_parameter<bool>("enable_ring_bag", false);
  rb_cfg.output_dir = ros_node_->declare_parameter<std::string>("ring_bag_dir", "bags/ring");
  rb_cfg.pre_buffer_sec = ros_node_->declare_parameter<double>("ring_bag_pre_sec", 3.0);
  rb_cfg.post_hold_sec = ros_node_->declare_parameter<double>("ring_bag_post_sec", 3.0);
  rb_cfg.max_pre_buffer_mb = ros_node_->declare_parameter<double>("ring_bag_max_mb", 256.0);
  rb_cfg.min_free_disk_gb = ros_node_->declare_parameter<double>("ring_bag_min_free_gb", 2.0);
  rb_cfg.fps = ros_node_->declare_parameter<double>("ring_bag_fps", 30.0);
  rb_cfg.frame_id = record_frame_id_;
  if (rb_cfg.enabled && enable_record_stream_) {
    utils::logger()->warn(
      "[Pipeline] enable_ring_bag 与 enable_record_stream 同时开启会双倍占用预缓冲内存，建议日常仅开启其一");
  }
  ring_bag_ = std::make_unique<RingBagRecorder>(rb_cfg);

  camera_ = std::make_unique<camera::Camera>(app_config.camera);
  detector_ = std::make_unique<armor_auto_aim::Detector>(app_config.detector);
  solver_ = std::make_unique<solver::Solver>(app_config.solver);
  yaw_optimizer_ = solver_->getYawOptimizer();
  tracker_ = std::make_unique<tracker::Tracker>(app_config.tracker, *solver_);
  planner_ = std::make_unique<plan::Planner>(app_config.planner);
  shooter_ = std::make_unique<shooter::Shooter>(app_config.shooter);

  if (run_mode_ == SentryRunMode::Direct) {
    utils::logger()->warn(
      "[Pipeline] run_mode=direct 已弃用（哨兵串口统一由 sentry_bridge wire v4 独占）；"
      "日常单调请使用 sentry_bridge autoaim_debug.launch.py + run_mode:=bridge");
    if (enable_self_vel_comp_) {
      utils::logger()->warn(
        "[Pipeline] run_mode=direct 下未启动 ROS Bridge 回调线程，enable_self_vel_comp:=true 不会生效");
    }
    sentry_ = std::make_unique<io::Sentry>(app_config.sentry);
  } else {
    if (app_config.sentry.q_calib) {
      bridge_q_calib_ = app_config.sentry.q_calib->normalized();
      utils::logger()->info(
        "[Pipeline/Bridge] q_calib = ({:.6f}, {:.6f}, {:.6f}, {:.6f})",
        bridge_q_calib_.w(), bridge_q_calib_.x(), bridge_q_calib_.y(), bridge_q_calib_.z());
    } else {
      bridge_q_calib_ = Eigen::Quaterniond::Identity();
      utils::logger()->info("[Pipeline/Bridge] q_calib = identity (未配置 q_calib)");
    }
    bridge_image_imu_offset_ = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(app_config.sentry.image_imu_offset));
    bridge_imu_buffer_ = std::make_unique<tools::ImuSnapshotBuffer>(
      1000, bridge_imu_clamp_tolerance_s);
    utils::logger()->info(
      "[Pipeline/Bridge] image_imu_offset = {:.6f} s, state_timeout = {:.3f} s, imu_clamp = {:.3f} s",
      app_config.sentry.image_imu_offset, bridge_state_timeout_s, bridge_imu_clamp_tolerance_s);

    gimbal_cmd_pub_ = ros_node_->create_publisher<autoaim_msgs::msg::GimbalCmd>(
      "/gimbal/cmd", rclcpp::QoS(10));
    gimbal_state_sub_ = ros_node_->create_subscription<autoaim_msgs::msg::GimbalState>(
      "/gimbal/state", rclcpp::SensorDataQoS(),
      [this](const autoaim_msgs::msg::GimbalState::SharedPtr msg) {
        gimbal_state_callback(msg);
      });

    if (enable_self_vel_comp_) {
      utils::SelfVelocityEstimator::Config vel_cfg;
      vel_cfg.timeout_s = odom_timeout_s;
      vel_cfg.max_speed_mps = max_self_speed_mps;
      vel_cfg.yaw_offset_rad = odom_yaw_offset_rad;
      vel_cfg.lpf_alpha = odom_lpf_alpha;
      vel_cfg.gimbal_lever_arm_child = Eigen::Vector3d(
        odom_gimbal_lever_arm_vec[0], odom_gimbal_lever_arm_vec[1], odom_gimbal_lever_arm_vec[2]);
      self_vel_estimator_ = std::make_unique<utils::SelfVelocityEstimator>(vel_cfg);
      odom_sub_ = ros_node_->create_subscription<nav_msgs::msg::Odometry>(
        odom_topic, rclcpp::SensorDataQoS(),
        [this](const nav_msgs::msg::Odometry::SharedPtr msg) {
          odom_callback(msg);
        });
      utils::logger()->info(
        "[Pipeline/Bridge] 已启用自车速度前馈补偿: topic={} timeout={:.3f}s max_speed={:.2f}m/s yaw_offset={:.4f}rad alpha={:.2f} lever=[{:.3f},{:.3f},{:.3f}]m muzzle={:.3f}m",
        odom_topic, odom_timeout_s, max_self_speed_mps, odom_yaw_offset_rad, odom_lpf_alpha,
        vel_cfg.gimbal_lever_arm_child.x(), vel_cfg.gimbal_lever_arm_child.y(),
        vel_cfg.gimbal_lever_arm_child.z(), muzzle_lever_arm_m_);
    }
  }

  if (enable_record_stream_) {
    auto record_qos = rclcpp::QoS(rclcpp::KeepLast(50)).reliable();
    record_image_pub_ = ros_node_->create_publisher<sensor_msgs::msg::Image>(
      record_image_topic_, record_qos);
    record_imu_pub_ = ros_node_->create_publisher<autoaim_msgs::msg::Orienta>(
      record_imu_topic_, record_qos);
    utils::logger()->info(
      "[Pipeline/Record] 已启用在线同步录包发布: image={} imu={} fps={} mode={}",
      record_image_topic_, record_imu_topic_,
      record_fps_ > 0.0 ? std::to_string(static_cast<int>(record_fps_)) + " (抽帧)"
                        : std::string("全发"),
      record_trigger_on_engage_
        ? fmt::format("接敌环形触发(pre={:.1f}s,post={:.1f}s)", record_pre_buffer_sec_, record_post_hold_sec_)
        : std::string("全量直通"));
  }

  visualization_frame_counter_.store(0);

  if (enable_visualization_) {
    utils::logger()->info("[Pipeline] 启用实时可视化输出");
  } else {
    utils::logger()->info("[Pipeline] 可视化已关闭");
  }

  utils::logger()->info(
    "[Pipeline] 模块初始化完成，运行模式: {}", run_mode_name_);
}

PipelineApp::~PipelineApp()
{
  request_stop();
  join_threads();
}

int PipelineApp::run()
{
  if (g_stop_requested.load() || !rclcpp::ok()) {
    return 0;
  }
  start_threads();
  std::string last_state = tracker_->state();
  const bool is_mindvision = (camera_ && camera_->camera_type() == "mindvision");
  auto detect_fps_tick = std::chrono::steady_clock::now();
  int detect_fps_frames = 0;
  std::optional<tracker::TargetVariant> latest_roi_target;
  std::chrono::steady_clock::time_point latest_roi_target_time{};
  std::optional<cv::Point2f> last_matched_center;
  int roi_temp_lost_frames = 0;

  while (!quit_.load()) {
    if (g_stop_requested.load()) {
      break;
    }

    cv::Mat img;
    std::chrono::steady_clock::time_point timestamp;
    double timestamp_sec{0.0};
    Eigen::Quaterniond orientation{Eigen::Quaterniond::Identity()};

    if (!camera_->read(img, timestamp, std::chrono::milliseconds(100))) {
      continue;
    }

    // camera shutdown 后 read() 会返回空帧，检查退出
    if (quit_.load() || g_stop_requested.load() || img.empty()) {
      break;
    }

    if (!has_runtime_state()) {
      auto now = std::chrono::steady_clock::now();
      if (utils::delta_time(now, last_state_wait_log_time_) >= 1.0) {
        utils::logger()->warn("[Pipeline] 尚未收到有效状态输入，等待中...");
        last_state_wait_log_time_ = now;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      continue;
    }

    DebugPacket debug_packet;
    timestamp_sec = utils::delta_time(timestamp, start_time_);

    // 统一全链路为真实 BGR8（HikCamera 拜耳解码已直出 BGR，仅 MindVision/灰度图做一次转换）
    if (is_mindvision && img.channels() == 3) {
      cv::cvtColor(img, debug_packet.bgr_image, cv::COLOR_RGB2BGR);
    } else if (img.channels() == 1) {
      cv::cvtColor(img, debug_packet.bgr_image, cv::COLOR_GRAY2BGR);
    } else {
      debug_packet.bgr_image = img;
    }

    auto orientation_opt = runtime_orientation(timestamp);
    if (!orientation_opt) {
      // Direct 模式无有效 IMU 样本：丢弃该帧，不用错误姿态污染 EKF。
      continue;
    }
    orientation = *orientation_opt;

    if (orientation_pub_) {
      auto msg = autoaim_msgs::msg::Orienta{};
      msg.w = orientation.w(),
      msg.x = orientation.x(),
      msg.y = orientation.y(),
      msg.z = orientation.z(),
      // msg.dm_w = dm_orientation.w(),
      // msg.dm_x = dm_orientation.x(),
      // msg.dm_y = dm_orientation.y(),
      // msg.dm_z = dm_orientation.z(),
      msg.dm_w = 0,
      msg.dm_x = 0,
      msg.dm_y = 0,
      msg.dm_z = 0,        
      orientation_pub_->publish(msg);
    }

    solver_->updateIMU(orientation, timestamp_sec);

    // 在 YOLO 推理前即对齐真实图像曝光时刻（同步扣除 bridge_image_imu_offset_）采样自车速度，
    // 避免长推理导致负 age_s 误触发 fail-closed 或读入未来速度
    const auto exposure_stamp =
      (run_mode_ == SentryRunMode::Bridge) ? (timestamp - bridge_image_imu_offset_) : timestamp;
    const Eigen::Vector3d track_self_vel =
      (enable_self_vel_comp_ && self_vel_estimator_)
        ? self_vel_estimator_->step_average_velocity(exposure_stamp)
        : Eigen::Vector3d::Zero();

    // 基于 EKF 目标状态 + 本帧最新云台姿态重投影动态 ROI（detecting / tracking / 短暂 temp_lost <= 3 帧维持）：
    // 彻底免疫 6 m 起跟失锁、单帧受击闪烁/数字误判失焦雪崩与友军/他车占窗
    constexpr int kMaxTempLostRoiFrames = 3;
    std::optional<cv::Point2f> roi_hint;
    const std::string pre_track_state = tracker_->state();
    if (
      latest_roi_target.has_value() &&
      (pre_track_state == "tracking" || pre_track_state == "detecting" ||
       (pre_track_state == "temp_lost" && roi_temp_lost_frames <= kMaxTempLostRoiFrames))) {
      const double roi_dt = utils::delta_time(timestamp, latest_roi_target_time);
      roi_hint = tracker::predict_roi_center_hint(
        *latest_roi_target, roi_dt, *solver_, debug_packet.bgr_image.cols,
        debug_packet.bgr_image.rows, track_self_vel);
      if (!roi_hint.has_value() && pre_track_state == "detecting" &&
          std::isfinite(roi_dt) && roi_dt >= -0.05 && roi_dt <= 0.1) {
        roi_hint = last_matched_center;
      }
    }

    auto armor = detector_->detect(debug_packet.bgr_image, roi_hint, nullptr, tracker_->enemy_color());

    std::list<armor_auto_aim::Armor> armor_list(
      armor.begin(), armor.end());
    auto targets = tracker_->track(armor_list, timestamp, true, track_self_vel);

    const std::string post_track_state = tracker_->state();
    ++detect_fps_frames;
    {
      const auto now_fps = std::chrono::steady_clock::now();
      const double el = std::chrono::duration<double>(now_fps - detect_fps_tick).count();
      if (el >= 0.5) {
        detect_fps_.store(static_cast<double>(detect_fps_frames) / el, std::memory_order_relaxed);
        detect_fps_frames = 0;
        detect_fps_tick = now_fps;
      }
    }

    if (ring_bag_ && ring_bag_->enabled()) {
      ring_bag_->push_frame(
        debug_packet.bgr_image, timestamp, orientation, post_track_state != "lost");
    }

    if (enable_record_stream_ && record_image_pub_ && record_imu_pub_) {
      bool should_record = true;
      if (record_fps_ > 0.0 && has_record_published_) {
        const double min_interval_s = 1.0 / record_fps_;
        const double since_last =
          std::chrono::duration<double>(timestamp - last_record_stamp_).count();
        if (since_last < min_interval_s) {
          should_record = false;
        }
      }
      if (should_record) {
        RecordPacket rec;
        rec.raw_image = img.clone();
        rec.timestamp = timestamp;
        rec.orientation = orientation;
        rec.engaged = (post_track_state != "lost");
        rec.valid = true;
        record_queue_.push(std::move(rec));
        has_record_published_ = true;
        last_record_stamp_ = timestamp;
      }
    }

    if (!targets.empty() && (post_track_state == "tracking" || post_track_state == "detecting" ||
                             post_track_state == "temp_lost")) {
      latest_roi_target = targets.front();
      latest_roi_target_time = timestamp;
      roi_temp_lost_frames = (post_track_state == "temp_lost") ? (roi_temp_lost_frames + 1) : 0;
      const auto tracked_name = std::visit([](const auto & t) { return t.name; }, targets.front());
      const auto tracked_type = std::visit([](const auto & t) { return t.armor_type; }, targets.front());
      last_matched_center.reset();
      for (const auto & a : armor_list) {
        if (a.name == tracked_name && a.type == tracked_type) {
          last_matched_center = a.center;
          break;
        }
      }
    } else {
      latest_roi_target.reset();
      last_matched_center.reset();
      roi_temp_lost_frames = 0;
    }

    // 图像<->IMU 偏移标定：核对 last_pnp.success 且本帧确实执行过 PnP
    // （注意 tracker.cpp 传给 solver_.processArmor() 的是 steady_clock 绝对秒数而非相对 start_time_ 的秒数）。
    {
      const double steady_epoch_sec =
        std::chrono::duration<double>(timestamp.time_since_epoch()).count();
      const auto last_pnp = solver_->getLastPnPResult();
      const auto last_pose = solver_->getLastpose();
      if (last_pnp.success && std::abs(last_pose.timestamp - steady_epoch_sec) < 1e-6) {
        const float armor_yaw = static_cast<float>(last_pose.world_spherical.yaw);
        const float gimbal_yaw = static_cast<float>(solver_->getCurrentAngles().yaw);
        if (std::isfinite(armor_yaw) && std::isfinite(gimbal_yaw)) {
          std::lock_guard<std::mutex> lk(raw_calib_mutex_);
          raw_calib_armor_yaw_ = armor_yaw;
          raw_calib_gimbal_yaw_ = gimbal_yaw;
          ++raw_calib_seq_;
        }
      }
    }

    if (!targets.empty())
      target_queue.push(targets.front());
    else
      target_queue.push(std::nullopt);


    // 无头压缩流模式下提前按目标 fps 节流，跳过 85% 冗余重投影与 HUD 绘制；零订阅时完全零开销
    const bool need_debug_stream =
      enable_visualization_ || (debug_stream_ && debug_stream_->should_publish_image_now());
    if (need_debug_stream) {
      debug_packet.has_state = has_runtime_state();
      if (debug_packet.has_state) {
        debug_packet.bullet_speed = runtime_state().bullet_speed;
      }
      debug_packet.enemy_color =
        (tracker_->enemy_color() == armor_auto_aim::Color::red) ? "RED" : "BLUE";

      debug_packet.reprojected_armors.reserve(targets.size() * 4);
      for (const auto & target : targets) {
        if (debug_packet.model_label == "-") {
          if (const auto * normal = std::get_if<predict::Target>(&target)) {
            debug_packet.model_label =
              (normal->active_model() == predict::TrackingModelType::SingleArmor)
                ? "SingleArmor"
                : "Vehicle";
          } else {
            debug_packet.model_label = "Outpost";
          }
          std::visit([&debug_packet](const auto & t) {
            const auto x = t.ekf_x();
            if (x.size() >= 6) {
              debug_packet.target_dist_m = std::sqrt(x[0] * x[0] + x[2] * x[2] + x[4] * x[4]);
            }
            if (x.size() >= 8) {
              debug_packet.target_omega_rad_s = x[7];
            }
          }, target);
        }

        const auto armor_xyza_list = std::visit(
          [](const auto & t) { return t.armor_xyza_list(); }, target);
        const auto armor_type = std::visit(
          [](const auto & t) { return t.armor_type; }, target);
        const auto target_name = std::visit(
          [](const auto & t) { return t.name; }, target);

        const auto * normal_target = std::get_if<predict::Target>(&target);
        for (std::size_t plate_id = 0; plate_id < armor_xyza_list.size(); ++plate_id) {
          const auto & xyza = armor_xyza_list[plate_id];
          Eigen::Vector3d world_point(xyza.x(), xyza.y(), xyza.z());
          auto image_points =
            yaw_optimizer_->reproject_armor_out(world_point, xyza[3], armor_type, target_name);

          if (image_points.size() == 4) {
            Visualization vis_armor;
            std::copy(image_points.begin(), image_points.end(), vis_armor.corners.begin());
            vis_armor.name = target_name;
            vis_armor.type = armor_type;
            vis_armor.synthetic = normal_target &&
              normal_target->active_model() == predict::TrackingModelType::SingleArmor &&
              static_cast<int>(plate_id) != normal_target->last_id;
            debug_packet.reprojected_armors.push_back(vis_armor);
          }
        }
      }
    }

    debug_packet.tracker_state = tracker_->state();
    debug_packet.valid = true;

    if (need_debug_stream) {
      visualization_queue.push(std::move(debug_packet));
    }

    if (debug_packet.tracker_state != last_state) {
      utils::logger()->info(
        "[Pipeline] Tracker状态切换: {} -> {}", last_state, debug_packet.tracker_state);
      last_state = debug_packet.tracker_state;
    }
  }

  request_stop();
  join_threads();
  return 0;
}

void PipelineApp::request_stop()
{
  if (!quit_.exchange(true)) {
    // 关闭所有队列，唤醒阻塞在 pop/front 上的线程
    visualization_queue.shutdown();
    record_queue_.shutdown();
    target_queue.shutdown();
    if (ring_bag_) {
      ring_bag_->request_stop();
    }

    // 停止 sentry，唤醒阻塞在 q() 中的主线程
    if (run_mode_ == SentryRunMode::Direct && sentry_) {
      sentry_->stop();
    }

    // 关闭相机，使 camera_->read() 不再阻塞
    if (camera_) {
      camera_->stop();
    }

    // 唤醒阻塞在 bridge_executor_->spin() 中的 ROS 回调线程
    if (bridge_executor_) {
      bridge_executor_->cancel();
    }

    utils::logger()->info("[Pipeline] 正在停止...");
  }
}

void PipelineApp::start_threads()
{
  quit_.store(false);
  visualization_frame_counter_.store(0);
  if (planner_) {
    planner_thread_ = std::thread(&PipelineApp::planner_loop, this);
  }
  if (enable_visualization_ || (debug_stream_ && debug_stream_->enabled())) {
    visualization_thread_ = std::thread(&PipelineApp::visualization_loop, this);
  }
  if (enable_record_stream_) {
    record_thread_ = std::thread(&PipelineApp::record_loop, this);
  }
  if (run_mode_ == SentryRunMode::Bridge) {
    bridge_executor_ = std::make_unique<rclcpp::executors::SingleThreadedExecutor>();
    bridge_executor_->add_node(ros_node_);
    bridge_executor_has_node_ = true;
    spin_thread_ = std::thread([this]() {
      // 有界 waitset 等待 + 显式检查 quit_，兼顾事件驱动低延迟唤醒与 0 死锁退出
      // （消除 cancel() 早于 spin() 置位 spinning 标志时的永久阻塞竞态）。
      while (!quit_.load() && !g_stop_requested.load() && rclcpp::ok()) {
        bridge_executor_->spin_once(std::chrono::milliseconds(50));
      }
    });
  }
}

void PipelineApp::join_threads()
{
  const bool joined_planner = planner_thread_.joinable();
  if (joined_planner) {
    planner_thread_.join();
  }
  // 规划线程完全退出后发送安全停控包，避免总线上残留最后一帧追踪/开火指令
  if (joined_planner) {
    const auto gs = runtime_state();
    if (run_mode_ == SentryRunMode::Bridge && gimbal_cmd_pub_ && rclcpp::ok()) {
      plan::Plan hold_plan{};
      hold_plan.control = false;
      hold_plan.fire = false;
      output_control(hold_plan, gs);
    } else if (run_mode_ == SentryRunMode::Direct && sentry_) {
      const float hy = std::isfinite(gs.yaw) ? gs.yaw : 0.0f;
      const float hp = std::isfinite(gs.pitch) ? gs.pitch : 0.0f;
      for (int i = 0; i < 3; ++i) {
        sentry_->send(static_cast<uint8_t>(0), hy, hp, 0.0f, 0.0f, 0.0f);
      }
    }
  }
  if (visualization_thread_.joinable()) {
    visualization_thread_.join();
  }
  if (record_thread_.joinable()) {
    record_thread_.join();
  }
  if (ring_bag_) {
    ring_bag_->stop_and_join();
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

void PipelineApp::visualization_loop()
{
  utils::logger()->info(
    "[Pipeline] 调试渲染线程启动 (local_window={}, compressed_stream={})",
    enable_visualization_, debug_stream_ && debug_stream_->enabled());
  bool window_created = false;
  if (enable_visualization_) {
    try {
      cv::namedWindow(visualization_window_name_, cv::WINDOW_NORMAL);
      window_created = true;
    } catch (const cv::Exception & e) {
      utils::logger()->error("[Pipeline] 创建可视化窗口失败，降级仅保留按需压缩流: {}", e.what());
      window_created = false;
    }
  }

  auto last_fps_tick = std::chrono::steady_clock::now();
  int fps_frames = 0;
  double vis_fps = 0.0;
  // OpenCV 4.5 GTK3 下 WND_PROP_VISIBLE 不受支持并恒返回 -1.0；
  // 仅当曾经观测到 >= 1.0 后再跌落才认定窗口被用户关闭，防止首帧误退。
  bool window_seen_visible = false;

  while (!quit_.load()) {
    if (g_stop_requested.load()) {
      break;
    }

    DebugPacket packet;
    visualization_queue.pop(packet);

    if (!packet.valid || packet.bgr_image.empty()) {
      break;
    }
    const bool want_stream = debug_stream_ && debug_stream_->has_image_subscribers();
    if (!window_created && !want_stream) {
      continue;
    }

    try {
      ++fps_frames;
      const auto now = std::chrono::steady_clock::now();
      const double elapsed = std::chrono::duration<double>(now - last_fps_tick).count();
      if (elapsed >= 0.5) {
        vis_fps = static_cast<double>(fps_frames) / elapsed;
        fps_frames = 0;
        last_fps_tick = now;
      }

      // 独立拷贝真实 BGR 画布，统一本地 imshow 与 web_monitor JPEG 编码色道（零红蓝反色）
      cv::Mat canvas = packet.bgr_image.clone();
      const int frame_index = visualization_frame_counter_.fetch_add(1) + 1;
      const cv::Point dynamic_center(canvas.cols / 2, canvas.rows / 2);
      detector_->visualize_results(canvas, packet.reprojected_armors, dynamic_center, frame_index);

      // 最小只读状态 HUD（不改变控制逻辑，便于台架一眼定位状态与硬锁）
      std::vector<std::pair<std::string, cv::Scalar>> hud_lines;
      if (camera_uncalibrated_) {
        hud_lines.emplace_back(
          "LOCKED: UNCALIBRATED (control=0 fire=0)", cv::Scalar(0, 0, 255));
      }
      if (!packet.has_state) {
        hud_lines.emplace_back(
          "WARN: NO /gimbal/state (stale/offline)", cv::Scalar(0, 140, 255));
      }
      hud_lines.emplace_back(
        fmt::format(
          "MODE: {} | FPS: {:.1f} | IMU: {} | Vb: {:.1f} m/s",
          run_mode_name_, vis_fps, packet.has_state ? "OK" : "WAIT", packet.bullet_speed),
        cv::Scalar(240, 240, 240));
      hud_lines.emplace_back(
        fmt::format(
          "ENEMY: {} | TRK: {} [{}] | D: {:.2f}m w: {:.2f} rad/s",
          packet.enemy_color, packet.tracker_state, packet.model_label,
          packet.target_dist_m, packet.target_omega_rad_s),
        cv::Scalar(220, 255, 220));
      const auto rec_frames = record_published_frames_.load();
      hud_lines.emplace_back(
        fmt::format(
          "OUT: CTRL={} FIRE={} | REC: {} | [q/ESC: quit]",
          last_cmd_control_.load() ? 1 : 0,
          last_cmd_fire_.load() ? 1 : 0,
          enable_record_stream_ ? fmt::format("ON({})", rec_frames) : "OFF"),
        cv::Scalar(220, 235, 255));

      const int line_h = 22;
      const int panel_x = 8;
      const int panel_y = 42;
      const int panel_w = std::min(canvas.cols - 16, 620);
      const int panel_h = static_cast<int>(hud_lines.size()) * line_h + 12;
      if (panel_w > 40 && panel_y + panel_h < canvas.rows) {
        cv::Mat roi = canvas(cv::Rect(panel_x, panel_y, panel_w, panel_h));
        cv::Mat bg(roi.size(), roi.type(), cv::Scalar(15, 15, 15));
        cv::addWeighted(bg, 0.55, roi, 0.45, 0.0, roi);
        int text_y = panel_y + 20;
        for (const auto & item : hud_lines) {
          cv::putText(
            canvas, item.first, cv::Point(panel_x + 8, text_y),
            cv::FONT_HERSHEY_SIMPLEX, 0.55, item.second, 1, cv::LINE_AA);
          text_y += line_h;
        }
      }

      if (want_stream) {
        debug_stream_->maybe_publish_bgr(canvas);
      }

      if (window_created) {
        cv::imshow(visualization_window_name_, canvas);
        const int key = cv::waitKey(1);
        if (key == 'q' || key == 'Q' || key == 27) {
          utils::logger()->info("[Pipeline] 可视化窗口收到退出键，正在停止...");
          request_stop();
          break;
        }
        const double visible = cv::getWindowProperty(visualization_window_name_, cv::WND_PROP_VISIBLE);
        if (visible >= 1.0) {
          window_seen_visible = true;
        } else if (window_seen_visible && visible < 1.0) {
          utils::logger()->info("[Pipeline] 可视化窗口已关闭，正在停止...");
          request_stop();
          break;
        }
      }
    } catch (const std::exception & e) {
      utils::logger()->warn("[Pipeline] 可视化帧处理失败: {}", e.what());
    }
  }

  if (window_created) {
    try {
      cv::destroyWindow(visualization_window_name_);
    } catch (const cv::Exception &) {
    }
  }
  utils::logger()->info("[Pipeline] 可视化线程退出");
}

void PipelineApp::record_loop()
{
  utils::logger()->info("[Pipeline/Record] 同步录包发布线程启动");
  const bool is_mindvision = (camera_ && camera_->camera_type() == "mindvision");
  std::uint64_t total_frames = 0;
  std::uint64_t window_frames = 0;
  auto last_log = std::chrono::steady_clock::now();

  // 接敌环形缓冲触发态状态（仅在 record_trigger_on_engage_ == true 时使用）
  constexpr std::size_t kMaxPreBufferFrames = 240;
  std::deque<RecordPacket> pre_buffer;
  bool ever_engaged = false;
  bool recording_active = false;
  std::chrono::steady_clock::time_point last_engaged_stamp{};

  auto publish_one = [&](const RecordPacket & pkt) {
    cv::Mat bgr;
    if (is_mindvision) {
      cv::cvtColor(pkt.raw_image, bgr, cv::COLOR_RGB2BGR);
    } else if (pkt.raw_image.channels() == 1) {
      cv::cvtColor(pkt.raw_image, bgr, cv::COLOR_GRAY2BGR);
    } else if (!pkt.raw_image.isContinuous()) {
      bgr = pkt.raw_image.clone();
    } else {
      bgr = pkt.raw_image;
    }

    if (bgr.type() != CV_8UC3) {
      utils::logger()->warn(
        "[Pipeline/Record] 跳过非 CV_8UC3 图像帧 (type={})", bgr.type());
      return;
    }

    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
      pkt.timestamp.time_since_epoch()).count();
    const rclcpp::Time stamp(ns, RCL_STEADY_TIME);

    sensor_msgs::msg::Image img_msg;
    img_msg.header.stamp = stamp;
    img_msg.header.frame_id = record_frame_id_;
    img_msg.height = static_cast<std::uint32_t>(bgr.rows);
    img_msg.width = static_cast<std::uint32_t>(bgr.cols);
    img_msg.encoding = "bgr8";
    img_msg.is_bigendian = false;
    img_msg.step = static_cast<std::uint32_t>(bgr.cols * 3);
    const std::size_t bytes = bgr.total() * bgr.elemSize();
    img_msg.data.assign(bgr.data, bgr.data + bytes);

    autoaim_msgs::msg::Orienta imu_msg;
    imu_msg.w = static_cast<float>(pkt.orientation.w());
    imu_msg.x = static_cast<float>(pkt.orientation.x());
    imu_msg.y = static_cast<float>(pkt.orientation.y());
    imu_msg.z = static_cast<float>(pkt.orientation.z());
    imu_msg.dm_w = 0.0f;
    imu_msg.dm_x = 0.0f;
    imu_msg.dm_y = 0.0f;
    imu_msg.dm_z = 0.0f;

    // 严格先发图像再发姿态，保持与 record_node / replay_node 1:1 顺序配对契约
    record_image_pub_->publish(img_msg);
    record_imu_pub_->publish(imu_msg);

    ++total_frames;
    record_published_frames_.store(total_frames);
    ++window_frames;
  };

  while (!quit_.load()) {
    if (g_stop_requested.load()) {
      break;
    }

    RecordPacket packet;
    record_queue_.pop(packet);
    if (!packet.valid || packet.raw_image.empty()) {
      break;
    }

    try {
      if (!record_trigger_on_engage_) {
        publish_one(packet);
      } else if (packet.engaged) {
        if (!recording_active) {
          utils::logger()->info(
            "[Pipeline/Record] 检测到接敌，冲刷环形预缓冲 {} 帧并开始同步录包", pre_buffer.size());
          while (!pre_buffer.empty()) {
            publish_one(pre_buffer.front());
            pre_buffer.pop_front();
          }
          recording_active = true;
        }
        ever_engaged = true;
        last_engaged_stamp = packet.timestamp;
        publish_one(packet);
      } else {
        const bool in_post_hold =
          ever_engaged &&
          std::chrono::duration<double>(packet.timestamp - last_engaged_stamp).count() <=
            record_post_hold_sec_;
        if (recording_active && in_post_hold) {
          publish_one(packet);
        } else {
          if (recording_active) {
            utils::logger()->info(
              "[Pipeline/Record] 脱战尾录 {:.1f}s 完成，恢复环形待机缓冲", record_post_hold_sec_);
            recording_active = false;
          }
          if (record_pre_buffer_sec_ > 0.0) {
            pre_buffer.push_back(std::move(packet));
            while (pre_buffer.size() > kMaxPreBufferFrames) {
              pre_buffer.pop_front();
            }
            const auto newest = pre_buffer.back().timestamp;
            while (
              pre_buffer.size() > 1 &&
              std::chrono::duration<double>(newest - pre_buffer.front().timestamp).count() >
                record_pre_buffer_sec_) {
              pre_buffer.pop_front();
            }
          }
        }
      }

      const auto now = std::chrono::steady_clock::now();
      if (now - last_log >= std::chrono::seconds(5)) {
        const double elapsed = std::chrono::duration<double>(now - last_log).count();
        const double fps = elapsed > 0.0 ? static_cast<double>(window_frames) / elapsed : 0.0;
        utils::logger()->info(
          "[Pipeline/Record] 已发布同步录包 {} 帧，当前 {:.1f} fps (pre_buf={})",
          total_frames, fps, pre_buffer.size());
        last_log = now;
        window_frames = 0;
      }
    } catch (const std::exception & e) {
      utils::logger()->warn("[Pipeline/Record] 同步录包帧发布失败: {}", e.what());
    }
  }

  utils::logger()->info("[Pipeline/Record] 同步录包发布线程退出，共发布 {} 帧", total_frames);
}

void PipelineApp::planner_loop()
{
  utils::logger()->info("[Pipeline] 规划线程启动");
  constexpr auto kPlanPeriod = std::chrono::milliseconds(10);
  auto next_tick = std::chrono::steady_clock::now() + kPlanPeriod;
  const auto sleep_next_tick = [&next_tick, kPlanPeriod]() {
    const auto now = std::chrono::steady_clock::now();
    if (next_tick <= now) {
      // 超期则以当前时刻重锚，避免连续追赶导致控制脉冲拥塞
      next_tick = now + kPlanPeriod;
      return;
    }
    std::this_thread::sleep_until(next_tick);
    next_tick += kPlanPeriod;
  };

  auto plan_fps_tick = std::chrono::steady_clock::now();
  int plan_fps_frames = 0;
  auto publish_health_if_needed = [this]() {
    if (!debug_stream_ || !debug_stream_->should_publish_health_now()) return;
    NodeHealthSnapshot snap;
    snap.node_name = "sentry_node";
    snap.detect_fps = detect_fps_.load(std::memory_order_relaxed);
    snap.plan_fps = plan_fps_.load(std::memory_order_relaxed);
    if (ring_bag_) {
      const auto rs = ring_bag_->status();
      snap.ring_bag_enabled = rs.enabled;
      snap.ring_bag_recording = rs.recording;
      snap.ring_bag_total_bags = rs.total_bags;
      snap.ring_bag_free_gb = rs.free_disk_gb;
    }
    snap.serial_present = (run_mode_ == SentryRunMode::Direct);
    snap.serial_connected = has_runtime_state();
    debug_stream_->maybe_publish_health(snap);
  };

  while (!quit_.load()) {
    if (g_stop_requested.load()) {
      break;
    }

    if (!planner_) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      next_tick = std::chrono::steady_clock::now() + kPlanPeriod;
      continue;
    }

    ++plan_fps_frames;
    {
      const auto now_fps = std::chrono::steady_clock::now();
      const double el = std::chrono::duration<double>(now_fps - plan_fps_tick).count();
      if (el >= 0.5) {
        plan_fps_.store(static_cast<double>(plan_fps_frames) / el, std::memory_order_relaxed);
        plan_fps_frames = 0;
        plan_fps_tick = now_fps;
      }
    }
    publish_health_if_needed();

    if (!has_runtime_state()) {
      // 状态缺失或超时：fail-closed 停止输出追踪与开火，并清空过期目标缓存与选板状态，
      // 防止重连瞬间把断流前残留目标做长跨度外推。
      target_queue.clear();
      planner_->plan(std::optional<tracker::TargetVariant>{std::nullopt}, 0.0);
      if (run_mode_ == SentryRunMode::Bridge && gimbal_cmd_pub_) {
        auto gs = runtime_state();
        plan::Plan hold_plan{};
        hold_plan.control = false;
        hold_plan.fire = false;
        output_control(hold_plan, gs);
      }
      sleep_next_tick();
      continue;
    }

    if (target_queue.empty()) {
      sleep_next_tick();
      continue;
    }

    auto target = target_queue.front();

    auto gs = runtime_state();
    const auto plan_now = std::chrono::steady_clock::now();

    // 相机取流超时/管线卡顿防盲推（与 Tracker 的 temp_lost 解耦）：
    // 1) pipeline_age 基于 max(observed_at, predicted_at)：正常出帧期间不误杀前哨站背面空窗或 50 帧 temp_lost，
    //    一旦相机/检测管线断流超 0.25 s 立即停控（Bridge 与 Direct 模式均发停控包并清零状态位）；
    // 2) obs_age 二级兜底：前哨站 1.50 s / 普通目标 0.60 s。
    constexpr double kPipelineStallTimeoutSec = 0.25;
    if (target.has_value()) {
      const bool is_outpost = std::holds_alternative<predict::OutpostTarget>(*target);
      const double max_obs_stale_sec = is_outpost ? 1.50 : 0.60;
      const auto obs_t = std::visit([](const auto & t) { return t.observed_at(); }, *target);
      const auto pred_t = std::visit([](const auto & t) { return t.predicted_at(); }, *target);
      const auto zero_tp = std::chrono::steady_clock::time_point{};
      const auto fresh_t = (obs_t != zero_tp && pred_t != zero_tp)
                             ? std::max(obs_t, pred_t)
                             : (pred_t != zero_tp ? pred_t : obs_t);
      const double pipeline_age = (fresh_t != zero_tp) ? utils::delta_time(plan_now, fresh_t) : 0.0;
      const double obs_age = (obs_t != zero_tp) ? utils::delta_time(plan_now, obs_t) : 0.0;
      const bool pipeline_stalled = (fresh_t != zero_tp) && (pipeline_age > kPipelineStallTimeoutSec);
      const bool obs_stalled = (obs_t != zero_tp) && (obs_age > max_obs_stale_sec);
      if (pipeline_stalled || obs_stalled) {
        target_queue.clear();
        planner_->plan(std::optional<tracker::TargetVariant>{std::nullopt}, 0.0);
        plan::Plan hold_plan{};
        hold_plan.control = false;
        hold_plan.fire = false;
        if (
          (run_mode_ == SentryRunMode::Bridge && gimbal_cmd_pub_) ||
          (run_mode_ == SentryRunMode::Direct && sentry_)) {
          output_control(hold_plan, gs);
        } else {
          last_cmd_control_.store(false);
          last_cmd_fire_.store(false);
        }
        if (
          last_stale_target_warn_time_ == zero_tp ||
          utils::delta_time(plan_now, last_stale_target_warn_time_) >= 1.0) {
          utils::logger()->warn(
            "[Pipeline] 目标缓存超期 (pipeline_age={:.3f}s>{:.2f}s || obs_age={:.3f}s>{:.2f}s)，fail-closed 停控并清空缓存",
            pipeline_age, kPipelineStallTimeoutSec, obs_age, max_obs_stale_sec);
          last_stale_target_warn_time_ = plan_now;
        }
        sleep_next_tick();
        continue;
      }
    }

    Eigen::Vector3d plan_self_vel =
      (enable_self_vel_comp_ && self_vel_estimator_)
        ? self_vel_estimator_->velocity(plan_now)
        : Eigen::Vector3d::Zero();
    if (enable_self_vel_comp_ && muzzle_lever_arm_m_ > 0.0) {
      plan_self_vel += utils::SelfVelocityEstimator::muzzle_tangential_velocity(
        gs.yaw, gs.pitch, gs.yaw_vel, gs.pitch_vel, muzzle_lever_arm_m_);
    }

    auto plan_result = planner_->plan(target, gs.bullet_speed, plan_now, plan_self_vel);

    // 先做未标定硬锁与有限性安全兜底，再进入 checkfire，避免未标定内参或非有限规划角驱动云台/开火
    const bool plan_finite =
      std::isfinite(static_cast<float>(plan_result.yaw)) &&
      std::isfinite(static_cast<float>(plan_result.pitch));
    const bool safe = !camera_uncalibrated_ && plan_result.control && plan_finite;

    if (safe && target.has_value()) {
      bool enable_shoot = shooter_->checkfire(
        plan_result.check_yaw, plan_result.check_pitch, gs, target.value(),
        plan_result.aim_plate_dist, plan_result.aim_plate_cos_inc);
      plan_result.fire = plan_result.fire && enable_shoot;
    } else {
      plan_result.fire = false;
    }

    const bool fire = plan_result.fire && safe;
    const float send_yaw = safe ? static_cast<float>(plan_result.yaw)
                                : (std::isfinite(gs.yaw) ? gs.yaw : 0.0f);
    const float send_pitch = safe ? static_cast<float>(plan_result.pitch)
                                  : (std::isfinite(gs.pitch) ? gs.pitch : 0.0f);
    const float send_yaw_vel = safe && std::isfinite(static_cast<float>(plan_result.yaw_vel))
                                 ? static_cast<float>(plan_result.yaw_vel) : 0.0f;
    if (!camera_uncalibrated_ && !plan_finite && plan_result.control) {
      utils::logger()->warn(
        "[Pipeline] 安全回退: plan值异常 yaw={:.4f} pitch={:.4f}, 回退到gs yaw={:.4f} pitch={:.4f}",
        plan_result.yaw, plan_result.pitch, gs.yaw, gs.pitch);
    }

    output_control(plan_result, gs);

    // 统计滑动窗口内fire占比
    {
      auto now_fire = std::chrono::steady_clock::now();
      fire_window_.emplace_back(now_fire, fire);
      auto cutoff = now_fire - std::chrono::duration<double>(fire_window_sec_);
      while (!fire_window_.empty() && fire_window_.front().first < cutoff) {
        fire_window_.pop_front();
      }
    }

    if (debug_pub_) {
      // 计算fire_rate（窗口内fire帧占比）
      float fire_rate = 0.0f;
      if (!fire_window_.empty()) {
        int fire_count = 0;
        for (const auto & [t, f] : fire_window_) {
          if (f) fire_count++;
        }
        fire_rate = static_cast<float>(fire_count) / static_cast<float>(fire_window_.size());
      }

      auto now = std::chrono::steady_clock::now();
      float yaw_acc_gimbal = 0.0f;
      float pitch_acc_gimbal = 0.0f;
      if (gs_initialized_) {
        auto dt = std::chrono::duration<float>(now - last_gs_time_).count();
        if (dt > 0.001f) {
          yaw_acc_gimbal = (gs.yaw_vel - last_gs_yaw_vel_) / dt;
          pitch_acc_gimbal = (gs.pitch_vel - last_gs_pitch_vel_) / dt;
        }
      }
      last_gs_yaw_vel_ = gs.yaw_vel;
      last_gs_pitch_vel_ = gs.pitch_vel;
      last_gs_time_ = now;
      gs_initialized_ = true;

      auto msg = autoaim_msgs::msg::Debug{};
      msg.enable_control = safe;
      msg.fire = fire;
      msg.fire_rate = fire_rate;
      msg.yaw_offest = (std::isfinite(send_yaw) && std::isfinite(gs.yaw))
                         ? static_cast<float>(utils::limit_rad(send_yaw - gs.yaw))
                         : 0.0f;
      msg.pitch_offset = (std::isfinite(send_pitch) && std::isfinite(gs.pitch))
                           ? (send_pitch - gs.pitch)
                           : 0.0f;
      msg.yaw = send_yaw;
      msg.pitch = send_pitch;
      msg.yaw_gimbal = gs.yaw;
      msg.pitch_gimbal = gs.pitch;
      msg.bullet_speed = gs.bullet_speed;
      msg.yaw_vel = send_yaw_vel;
      msg.pitch_vel = safe ? static_cast<float>(plan_result.pitch_vel) : 0.0f;
      msg.yaw_acc = safe ? static_cast<float>(plan_result.yaw_acc) : 0.0f;
      msg.pitch_acc = safe ? static_cast<float>(plan_result.pitch_acc) : 0.0f;
      msg.yaw_vel_gimbal = gs.yaw_vel;
      msg.pitch_vel_gimbal = gs.pitch_vel;
      msg.yaw_acc_gimbal = yaw_acc_gimbal;
      msg.pitch_acc_gimbal = pitch_acc_gimbal;

      // 小陀螺观测与选板字段（复用 Debug.msg 既有字段）
      msg.target_valid = target.has_value();
      msg.aim_plate_index = plan_result.aim_plate_index;
      msg.target_yaw = static_cast<float>(plan_result.target_yaw);
      msg.theta = 0.0f;
      msg.omega = 0.0f;
      msg.center_yaw = 0.0f;
      msg.radius = 0.0f;
      msg.single_plate = false;
      if (target.has_value()) {
        std::visit([&msg](const auto & t) {
          const auto x = t.ekf_x();
          if (x.size() >= 9) {
            msg.theta = static_cast<float>(x[6]);
            msg.omega = static_cast<float>(x[7]);
            msg.center_yaw = static_cast<float>(std::atan2(x[2], x[0]));
            msg.radius = static_cast<float>(x[8]);
          }
        }, target.value());
        if (const auto * tracked_target = std::get_if<predict::Target>(&target.value())) {
          msg.single_plate = tracked_target->single_plate_mode;
        }
      }

      // 图像<->IMU 偏移标定：保持最近有效角不归零，仅在新视觉帧首次消费拍置 raw_armor_valid=true
      {
        std::lock_guard<std::mutex> lk(raw_calib_mutex_);
        msg.raw_armor_yaw = raw_calib_armor_yaw_;
        msg.raw_gimbal_yaw = raw_calib_gimbal_yaw_;
        if (raw_calib_seq_ != last_published_raw_seq_) {
          msg.raw_armor_valid = true;
          last_published_raw_seq_ = raw_calib_seq_;
        } else {
          msg.raw_armor_valid = false;
        }
      }
      debug_pub_->publish(msg);
      if (ring_bag_ && ring_bag_->enabled()) {
        ring_bag_->push_debug(msg);
      }
    }

    // 发布 /target（读取当前激活模型的 ekf_x()，支撑 PlotJuggler 5 姿态法）
    if (target_pub_ && target.has_value()) {
      auto target_msg = autoaim_msgs::msg::Target{};
      bool valid_target_msg = false;
      std::visit([&target_msg, &valid_target_msg](const auto & t) {
        const auto x = t.ekf_x();
        if (x.size() >= 6) {
          target_msg.x = static_cast<float>(x[0]);
          target_msg.vx = static_cast<float>(x[1]);
          target_msg.y = static_cast<float>(x[2]);
          target_msg.vy = static_cast<float>(x[3]);
          target_msg.z = static_cast<float>(x[4]);
          target_msg.vz = static_cast<float>(x[5]);
          valid_target_msg = true;
        }
      }, target.value());
      if (valid_target_msg) {
        target_pub_->publish(target_msg);
        if (ring_bag_ && ring_bag_->enabled()) {
          ring_bag_->push_target(target_msg);
        }
      }
    }

    sleep_next_tick();
  }

  utils::logger()->info("[Pipeline] 规划线程退出");
}

void PipelineApp::gimbal_state_callback(const autoaim_msgs::msg::GimbalState::SharedPtr msg)
{
  const auto rx_steady = std::chrono::steady_clock::now();
  const auto rx_sys = std::chrono::system_clock::now();
  const int64_t msg_stamp_ns =
    static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL +
    static_cast<int64_t>(msg->header.stamp.nanosec);
  // 还原 sentry_bridge 串口收到 0xB1 瞬间的 steady_clock 时刻，剥离 DDS 投递与调度抖动
  const auto sample_time = tools::resolve_bridge_sample_time(rx_steady, rx_sys, msg_stamp_ns);

  const bool scalars_finite =
    std::isfinite(msg->yaw) && std::isfinite(msg->pitch) &&
    std::isfinite(msg->yaw_vel) && std::isfinite(msg->pitch_vel) &&
    std::isfinite(msg->bullet_speed);
  const bool quat_finite =
    std::isfinite(msg->orientation.w) && std::isfinite(msg->orientation.x) &&
    std::isfinite(msg->orientation.y) && std::isfinite(msg->orientation.z);
  const Eigen::Quaterniond q_raw(
    msg->orientation.w,
    msg->orientation.x,
    msg->orientation.y,
    msg->orientation.z);
  const double q_norm = q_raw.norm();
  if (!scalars_finite || !quat_finite || !std::isfinite(q_norm) || q_norm < 1e-6) {
    if (rx_steady - bridge_last_invalid_warn_ > std::chrono::seconds(1)) {
      utils::logger()->warn("[Pipeline/Bridge] 丢弃非有限或零四元数的 /gimbal/state 样本");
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
    bridge_state_.yaw = msg->yaw;
    bridge_state_.pitch = msg->pitch;
    bridge_state_.yaw_vel = msg->yaw_vel;
    bridge_state_.pitch_vel = msg->pitch_vel;
    bridge_state_.bullet_speed = msg->bullet_speed;
    bridge_state_.bullet_count = msg->bullet_count;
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

void PipelineApp::odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg)
{
  if (!enable_self_vel_comp_ || !self_vel_estimator_ || !msg) {
    return;
  }
  const auto rx_steady = std::chrono::steady_clock::now();
  const auto rx_sys = std::chrono::system_clock::now();
  const int64_t msg_stamp_ns =
    static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL +
    static_cast<int64_t>(msg->header.stamp.nanosec);
  // Point-LIO 扫描+解算延迟常在 60–150 ms，放宽传输窗口至 300 ms 避免跨 200 ms 边界回退抖动
  const auto sample_time = tools::resolve_bridge_sample_time(
    rx_steady, rx_sys, msg_stamp_ns, std::chrono::milliseconds(300));

  const Eigen::Quaterniond q_child_to_odom(
    msg->pose.pose.orientation.w,
    msg->pose.pose.orientation.x,
    msg->pose.pose.orientation.y,
    msg->pose.pose.orientation.z);
  const Eigen::Vector3d v_child(
    msg->twist.twist.linear.x,
    msg->twist.twist.linear.y,
    msg->twist.twist.linear.z);
  const Eigen::Vector3d omega_child(
    msg->twist.twist.angular.x,
    msg->twist.twist.angular.y,
    msg->twist.twist.angular.z);

  if (!self_vel_estimator_->update_from_child_twist(
        q_child_to_odom, v_child, omega_child, sample_time)) {
    if (rx_steady - odom_last_invalid_warn_ > std::chrono::seconds(1)) {
      if (self_vel_estimator_->is_valid(rx_steady)) {
        utils::logger()->warn(
          "[Pipeline/Bridge] 丢弃轻微乱序 /odom 旧帧，保留最近有效自车速度");
      } else {
        utils::logger()->warn(
          "[Pipeline/Bridge] 丢弃非法/超速/回拨 /odom 速度样本，已 fail-closed 归零自车速度前馈");
      }
      odom_last_invalid_warn_ = rx_steady;
    }
  }
}

bool PipelineApp::has_runtime_state() const
{
  if (run_mode_ == SentryRunMode::Direct) {
    return sentry_ != nullptr;
  }
  std::lock_guard<std::mutex> lock(bridge_state_mutex_);
  if (!bridge_has_state_) {
    return false;
  }
  return (std::chrono::steady_clock::now() - bridge_last_state_time_) <= bridge_state_timeout_;
}

io::GimbalState PipelineApp::runtime_state() const
{
  if (run_mode_ == SentryRunMode::Direct) {
    return sentry_->state();
  }
  std::lock_guard<std::mutex> lock(bridge_state_mutex_);
  return bridge_state_;
}

std::optional<Eigen::Quaterniond> PipelineApp::runtime_orientation(std::chrono::steady_clock::time_point timestamp) const
{
  if (run_mode_ == SentryRunMode::Direct) {
    return sentry_->q_for_image(timestamp);  // optional：无有效样本则 nullopt
  }
  if (!bridge_imu_buffer_) {
    return std::nullopt;
  }
  auto q_opt = bridge_imu_buffer_->interpolate(timestamp - bridge_image_imu_offset_);
  if (!q_opt) {
    const auto fail_count = bridge_interp_fail_count_.fetch_add(1) + 1;
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> warn_lock(bridge_warn_mutex_);
    if (now - bridge_last_interp_warn_ > std::chrono::seconds(1)) {
      utils::logger()->warn(
        "[Pipeline/Bridge] 图像时刻姿态插值无有效样本，丢帧(累计 {} 次)——检查 /gimbal/state 频率与延迟",
        fail_count);
      bridge_last_interp_warn_ = now;
    }
  }
  return q_opt;
}

void PipelineApp::output_control(const plan::Plan & plan_result, const io::GimbalState & gs)
{
  const bool safe = !camera_uncalibrated_ && plan_result.control &&
    std::isfinite(static_cast<float>(plan_result.yaw)) &&
    std::isfinite(static_cast<float>(plan_result.pitch));

  const bool fire = plan_result.fire && safe;
  last_cmd_control_.store(safe);
  last_cmd_fire_.store(fire);
  const auto finite_or_zero = [](double v) {
    const float f = static_cast<float>(v);
    return std::isfinite(f) ? f : 0.0f;
  };
  const float send_yaw = safe ? static_cast<float>(plan_result.yaw)
                              : (std::isfinite(gs.yaw) ? gs.yaw : 0.0f);
  const float send_pitch = safe ? static_cast<float>(plan_result.pitch)
                                : (std::isfinite(gs.pitch) ? gs.pitch : 0.0f);
  const float send_yaw_vel = safe ? finite_or_zero(plan_result.yaw_vel) : 0.0f;
  const float send_pitch_vel = safe ? finite_or_zero(plan_result.pitch_vel) : 0.0f;
  const float send_yaw_acc = safe ? finite_or_zero(plan_result.yaw_acc) : 0.0f;
  const float send_pitch_acc = safe ? finite_or_zero(plan_result.pitch_acc) : 0.0f;

  if (run_mode_ == SentryRunMode::Direct) {
    const uint8_t send_mode = safe ? static_cast<uint8_t>(fire ? 2 : 1) : static_cast<uint8_t>(0);
    sentry_->send(send_mode, send_yaw, send_pitch, 0.0f, 0.0f, 0.0f);
    return;
  }

  auto gimbal_cmd_msg = autoaim_msgs::msg::GimbalCmd{};
  gimbal_cmd_msg.header.stamp = ros_node_->now();
  gimbal_cmd_msg.control = safe;
  gimbal_cmd_msg.fire_advice = fire;
  gimbal_cmd_msg.yaw = send_yaw;
  gimbal_cmd_msg.pitch = send_pitch;
  gimbal_cmd_msg.yaw_vel = send_yaw_vel;
  gimbal_cmd_msg.pitch_vel = send_pitch_vel;
  gimbal_cmd_msg.yaw_acc = send_yaw_acc;
  gimbal_cmd_msg.pitch_acc = send_pitch_acc;
  gimbal_cmd_pub_->publish(gimbal_cmd_msg);
}

}  // namespace Application

int main(int argc, char ** argv)
{
  bool show_help = false;
  std::string config_path = std::filesystem::current_path().string() + "/src/config/sentry.yaml";
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "--help" || arg == "-h" || arg == "help") {
      show_help = true;
      break;
    }
    if (arg == "--ros-args") {
      break;
    }
    if (!arg.empty() && arg[0] != '-') {
      config_path = arg;
      break;
    }
  }

  if (show_help) {
    std::cout
      << "用法: ros2 run pipeline sentry_node [config-path] [--ros-args -p key:=val ...]\n"
      << "默认 run_mode:=bridge（串口由 ITL_SentryNav/sentry_bridge 独占）\n"
      << "常用 ROS 参数:\n"
      << "  run_mode              : bridge | direct (默认 bridge)\n"
      << "  enable_visualization  : true | false (默认 false)\n"
      << "  enable_record_stream  : true | false (默认 false，开启后异步发布 /image_raw + /imu/quaternion)\n"
      << "  record_fps            : 同步录包抽帧率 Hz (默认 60.0，<=0 表示全发)\n"
      << "  enable_self_vel_comp  : true | false (默认 false，边走边打自车速度前馈)\n";
    return 0;
  }

  rclcpp::init(argc, argv);
  std::signal(SIGINT, Application::handle_signal);
  std::signal(SIGTERM, Application::handle_signal);

  int ret = 1;
  try {
    Application::PipelineApp app(app_config::AppConfig::load(config_path));
    ret = app.run();
  } catch (const std::exception & e) {
    utils::logger()->error("[Pipeline] 程序异常终止: {}", e.what());
    ret = 1;
  }

  if (rclcpp::ok()) {
    rclcpp::shutdown();
  }
  return ret;
}
