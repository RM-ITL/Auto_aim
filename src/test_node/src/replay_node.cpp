#include "replay_node.hpp"

#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <list>
#include <map>
#include <optional>
#include <stdexcept>
#include <variant>
#include <vector>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/serialization.hpp>
#include <rclcpp/serialized_message.hpp>
#include <rosbag2_cpp/reader.hpp>
#include <rosbag2_storage/storage_filter.hpp>
#include <rosbag2_storage/storage_options.hpp>

#include "app_config/app_config.hpp"
#include "armor.hpp"
#include "logger.hpp"

namespace Application
{

using Visualization = armor_auto_aim::Visualization;

namespace
{
std::atomic<bool> g_stop_requested{false};
ReplayApp * g_app_instance{nullptr};

void handle_signal(int)
{
  g_stop_requested.store(true);
  if (g_app_instance) {
    g_app_instance->request_stop();
  }
}
}  // namespace

ReplayApp::ReplayApp(const app_config::AppConfig & app_config)
: last_log_time_(std::chrono::steady_clock::now())
{
  ros_node_ = std::make_shared<rclcpp::Node>("replay_node");

  image_topic_ = ros_node_->declare_parameter<std::string>("image_topic", image_topic_);
  imu_topic_ = ros_node_->declare_parameter<std::string>("imu_topic", imu_topic_);
  bag_path_ = ros_node_->declare_parameter<std::string>("bag_path", "");
  use_dynamic_roi_ = ros_node_->declare_parameter<bool>("use_dynamic_roi", true);
  // 兼容历史录包开关：2026-12-17 修正 HikCamera Bayer 映射前录制的包在 bgr8 话题里实际存的是 RGB，
  // 回放此类旧包时传 -p legacy_rgb_bag:=true 自动翻回真实 BGR；新录包默认 false 零拷贝直通 BGR。
  legacy_rgb_bag_ = ros_node_->declare_parameter<bool>("legacy_rgb_bag", false);
  replay_bullet_speed_ = ros_node_->declare_parameter<double>("bullet_speed", 23.0);
  if (!std::isfinite(replay_bullet_speed_) || replay_bullet_speed_ <= 0.0) {
    replay_bullet_speed_ = 23.0;
  }

  detector_ = std::make_unique<armor_auto_aim::Detector>(app_config.detector);
  solver_ = std::make_unique<solver::Solver>(app_config.solver);
  yaw_optimizer_ = solver_->getYawOptimizer();
  // 全链路：Detector -> Solver -> Tracker -> Planner(确定性包时钟) -> Shooter
  tracker_ = std::make_unique<tracker::Tracker>(app_config.tracker, *solver_);
  planner_ = std::make_unique<plan::Planner>(app_config.planner);
  planner_->set_compensate_compute_time(false);
  shooter_ = std::make_unique<shooter::Shooter>(app_config.shooter);
  uv_mode_ = app_config.tracker.use_uv_observation;  // 决定 [NIS-STAT] 逐维残差标签语义

  const auto diag_path = ros_node_->declare_parameter<std::string>("diag_csv", "");
  if (!diag_path.empty()) {
    diag_csv_.open(diag_path);
    diag_csv_ << "t,state,has_target,active_model,last_id,switch_count,switch_reason,"
                 "armor_init,armor_healthy,armor_conf,armor_nis_rate,armor_yaw_rate,"
                 "armor_x,armor_y,armor_z,armor_yaw,prior_x,prior_y,prior_z,prior_yaw,"
                 "obs_valid,obs_x,obs_y,obs_z,obs_yaw,nis_x,nis_y,nis_z,nis_yaw,"
                 "r,l,h,P_h,vehicle_nis_rate,t_other,out_x,out_y,out_z,out_yaw,omega_out,"
                 "recovering_vehicle,recovery_good_frames,valid_slot_count,P_r,P_l,"
                 "plan_control,plan_fire,shooter_fire,aim_plate_index,plan_yaw,plan_pitch\n";
    utils::logger()->info("[Replay] 逐帧诊断 CSV: {}", diag_path);
  }

  orientation_pub_ = ros_node_->create_publisher<autoaim_msgs::msg::Orienta>(
    "orientation", rclcpp::QoS(10));
  debug_pub_ = ros_node_->create_publisher<autoaim_msgs::msg::Debug>(
    "debug", rclcpp::QoS(10));

  // 直读 bag_path 模式下不创建 DDS 订阅，避免同域其他节点话题串扰；仅订阅模式才挂载 DDS 回调。
  if (bag_path_.empty()) {
    // 与 record_node 一致：可靠 QoS + 深队列，避免回放丢帧。
    auto qos = rclcpp::QoS(rclcpp::KeepLast(50)).reliable();
    image_sub_ = ros_node_->create_subscription<sensor_msgs::msg::Image>(
      image_topic_, qos,
      [this](const sensor_msgs::msg::Image::ConstSharedPtr msg) { image_callback(msg); });
    imu_sub_ = ros_node_->create_subscription<autoaim_msgs::msg::Orienta>(
      imu_topic_, qos,
      [this](const autoaim_msgs::msg::Orienta::ConstSharedPtr msg) { imu_callback(msg); });
  }

  const char * display = std::getenv("DISPLAY");
  if (display != nullptr && display[0] != '\0') {
    try {
      cv::namedWindow(visualization_window_name_, cv::WINDOW_NORMAL);
      window_created_ = true;
    } catch (const cv::Exception & e) {
      utils::logger()->warn("[Replay] 创建可视化窗口失败: {}", e.what());
    }
  } else {
    utils::logger()->info("[Replay] 未检测到 DISPLAY，自动无头模式运行");
  }

  utils::logger()->info(
    "[Replay] 全链路模块初始化完成 (mode={}, dynamic_roi={}, legacy_rgb_bag={}, bullet_speed={:.1f}m/s)",
    bag_path_.empty() ? "dds" : "direct_bag", use_dynamic_roi_, legacy_rgb_bag_, replay_bullet_speed_);
  if (!bag_path_.empty()) {
    utils::logger()->info("[Replay] 直读录包路径: {}", bag_path_);
  }
  utils::logger()->info("[Replay] 图像话题: {}", image_topic_);
  utils::logger()->info("[Replay] 四元数话题: {}", imu_topic_);
  utils::logger()->info("[Replay] 检测+解算+Tracker+Planner+Shooter 全链路离线回放，输出 /debug 与 [NIS-STAT]");
  g_app_instance = this;
}

ReplayApp::~ReplayApp()
{
  g_app_instance = nullptr;
  request_stop();
  if (window_created_) {
    try {
      cv::destroyWindow(visualization_window_name_);
    } catch (const cv::Exception &) {
    }
  }
}

void ReplayApp::request_stop()
{
  quit_.store(true);
}

void ReplayApp::image_callback(const sensor_msgs::msg::Image::ConstSharedPtr & msg)
{
  try {
    // record 端以 bgr8 编码发布，这里同样按 bgr8 取回。
    last_bgr_ = cv_bridge::toCvCopy(msg, "bgr8")->image;
  } catch (const cv_bridge::Exception & e) {
    utils::logger()->warn("[Replay] cv_bridge 转换失败: {}", e.what());
    return;
  }

  const std::int64_t stamp_ns = rclcpp::Time(msg->header.stamp).nanoseconds();
  if (!first_stamp_set_) {
    first_stamp_ns_ = stamp_ns;
    last_stamp_ns_ = stamp_ns;
    first_stamp_set_ = true;
  } else if (stamp_ns < last_stamp_ns_) {
    utils::logger()->warn(
      "[Replay] 检测到非单调回退图像时间戳 (dt={:.4f}s)，跳过本帧防污染 Tracker 时钟",
      static_cast<double>(stamp_ns - last_stamp_ns_) / 1e9);
    has_image_ = false;
    return;
  } else {
    last_stamp_ns_ = stamp_ns;
  }
  last_ts_sec_ = static_cast<double>(stamp_ns - first_stamp_ns_) / 1e9;
  has_image_ = true;
}

void ReplayApp::imu_callback(const autoaim_msgs::msg::Orienta::ConstSharedPtr & msg)
{
  // Orienta 无 header/stamp，靠 record 端「先 image 后 imu」的 1:1 顺序配对：
  // 此刻 last_bgr_ 即本帧图像。首个 imu 若早于任何 image 则跳过。
  if (!has_image_ || last_bgr_.empty()) {
    ++unpaired_imu_;
    if (unpaired_imu_ == 1 || unpaired_imu_ % 100 == 0) {
      utils::logger()->warn("[Replay] IMU 无新图像配对已丢弃 {} 次（DDS 丢图/乱序，回放可降速）", unpaired_imu_);
    }
    return;
  }
  // 每帧图像只消费一次：防止 DDS 丢图/大图晚到时后续 IMU 重复消费旧图，喂入「旧图像 + 新姿态」错配。
  has_image_ = false;

  const Eigen::Quaterniond q_raw(msg->w, msg->x, msg->y, msg->z);  // wxyz
  const double q_norm = q_raw.norm();
  if (!std::isfinite(q_raw.w()) || !std::isfinite(q_raw.x()) ||
      !std::isfinite(q_raw.y()) || !std::isfinite(q_raw.z()) ||
      !std::isfinite(q_norm) || q_norm < 1e-6) {
    utils::logger()->warn("[Replay] 跳过非有限或零四元数样本");
    return;
  }
  const Eigen::Quaterniond orientation = q_raw.normalized();

  // 回显姿态，便于 rqt/plotjuggler 对齐观察。
  orientation_pub_->publish(*msg);

  cv::Mat input_bgr;
  if (legacy_rgb_bag_ && last_bgr_.channels() == 3) {
    cv::cvtColor(last_bgr_, input_bgr, cv::COLOR_RGB2BGR);
  } else {
    input_bgr = last_bgr_;
  }

  solver_->updateIMU(orientation, last_ts_sec_);

  // 包内单调时间戳（确定性回放）
  const auto track_t = std::chrono::steady_clock::time_point(
    std::chrono::nanoseconds(static_cast<std::int64_t>(last_ts_sec_ * 1e9)));

  // 可选 EKF 重投影动态 ROI（与实车节点 100% 同源）
  constexpr int kMaxTempLostRoiFrames = 3;
  std::optional<cv::Point2f> roi_hint;
  if (use_dynamic_roi_) {
    const std::string pre_track_state = tracker_->state();
    if (
      latest_roi_target_.has_value() &&
      (pre_track_state == "tracking" || pre_track_state == "detecting" ||
       (pre_track_state == "temp_lost" && roi_temp_lost_frames_ <= kMaxTempLostRoiFrames))) {
      const double roi_dt = utils::delta_time(track_t, latest_roi_target_time_);
      roi_hint = tracker::predict_roi_center_hint(
        *latest_roi_target_, roi_dt, *solver_, input_bgr.cols, input_bgr.rows);
      if (
        !roi_hint.has_value() && pre_track_state == "detecting" &&
        std::isfinite(roi_dt) && roi_dt >= -0.05 && roi_dt <= 0.1) {
        roi_hint = last_matched_center_;
      }
    }
  }

  const auto armors = detector_->detect(input_bgr, roi_hint, nullptr, tracker_->enemy_color());

  std::vector<Visualization> reprojected;
  reprojected.reserve(armors.size());
  std::uint64_t pnp_ok = 0;
  for (const auto & armor : armors) {
    const auto pose = solver_->processArmor(armor, last_ts_sec_);
    if (!solver_->getLastPnPResult().success) {
      continue;
    }
    ++pnp_ok;
    const auto corners = yaw_optimizer_->reproject_armor_out(
      pose.world_position, pose.world_orientation.yaw, armor.type, armor.name);
    if (corners.size() == 4) {
      Visualization vis;
      std::copy(corners.begin(), corners.end(), vis.corners.begin());
      vis.name = armor.name;
      vis.type = armor.type;
      reprojected.push_back(vis);
    }
  }

  if (window_created_) {
    try {
      cv::Mat canvas = input_bgr.clone();
      const cv::Point dynamic_center(canvas.cols / 2, canvas.rows / 2);
      detector_->visualize_results(canvas, reprojected, dynamic_center, ++frame_index_);
      cv::imshow(visualization_window_name_, canvas);
      cv::waitKey(1);
    } catch (const std::exception & e) {
      utils::logger()->warn("[Replay] 可视化失败: {}", e.what());
    }
  }

  std::list<armor_auto_aim::Armor> armor_list(armors.begin(), armors.end());
  auto targets = tracker_->track(armor_list, track_t);

  const std::string post_track_state = tracker_->state();
  if (
    !targets.empty() &&
    (post_track_state == "tracking" || post_track_state == "detecting" ||
     post_track_state == "temp_lost")) {
    latest_roi_target_ = targets.front();
    latest_roi_target_time_ = track_t;
    roi_temp_lost_frames_ = (post_track_state == "temp_lost") ? (roi_temp_lost_frames_ + 1) : 0;
    const auto tracked_name = std::visit([](const auto & t) { return t.name; }, targets.front());
    const auto tracked_type =
      std::visit([](const auto & t) { return t.armor_type; }, targets.front());
    last_matched_center_.reset();
    for (const auto & a : armor_list) {
      if (a.name == tracked_name && a.type == tracked_type) {
        last_matched_center_ = a.center;
        break;
      }
    }
  } else {
    latest_roi_target_.reset();
    last_matched_center_.reset();
    roi_temp_lost_frames_ = 0;
  }

  // 全链路 Planner + Shooter 离线评估（使用包内同步时间戳与当前云台角）
  std::optional<tracker::TargetVariant> opt_target;
  if (!targets.empty()) {
    opt_target = targets.front();
  }
  const auto plan_result = planner_->plan(opt_target, replay_bullet_speed_, track_t);
  const auto angles = solver_->getCurrentAngles();
  io::GimbalState gs{};
  gs.yaw = static_cast<float>(angles.yaw);
  gs.pitch = static_cast<float>(angles.pitch);
  gs.bullet_speed = static_cast<float>(replay_bullet_speed_);
  bool shooter_fire = false;
  if (opt_target.has_value() && plan_result.control) {
    shooter_fire = plan_result.fire && shooter_->checkfire(
      plan_result.check_yaw, plan_result.check_pitch, gs, *opt_target,
      plan_result.aim_plate_dist, plan_result.aim_plate_cos_inc);
  }

  if (debug_pub_) {
    auto dmsg = autoaim_msgs::msg::Debug{};
    dmsg.enable_control = plan_result.control;
    dmsg.fire = shooter_fire;
    dmsg.yaw = static_cast<float>(plan_result.yaw);
    dmsg.pitch = static_cast<float>(plan_result.pitch);
    dmsg.yaw_gimbal = gs.yaw;
    dmsg.pitch_gimbal = gs.pitch;
    dmsg.bullet_speed = gs.bullet_speed;
    dmsg.yaw_vel = static_cast<float>(plan_result.yaw_vel);
    dmsg.pitch_vel = static_cast<float>(plan_result.pitch_vel);
    dmsg.yaw_acc = static_cast<float>(plan_result.yaw_acc);
    dmsg.pitch_acc = static_cast<float>(plan_result.pitch_acc);
    dmsg.target_valid = opt_target.has_value();
    dmsg.aim_plate_index = plan_result.aim_plate_index;
    dmsg.target_yaw = static_cast<float>(plan_result.target_yaw);
    if (opt_target.has_value()) {
      std::visit([&dmsg](const auto & t) {
        const auto x = t.ekf_x();
        if (x.size() >= 9) {
          dmsg.theta = static_cast<float>(x[6]);
          dmsg.omega = static_cast<float>(x[7]);
          dmsg.center_yaw = static_cast<float>(std::atan2(x[2], x[0]));
          dmsg.radius = static_cast<float>(x[8]);
        }
      }, *opt_target);
      if (const auto * normal = std::get_if<predict::Target>(&(*opt_target))) {
        dmsg.single_plate = normal->single_plate_mode;
      }
    }
    debug_pub_->publish(dmsg);
  }

  write_diag_row(targets, plan_result, shooter_fire);

  if (!targets.empty()) {
    // 取当前锁定目标的 EKF 诊断数据（Target/OutpostTarget 均暴露 ekf()）。
    const auto & data = std::visit(
      [](auto & tgt) -> const std::map<std::string, double> & { return tgt.ekf().data; },
      targets.front());

    const double nis = data.at("nis");
    const double nis_thresh = uv_mode_ ? 15.507 : 9.488;
    ++nis_frames_window_;
    nis_sum_window_ += nis;
    nis_max_window_ = std::max(nis_max_window_, nis);
    if (nis > nis_thresh) ++nis_over_window_;

    const char * nres_keys[4] = {"nres_yaw", "nres_pitch", "nres_distance", "nres_angle"};
    for (int i = 0; i < 4; ++i) {
      const double v = data.at(nres_keys[i]);
      nres_sq_sum_[i] += v * v;
    }
  }

  // 统计
  ++frame_count_window_;
  armor_count_window_ += armors.size();
  pnp_success_window_ += pnp_ok;
  const auto now = std::chrono::steady_clock::now();
  if (now - last_log_time_ >= std::chrono::seconds(1)) {
    const double elapsed = std::chrono::duration<double>(now - last_log_time_).count();
    const double fps = elapsed > 0.0 ? frame_count_window_ / elapsed : 0.0;
    const double pnp_rate =
      armor_count_window_ > 0
        ? 100.0 * static_cast<double>(pnp_success_window_) / static_cast<double>(armor_count_window_)
        : 0.0;
    utils::logger()->info(
      "[Replay] {:.1f} fps | 本窗口装甲板 {} 个，PnP 成功 {} ({:.0f}%)",
      fps, armor_count_window_, pnp_success_window_, pnp_rate);

    // NIS 一致性聚合：一致时 nis_mean≈4(YPDA)/8(UV)、超 χ² 95% 分位约 5%、各维 nres_rms≈1。
    // 逐维标签随观测模式切换：YPDA=[yaw,pitch,dist,angle]；uv=[u_up,v_up,u_lo,v_lo]（灯条上/下端点像素）。
    if (nis_frames_window_ > 0) {
      const double n = static_cast<double>(nis_frames_window_);
      const double nis_thresh_label = uv_mode_ ? 15.507 : 9.488;
      const char * l0 = uv_mode_ ? "u_up" : "yaw";
      const char * l1 = uv_mode_ ? "v_up" : "pitch";
      const char * l2 = uv_mode_ ? "u_lo" : "dist";
      const char * l3 = uv_mode_ ? "v_lo" : "angle";
      utils::logger()->info(
        "[NIS-STAT] frames={} nis_mean={:.2f} nis_max={:.2f} over{:.3f}={:.1f}% "
        "nres_rms {}={:.2f} {}={:.2f} {}={:.2f} {}={:.2f}",
        nis_frames_window_, nis_sum_window_ / n, nis_max_window_, nis_thresh_label,
        100.0 * static_cast<double>(nis_over_window_) / n,
        l0, std::sqrt(nres_sq_sum_[0] / n), l1, std::sqrt(nres_sq_sum_[1] / n),
        l2, std::sqrt(nres_sq_sum_[2] / n), l3, std::sqrt(nres_sq_sum_[3] / n));
    }

    last_log_time_ = now;
    frame_count_window_ = 0;
    armor_count_window_ = 0;
    pnp_success_window_ = 0;
    nis_frames_window_ = 0;
    nis_sum_window_ = 0.0;
    nis_max_window_ = 0.0;
    nis_over_window_ = 0;
    nres_sq_sum_[0] = nres_sq_sum_[1] = nres_sq_sum_[2] = nres_sq_sum_[3] = 0.0;
  }
}

void ReplayApp::write_diag_row(
  const std::list<tracker::TargetVariant> & targets,
  const plan::Plan & plan_result, bool shooter_fire)
{
  if (!diag_csv_.is_open()) return;

  diag_csv_ << fmt::format("{:.4f},{},{}", last_ts_sec_, tracker_->state(), targets.empty() ? 0 : 1);
  const predict::Target * t =
    targets.empty() ? nullptr : std::get_if<predict::Target>(&targets.front());
  if (t == nullptr) {
    if (!targets.empty() && std::holds_alternative<predict::OutpostTarget>(targets.front())) {
      diag_csv_ << ",Outpost" << std::string(41, ',');
    } else {
      diag_csv_ << std::string(42, ',');
    }
    diag_csv_ << fmt::format(
                   ",{},{},{},{},{:.5f},{:.5f}\n",
                   plan_result.control ? 1 : 0, plan_result.fire ? 1 : 0,
                   shooter_fire ? 1 : 0, plan_result.aim_plate_index,
                   plan_result.yaw, plan_result.pitch);
    return;
  }

  const auto d = t->diag();
  const auto out = t->armor_xyza_list()[t->last_id];
  diag_csv_ << fmt::format(
    ",{},{},{},{},{},{},{:.3f},{:.3f},{:.4f}"
    ",{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f}"
    ",{},{:.4f},{:.4f},{:.4f},{:.4f},{:.3f},{:.3f},{:.3f},{:.3f}"
    ",{:.4f},{:.4f},{:.4f},{:.5f},{:.3f},{:.3f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f}",
    d.active_model == predict::TrackingModelType::SingleArmor ? "SingleArmor" : "Vehicle11D",
    d.last_id, d.model_switch_count, d.last_switch_reason, d.armor_initialized ? 1 : 0,
    d.armor_healthy ? 1 : 0, d.armor_confidence, d.armor_nis_fail_rate, d.armor_yaw_rate,
    d.armor_xyza[0], d.armor_xyza[1], d.armor_xyza[2], d.armor_xyza[3],
    d.armor_prior_xyza[0], d.armor_prior_xyza[1], d.armor_prior_xyza[2], d.armor_prior_xyza[3],
    d.armor_obs_valid ? 1 : 0, d.armor_obs_xyza[0], d.armor_obs_xyza[1], d.armor_obs_xyza[2],
    d.armor_obs_xyza[3], d.armor_last_nis[0], d.armor_last_nis[1], d.armor_last_nis[2],
    d.armor_last_nis[3], d.r, d.l, d.h, d.P_h, d.vehicle_nis_fail_rate, d.time_since_other_class,
    out[0], out[1], out[2], out[3], t->ekf_x()[7]);
  diag_csv_ << fmt::format(
    ",{},{},{},{:.5f},{:.5f},{},{},{},{},{:.5f},{:.5f}\n",
    d.recovering_vehicle ? 1 : 0, d.recovery_good_frames,
    d.valid_slot_count, d.P_r, d.P_l,
    plan_result.control ? 1 : 0, plan_result.fire ? 1 : 0,
    shooter_fire ? 1 : 0, plan_result.aim_plate_index,
    plan_result.yaw, plan_result.pitch);
}

int ReplayApp::run_direct_bag()
{
  const std::filesystem::path raw_path(bag_path_);
  if (!std::filesystem::exists(raw_path)) {
    utils::logger()->error("[Replay] bag_path 不存在: {}", bag_path_);
    return 1;
  }

  auto normalize_topic = [](const std::string & t) -> std::string {
    if (!t.empty() && t.front() != '/') {
      return "/" + t;
    }
    return t;
  };
  const std::string img_topic = normalize_topic(image_topic_);
  const std::string imu_topic = normalize_topic(imu_topic_);

  rosbag2_storage::StorageOptions storage_options;
  storage_options.uri = raw_path.string();
  // 传入单个 .db3 文件时严格仅打开该文件（不静默重定向到父目录，防止相对路径空 URI 或多片分包串读）；
  // 传入 bag 目录时由 rosbag2 自动按 metadata.yaml 读取完整分片。
  if (std::filesystem::is_regular_file(raw_path) && raw_path.extension() == ".db3") {
    storage_options.storage_id = "sqlite3";
  }

  rosbag2_cpp::Reader reader;
  reader.open(storage_options);

  rosbag2_storage::StorageFilter filter;
  filter.topics = {img_topic, imu_topic};
  reader.set_filter(filter);

  rclcpp::Serialization<sensor_msgs::msg::Image> image_ser;
  rclcpp::Serialization<autoaim_msgs::msg::Orienta> imu_ser;

  std::uint64_t total_images = 0;
  std::uint64_t total_imus = 0;
  utils::logger()->info("[Replay] 开始直读录包零丢帧离线回放: {}", storage_options.uri);

  while (rclcpp::ok() && !quit_.load() && !g_stop_requested.load() && reader.has_next()) {
    auto bag_msg = reader.read_next();
    if (!bag_msg || !bag_msg->serialized_data) {
      continue;
    }
    rclcpp::SerializedMessage serialized_msg(*bag_msg->serialized_data);
    if (bag_msg->topic_name == img_topic) {
      auto msg = std::make_shared<sensor_msgs::msg::Image>();
      image_ser.deserialize_message(&serialized_msg, msg.get());
      ++total_images;
      image_callback(msg);
    } else if (bag_msg->topic_name == imu_topic) {
      auto msg = std::make_shared<autoaim_msgs::msg::Orienta>();
      imu_ser.deserialize_message(&serialized_msg, msg.get());
      ++total_imus;
      imu_callback(msg);
    }
  }

  if (diag_csv_.is_open()) {
    diag_csv_.flush();
  }
  utils::logger()->info(
    "[Replay] 直读回放完成: images={}, imus={}, unpaired_imu={}",
    total_images, total_imus, unpaired_imu_);

  if (!quit_.load() && !g_stop_requested.load() && (total_images == 0 || total_imus == 0)) {
    std::string avail;
    for (const auto & tm : reader.get_all_topics_and_types()) {
      if (!avail.empty()) avail += ", ";
      avail += tm.name;
    }
    utils::logger()->error(
      "[Replay] 录包缺少有效图像/姿态帧 (images={}, imus={}, 期望话题: {} & {}, 包内话题: [{}])",
      total_images, total_imus, img_topic, imu_topic, avail);
    return 1;
  }
  return 0;
}

int ReplayApp::run()
{
  if (!bag_path_.empty()) {
    return run_direct_bag();
  }
  utils::logger()->info("[Replay] 开始回放，等待 `ros2 bag play` 数据；Ctrl-C 停止");
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(ros_node_);
  while (rclcpp::ok() && !quit_.load() && !g_stop_requested.load()) {
    executor.spin_some(std::chrono::milliseconds(10));
  }
  utils::logger()->info("[Replay] 回放结束");
  return 0;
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
    utils::logger()->warn("[Replay] 忽略未识别参数: {}", arg);
  }

  if (show_help) {
    std::cout
      << "用法: ros2 run test_pipeline replay_node [config-path] [--ros-args -p key:=val ...]\n"
      << "默认 config-path: src/config/standard3.yaml\n\n"
      << "ROS 参数（通过 --ros-args -p key:=val 传入）:\n"
      << "  bag_path        : 直读 rosbag2 目录或 .db3 文件零丢帧离线回放 (默认空=DDS 订阅)\n"
      << "  image_topic     : 图像话题 (默认 /image_raw)\n"
      << "  imu_topic       : 四元数话题 (默认 /imu/quaternion)\n"
      << "  use_dynamic_roi : 启用 EKF 重投影动态 ROI (默认 true)\n"
      << "  legacy_rgb_bag  : 兼容 BGR8 修复前旧录包的 RGB->BGR 翻转 (默认 false)\n"
      << "  bullet_speed    : 回放 Planner/Shooter 使用弹速 m/s (默认 23.0)\n"
      << "  diag_csv        : 逐帧全链路诊断 CSV 输出路径 (默认空=关闭)\n";
    rclcpp::shutdown();
    return 0;
  }

  std::signal(SIGINT, Application::handle_signal);
  std::signal(SIGTERM, Application::handle_signal);

  int ret = 1;
  try {
    Application::ReplayApp app(app_config::AppConfig::load(config_path));
    ret = app.run();
  } catch (const std::exception & e) {
    utils::logger()->error("[Replay] 程序异常终止: {}", e.what());
    ret = 1;
  }

  if (rclcpp::ok()) {
    rclcpp::shutdown();
  }
  return ret;
}
