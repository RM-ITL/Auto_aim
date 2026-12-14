#include "replay_node.hpp"

#include <algorithm>
#include <cmath>
#include <csignal>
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

  detector_ = std::make_unique<armor_auto_aim::Detector>(app_config.detector);
  solver_ = std::make_unique<solver::Solver>(app_config.solver);
  yaw_optimizer_ = solver_->getYawOptimizer();
  // 接上 tracker，使解算结果流入 EKF，从而产出 NIS/归一化残差用于一致性对比。
  tracker_ = std::make_unique<tracker::Tracker>(app_config.tracker, *solver_);
  uv_mode_ = app_config.tracker.use_uv_observation;  // 决定 [NIS-STAT] 逐维残差标签语义

  const auto diag_path = ros_node_->declare_parameter<std::string>("diag_csv", "");
  if (!diag_path.empty()) {
    diag_csv_.open(diag_path);
    diag_csv_ << "t,state,has_target,active_model,last_id,switch_count,switch_reason,"
                 "armor_init,armor_healthy,armor_conf,armor_nis_rate,armor_yaw_rate,"
                 "armor_x,armor_y,armor_z,armor_yaw,prior_x,prior_y,prior_z,prior_yaw,"
                 "obs_valid,obs_x,obs_y,obs_z,obs_yaw,nis_x,nis_y,nis_z,nis_yaw,"
                 "r,l,h,P_h,vehicle_nis_rate,t_other,out_x,out_y,out_z,out_yaw,omega_out,recovering_vehicle,recovery_good_frames,valid_slot_count,P_r,P_l\n";
    utils::logger()->info("[Replay] 逐帧诊断 CSV: {}", diag_path);
  }

  orientation_pub_ = ros_node_->create_publisher<autoaim_msgs::msg::Orienta>(
    "orientation", rclcpp::QoS(10));

  // 与 record_node 一致：可靠 QoS + 深队列，避免回放丢帧。
  auto qos = rclcpp::QoS(rclcpp::KeepLast(50)).reliable();
  image_sub_ = ros_node_->create_subscription<sensor_msgs::msg::Image>(
    image_topic_, qos,
    [this](const sensor_msgs::msg::Image::ConstSharedPtr msg) { image_callback(msg); });
  imu_sub_ = ros_node_->create_subscription<autoaim_msgs::msg::Orienta>(
    imu_topic_, qos,
    [this](const autoaim_msgs::msg::Orienta::ConstSharedPtr msg) { imu_callback(msg); });

  try {
    cv::namedWindow(visualization_window_name_, cv::WINDOW_NORMAL);
    window_created_ = true;
  } catch (const cv::Exception & e) {
    utils::logger()->warn("[Replay] 创建可视化窗口失败: {}", e.what());
  }

  utils::logger()->info("[Replay] 模块初始化完成");
  utils::logger()->info("[Replay] 图像话题: {}", image_topic_);
  utils::logger()->info("[Replay] 四元数话题: {}", imu_topic_);
  utils::logger()->info("[Replay] 检测+解算+tracker(EKF)，输出 [NIS-STAT] 一致性统计");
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
    first_stamp_set_ = true;
  }
  last_ts_sec_ = static_cast<double>(stamp_ns - first_stamp_ns_) / 1e9;
  has_image_ = true;
}

void ReplayApp::imu_callback(const autoaim_msgs::msg::Orienta::ConstSharedPtr & msg)
{
  // Orienta 无 header/stamp，靠 record 端「先 image 后 imu」的 1:1 顺序配对：
  // 此刻 last_bgr_ 即本帧图像。首个 imu 若早于任何 image 则跳过。
  if (!has_image_ || last_bgr_.empty()) {
    return;
  }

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

  cv::Mat rgb;
  cv::cvtColor(last_bgr_, rgb, cv::COLOR_BGR2RGB);

  solver_->updateIMU(orientation, last_ts_sec_);

  const auto armors = detector_->detect(rgb, std::nullopt, nullptr, tracker_->enemy_color());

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
      cv::Mat canvas = rgb.clone();
      const cv::Point dynamic_center(canvas.cols / 2, canvas.rows / 2);
      detector_->visualize_results(canvas, reprojected, dynamic_center, ++frame_index_);
      cv::imshow(visualization_window_name_, canvas);
      cv::waitKey(1);
    } catch (const std::exception & e) {
      utils::logger()->warn("[Replay] 可视化失败: {}", e.what());
    }
  }

  // tracker/EKF：用包内相对时间戳（单调递增），保证 dt 与录制时一致、回放确定。
  const auto track_t = std::chrono::steady_clock::time_point(
    std::chrono::nanoseconds(static_cast<std::int64_t>(last_ts_sec_ * 1e9)));
  std::list<armor_auto_aim::Armor> armor_list(armors.begin(), armors.end());
  auto targets = tracker_->track(armor_list, track_t);
  write_diag_row(targets);

  if (!targets.empty()) {
    // 取当前锁定目标的 EKF 诊断数据（Target/OutpostTarget 均暴露 ekf()）。
    const auto & data = std::visit(
      [](auto & tgt) -> const std::map<std::string, double> & { return tgt.ekf().data; },
      targets.front());

    const double nis = data.at("nis");
    ++nis_frames_window_;
    nis_sum_window_ += nis;
    nis_max_window_ = std::max(nis_max_window_, nis);
    if (nis > 9.488) ++nis_over_window_;  // χ²(4) 95% 上分位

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

    // NIS 一致性聚合：一致时 nis_mean≈4、over9.488≈5%、各维 nres_rms≈1。
    // 逐维标签随观测模式切换：YPDA=[yaw,pitch,dist,angle]；uv=[u_up,v_up,u_lo,v_lo]（灯条上/下端点像素）。
    if (nis_frames_window_ > 0) {
      const double n = static_cast<double>(nis_frames_window_);
      const char * l0 = uv_mode_ ? "u_up" : "yaw";
      const char * l1 = uv_mode_ ? "v_up" : "pitch";
      const char * l2 = uv_mode_ ? "u_lo" : "dist";
      const char * l3 = uv_mode_ ? "v_lo" : "angle";
      utils::logger()->info(
        "[NIS-STAT] frames={} nis_mean={:.2f} nis_max={:.2f} over9.488={:.1f}% "
        "nres_rms {}={:.2f} {}={:.2f} {}={:.2f} {}={:.2f}",
        nis_frames_window_, nis_sum_window_ / n, nis_max_window_,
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

void ReplayApp::write_diag_row(const std::list<tracker::TargetVariant> & targets)
{
  if (!diag_csv_.is_open()) return;

  diag_csv_ << fmt::format("{:.4f},{},{}", last_ts_sec_, tracker_->state(), targets.empty() ? 0 : 1);
  const predict::Target * t =
    targets.empty() ? nullptr : std::get_if<predict::Target>(&targets.front());
  if (t == nullptr) {
    diag_csv_ << std::string(42, ',') << "\n";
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
    ",{},{},{},{:.5f},{:.5f}\n", d.recovering_vehicle ? 1 : 0, d.recovery_good_frames,
    d.valid_slot_count, d.P_r, d.P_l);
}

int ReplayApp::run()
{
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
      << "  image_topic : 图像话题 (默认 /image_raw)\n"
      << "  imu_topic   : 四元数话题 (默认 /imu/quaternion)\n"
      << "  diag_csv    : 逐帧 EKF 诊断 CSV 输出路径 (默认空=关闭)\n";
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
