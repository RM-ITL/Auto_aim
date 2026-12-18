#include "direct_app.hpp"

#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>

#include <fmt/format.h>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include "logger.hpp"
#include "math_tools.hpp"

namespace Application
{
namespace
{
std::atomic<bool> g_direct_stop_requested{false};

void handle_direct_signal(int)
{
  g_direct_stop_requested.store(true);
}

void log_direct_app_config(const std::string & prefix, const app_config::AppConfig & app_config)
{
  utils::logger()->info("[{}] config.absolute_path = {}", prefix, app_config.source_path);
  utils::logger()->info("[{}] config.file_size     = {} bytes", prefix, app_config.source_file_size);
  utils::logger()->info(
    "[{}] config.last_write_time_raw = {}", prefix, app_config.source_last_write_raw);
}

bool has_usable_display()
{
  const char * display = std::getenv("DISPLAY");
  return display != nullptr && display[0] != '\0';
}

}  // namespace

DirectAutoAimApp::DirectAutoAimApp(
  const app_config::AppConfig & app_config,
  std::string app_tag,
  std::string ros_node_name)
: app_tag_(std::move(app_tag)),
  ros_node_name_(std::move(ros_node_name)),
  visualization_window_name_(ros_node_name_ + "_detection"),
  start_time_(std::chrono::steady_clock::now())
{
  utils::logger()->info("[{}] 正在初始化，配置文件: {}", app_tag_, app_config.source_path);
  log_direct_app_config(app_tag_, app_config);

  camera_uncalibrated_ = app_config.solver.camera_intri.uncalibrated;
  if (camera_uncalibrated_) {
    utils::logger()->error(
      "[{}] 警告：当前相机内参 profile='{}' 标记为 uncalibrated: true（理论占位初值）！"
      "已进入只读安全模式（硬锁 control=false, fire=false）；请先完成内参标定并删除 uncalibrated: true",
      app_tag_, app_config.camera.lens);
  }

  ros_node_ = rclcpp::Node::make_shared(ros_node_name_);
  enable_visualization_ = ros_node_->declare_parameter<bool>("enable_visualization", false);
  respect_gimbal_mode_ = ros_node_->declare_parameter<bool>("respect_gimbal_mode", false);
  state_timeout_sec_ = ros_node_->declare_parameter<double>("state_timeout_sec", 0.3);
  if (!std::isfinite(state_timeout_sec_) || state_timeout_sec_ <= 0.05) {
    state_timeout_sec_ = 0.3;
  }
  if (enable_visualization_ && !has_usable_display()) {
    utils::logger()->warn(
      "[{}] 未检测到 DISPLAY 环境变量，已自动降级无头模式 (enable_visualization=false)", app_tag_);
    enable_visualization_ = false;
  }

  debug_pub_ = ros_node_->create_publisher<autoaim_msgs::msg::Debug>("/debug", 10);
  orientation_pub_ = ros_node_->create_publisher<autoaim_msgs::msg::Orienta>("/orientation", 10);
  target_pub_ = ros_node_->create_publisher<autoaim_msgs::msg::Target>("/target", 10);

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
  ring_bag_ = std::make_unique<RingBagRecorder>(rb_cfg);

  camera_ = std::make_unique<camera::Camera>(app_config.camera);
  utils::logger()->info("[{}] 相机初始化完成 (type={})", app_tag_, camera_->camera_type());

  detector_ = std::make_unique<armor_auto_aim::Detector>(app_config.detector);
  solver_ = std::make_unique<solver::Solver>(app_config.solver);
  yaw_optimizer_ = solver_->getYawOptimizer();
  tracker_ = std::make_unique<tracker::Tracker>(app_config.tracker, *solver_);
  planner_ = std::make_unique<plan::Planner>(app_config.planner);
  gimbal_ = std::make_unique<io::Gimbal>(app_config.gimbal);
  utils::logger()->info("[{}] 云台串口初始化完成", app_tag_);

  shooter_ = std::make_unique<shooter::Shooter>(app_config.shooter);
  utils::logger()->info(
    "[{}] 所有模块初始化完成 (vis={}, respect_mode={}, state_timeout={:.2f}s)",
    app_tag_, enable_visualization_, respect_gimbal_mode_, state_timeout_sec_);
}

DirectAutoAimApp::~DirectAutoAimApp()
{
  request_stop();
  join_threads();
}

void DirectAutoAimApp::start_threads()
{
  if (planner_) {
    planner_thread_ = std::thread(&DirectAutoAimApp::planner_loop, this);
  }
  if (enable_visualization_ || (debug_stream_ && debug_stream_->enabled())) {
    visualization_thread_ = std::thread(&DirectAutoAimApp::visualization_loop, this);
  }
}

void DirectAutoAimApp::join_threads()
{
  const bool joined_planner = planner_thread_.joinable();
  if (joined_planner) {
    planner_thread_.join();
  }
  // 严格在规划线程完全退出后仅一次连发 mode=0 安全停控包，确保最后离开串口的必为停控帧
  if (joined_planner && gimbal_) {
    const bool has_state = gimbal_->has_fresh_state(state_timeout_sec_);
    const auto gs = has_state ? gimbal_->state() : io::GimbalState{};
    gimbal_->send_safe_stop(3, has_state ? gs.yaw : 0.0f, has_state ? gs.pitch : 0.0f);
  }
  if (visualization_thread_.joinable()) {
    visualization_thread_.join();
  }
  if (ring_bag_) {
    ring_bag_->stop_and_join();
  }
}

int DirectAutoAimApp::run()
{
  utils::logger()->info("[{}] 主循环启动", app_tag_);
  quit_.store(false);
  start_threads();

  std::string last_state = tracker_->state();
  const bool is_mindvision = (camera_ && camera_->camera_type() == "mindvision");
  auto detect_fps_tick = std::chrono::steady_clock::now();
  int detect_fps_frames = 0;

  // EKF 重投影动态 ROI 缓存（与 sentry_node 同源：detecting / tracking / 短暂 temp_lost <= 3 帧维持）
  std::optional<tracker::TargetVariant> latest_roi_target;
  std::chrono::steady_clock::time_point latest_roi_target_time{};
  std::optional<cv::Point2f> last_matched_center;
  int roi_temp_lost_frames = 0;

  while (!quit_.load()) {
    if (g_direct_stop_requested.load() || !rclcpp::ok()) {
      break;
    }

    cv::Mat img;
    std::chrono::steady_clock::time_point timestamp;
    if (!camera_->read(img, timestamp, std::chrono::milliseconds(100))) {
      continue;
    }

    if (quit_.load() || g_direct_stop_requested.load() || !rclcpp::ok() || img.empty()) {
      break;
    }

    const double timestamp_sec = utils::delta_time(timestamp, start_time_);

    auto orientation_opt = gimbal_->q_for_image(timestamp);
    if (!orientation_opt) {
      const auto now = std::chrono::steady_clock::now();
      if (utils::delta_time(now, last_state_wait_log_time_) >= 2.0) {
        utils::logger()->warn("[{}] 等待有效云台 IMU 姿态样本，本帧跳过", app_tag_);
        last_state_wait_log_time_ = now;
      }
      continue;
    }
    const Eigen::Quaterniond orientation = *orientation_opt;

    if (orientation_pub_) {
      auto msg = autoaim_msgs::msg::Orienta{};
      msg.w = orientation.w();
      msg.x = orientation.x();
      msg.y = orientation.y();
      msg.z = orientation.z();
      msg.dm_w = 0.0;
      msg.dm_x = 0.0;
      msg.dm_y = 0.0;
      msg.dm_z = 0.0;
      orientation_pub_->publish(msg);
    }

    solver_->updateIMU(orientation, timestamp_sec);

    DirectDebugPacket debug_packet;
    // 统一全链路为真实 BGR8（HikCamera 拜耳解码已直出 BGR，仅 MindVision/灰度图做一次转换）
    if (is_mindvision && img.channels() == 3) {
      cv::cvtColor(img, debug_packet.bgr_image, cv::COLOR_RGB2BGR);
    } else if (img.channels() == 1) {
      cv::cvtColor(img, debug_packet.bgr_image, cv::COLOR_GRAY2BGR);
    } else {
      debug_packet.bgr_image = img;
    }

    constexpr int kMaxTempLostRoiFrames = 3;
    std::optional<cv::Point2f> roi_hint;
    const std::string pre_track_state = tracker_->state();
    if (
      latest_roi_target.has_value() &&
      (pre_track_state == "tracking" || pre_track_state == "detecting" ||
       (pre_track_state == "temp_lost" && roi_temp_lost_frames <= kMaxTempLostRoiFrames))) {
      const double roi_dt = utils::delta_time(timestamp, latest_roi_target_time);
      roi_hint = tracker::predict_roi_center_hint(
        *latest_roi_target, roi_dt, *solver_,
        debug_packet.bgr_image.cols, debug_packet.bgr_image.rows);
      if (
        !roi_hint.has_value() && pre_track_state == "detecting" &&
        std::isfinite(roi_dt) && roi_dt >= -0.05 && roi_dt <= 0.1) {
        roi_hint = last_matched_center;
      }
    }

    auto armors = detector_->detect(
      debug_packet.bgr_image, roi_hint, nullptr, tracker_->enemy_color());
    std::list<armor_auto_aim::Armor> armor_list(armors.begin(), armors.end());
    auto targets = tracker_->track(armor_list, timestamp);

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

    if (
      !targets.empty() &&
      (post_track_state == "tracking" || post_track_state == "detecting" ||
       post_track_state == "temp_lost")) {
      latest_roi_target = targets.front();
      latest_roi_target_time = timestamp;
      roi_temp_lost_frames = (post_track_state == "temp_lost") ? (roi_temp_lost_frames + 1) : 0;
      const auto tracked_name = std::visit([](const auto & t) { return t.name; }, targets.front());
      const auto tracked_type =
        std::visit([](const auto & t) { return t.armor_type; }, targets.front());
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

    // 同帧去重图像<->IMU 偏移标定缓存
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

    if (!targets.empty()) {
      target_queue_.push(targets.front());
    } else {
      target_queue_.push(std::nullopt);
    }

    // 无头压缩流模式下提前按目标 fps 节流，跳过 85% 冗余重投影与 HUD 绘制；零订阅时完全零开销
    const bool need_debug_stream =
      enable_visualization_ || (debug_stream_ && debug_stream_->should_publish_image_now());
    if (need_debug_stream) {
      debug_packet.has_state = gimbal_->has_fresh_state(state_timeout_sec_);
      if (debug_packet.has_state) {
        debug_packet.bullet_speed = gimbal_->state().bullet_speed;
      }
      debug_packet.enemy_color =
        (tracker_->enemy_color() == armor_auto_aim::Color::red) ? "RED" : "BLUE";
      debug_packet.tracker_state = post_track_state;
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
            armor_auto_aim::Visualization vis_armor;
            std::copy(image_points.begin(), image_points.end(), vis_armor.corners.begin());
            vis_armor.name = target_name;
            vis_armor.type = armor_type;
            vis_armor.synthetic =
              normal_target &&
              normal_target->active_model() == predict::TrackingModelType::SingleArmor &&
              static_cast<int>(plate_id) != normal_target->last_id;
            debug_packet.reprojected_armors.push_back(vis_armor);
          }
        }
      }

      debug_packet.valid = true;
      visualization_queue_.push(std::move(debug_packet));
    }

    if (post_track_state != last_state) {
      utils::logger()->info(
        "[{}] Tracker状态切换: {} -> {}", app_tag_, last_state, post_track_state);
      last_state = post_track_state;
    }
  }

  request_stop();
  join_threads();
  utils::logger()->info("[{}] 程序正常退出", app_tag_);
  return 0;
}

void DirectAutoAimApp::request_stop()
{
  if (!quit_.exchange(true)) {
    target_queue_.shutdown();
    visualization_queue_.shutdown();
    if (ring_bag_) {
      ring_bag_->request_stop();
    }
    if (gimbal_) {
      gimbal_->stop();
    }
    if (camera_) {
      camera_->stop();
    }
    utils::logger()->info("[{}] 正在停止...", app_tag_);
  }
}

void DirectAutoAimApp::visualization_loop()
{
  utils::logger()->info(
    "[{}] 调试渲染线程启动 (local_window={}, compressed_stream={})",
    app_tag_, enable_visualization_, debug_stream_ && debug_stream_->enabled());
  bool window_created = false;
  if (enable_visualization_) {
    try {
      cv::namedWindow(visualization_window_name_, cv::WINDOW_NORMAL);
      window_created = true;
    } catch (const cv::Exception & e) {
      utils::logger()->error("[{}] 创建可视化窗口失败，降级仅保留按需压缩流: {}", app_tag_, e.what());
      window_created = false;
    }
  }

  auto last_fps_tick = std::chrono::steady_clock::now();
  int fps_frames = 0;
  double vis_fps = 0.0;
  // OpenCV 4.5 GTK3 下 WND_PROP_VISIBLE 不受支持并恒返回 -1.0；
  // 仅当曾经观测到 >= 1.0 后再跌落才认定窗口被用户关闭，防止首帧误退。
  bool window_seen_visible = false;

  while (!quit_.load() && !g_direct_stop_requested.load()) {
    DirectDebugPacket packet;
    visualization_queue_.pop(packet);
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

      std::vector<std::pair<std::string, cv::Scalar>> hud_lines;
      if (camera_uncalibrated_) {
        hud_lines.emplace_back(
          "LOCKED: UNCALIBRATED (control=0 fire=0)", cv::Scalar(0, 0, 255));
      }
      if (!packet.has_state) {
        hud_lines.emplace_back(
          "WARN: NO GIMBAL SERIAL STATE (stale/offline)", cv::Scalar(0, 140, 255));
      }
      hud_lines.emplace_back(
        fmt::format(
          "APP: {} | FPS: {:.1f} | IMU: {} | Vb: {:.1f} m/s",
          app_tag_, vis_fps, packet.has_state ? "OK" : "WAIT", packet.bullet_speed),
        cv::Scalar(240, 240, 240));
      hud_lines.emplace_back(
        fmt::format(
          "ENEMY: {} | TRK: {} [{}] | D: {:.2f}m w: {:.2f} rad/s",
          packet.enemy_color, packet.tracker_state, packet.model_label,
          packet.target_dist_m, packet.target_omega_rad_s),
        cv::Scalar(220, 255, 220));
      hud_lines.emplace_back(
        fmt::format(
          "OUT: CTRL={} FIRE={} | [q/ESC: quit]",
          last_cmd_control_.load() ? 1 : 0,
          last_cmd_fire_.load() ? 1 : 0),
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
          utils::logger()->info("[{}] 可视化窗口收到退出键，正在停止...", app_tag_);
          request_stop();
          break;
        }
        const double visible = cv::getWindowProperty(visualization_window_name_, cv::WND_PROP_VISIBLE);
        if (visible >= 1.0) {
          window_seen_visible = true;
        } else if (window_seen_visible && visible < 1.0) {
          utils::logger()->info("[{}] 可视化窗口已关闭，正在停止...", app_tag_);
          request_stop();
          break;
        }
      }
    } catch (const std::exception & e) {
      utils::logger()->warn("[{}] 可视化帧处理失败: {}", app_tag_, e.what());
    }
  }

  if (window_created) {
    try {
      cv::destroyWindow(visualization_window_name_);
    } catch (const cv::Exception &) {
    }
  }
  utils::logger()->info("[{}] 可视化线程退出", app_tag_);
}

void DirectAutoAimApp::planner_loop()
{
  utils::logger()->info("[{}] 规划线程启动 (100 Hz)", app_tag_);
  constexpr auto kPlanPeriod = std::chrono::milliseconds(10);
  auto next_tick = std::chrono::steady_clock::now() + kPlanPeriod;
  const auto sleep_next_tick = [&next_tick, kPlanPeriod]() {
    const auto now = std::chrono::steady_clock::now();
    if (next_tick <= now) {
      next_tick = now + kPlanPeriod;
      return;
    }
    std::this_thread::sleep_until(next_tick);
    next_tick += kPlanPeriod;
  };

  auto plan_fps_tick = std::chrono::steady_clock::now();
  int plan_fps_frames = 0;
  auto last_idle_hb = std::chrono::steady_clock::time_point{};
  const double hb_hz = gimbal_ ? gimbal_->tx_heartbeat_hz() : 0.0;

  auto publish_health_if_needed = [this]() {
    if (!debug_stream_ || !debug_stream_->should_publish_health_now()) return;
    NodeHealthSnapshot snap;
    snap.node_name = ros_node_name_;
    snap.detect_fps = detect_fps_.load(std::memory_order_relaxed);
    snap.plan_fps = plan_fps_.load(std::memory_order_relaxed);
    if (ring_bag_) {
      const auto rs = ring_bag_->status();
      snap.ring_bag_enabled = rs.enabled;
      snap.ring_bag_recording = rs.recording;
      snap.ring_bag_total_bags = rs.total_bags;
      snap.ring_bag_free_gb = rs.free_disk_gb;
    }
    if (gimbal_) {
      const auto gs = gimbal_->stats();
      snap.serial_present = true;
      snap.serial_connected = gs.connected;
      snap.serial_rx_ok = gs.rx_ok;
      snap.serial_rx_err = gs.rx_err;
      snap.serial_tx_ok = gs.tx_ok;
      snap.serial_tx_err = gs.tx_err;
      snap.serial_reconnects = gs.reconnect_count;
    }
    debug_stream_->maybe_publish_health(snap);
  };

  auto maybe_send_idle_heartbeat = [this, &last_idle_hb, hb_hz](bool has_fresh_state) {
    if (!gimbal_ || hb_hz <= 0.0) return;
    const auto now = std::chrono::steady_clock::now();
    if (
      last_idle_hb.time_since_epoch().count() != 0 &&
      std::chrono::duration<double>(now - last_idle_hb).count() < (1.0 / hb_hz)) {
      return;
    }
    last_idle_hb = now;
    const auto gs = has_fresh_state ? gimbal_->state() : io::GimbalState{};
    const float hold_yaw = (has_fresh_state && std::isfinite(gs.yaw)) ? gs.yaw : 0.0f;
    const float hold_pitch = (has_fresh_state && std::isfinite(gs.pitch)) ? gs.pitch : 0.0f;
    // 空闲/异常心跳严格只发 mode=0，任何情况（含 camera_uncalibrated_）绝不置控制/开火位
    gimbal_->send(false, false, hold_yaw, 0.0f, 0.0f, hold_pitch, 0.0f, 0.0f);
  };

  while (!quit_.load()) {
    if (g_direct_stop_requested.load() || !rclcpp::ok()) {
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

    // 串口状态超时/断流 fail-closed：清空陈旧目标与选板缓存，并周期发送 mode=0 安全停控心跳
    if (!gimbal_->has_fresh_state(state_timeout_sec_)) {
      target_queue_.clear();
      planner_->plan(std::optional<tracker::TargetVariant>{std::nullopt}, 0.0);
      last_cmd_control_.store(false);
      last_cmd_fire_.store(false);
      maybe_send_idle_heartbeat(false);
      sleep_next_tick();
      continue;
    }

    if (target_queue_.empty()) {
      last_cmd_control_.store(false);
      last_cmd_fire_.store(false);
      maybe_send_idle_heartbeat(true);
      sleep_next_tick();
      continue;
    }

    auto target = target_queue_.front();
    auto gs = gimbal_->state();
    const auto plan_now = std::chrono::steady_clock::now();

    // 相机取流超时/管线卡顿防盲推（与 Tracker 的 temp_lost 解耦）：
    // 1) pipeline_age 基于 max(observed_at, predicted_at)：只要相机正常出帧，Tracker 每帧都会推进 predicted_at()，
    //    不会误杀前哨站 0.5–0.8 s 背面空窗或高 max_temp_lost_count 正常外推；一旦相机超时/断流超过 0.25 s 立即停控；
    // 2) obs_age 二级兜底：防连续有效匹配却全被门控拒收的极端僵尸态（前哨站放宽至 1.50 s，普通目标 0.60 s）。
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
        target_queue_.clear();
        planner_->plan(std::optional<tracker::TargetVariant>{std::nullopt}, 0.0);
        last_cmd_control_.store(false);
        last_cmd_fire_.store(false);
        if (gimbal_) {
          const float hold_yaw = std::isfinite(gs.yaw) ? gs.yaw : 0.0f;
          const float hold_pitch = std::isfinite(gs.pitch) ? gs.pitch : 0.0f;
          gimbal_->send(false, false, hold_yaw, 0.0f, 0.0f, hold_pitch, 0.0f, 0.0f);
          last_idle_hb = plan_now;
        }
        if (
          last_stale_target_warn_time_ == zero_tp ||
          utils::delta_time(plan_now, last_stale_target_warn_time_) >= 1.0) {
          utils::logger()->warn(
            "[{}] 目标缓存超期 (pipeline_age={:.3f}s>{:.2f}s || obs_age={:.3f}s>{:.2f}s)，fail-closed 停控并清空缓存",
            app_tag_, pipeline_age, kPipelineStallTimeoutSec, obs_age, max_obs_stale_sec);
          last_stale_target_warn_time_ = plan_now;
        }
        sleep_next_tick();
        continue;
      }
    }

    auto plan_result = planner_->plan(target, gs.bullet_speed, plan_now);

    const bool mode_allows_aim =
      !respect_gimbal_mode_ || (gimbal_->mode() == io::GimbalMode::AUTO_AIM);
    const bool plan_finite =
      std::isfinite(static_cast<float>(plan_result.yaw)) &&
      std::isfinite(static_cast<float>(plan_result.pitch));
    const bool safe = !camera_uncalibrated_ && mode_allows_aim && plan_result.control && plan_finite;

    if (safe && target.has_value()) {
      const bool enable_shoot = shooter_->checkfire(
        plan_result.check_yaw, plan_result.check_pitch, gs, target.value(),
        plan_result.aim_plate_dist, plan_result.aim_plate_cos_inc);
      plan_result.fire = plan_result.fire && enable_shoot;
    } else {
      plan_result.fire = false;
    }

    const bool fire = plan_result.fire && safe;
    const float send_yaw =
      safe ? static_cast<float>(plan_result.yaw) : (std::isfinite(gs.yaw) ? gs.yaw : 0.0f);
    const float send_pitch =
      safe ? static_cast<float>(plan_result.pitch) : (std::isfinite(gs.pitch) ? gs.pitch : 0.0f);
    const float send_yaw_vel =
      (safe && std::isfinite(static_cast<float>(plan_result.yaw_vel)))
        ? static_cast<float>(plan_result.yaw_vel)
        : 0.0f;
    const float send_yaw_acc =
      (safe && std::isfinite(static_cast<float>(plan_result.yaw_acc)))
        ? static_cast<float>(plan_result.yaw_acc)
        : 0.0f;
    const float send_pitch_vel =
      (safe && std::isfinite(static_cast<float>(plan_result.pitch_vel)))
        ? static_cast<float>(plan_result.pitch_vel)
        : 0.0f;
    const float send_pitch_acc =
      (safe && std::isfinite(static_cast<float>(plan_result.pitch_acc)))
        ? static_cast<float>(plan_result.pitch_acc)
        : 0.0f;

    if (!camera_uncalibrated_ && !plan_finite && plan_result.control) {
      utils::logger()->warn(
        "[{}] 安全回退: plan值异常 yaw={:.4f} pitch={:.4f}, 回退到gs yaw={:.4f} pitch={:.4f}",
        app_tag_, plan_result.yaw, plan_result.pitch, gs.yaw, gs.pitch);
    }

    last_cmd_control_.store(safe);
    last_cmd_fire_.store(fire);
    gimbal_->send(
      safe, fire, send_yaw, send_yaw_vel, send_yaw_acc,
      send_pitch, send_pitch_vel, send_pitch_acc);

    // 统计滑动窗口内 fire 占比
    {
      const auto now_fire = std::chrono::steady_clock::now();
      fire_window_.emplace_back(now_fire, fire);
      const auto cutoff = now_fire - std::chrono::duration<double>(fire_window_sec_);
      while (!fire_window_.empty() && fire_window_.front().first < cutoff) {
        fire_window_.pop_front();
      }
    }

    if (debug_pub_) {
      float fire_rate = 0.0f;
      if (!fire_window_.empty()) {
        int fire_count = 0;
        for (const auto & [t, f] : fire_window_) {
          if (f) fire_count++;
        }
        fire_rate = static_cast<float>(fire_count) / static_cast<float>(fire_window_.size());
      }

      const auto now = std::chrono::steady_clock::now();
      float yaw_acc_gimbal = 0.0f;
      float pitch_acc_gimbal = 0.0f;
      if (gs_initialized_) {
        const auto dt = std::chrono::duration<float>(now - last_gs_time_).count();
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
      msg.pitch_vel = send_pitch_vel;
      msg.yaw_acc = send_yaw_acc;
      msg.pitch_acc = send_pitch_acc;
      msg.yaw_vel_gimbal = gs.yaw_vel;
      msg.pitch_vel_gimbal = gs.pitch_vel;
      msg.yaw_acc_gimbal = yaw_acc_gimbal;
      msg.pitch_acc_gimbal = pitch_acc_gimbal;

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

  utils::logger()->info("[{}] 规划线程退出", app_tag_);
}

int run_direct_autoaim_main(
  int argc, char ** argv,
  const std::string & app_tag,
  const std::string & ros_node_name,
  const std::string & default_config_relpath)
{
  const auto non_ros_args = rclcpp::remove_ros_arguments(argc, argv);
  for (std::size_t i = 1; i < non_ros_args.size(); ++i) {
    if (
      non_ros_args[i] == "-h" || non_ros_args[i] == "--help" ||
      non_ros_args[i] == "-?" || non_ros_args[i] == "--usage") {
      std::cout
        << "Usage: " << ros_node_name << " [config-path] [--ros-args -p enable_visualization:=true/false"
        << " -p respect_gimbal_mode:=true/false -p state_timeout_sec:=0.3]\n"
        << "Default config: " << default_config_relpath << "\n";
      return 0;
    }
  }

  std::string config_path =
    (std::filesystem::current_path() / default_config_relpath).string();
  if (non_ros_args.size() >= 2 && !non_ros_args[1].empty() && non_ros_args[1][0] != '-') {
    config_path = non_ros_args[1];
  }

  g_direct_stop_requested.store(false);
  rclcpp::init(argc, argv);
  std::signal(SIGINT, handle_direct_signal);
  std::signal(SIGTERM, handle_direct_signal);

  int ret = 1;
  try {
    const auto app_config = app_config::AppConfig::load(config_path);
    DirectAutoAimApp app(app_config, app_tag, ros_node_name);
    ret = app.run();
  } catch (const std::exception & e) {
    utils::logger()->error("[{}] 程序异常终止: {}", app_tag, e.what());
    ret = 1;
  }

  if (rclcpp::ok()) {
    rclcpp::shutdown();
  }
  return ret;
}

}  // namespace Application
