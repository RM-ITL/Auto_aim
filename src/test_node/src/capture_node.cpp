#include "capture_node.hpp"

#include <poll.h>
#include <unistd.h>

#include <cmath>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <fmt/core.h>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include "app_config/app_config.hpp"
#include "bridge_time_sync.hpp"
#include "calibration_common.hpp"
#include "draw_tools.hpp"
#include "logger.hpp"
#include "math_tools.hpp"

namespace Application
{

namespace
{
std::atomic<bool> g_stop_requested{false};

void handle_signal(int)
{
  g_stop_requested.store(true);
}

bool env_display_available()
{
  const char * d = std::getenv("DISPLAY");
  return d != nullptr && d[0] != '\0';
}

// 非交互后台或管道重定向 stdin 时绝不轮询，避免 EOF 造成 100% 忙等；
// 交互终端按字符读取（例如输入 "s" + 回车 触发存图，"q" + 回车 退出）。
char poll_headless_key(bool & stdin_enabled)
{
  if (!stdin_enabled) {
    return 0;
  }
  struct pollfd pfd{};
  pfd.fd = STDIN_FILENO;
  pfd.events = POLLIN;
  const int rc = ::poll(&pfd, 1, 0);
  if (rc <= 0) {
    return 0;
  }
  if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) {
    stdin_enabled = false;
    return 0;
  }
  if (pfd.revents & POLLIN) {
    char buf[64];
    const ssize_t n = ::read(STDIN_FILENO, buf, sizeof(buf));
    if (n <= 0) {
      stdin_enabled = false;
      return 0;
    }
    for (ssize_t i = 0; i < n; ++i) {
      if (buf[i] == 'q' || buf[i] == 'Q') {
        return 'q';
      }
      if (buf[i] == 's' || buf[i] == 'S') {
        return 's';
      }
    }
  }
  return 0;
}
}  // namespace

CaptureApp::CaptureApp(const app_config::AppConfig & app_config, const std::string & output_folder)
: output_folder_(output_folder)
{
  ros_node_ = std::make_shared<rclcpp::Node>("capture_node");
  pose_source_ = ros_node_->declare_parameter<std::string>("pose_source", "gimbal");
  diag_mode_ = ros_node_->declare_parameter<bool>("diag", false);
  const bool headless_param = ros_node_->declare_parameter<bool>("headless", false);
  headless_ = headless_param || !env_display_available();
  if (!headless_param && headless_) {
    utils::logger()->warn("[Capture] 未检测到 DISPLAY 环境变量，自动降级为无头纯终端模式");
  }

  const int pattern_cols = ros_node_->declare_parameter<int>("pattern_cols", 8);
  const int pattern_rows = ros_node_->declare_parameter<int>("pattern_rows", 11);
  square_size_mm_ = ros_node_->declare_parameter<double>("square_size_mm", 15.0);
  if (pattern_cols < 2 || pattern_rows < 2 || !std::isfinite(square_size_mm_) || square_size_mm_ <= 0.0) {
    throw std::invalid_argument("pattern_cols/pattern_rows 必须 >= 2 且 square_size_mm 必须为正数");
  }
  pattern_size_ = cv::Size(pattern_cols, pattern_rows);
  board_size_mm_ = cv::Size(
    static_cast<int>(std::lround((pattern_cols + 1) * square_size_mm_)),
    static_cast<int>(std::lround((pattern_rows + 1) * square_size_mm_)));

  if (pose_source_ != "gimbal" && pose_source_ != "dm_imu" &&
      pose_source_ != "bridge" && pose_source_ != "none") {
    throw std::invalid_argument("pose_source 必须是 'gimbal', 'dm_imu', 'bridge' 或 'none'");
  }

  auto unflatten_3x3 = [](const std::vector<double> & data) -> Eigen::Matrix3d {
    if (data.size() != 9) {
      throw std::runtime_error("rotation_matrix_gimbal_to_imu 数据长度不是 9");
    }
    return Eigen::Matrix<double, 3, 3, Eigen::RowMajor>(data.data());
  };

  auto init_bridge = [&]() {
    // 与 sentry_node bridge 模式 1:1 对齐：读取 YAML Gimbal 段（app_config.sentry 复用该段）
    if (app_config.sentry.q_calib) {
      bridge_q_calib_ = app_config.sentry.q_calib->normalized();
      utils::logger()->info(
        "[Capture/Bridge] q_calib = ({:.6f}, {:.6f}, {:.6f}, {:.6f})",
        bridge_q_calib_.w(), bridge_q_calib_.x(), bridge_q_calib_.y(), bridge_q_calib_.z());
    } else {
      bridge_q_calib_ = Eigen::Quaterniond::Identity();
      utils::logger()->info("[Capture/Bridge] q_calib = identity (未配置 q_calib)");
    }
    bridge_image_imu_offset_ = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(app_config.sentry.image_imu_offset));
    // clamp_tolerance_s 显式设为 0.02 s，与 sentry_node 默认值一致，避免默认 0.01 s 过严拒存
    bridge_imu_buffer_ = std::make_unique<tools::ImuSnapshotBuffer>(1000, 0.02);
    utils::logger()->info(
      "[Capture/Bridge] image_imu_offset = {:.6f} s, clamp_tolerance = 0.020 s",
      app_config.sentry.image_imu_offset);

    gimbal_state_sub_ = ros_node_->create_subscription<autoaim_msgs::msg::GimbalState>(
      "/gimbal/state", rclcpp::SensorDataQoS(),
      [this](const autoaim_msgs::msg::GimbalState::SharedPtr msg) {
        gimbal_state_callback(msg);
      });
  };

  if (diag_mode_) {
    if (pose_source_ != "gimbal" && pose_source_ != "bridge") {
      throw std::invalid_argument("diag 模式仅支持 pose_source 为 'gimbal' 或 'bridge'");
    }
    if (pose_source_ == "gimbal") {
      gimbal_ = std::make_unique<io::Gimbal>(app_config.gimbal);
    } else {
      init_bridge();
    }
    r_gimbal_to_imu_ = unflatten_3x3(app_config.solver.coord_converter.rotation_matrix_gimbal_to_imu);
    std::filesystem::create_directories(output_folder_);
    if (pose_source_ == "bridge") {
      start_bridge_spinner();
    }
    utils::logger()->info(
      "[Capture/Diag] 进入姿态诊断模式（不打开相机），pose_source={}, headless={}",
      pose_source_, headless_);
    utils::logger()->info("[Capture/Diag] 输出文件夹: {}", output_folder_);
    return;
  }

  camera_ = std::make_unique<camera::Camera>(app_config.camera);
  if (pose_source_ == "gimbal") {
    gimbal_ = std::make_unique<io::Gimbal>(app_config.gimbal);
  } else if (pose_source_ == "dm_imu") {
    gimbal_ = std::make_unique<io::Gimbal>(app_config.gimbal);
    dm_imu_ = std::make_unique<io::DmImu>(app_config.dm_imu);
  } else if (pose_source_ == "bridge") {
    init_bridge();
  }
  // pose_source_ == "none"：纯内参采集，不打开任何串口也不订阅姿态话题

  std::filesystem::create_directories(output_folder_);
  if (pose_source_ == "bridge") {
    start_bridge_spinner();
  }

  utils::logger()->info("[Capture] 模块初始化完成");
  utils::logger()->info(
    "[Capture] 棋盘格内角点: {}x{} (列x行)", pattern_size_.width, pattern_size_.height);
  utils::logger()->info(
    "[Capture] 单格边长: {:.1f} mm, 板尺寸约: {}x{} mm",
    square_size_mm_, board_size_mm_.width, board_size_mm_.height);
  utils::logger()->info("[Capture] 姿态来源: {}, headless={}", pose_source_, headless_);
  utils::logger()->info("[Capture] 输出文件夹: {}", output_folder_);
}

CaptureApp::~CaptureApp()
{
  request_stop();
  stop_bridge_spinner();
}

void CaptureApp::start_bridge_spinner()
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

void CaptureApp::stop_bridge_spinner()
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

void CaptureApp::gimbal_state_callback(const autoaim_msgs::msg::GimbalState::SharedPtr msg)
{
  const auto rx_steady = std::chrono::steady_clock::now();
  const auto rx_sys = std::chrono::system_clock::now();
  const int64_t msg_stamp_ns =
    static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL +
    static_cast<int64_t>(msg->header.stamp.nanosec);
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
      utils::logger()->warn("[Capture/Bridge] 丢弃非有限或零四元数的 /gimbal/state 样本");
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

bool CaptureApp::has_bridge_state() const
{
  std::lock_guard<std::mutex> lock(bridge_state_mutex_);
  if (!bridge_has_state_) {
    return false;
  }
  return (std::chrono::steady_clock::now() - bridge_last_state_time_) <= bridge_state_timeout_;
}

io::GimbalState CaptureApp::current_bridge_state() const
{
  std::lock_guard<std::mutex> lock(bridge_state_mutex_);
  return bridge_state_;
}

void CaptureApp::write_q(const std::string & q_path, const Eigen::Quaterniond & q)
{
  std::ofstream q_file(q_path);
  Eigen::Vector4d xyzw = q.coeffs();
  // 输出顺序为 wxyz
  q_file << fmt::format("{} {} {} {}", xyzw[3], xyzw[0], xyzw[1], xyzw[2]);
  q_file.close();
}

void CaptureApp::write_timestamp(
  const std::string & timestamp_path, std::chrono::steady_clock::time_point timestamp)
{
  std::ofstream timestamp_file(timestamp_path);
  auto timestamp_ns =
    std::chrono::duration_cast<std::chrono::nanoseconds>(timestamp.time_since_epoch()).count();
  timestamp_file << timestamp_ns;
  timestamp_file.close();
}

std::optional<Eigen::Quaterniond> CaptureApp::pose_at(
  std::chrono::steady_clock::time_point timestamp)
{
  if (pose_source_ == "none") {
    return std::nullopt;
  }
  if (pose_source_ == "bridge") {
    if (!bridge_imu_buffer_ || !has_bridge_state()) {
      return std::nullopt;
    }
    return bridge_imu_buffer_->interpolate(timestamp - bridge_image_imu_offset_);
  }
  if (pose_source_ == "dm_imu") {
    return dm_imu_->imu_at(timestamp);
  }
  return gimbal_->q_for_image(timestamp);
}

int CaptureApp::run()
{
  if (diag_mode_) return run_diag();

  if (!headless_) {
    cv::namedWindow(window_name_, cv::WINDOW_NORMAL);
  } else {
    utils::logger()->info(
      "[Capture] 无头模式运行中：{}（Ctrl-C 退出）",
      (::isatty(STDIN_FILENO) ? "终端输入 s + 回车 存图，q + 回车 退出" : "非交互 stdin，仅打印取流与棋盘格体检日志"));
  }

  int count = 0;
  int frames_since_report = 0;
  auto last_report_time = std::chrono::steady_clock::now();
  bool stdin_enabled = headless_ && (::isatty(STDIN_FILENO) != 0);
  const calibration::PatternConfig pattern{pattern_size_, square_size_mm_};

  while (!quit_.load()) {
    if (g_stop_requested.load()) {
      break;
    }

    cv::Mat img;
    std::chrono::steady_clock::time_point timestamp;

    if (!camera_->read(img, timestamp, std::chrono::milliseconds(100))) {
      continue;
    }
    if (quit_.load() || g_stop_requested.load() || img.empty()) {
      break;
    }

    std::optional<Eigen::Quaterniond> q_opt;
    if (pose_source_ != "none") {
      q_opt = pose_at(timestamp);
    }

    cv::Mat img_bgr;
    if (camera_->camera_type() == "mindvision") {
      cv::cvtColor(img, img_bgr, cv::COLOR_RGB2BGR);
    } else {
      img_bgr = img;
    }

    // 预览图缩放后再检测，保证实时显示与无头周期日志流畅
    cv::Mat preview_img;
    cv::resize(img_bgr, preview_img, {}, preview_scale_, preview_scale_);
    std::vector<cv::Point2f> preview_centers;
    const bool preview_success =
      calibration::find_chessboard_corners(preview_img, pattern, preview_centers, false);

    int key = -1;
    if (!headless_) {
      auto img_with_ypr = preview_img.clone();
      if (pose_source_ == "none") {
        utils::draw_text(img_with_ypr, "pose: none (intrinsic-only)", {20, 25}, {0, 255, 255});
      } else if (q_opt.has_value()) {
        Eigen::Vector3d zyx = utils::eulers(*q_opt, 2, 1, 0) * 57.3;
        utils::draw_text(img_with_ypr, fmt::format("Z {:.2f}", zyx[0]), {20, 20}, {0, 0, 255});
        utils::draw_text(img_with_ypr, fmt::format("Y {:.2f}", zyx[1]), {20, 50}, {0, 0, 255});
        utils::draw_text(img_with_ypr, fmt::format("X {:.2f}", zyx[2]), {20, 80}, {0, 0, 255});
      } else {
        utils::draw_text(img_with_ypr, "pose: WAIT / INTERP FAIL", {20, 25}, {0, 128, 255});
      }

      cv::drawChessboardCorners(img_with_ypr, pattern_size_, preview_centers, preview_success);
      cv::imshow(window_name_, img_with_ypr);
      key = cv::waitKey(1);
    } else {
      ++frames_since_report;
      const auto now = std::chrono::steady_clock::now();
      const double elapsed = std::chrono::duration<double>(now - last_report_time).count();
      if (elapsed >= 1.0) {
        const double fps = static_cast<double>(frames_since_report) / elapsed;
        utils::logger()->info(
          "[Capture/Headless] {}x{} | {:.1f} fps | chessboard={} | pose_ok={} | saved={}",
          img_bgr.cols, img_bgr.rows, fps, preview_success,
          (pose_source_ == "none" ? true : q_opt.has_value()), count);
        frames_since_report = 0;
        last_report_time = now;
      }
      const char ch = poll_headless_key(stdin_enabled);
      if (ch != 0) {
        key = static_cast<int>(ch);
      }
    }

    if (key == 'q') {
      break;
    } else if (key != 's') {
      continue;
    }

    if (pose_source_ != "none" && !q_opt.has_value()) {
      utils::logger()->warn(
        "[Capture] 当前帧无有效同步姿态（pose_source={} 插值失败），拒绝保存以防污染手眼数据集",
        pose_source_);
      continue;
    }

    // 保存前做一次全分辨率棋盘格检测（仅作存帧闸门，无需亚像素精化）
    std::vector<cv::Point2f> centers;
    const bool success = calibration::find_chessboard_corners(img_bgr, pattern, centers, false);
    if (!success) {
      utils::logger()->warn("[Capture] 当前帧未检测到完整棋盘格，未保存");
      continue;
    }

    count++;
    auto img_path = fmt::format("{}/{}.jpg", output_folder_, count);
    auto timestamp_path = fmt::format("{}/{}_timestamp.txt", output_folder_, count);
    cv::imwrite(img_path, img_bgr);
    write_timestamp(timestamp_path, timestamp);
    if (pose_source_ != "none" && q_opt.has_value()) {
      auto q_path = fmt::format("{}/{}.txt", output_folder_, count);
      write_q(q_path, *q_opt);
    }
    utils::logger()->info("[Capture] [{}] 已保存至 {}", count, output_folder_);
  }

  if (!headless_) {
    cv::destroyWindow(window_name_);
  }
  if (pose_source_ != "none") {
    utils::logger()->warn("[Capture] 注意四元数输出顺序为 wxyz");
  }

  return 0;
}

void CaptureApp::request_stop()
{
  if (!quit_.exchange(true)) {
    if (camera_) {
      camera_->stop();
    }
    if (bridge_executor_) {
      bridge_executor_->cancel();
    }
  }
}

void CaptureApp::write_diag_header(const std::string & csv_path)
{
  std::ofstream f(csv_path, std::ios::out | std::ios::trunc);
  f << "idx,t_ns,qw,qx,qy,qz,"
       "q_yaw_deg,q_pitch_deg,q_roll_deg,"
       "state_yaw_deg,state_pitch_deg,"
       "g2w_yaw_deg,g2w_pitch_deg,g2w_roll_deg\n";
}

void CaptureApp::append_diag_row(
  const std::string & csv_path,
  int idx,
  std::chrono::steady_clock::time_point t,
  const Eigen::Quaterniond & q,
  const Eigen::Vector3d & q_ypr_deg,
  const io::GimbalState & state,
  const Eigen::Vector3d & g2w_ypr_deg)
{
  std::ofstream f(csv_path, std::ios::app);
  f << std::fixed << std::setprecision(4);
  const auto t_ns =
    std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
  f << idx << "," << t_ns << ","
    << q.w() << "," << q.x() << "," << q.y() << "," << q.z() << ","
    << q_ypr_deg[0] << "," << q_ypr_deg[1] << "," << q_ypr_deg[2] << ","
    << (state.yaw * 57.2957795) << "," << (state.pitch * 57.2957795) << ","
    << g2w_ypr_deg[0] << "," << g2w_ypr_deg[1] << "," << g2w_ypr_deg[2] << "\n";
}

int CaptureApp::run_diag()
{
  const std::string csv_path = output_folder_ + "/diag_snapshots.csv";
  write_diag_header(csv_path);

  const std::string win = "gimbal diag";
  cv::Mat hint;
  if (!headless_) {
    hint = cv::Mat(100, 480, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::putText(
      hint, "Press s: snapshot,  q/ESC: quit",
      {10, 55}, cv::FONT_HERSHEY_SIMPLEX, 0.6, {255, 255, 255}, 1);
    cv::namedWindow(win, cv::WINDOW_NORMAL);
    cv::imshow(win, hint);
  }

  int snapshot_idx = 0;
  auto last_headless_csv_time = std::chrono::steady_clock::now() - std::chrono::seconds(1);
  auto last_wait_log_time = std::chrono::steady_clock::now() - std::chrono::seconds(2);
  bool stdin_enabled = headless_ && (::isatty(STDIN_FILENO) != 0);

  while (!quit_.load() && !g_stop_requested.load()) {
    const auto t_now = std::chrono::steady_clock::now();
    std::optional<Eigen::Quaterniond> q_opt;
    io::GimbalState state{};

    if (pose_source_ == "bridge") {
      if (has_bridge_state() && bridge_imu_buffer_) {
        q_opt = bridge_imu_buffer_->interpolate(t_now);
        if (!q_opt.has_value() && !bridge_imu_buffer_->empty()) {
          q_opt = bridge_imu_buffer_->newest_or_identity();
        }
        state = current_bridge_state();
      }
    } else {
      q_opt = gimbal_->q(t_now);
      state = gimbal_->state();
    }

    if (!q_opt.has_value()) {
      if (t_now - last_wait_log_time >= std::chrono::seconds(1)) {
        utils::logger()->warn(
          "[Capture/Diag] 等待有效姿态输入（pose_source={}）...", pose_source_);
        last_wait_log_time = t_now;
      }
      if (!headless_) {
        cv::imshow(win, hint);
        const int key = cv::waitKey(50);
        if (key == 'q' || key == 27) break;
      } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
      continue;
    }

    const Eigen::Quaterniond q = *q_opt;
    const Eigen::Matrix3d R_q = q.toRotationMatrix();
    const Eigen::Matrix3d R_g2w =
      r_gimbal_to_imu_.transpose() * R_q * r_gimbal_to_imu_;

    const Eigen::Vector3d q_ypr_deg = utils::eulers(R_q, 2, 1, 0) * 57.2957795;
    const Eigen::Vector3d g_ypr_deg = utils::eulers(R_g2w, 2, 1, 0) * 57.2957795;

    if (!headless_) {
      std::cout << "\033[H\033[2J"
                << std::fixed << std::setprecision(3)
                << "=== gimbal pose diag [" << pose_source_ << "] (press s: snapshot, q: quit) ===\n"
                << "raw q (wxyz)     : "
                << q.w() << "  " << q.x() << "  " << q.y() << "  " << q.z() << "\n"
                << "q.toR -> ZYX deg : yaw=" << q_ypr_deg[0]
                << "  pitch=" << q_ypr_deg[1]
                << "  roll=" << q_ypr_deg[2] << "\n"
                << "state (rx) deg   : yaw=" << (state.yaw * 57.2957795)
                << "  pitch=" << (state.pitch * 57.2957795) << "\n"
                << "R_g2w  -> ZYX deg: yaw=" << g_ypr_deg[0]
                << "  pitch=" << g_ypr_deg[1]
                << "  roll=" << g_ypr_deg[2] << "\n"
                << "snapshots saved  : " << snapshot_idx << "\n"
                << "csv path         : " << csv_path << "\n";
      std::cout.flush();

      cv::imshow(win, hint);
      const int key = cv::waitKey(50);
      if (key == 'q' || key == 27) break;
      if (key == 's') {
        append_diag_row(csv_path, ++snapshot_idx, t_now, q, q_ypr_deg, state, g_ypr_deg);
      }
    } else {
      const char ch = poll_headless_key(stdin_enabled);
      if (ch == 'q') break;
      const bool auto_tick = (t_now - last_headless_csv_time) >= std::chrono::milliseconds(200);
      if (ch == 's' || auto_tick) {
        append_diag_row(csv_path, ++snapshot_idx, t_now, q, q_ypr_deg, state, g_ypr_deg);
        last_headless_csv_time = t_now;
        utils::logger()->info(
          "[Capture/Diag] #{} source={} q_ypr=({:.2f},{:.2f},{:.2f}) state=({:.2f},{:.2f}) g2w=({:.2f},{:.2f},{:.2f})",
          snapshot_idx, pose_source_,
          q_ypr_deg[0], q_ypr_deg[1], q_ypr_deg[2],
          state.yaw * 57.2957795, state.pitch * 57.2957795,
          g_ypr_deg[0], g_ypr_deg[1], g_ypr_deg[2]);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
  }

  if (!headless_) {
    cv::destroyWindow(win);
  }
  return 0;
}

}  // namespace Application

int main(int argc, char ** argv)
{
  // 先初始化 ROS 并剥离 --ros-args -p ...，同时手动支持 -o DIR / -o=DIR / --output-folder
  // （避免 OpenCV CommandLineParser 将 "-o /path" 误解析为布尔 "true" 的已知缺陷）
  rclcpp::init(argc, argv);
  const auto clean_args = rclcpp::remove_ros_arguments(argc, argv);

  bool show_help = false;
  std::string config_path = std::filesystem::current_path().string() + "/src/config/config.yaml";
  std::string output_folder = "assets/img_with_q";
  bool config_set = false;

  for (std::size_t i = 1; i < clean_args.size(); ++i) {
    const std::string & arg = clean_args[i];
    if (arg == "-h" || arg == "--help" || arg == "-?" || arg == "help") {
      show_help = true;
      break;
    }
    if (arg == "-o" || arg == "--output-folder") {
      if (i + 1 >= clean_args.size()) {
        utils::logger()->error("[Capture] 选项 {} 缺少输出文件夹参数", arg);
        rclcpp::shutdown();
        return 2;
      }
      output_folder = clean_args[++i];
      continue;
    }
    if (arg.rfind("-o=", 0) == 0) {
      output_folder = arg.substr(3);
      continue;
    }
    if (arg.rfind("--output-folder=", 0) == 0) {
      output_folder = arg.substr(16);
      continue;
    }
    if (!arg.empty() && arg[0] != '-' && !config_set) {
      config_path = arg;
      config_set = true;
      continue;
    }
    utils::logger()->warn("[Capture] 忽略未识别参数: {}", arg);
  }

  if (show_help) {
    std::cout
      << "用法: ros2 run test_pipeline capture_node [config-path] [-o <output-folder>] "
      << "[--ros-args -p key:=val ...]\n"
      << "默认 config-path  : src/config/config.yaml\n"
      << "默认 output-folder: assets/img_with_q\n\n"
      << "ROS 参数（通过 --ros-args -p key:=val 传入）:\n"
      << "  pose_source   : gimbal | dm_imu | bridge | none (默认 gimbal)\n"
      << "  diag          : true | false (默认 false，姿态方向诊断不打开相机)\n"
      << "  headless      : true | false (默认 false，无 DISPLAY 自动降级无头)\n"
      << "  pattern_cols  : 棋盘格内角点列数 (默认 8)\n"
      << "  pattern_rows  : 棋盘格内角点行数 (默认 11)\n"
      << "  square_size_mm: 棋盘格单格边长 mm (默认 15.0)\n";
    rclcpp::shutdown();
    return 0;
  }

  std::signal(SIGINT, Application::handle_signal);
  std::signal(SIGTERM, Application::handle_signal);

  int ret = 1;
  try {
    // 独立作用域：确保 CaptureApp 先 cancel/join spin_thread_ 并释放 Node，再调用 rclcpp::shutdown()
    Application::CaptureApp app(app_config::AppConfig::load(config_path), output_folder);
    ret = app.run();
  } catch (const std::exception & e) {
    utils::logger()->error("[Capture] 程序异常终止: {}", e.what());
    ret = 1;
  }

  if (rclcpp::ok()) {
    rclcpp::shutdown();
  }
  return ret;
}
