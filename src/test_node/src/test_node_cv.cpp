#include "test_node_cv.hpp"

#include <csignal>
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <iomanip>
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

void handle_signal(int)
{
  g_stop_requested.store(true);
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
: start_time_(std::chrono::steady_clock::now())
{
  ros_node_ = std::make_shared<rclcpp::Node>("pipeline_debug_node");
  debug_pub_ = ros_node_->create_publisher<autoaim_msgs::msg::Debug>(
    "debug", rclcpp::QoS(10));

  imu_source_name_ = ros_node_->declare_parameter<std::string>("imu_source", "gimbal");
  if (imu_source_name_ != "gimbal" && imu_source_name_ != "dm_imu") {
    throw std::invalid_argument("imu_source 只能是 gimbal 或 dm_imu");
  }
  imu_source_ = (imu_source_name_ == "dm_imu") ? ImuSource::DmImu : ImuSource::Gimbal;
  utils::logger()->info("[Pipeline] 姿态来源: {}", imu_source_name_);
  log_app_config("Pipeline", app_config);

  camera_ = std::make_unique<camera::Camera>(app_config.camera);
  if (imu_source_ == ImuSource::DmImu) {
    dm_imu_ = std::make_unique<io::DmImu>(app_config.dm_imu);
  }
  detector_ = std::make_unique<armor_auto_aim::Traditional_Detector>(
    app_config.detector.traditional, app_config.detector.classifier, true);  // 使用传统检测器，启用debug
  solver_ = std::make_unique<solver::Solver>(app_config.solver);
  yaw_optimizer_ = solver_->getYawOptimizer();

  // 安全检查：验证yaw_optimizer_是否有效
  if (!yaw_optimizer_) {
    utils::logger()->error("[Pipeline] yaw_optimizer_初始化失败！");
    throw std::runtime_error("yaw_optimizer_为空指针");
  }
  utils::logger()->info("[Pipeline] yaw_optimizer_初始化成功");

  tracker_ = std::make_unique<tracker::Tracker>(app_config.tracker, *solver_);
  planner_ = std::make_unique<plan::Planner>(app_config.planner);
  gimbal_ = std::make_unique<io::Gimbal>(app_config.gimbal);

  // enable_visualization_ = detector_->config().enable_visualization;
  // visualization_center_point_ = detector_->config().center_point;
  visualization_frame_counter_.store(0);

  if (enable_visualization_ && !utils::has_usable_display()) {
    utils::logger()->warn("[Pipeline] 未检测到可用图形显示 (DISPLAY/WAYLAND_DISPLAY)，自动关闭可视化窗口");
    enable_visualization_ = false;
  }

  if (enable_visualization_) {
    utils::logger()->info("[Pipeline] 启用实时可视化输出");
  } else {
    utils::logger()->info("[Pipeline] 可视化已关闭");
  }

  utils::logger()->info("[Pipeline] 模块初始化完成");
}

PipelineApp::~PipelineApp()
{
  request_stop();
  join_threads();
}

int PipelineApp::run()
{
  start_threads();
  std::string last_state = tracker_->state();
  int frame_count = 0;  // 添加帧计数器

  while (!quit_.load()) {
    if (g_stop_requested.load()) {
      break;
    }

    cv::Mat img;
    std::chrono::steady_clock::time_point timestamp;
    double timestamp_sec{0.0};
    Eigen::Quaterniond orientation{Eigen::Quaterniond::Identity()};

    camera_->read(img, timestamp);

    DebugPacket debug_packet;
    timestamp_sec = utils::delta_time(timestamp, start_time_);

    if (camera_ && camera_->camera_type() == "mindvision" && img.channels() == 3) {
      cv::cvtColor(img, debug_packet.rgb_image, cv::COLOR_RGB2BGR);
    } else if (img.channels() == 1) {
      cv::cvtColor(img, debug_packet.rgb_image, cv::COLOR_GRAY2BGR);
    } else {
      debug_packet.rgb_image = img;
    }

    orientation = (imu_source_ == ImuSource::DmImu)
                  ? dm_imu_->imu_at(timestamp)
                  : gimbal_->q(timestamp);

    solver_->updateIMU(orientation, timestamp_sec);

    auto armor = detector_->detect(debug_packet.rgb_image, frame_count++);

    std::list<armor_auto_aim::Armor> armor_list(
      armor.begin(), armor.end());
    auto targets = tracker_->track(armor_list, timestamp);
    if (!targets.empty())
      target_queue.push(targets.front());
    else
      target_queue.push(std::nullopt);

    if (enable_visualization_) {
      debug_packet.reprojected_armors.reserve(targets.size() * 4);
    }

    bool is_first_target = true;
    for (const auto & target : targets) {
      // 使用 std::visit 访问 variant 成员
      const auto armor_xyza_list = std::visit(
        [](const auto & t) { return t.armor_xyza_list(); }, target);
      const auto armor_type = std::visit(
        [](const auto & t) { return t.armor_type; }, target);
      const auto target_name = std::visit(
        [](const auto & t) { return t.name; }, target);

      // 安全检查：验证armor_xyza_list不为空
      if (armor_xyza_list.empty()) {
        utils::logger()->warn("[Pipeline] armor_xyza_list为空，跳过该target");
        continue;
      }

      const auto * normal_target = std::get_if<predict::Target>(&target);
      for (std::size_t plate_id = 0; plate_id < armor_xyza_list.size(); ++plate_id) {
        const auto & xyza = armor_xyza_list[plate_id];
        Eigen::Vector3d world_point(xyza.x(), xyza.y(), xyza.z());

        // 安全检查：确保yaw_optimizer_仍然有效
        if (!yaw_optimizer_) {
          utils::logger()->error("[Pipeline] yaw_optimizer_在运行时变为空指针！");
          break;
        }

        auto image_points =
          yaw_optimizer_->reproject_armor_out(world_point, xyza[3], armor_type, target_name);
        
        // utils::logger()->debug(
        //   "识别到的当前目标的yaw姿态是:{:.2f}",
        //   xyza[3]
        // );

        if (image_points.size() == 4) {
          // 如果是第一个target（即queue的front），计算并打印中心点
          if (is_first_target) {
            cv::Point2f center(0, 0);
            for (const auto& pt : image_points) {
              center += pt;
            }
            center.x /= 4.0f;
            center.y /= 4.0f;

            // utils::logger()->debug(
            //   "[Pipeline] Target queue front 重投影中心点: ({:.2f}, {:.2f})",
            //   center.x, center.y);
            // is_first_target = false;
          }

          if (enable_visualization_) {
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

    if (enable_visualization_) {
      visualization_queue.push(debug_packet);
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
    if (enable_visualization_) {
      visualization_queue.push(DebugPacket{});
    }
  }
}

void PipelineApp::start_threads()
{
  quit_.store(false);
  visualization_frame_counter_.store(0);
  if (planner_) {
    planner_thread_ = std::thread(&PipelineApp::planner_loop, this);
  }
  if (enable_visualization_) {
    visualization_thread_ = std::thread(&PipelineApp::visualization_loop, this);
  }
}

void PipelineApp::join_threads()
{
  if (planner_thread_.joinable()) {
    planner_thread_.join();
  }
  if (visualization_thread_.joinable()) {
    visualization_thread_.join();
  }
}

void PipelineApp::visualization_loop()
{
  utils::logger()->info("[Pipeline] 可视化线程启动");
  try {
    cv::namedWindow(visualization_window_name_, cv::WINDOW_NORMAL);
  } catch (const cv::Exception & e) {
    utils::logger()->error("[Pipeline] 创建可视化窗口失败: {}", e.what());
    return;
  }

  while (!quit_.load()) {
    if (g_stop_requested.load()) {
      break;
    }

    DebugPacket packet;
    visualization_queue.pop(packet);

    if (!packet.valid) {
      break;
    }

    try {
      // 安全检查：验证rgb_image有效
      if (packet.rgb_image.empty()) {
        utils::logger()->warn("[Pipeline] 可视化：rgb_image为空，跳过本帧");
        continue;
      }

      cv::Mat canvas = packet.rgb_image.clone();

      // 安全检查：验证clone成功
      if (canvas.empty()) {
        utils::logger()->error("[Pipeline] 可视化：canvas clone失败！");
        continue;
      }

      const int frame_index = visualization_frame_counter_.fetch_add(1) + 1;
      detector_->visualize_results(canvas, packet.reprojected_armors, visualization_center_point_, frame_index);

      // if (canvas.channels() == 3) {
      //   cv::cvtColor(canvas, canvas, cv::COLOR_RGB2BGR);
      // }

      cv::imshow(visualization_window_name_, canvas);
      cv::waitKey(1);
    } catch (const std::exception & e) {
      utils::logger()->warn("[Pipeline] 可视化帧处理失败: {}", e.what());
    }
  }

  cv::destroyWindow(visualization_window_name_);
  utils::logger()->info("[Pipeline] 可视化线程退出");
}

void PipelineApp::planner_loop()
{
  utils::logger()->info("[Pipeline] 规划线程启动");

  auto last_log_time = std::chrono::steady_clock::now();

  while (!quit_.load()) {
    if (g_stop_requested.load()) {
      break;
    }

    if (!planner_) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      continue;
    }

    if (target_queue.empty()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      continue;
    }

    auto target = target_queue.front();



    auto plan_result = planner_->plan(target, bullet_speed_);
    auto gs = gimbal_->state();
    if (plan_result.control) {
      gimbal_->send(
        plan_result.control, plan_result.fire, plan_result.yaw, plan_result.yaw_vel,
        plan_result.yaw_acc, plan_result.pitch, plan_result.pitch_vel, plan_result.pitch_acc);
        // gimbal_->send_simple(plan_result.control, plan_result.fire, plan_result.yaw, plan_result.pitch);
    } else {
      gimbal_->send(false, false, 0, 0, 0, 0, 0, 0);
    }

    // 验证通讯帧率

    // {
    //   static bool timers_initialized = false;
    //   static std::chrono::steady_clock::time_point last_send_time;
    //   static std::chrono::steady_clock::time_point window_start_time;
    //   static int send_count = 0;

    //   const auto send_time = std::chrono::steady_clock::now();

    //   if (!timers_initialized) {
    //     timers_initialized = true;
    //     last_send_time = send_time;
    //     window_start_time = send_time;
    //     send_count = 1;
    //   } else {
    //     auto dt_us =
    //       std::chrono::duration_cast<std::chrono::microseconds>(send_time - last_send_time);
    //     utils::logger()->debug(
    //       "[Pipeline] gimbal send dt = {:.3f} ms", dt_us.count() / 1000.0);
    //     last_send_time = send_time;
    //     send_count++;
    //   }

    //   auto window_elapsed = send_time - window_start_time;
    //   if (window_elapsed >= std::chrono::seconds(1)) {
    //     const double elapsed_sec = std::chrono::duration<double>(window_elapsed).count();
    //     const double freq_hz = elapsed_sec > 0.0 ? send_count / elapsed_sec : 0.0;
    //     utils::logger()->debug("[Pipeline] gimbal send freq = {:.1f} Hz", freq_hz);
    //     window_start_time = send_time;
    //     send_count = 0;
    //   }
    // }
      
    if (debug_pub_) {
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
      msg.enable_control = plan_result.control;
      msg.fire = plan_result.fire;
      msg.yaw_offest = plan_result.yaw - gs.yaw;
      msg.pitch_offset = plan_result.pitch - gs.pitch;
      msg.yaw = plan_result.yaw;
      msg.pitch = plan_result.pitch;
      msg.yaw_gimbal = gs.yaw;
      msg.pitch_gimbal = gs.pitch;
      msg.bullet_speed = gs.bullet_speed;
      msg.yaw_vel = plan_result.yaw_vel;
      msg.pitch_vel = plan_result.pitch_vel;
      msg.yaw_acc = plan_result.yaw_acc;
      msg.pitch_acc = plan_result.pitch_acc;
      msg.yaw_vel_gimbal = gs.yaw_vel;
      msg.pitch_vel_gimbal = gs.pitch_vel;
      msg.yaw_acc_gimbal = yaw_acc_gimbal;
      msg.pitch_acc_gimbal = pitch_acc_gimbal;
      debug_pub_->publish(msg);
    }

    auto now = std::chrono::steady_clock::now();
    if (
      plan_result.control && now - last_log_time >
      std::chrono::milliseconds(200)) {
      // utils::logger()->debug(
      //   "[Pipeline] 规划输出: yaw={:.3f} pitch={:.3f} fire={} "
      //   "target_pitch={:.3f} "
      //   "Gimbal_yaw={:.3f} Gimbal_pitch={:.3f}",
      //   plan_result.yaw, plan_result.pitch, plan_result.fire,
      //   plan_result.target_pitch, gs.yaw, gs.pitch);
      last_log_time = now;
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  utils::logger()->info("[Pipeline] 规划线程退出");
}

}  // namespace pipeline

int main(int argc, char ** argv)
{
  const std::string keys =
    "{help h usage ? | | 输出命令行参数说明}"
    "{@config-path   | | YAML配置文件路径}";

  cv::CommandLineParser cli(argc, argv, keys);
  if (cli.has("help")) {
    cli.printMessage();
    return 0;
  }

  std::string config_path = std::filesystem::current_path().string() + "/src/config/standard3.yaml";
  if (cli.has("@config-path")) {
    config_path = cli.get<std::string>("@config-path");
  }

  rclcpp::init(argc, argv);
  std::signal(SIGINT, Application::handle_signal);

  try {
    Application::PipelineApp app(app_config::AppConfig::load(config_path));
    int ret = app.run();
    rclcpp::shutdown();
    return ret;
  } catch (const std::exception & e) {
    utils::logger()->error("[Pipeline] 程序异常终止: {}", e.what());
  }

  rclcpp::shutdown();
  return 1;
}
