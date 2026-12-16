// sim_node.cpp
//
// rm_aim_sim 闭环接入节点：用 SimClient 替换实车相机/串口，复用 Auto_aim 的
// Solver/Tracker/Planner/Shooter 内核，不改动既有包。
//
// 两种模式（--mode）：
//   ideal  仿真理想角点(state.camera.armors)→合成 Armor，绕过检测，验证解算/跟踪/控制闭环。
//          可配合无界面仿真 ./run.sh --headless -- --remote。
//   image  取渲染帧→Auto_aim 真实 Detector→全链路。需图形仿真 ./run.sh -- --remote。
//
// 坐标/符号约定已对齐（见 src/config/sim.yaml 的内外参注释）。
// 默认绝不开火；通过 --fire 显式开启火控，前提是已完成不开火验收。
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <list>
#include <map>
#include <optional>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include <Eigen/Geometry>
#include <opencv2/imgproc.hpp>

#include "app_config/app_config.hpp"
#include "armor.hpp"
#include "detect_node.hpp"
#include "gimbal.hpp"
#include "logger.hpp"
#include "math_tools.hpp"
#include "planner.hpp"
#include "shooter.hpp"
#include "solver_node.hpp"
#include "tracker.hpp"

#include "sim_client.hpp"
#include "sim_feedback.hpp"

namespace
{
using Armor = armor_auto_aim::Armor;
using Clock = std::chrono::steady_clock;
std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop.store(true); }

// 仿真车型 → Auto_aim 装甲名 / 类型。sim 的 sentry 逻辑编号 7，映射到 ArmorName::sentry。
std::pair<armor_auto_aim::ArmorName, armor_auto_aim::ArmorType> robot_to_armor(const std::string & r)
{
  using N = armor_auto_aim::ArmorName;
  using T = armor_auto_aim::ArmorType;
  if (r == "hero") return {N::one, T::big};
  if (r == "infantry_3") return {N::three, T::small};
  if (r == "infantry_4") return {N::four, T::small};
  if (r == "infantry_5") return {N::five, T::small};
  if (r == "sentry") return {N::sentry, T::small};
  return {N::three, T::small};
}

// 从 state.camera.armors 的理想角点(TL/TR/BR/BL 像素)合成 Armor，供 solver/tracker 使用。
std::list<Armor> ideal_armors(const sim::Json & state)
{
  std::list<Armor> armors;
  if (!state.contains("camera") || !state["camera"].contains("armors")) return armors;
  const auto [name, type] = robot_to_armor(state.value("appearance", sim::Json::object())
                                             .value("robot", std::string("infantry_3")));
  const bool red = state.value("appearance", sim::Json::object()).value("team", std::string()) == "red";
  const auto color = red ? armor_auto_aim::Color::red : armor_auto_aim::Color::blue;
  for (const auto & a : state["camera"]["armors"]) {
    if (!a.contains("corners")) continue;
    std::vector<cv::Point2f> pts;
    for (const auto & c : a["corners"]) {
      if (c.size() != 2) continue;
      pts.emplace_back(c[0].get<float>(), c[1].get<float>());
    }
    if (pts.size() != 4) continue;
    Armor armor;
    armor.color = color;
    armor.name = name;
    armor.type = type;
    armor.rank = Armor::getRankFromName(name);
    armor.points = pts;
    armor.center = (pts[0] + pts[1] + pts[2] + pts[3]) / 4.0F;
    armor.confidence = 1.0F;
    armor.is_valid = true;
    armors.push_back(std::move(armor));
  }
  return armors;
}
}  // namespace

int main(int argc, char ** argv)
{
  std::string channel = "default";
  std::string config_path = std::filesystem::current_path().string() + "/src/config/sim.yaml";
  std::string mode = "ideal";
  bool allow_fire = false;
  double duration = 0.0;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      std::printf(
        "sim_node [--channel=default] [--config=PATH] [--mode=ideal|image] [--fire] [--duration=0]\n"
        "  先启动仿真: ideal 可 ./run.sh --headless -- --remote; image 需 ./run.sh -- --remote\n"
        "  角度单位 rad；默认绝不开火，--fire 才启用火控。\n");
      return 0;
    }
    if (arg == "--fire") { allow_fire = true; continue; }
    const auto eq = arg.find('=');
    if (eq == std::string::npos) { std::fprintf(stderr, "Use --opt=value: %s\n", arg.c_str()); return 1; }
    const auto key = arg.substr(0, eq), val = arg.substr(eq + 1);
    if (key == "--channel") channel = val;
    else if (key == "--config") config_path = val;
    else if (key == "--mode") mode = val;
    else if (key == "--duration") duration = std::stod(val);
    else { std::fprintf(stderr, "Unknown option: %s\n", arg.c_str()); return 1; }
  }
  if (mode != "ideal" && mode != "image") {
    std::fprintf(stderr, "--mode must be ideal or image\n");
    return 1;
  }
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);

  try {
    const auto app_config = app_config::AppConfig::load(config_path);
    auto solver = std::make_unique<solver::Solver>(app_config.solver);
    // Independent diagnostic solver: visualization must not change the tracker's PnP history.
    solver::Solver debug_solver(app_config.solver);
    auto tracker = std::make_unique<tracker::Tracker>(app_config.tracker, *solver);
    auto planner = std::make_unique<plan::Planner>(app_config.planner);
    // sim_node 统一以仿真物理时钟 sim_time 驱动规划，禁用挂钟 compute_lead_ 避免时间轴混叠
    planner->set_compensate_compute_time(false);
    auto shooter = std::make_unique<shooter::Shooter>(app_config.shooter);
    std::unique_ptr<armor_auto_aim::Detector> detector;
    if (mode == "image") detector = std::make_unique<armor_auto_aim::Detector>(app_config.detector);

    sim::SimClient client(channel);
    utils::logger()->info(
      "[Sim] 已连接通道 '{}' | mode={} | fire={}", channel, mode, allow_fire ? "on" : "off");

    const auto start = Clock::now();
    auto last_report = start;
    std::string last_state = "lost";
    std::uint64_t tracking_generation = 0;
    utils::logger()->info(
      "[Sim] single-armor policy={} (dual_model_enabled={}, single_plate_debug={}) | feedback=detection.json",
      app_config.tracker.single_plate_debug ? "forced-debug" :
        app_config.tracker.dual_model_enabled ? "auto" : "off (legacy Vehicle11D)",
      app_config.tracker.dual_model_enabled, app_config.tracker.single_plate_debug);
    // 每秒窗口统计：处理帧数 / 进入 tracker 前的装甲数、颜色分布、与仿真车型一致的编号/类型数，
    // 以及 tracker 内部 PnP 失败次数（据 solver 最近一次结果判定）。
    std::uint64_t frames_window = 0, armors_window = 0, red_window = 0, blue_window = 0;
    std::uint64_t named_window = 0, pnp_fail_window = 0;
    std::map<std::string, std::uint64_t> mismatch_window;  // "name/type" → 次数

    // 图像模式下异步感知 + 高频控制状态（与实车 sentry_node 100 Hz planner_loop 同构）
    // 统一使用仿真物理时钟 sim_time 映射到单调 time_point，消除 GPU readback 慢动作造成的 wall/sim 时钟漂移
    auto sim_tp = [&](double sim_time_s) {
      const double safe_s = (std::isfinite(sim_time_s) && sim_time_s > 0.0) ? sim_time_s : 0.0;
      return start + std::chrono::duration_cast<Clock::duration>(
                       std::chrono::duration<double>(safe_s));
    };
    std::optional<tracker::TargetVariant> latest_target;
    Clock::time_point latest_target_time = start;
    std::optional<cv::Point2f> last_matched_center;
    int roi_temp_lost_frames = 0;

    auto sync_context_generation = [&]() -> bool {
      if (tracking_generation == client.context_generation()) {
        return false;
      }
      const bool changed = (tracking_generation != 0);
      if (changed) {
        tracker = std::make_unique<tracker::Tracker>(app_config.tracker, *solver);
        last_state = "lost";
        latest_target.reset();
        last_matched_center.reset();
        roi_temp_lost_frames = 0;
        utils::logger()->info("[Sim] Context changed; discarded the old tracking target");
      }
      tracking_generation = client.context_generation();
      return changed;
    };

    auto dispatch_control = [&](const std::optional<tracker::TargetVariant> & target_opt,
                                Clock::time_point ctrl_now) {
      io::GimbalState gs{};
      gs.yaw = static_cast<float>(client.gimbal_yaw());
      gs.pitch = static_cast<float>(client.gimbal_pitch());
      gs.yaw_vel = static_cast<float>(client.gimbal_yaw_vel());
      gs.pitch_vel = static_cast<float>(client.gimbal_pitch_vel());
      gs.bullet_speed = static_cast<float>(client.bullet_speed());

      auto plan = planner->plan(target_opt, gs.bullet_speed, ctrl_now);
      bool fire = false;
      if (allow_fire && target_opt.has_value())
        fire = plan.fire && shooter->checkfire(
          plan.check_yaw, plan.check_pitch, gs, target_opt.value(),
          plan.aim_plate_dist, plan.aim_plate_cos_inc);

      const bool safe = plan.control && std::isfinite(plan.yaw) && std::isfinite(plan.pitch);
      const bool live = safe && client.fresh() && !client.paused() && client.enabled();
      if (safe)
        client.send(
          true, fire, plan.yaw, plan.pitch, plan.yaw_vel, plan.pitch_vel, plan.yaw_acc,
          plan.pitch_acc);
      else
        client.send(false, false, gs.yaw, gs.pitch);
      return std::tuple<plan::Plan, io::GimbalState, bool, bool, bool>{plan, gs, safe, live, fire};
    };

    // 单次闭环：解算姿态 → 跟踪 → 规划 → 火控判定 → 下发绝对目标角。
    auto cycle = [&](std::list<Armor> & armors, const Eigen::Quaterniond & q,
                     Clock::time_point obs_tp, Clock::time_point ctrl_tp,
                     bool use_color, const sim::Json & observation) {
      const double t_sec = utils::delta_time(obs_tp, start);
      solver->updateIMU(q, t_sec);
      // tracker 会就地按 enemy_color 过滤，先统计输入，便于区分「检不出」「颜色不符」「编号/类型误判」。
      ++frames_window;
      const auto [want_name, want_type] = robot_to_armor(client.robot());
      for (const auto & a : armors) {
        ++armors_window;
        if (a.color == armor_auto_aim::Color::red) ++red_window;
        else if (a.color == armor_auto_aim::Color::blue) ++blue_window;
        if (a.name == want_name && a.type == want_type) {
          ++named_window;
        } else {
          ++mismatch_window[a.getNameString() + "/" + armor_auto_aim::ARMOR_TYPES[a.type]];
        }
      }
      const bool had_armor = !armors.empty();
      const auto detections = armors;  // Keep unfiltered input for the client overlay.
      auto targets = tracker->track(armors, obs_tp, use_color);
      if (had_armor && !solver->getLastPnPResult().success) ++pnp_fail_window;
      std::optional<tracker::TargetVariant> target;
      if (!targets.empty()) target = targets.front();
      latest_target = target;
      latest_target_time = obs_tp;

      const std::string cur_st = tracker->state();
      if (target.has_value() && (cur_st == "tracking" || cur_st == "detecting" || cur_st == "temp_lost")) {
        roi_temp_lost_frames = (cur_st == "temp_lost") ? (roi_temp_lost_frames + 1) : 0;
        const auto tracked_name = std::visit([](const auto & t) { return t.name; }, *target);
        const auto tracked_type = std::visit([](const auto & t) { return t.armor_type; }, *target);
        last_matched_center.reset();
        for (const auto & a : armors) {
          if (a.name == tracked_name && a.type == tracked_type) {
            last_matched_center = a.center;
            break;
          }
        }
      } else {
        last_matched_center.reset();
        roi_temp_lost_frames = 0;
      }

      auto [plan, gs, safe, live, fire] = dispatch_control(target, ctrl_tp);

      const auto st = tracker->state();
      debug_solver.updateIMU(q, t_sec);
      auto feedback = sim::make_feedback(
        detections, debug_solver, t_sec, target, st, app_config.tracker, plan, live, live && fire,
        allow_fire, use_color);
      feedback["mode"] = mode;
      client.send_feedback(observation, std::move(feedback));
      if (st != last_state) {
        utils::logger()->info("[Sim] tracker: {} -> {}", last_state, st);
        last_state = st;
      }
      const auto wall_now = Clock::now();
      if (wall_now - last_report > std::chrono::seconds(1)) {
        last_report = wall_now;
        utils::logger()->info(
          "[Sim] frames={} armors={}(red={},blue={},named={}) pnp_fail={} state={} target={} "
          "cmd(yaw={:.3f},pitch={:.3f}) actual(yaw={:.3f},pitch={:.3f}) bullet={:.1f} fire={}",
          frames_window, armors_window, red_window, blue_window, named_window, pnp_fail_window, st,
          target.has_value(), safe ? plan.yaw : 0.F, safe ? plan.pitch : 0.F, gs.yaw, gs.pitch,
          gs.bullet_speed, fire);
        if (!mismatch_window.empty()) {
          std::string other;
          for (const auto & [label, count] : mismatch_window)
            other += (other.empty() ? "" : ", ") + label + "x" + std::to_string(count);
          utils::logger()->info("[Sim]   编号/类型与仿真车型不符: {}", other);
        }
        frames_window = armors_window = red_window = blue_window = named_window = 0;
        pnp_fail_window = 0;
        mismatch_window.clear();
      }
    };

    auto last_fresh = start;
    auto last_stale_warn = start;
    while (!g_stop.load() &&
           (duration == 0.0 || utils::delta_time(Clock::now(), start) < duration)) {
      const bool got = client.poll_state();
      const auto loop_now = Clock::now();
      if (got) {
        last_fresh = loop_now;
        sync_context_generation();
      } else if (
        loop_now - last_fresh > std::chrono::seconds(1) &&
        loop_now - last_stale_warn > std::chrono::seconds(1)) {
        // 状态断流：仿真未启动/已退出/通道不一致。SimClient::send 内部已因 !fresh() 停控。
        last_stale_warn = loop_now;
        utils::logger()->warn(
          "[Sim] {:.1f}s 未收到新状态：检查仿真是否在运行、--channel 是否一致",
          utils::delta_time(loop_now, last_fresh));
      }
      if (client.has_state() && client.paused()) {
        if (got) client.send(false, false, client.gimbal_yaw(), client.gimbal_pitch());
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        continue;
      }
      if (mode == "ideal") {
        if (got) {
          auto armors = ideal_armors(client.state());
          const auto tp = sim_tp(client.state().value("sim_time", 0.0));
          cycle(armors, client.quaternion(), tp, tp, false, client.state());
        }
      } else {
        client.request_frame();
        sim::Sample s;
        if (client.try_frame(s)) {
          // 收到帧立即发起下一帧渲染请求，让 Godot GPU readback 与本端 CPU 检测流水线重叠
          client.request_frame();
          const auto obs_tp = sim_tp(s.metadata.value("sim_time", 0.0));
          const auto q = sim::quaternion_from(s.metadata.at("gimbal"));
          const double obs_sec = utils::delta_time(obs_tp, start);
          // 用当前帧精确曝光云台姿态 + EKF 目标预测重投影生成动态 ROI（detecting / tracking / 短暂 temp_lost <= 3 帧）
          constexpr int kMaxTempLostRoiFrames = 3;
          std::optional<cv::Point2f> roi_hint;
          const std::string pre_st = tracker->state();
          if (
            latest_target.has_value() &&
            (pre_st == "tracking" || pre_st == "detecting" ||
             (pre_st == "temp_lost" && roi_temp_lost_frames <= kMaxTempLostRoiFrames))) {
            solver->updateIMU(q, obs_sec);
            const double roi_dt = utils::delta_time(obs_tp, latest_target_time);
            roi_hint = tracker::predict_roi_center_hint(
              *latest_target, roi_dt, *solver, s.bgr.cols, s.bgr.rows);
            if (!roi_hint.has_value() && pre_st == "detecting" &&
                std::isfinite(roi_dt) && roi_dt >= -0.05 && roi_dt <= 0.1) {
              roi_hint = last_matched_center;
            }
          }
          auto dets = detector->detect(s.bgr, roi_hint, nullptr, tracker->enemy_color());
          // 检测完成后刷新一次最新仿真状态；若推理期间仿真切换会话或暂停则立即丢弃旧帧
          if (client.poll_state()) {
            last_fresh = Clock::now();
            if (sync_context_generation() || client.paused()) {
              continue;
            }
          }
          const auto raw_ctrl_tp = sim_tp(
            client.state().value("sim_time", s.metadata.value("sim_time", 0.0)));
          const auto ctrl_tp = (raw_ctrl_tp < obs_tp) ? obs_tp : raw_ctrl_tp;
          std::list<Armor> armors(dets.begin(), dets.end());
          cycle(armors, q, obs_tp, ctrl_tp, true, s.metadata);
        } else if (got && latest_target.has_value()) {
          // 在两帧图像之间按仿真高频状态持续规划与发控（与实车 100 Hz planner_loop 同构）
          const auto ctrl_tp = sim_tp(client.state().value("sim_time", 0.0));
          const double age = utils::delta_time(ctrl_tp, latest_target_time);
          if (std::isfinite(age) && age >= -0.05 && age <= 0.25) {
            dispatch_control(latest_target, ctrl_tp);
          } else {
            latest_target.reset();
            last_matched_center.reset();
            roi_temp_lost_frames = 0;
            dispatch_control(std::nullopt, ctrl_tp);
          }
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    client.send(false, false, 0.0, 0.0);
    utils::logger()->info("[Sim] 正常退出");
    return 0;
  } catch (const std::exception & e) {
    utils::logger()->error("[Sim] 异常终止: {}", e.what());
    return 1;
  }
}
