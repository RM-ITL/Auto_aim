#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "planner.hpp"
#include "tracker.hpp"

namespace
{
using Clock = std::chrono::steady_clock;
using Model = predict::TrackingModelType;
void check(bool ok, const std::string & message)
{
  if (!ok) throw std::runtime_error(message);
}
solver::Armor_pose pose(double angle, double height = 0.10, double radius = 0.24)
{
  solver::Armor_pose p;
  p.id = armor_auto_aim::three;
  p.type = armor_auto_aim::small;
  p.world_position = {3.0 - radius * std::cos(angle), -radius * std::sin(angle), height};
  const auto ypd = utils::xyz2ypd(p.world_position);
  p.world_spherical.yaw = ypd[0];
  p.world_spherical.pitch = ypd[1];
  p.world_spherical.distance = ypd[2];
  p.world_orientation.yaw = angle;
  p.timestamp = 0.0;
  return p;
}
struct Fixture
{
  Clock::time_point start = Clock::now();
  double elapsed = 0.0;
  predict::Target target;
  Fixture()
  : target(pose(-CV_PI / 4), start, 0.24, 4,
      (Eigen::VectorXd(11) << 1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1).finished())
  {
    target.single_plate_threshold = 20;
  }
  void step(std::vector<solver::Armor_pose> observations, double dt = 1.0 / 22.0)
  {
    elapsed += dt;
    for (auto & p : observations) p.timestamp = elapsed;
    target.predict(start + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(elapsed)));
    target.update(observations);
    check(target.ekf_x().allFinite(), "finite target output");
  }
};
std::vector<solver::Armor_pose> dual()
{
  return {pose(-CV_PI / 4), pose(CV_PI / 4, 0.04)};
}
void static_dual()
{
  Fixture f;
  for (int i = 0; i < 1320; ++i) f.step(dual());
  check(f.target.active_model() == Model::Vehicle11D, "static dual stays vehicle");
  check(f.target.diag().model_switch_count == 0, "static dual must not oscillate");
  check(std::abs(f.target.diag().h + 0.06) < 0.003, "height converges without periodic resets");
}
void recovery()
{
  Fixture f;
  for (int i = 0; i < 66; ++i) f.step({pose(-CV_PI / 4)});
  check(f.target.active_model() == Model::SingleArmor, "single plate downgrades");
  check(f.target.diag().model_switch_count == 1, "single downgrade only once");
  for (int i = 0; i < 1320; ++i) {
    f.step(dual());
    if (f.target.active_model() == Model::Vehicle11D && f.target.diag().model_switch_count == 2) {
      check(f.target.ekf().P(10, 10) < f.target.max_var_h,
            "promotion exposes an updated posterior, never construction covariance");
    }
  }
  check(f.target.active_model() == Model::Vehicle11D, "dual observations recover vehicle");
  check(f.target.diag().model_switch_count == 2, "recovery does not restart the oscillation");
  check(f.target.ekf().P(10, 10) < f.target.max_var_h, "recovered geometry is a posterior");
}
void reject_false_recovery()
{
  for (const std::string kind : {"opposite", "teleport", "wrong_angle", "nan"}) {
    Fixture f;
    for (int i = 0; i < 66; ++i) f.step({pose(-CV_PI / 4)});
    auto bad = pose(kind == "opposite" ? 3 * CV_PI / 4 : CV_PI / 4, 0.04);
    if (kind == "teleport") bad.world_position[0] += 2.0;
    if (kind == "wrong_angle") bad.world_orientation.yaw += 0.6;
    if (kind == "nan") bad.world_position[2] = std::numeric_limits<double>::quiet_NaN();
    for (int i = 0; i < 100; ++i) f.step({pose(-CV_PI / 4), bad});
    check(f.target.active_model() == Model::SingleArmor, "reject false recovery: " + kind);
    check(f.target.diag().model_switch_count == 1, "no false promotion: " + kind);
  }
}
void timing()
{
  for (double hz : {22.0, 60.0, 100.0}) {
    Fixture f;
    f.target.single_observation_time = 0.9;
    f.target.model_switch_debounce_time = 0.23;
    f.target.model_switch_cooldown_time = 0.45;
    f.target.switch_blend_time = 0.14;
    while (f.target.active_model() == Model::Vehicle11D && f.elapsed < 2.0)
      f.step({pose(-CV_PI / 4)}, 1.0 / hz);
    check(std::abs(f.elapsed - 0.9) <= 1.0 / hz + 1e-6, "seconds entry is frame-rate independent");
    check(f.target.transitioning(), "time blend starts on switch");
    for (int i = 0; i < int(std::ceil(0.16 * hz)); ++i) f.step({pose(-CV_PI / 4)}, 1.0 / hz);
    check(!f.target.transitioning(), "time blend completes independently of frame count");
  }
  Fixture f;
  f.target.single_observation_time = 0.9;
  f.target.unobs_timeout = 10.0;  // Isolate low-omega evidence from independent timeout degradation.
  for (int i = 0; i < 15; ++i) f.step({pose(-CV_PI / 4)});
  f.step({});
  for (int i = 0; i < 10; ++i) f.step({pose(-CV_PI / 4)});
  check(f.target.active_model() == Model::Vehicle11D, "missing evidence breaks continuous single window");
}
void emergency()
{
  Fixture f;
  for (int i = 0; i < 50; ++i) f.step(dual());
  // Fault injection into this mutable fixture: a failing vehicle must yield to a healthy shadow.
  auto & ekf = const_cast<motion_model::ExtendedKalmanFilter &>(f.target.ekf());
  ekf.x[8] = 0.60;
  f.target.update(std::vector<solver::Armor_pose>{});
  check(f.target.active_model() == Model::SingleArmor, "emergency degradation bypasses normal cooldown");
  check(f.target.diag().last_switch_reason == "vehicle_diverged", "emergency reason retained");
  check(!f.target.diverged(), "healthy single model remains usable");
}
app_config::PlannerConfig planner_config()
{
  app_config::PlannerConfig c;
  c.max_yaw_acc = c.max_pitch_acc = 20.0;
  c.Q_yaw = c.Q_pitch = {9e6, 0};
  c.R_yaw = c.R_pitch = {1};
  c.fire_thresh = 0.003;
  c.decision_speed = 7.0;
  return c;
}
void planning()
{
  auto config = planner_config();
  plan::Planner planner(config);
  Fixture f;
  for (int i = 0; i < 66; ++i) f.step({pose(-CV_PI / 4)});
  auto before = planner.plan(f.target, 23.0);
  check(before.control && before.aim_plate_index == f.target.last_id, "single plan uses observed plate");
  bool recovered = false;
  for (int i = 0; i < 1320; ++i) {
    f.step(dual());
    const auto p = planner.plan(f.target, 23.0);
    check(p.control && std::isfinite(p.yaw) && std::isfinite(p.pitch), "finite MPC plan");
    if (f.target.active_model() == Model::Vehicle11D) {
      check(p.aim_plate_index == f.target.last_id, "promotion preserves physical aim identity");
      check(!p.fire, "promotion settling is not fire-ready");
      recovered = true;
      break;
    }
  }
  check(recovered, "planner fixture recovers");
  const int count = f.target.diag().model_switch_count;
  const auto covariance = f.target.ekf().P;
  for (int i = 0; i < 3; ++i) planner.plan(f.target, 23.0);
  check(f.target.diag().model_switch_count == count && f.target.ekf().P == covariance,
        "MPC copies cannot advance tracker evidence or covariance");
  planner.plan(std::optional<predict::Target>{}, 23.0);
  Fixture other;
  other.step(dual());
  check(planner.plan(other.target, 23.0).control, "lost/reacquired target resets selection");
}
void rotating_recovery()
{
  Fixture f;
  for (int i = 0; i < 66; ++i) f.step({pose(-CV_PI / 4)});
  int vehicle_frames = 0;
  for (int i = 0; i < 440; ++i) {
    const double angle = -CV_PI / 4 + i * 2.0 / 22.0;
    std::vector<solver::Armor_pose> observations;
    for (int slot = 0; slot < 4; ++slot) {
      const double yaw = angle + slot * CV_PI / 2;
      auto p = pose(yaw, slot % 2 ? 0.04 : 0.10);
      if (p.world_position[0] * std::cos(yaw) + p.world_position[1] * std::sin(yaw) > 0.0)
        observations.push_back(p);
    }
    f.step(observations);
    vehicle_frames += f.target.active_model() == Model::Vehicle11D;
  }
  check(vehicle_frames > 100, "rotating observations can recover a usable vehicle model");
}
void uv_recovery(const app_config::AppConfig & config)
{
  solver::Solver solver(config.solver);
  solver.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
  Fixture f;
  f.target.set_uv_context(&solver, true, 6.0, 0.10, 0.40);
  auto projected = [&](std::vector<solver::Armor_pose> poses) {
    for (auto & p : poses) p.detected_corners = solver.getYawOptimizer()->reproject_armor_out(
      p.world_position, p.world_orientation.yaw, p.type, p.id);
    return poses;
  };
  for (int i = 0; i < 1320; ++i) f.step(projected(dual()));
  check(f.target.diag().model_switch_count == 0, "UV static dual does not oscillate");
  for (int i = 0; i < 66; ++i) f.step(projected({pose(-CV_PI / 4)}));
  check(f.target.active_model() == Model::SingleArmor, "UV single downgrade");
  for (int i = 0; i < 1320; ++i) f.step(projected(dual()));
  check(f.target.active_model() == Model::Vehicle11D && f.target.diag().model_switch_count == 2,
        "UV candidate recovers exactly once");

  Fixture bad;
  for (int i = 0; i < 66; ++i) bad.step({pose(-CV_PI / 4)});
  bad.target.set_uv_context(&solver, true, 6.0, 0.10, 0.40);
  auto invalid = projected(dual());
  // Valid pose metadata must not let a fully rejected pixel update qualify for recovery.
  for (auto & p : invalid) for (auto & c : p.detected_corners) c.x += 10000.0F;
  for (int i = 0; i < 200; ++i) bad.step(invalid);
  check(bad.target.active_model() == Model::SingleArmor, "rejected UV observations cannot promote");

  // UV 冷启动先验方差上限保护：构造阶段 r/l/h 方差应被约束至物理合理上限，同时仍严格高于收敛门限
  Fixture cold;
  cold.target.set_uv_context(&solver, true, 6.0, 0.10, 0.40);
  check(cold.target.ekf().P(8, 8) <= 0.05 + 1e-9 && cold.target.ekf().P(8, 8) > cold.target.geom_var_threshold,
        "UV cold-start P_r bounded yet above convergence threshold");
  check(cold.target.ekf().P(9, 9) <= 0.05 + 1e-9 && cold.target.ekf().P(9, 9) > cold.target.geom_var_threshold,
        "UV cold-start P_l bounded yet above convergence threshold");
  check(cold.target.ekf().P(10, 10) <= 0.02 + 1e-9 && cold.target.ekf().P(10, 10) > cold.target.max_var_h,
        "UV cold-start P_h bounded yet above convergence threshold");
  // YPDA 模式(use_uv=false)不受 UV 方差收窄影响
  Fixture ypda;
  ypda.target.set_uv_context(&solver, false, 6.0, 0.10, 0.40);
  check(ypda.target.ekf().P(8, 8) > 0.5, "YPDA P_r remains unchanged when use_uv=false");
}
void tracker_mislabel_tolerance(const app_config::AppConfig & cfg)
{
  solver::Solver solver(cfg.solver);
  solver.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
  tracker::Tracker trk(cfg.tracker, solver);
  auto * yaw_opt = solver.getYawOptimizer();
  check(yaw_opt != nullptr, "YawOptimizer must be available");

  const auto enemy_color = (cfg.tracker.enemy_color == "red")
                             ? armor_auto_aim::Color::red
                             : armor_auto_aim::Color::blue;
  auto make_armor = [&](const Eigen::Vector3d & world_pos, double yaw,
                        armor_auto_aim::ArmorName name, armor_auto_aim::ArmorType type) {
    auto pts = yaw_opt->reproject_armor_out(world_pos, yaw, type, name);
    check(pts.size() == 4, "synthetic armor projection must yield 4 corners");
    armor_auto_aim::Armor a;
    a.color = enemy_color;
    a.name = name;
    a.type = type;
    a.rank = armor_auto_aim::Armor::getRankFromName(name);
    a.points = pts;
    a.center = (pts[0] + pts[1] + pts[2] + pts[3]) * 0.25f;
    a.center_norm = {a.center.x / 1440.0f, a.center.y / 1080.0f};
    a.confidence = 0.95f;
    a.is_valid = true;
    return a;
  };

  auto now = Clock::now();
  const Eigen::Vector3d pos_a(3.5, 0.0, 0.10);
  // 连续 4 帧 3 号小装甲板进入稳定 tracking
  for (int i = 0; i < 4; ++i) {
    now += std::chrono::milliseconds(15);
    std::list<armor_auto_aim::Armor> dets = {
      make_armor(pos_a, 0.0, armor_auto_aim::three, armor_auto_aim::small)};
    auto res = trk.track(dets, now, true);
    if (i >= 2) check(trk.state() == "tracking" && !res.empty(), "tracker enters tracking");
  }

  // 1) 单帧与连续第 2 帧数字误判为 five，但位置/朝向均在严格门控内 -> 应保持 tracking 不丢跟
  now += std::chrono::milliseconds(15);
  {
    std::list<armor_auto_aim::Armor> dets = {
      make_armor(pos_a + Eigen::Vector3d(0.01, 0.01, 0.0), 0.0, armor_auto_aim::five, armor_auto_aim::small)};
    auto res = trk.track(dets, now, true);
    check(trk.state() == "tracking" && !res.empty(),
          "single-frame numeric mislabel within 0.18m must preserve tracking");
  }
  now += std::chrono::milliseconds(15);
  {
    std::list<armor_auto_aim::Armor> dets = {
      make_armor(pos_a + Eigen::Vector3d(0.01, 0.01, 0.0), 0.0, armor_auto_aim::five, armor_auto_aim::small)};
    auto res = trk.track(dets, now, true);
    check(trk.state() == "tracking" && !res.empty(),
          "second consecutive numeric mislabel within 0.18m preserves tracking");
  }
  // 连续第 3 帧仍未恢复精确 name 匹配 -> 必须触发连续回退上限拒连（防永久跨车劫持）
  now += std::chrono::milliseconds(15);
  {
    std::list<armor_auto_aim::Armor> dets = {
      make_armor(pos_a + Eigen::Vector3d(0.01, 0.01, 0.0), 0.0, armor_auto_aim::five, armor_auto_aim::small)};
    trk.track(dets, now, true);
    check(trk.state() == "temp_lost",
          "third consecutive mislabel fallback must be rejected to prevent permanent cross-car hijack");
  }

  // 恢复一帧精确 3 号匹配以清零连续回退计数，并记录当前 Solver 最近位姿
  now += std::chrono::milliseconds(15);
  {
    std::list<armor_auto_aim::Armor> dets = {
      make_armor(pos_a, 0.0, armor_auto_aim::three, armor_auto_aim::small)};
    auto res = trk.track(dets, now, true);
    check(trk.state() == "tracking" && !res.empty(), "exact match recovers tracking");
  }
  const double saved_last_pose_ts = solver.getLastpose().timestamp;

  // 2) 另一辆 1.0 m 外的 five 车 -> 必须严门控拒连进入 temp_lost，且绝不污染 Solver 最近位姿
  now += std::chrono::milliseconds(15);
  {
    std::list<armor_auto_aim::Armor> dets = {
      make_armor(pos_a + Eigen::Vector3d(0.0, 1.0, 0.0), 0.0, armor_auto_aim::five, armor_auto_aim::small)};
    trk.track(dets, now, true);
    check(trk.state() == "temp_lost",
          "distant mislabeled armor (>0.18m) must NOT hijack tracked target");
    check(std::abs(solver.getLastpose().timestamp - saved_last_pose_ts) < 1e-9,
          "rejected mislabel candidate must NOT pollute solver last_armor_pose_");
  }

  // 3) 即使贴近位置但误判为 outpost -> 必须拒连（特殊目标严格隔离）
  now += std::chrono::milliseconds(15);
  {
    std::list<armor_auto_aim::Armor> dets = {
      make_armor(pos_a, 0.0, armor_auto_aim::outpost, armor_auto_aim::small)};
    trk.track(dets, now, true);
    check(trk.state() == "temp_lost",
          "outpost detection must NOT be associated to normal vehicle target");
  }
}

void roi_hint_negative_k3_foldback_guard(const app_config::AppConfig & base_cfg)
{
  // 构造 8mm 强负 k3 (-2.92) 镜头参数，验证 45° 离轴目标被无畸变针孔视场门控拦截，绝不畸变翻折回画内
  app_config::SolverConfig solver_cfg = base_cfg.solver;
  solver_cfg.camera_intri.focal_length = {2400.0, 2400.0};
  solver_cfg.camera_intri.principal_point = {720.0, 540.0};
  solver_cfg.camera_intri.disto_param = {-0.08, 0.30, 0.0, 0.0, -2.92};
  solver::Solver solver(solver_cfg);
  solver.updateIMU(Eigen::Quaterniond::Identity(), 0.0);

  // 构造标准目标位于相机光轴正前方 4.0 m -> 合法画内投影应返回有效 ROI 提示
  Fixture f;
  f.target.dual_model_enabled = false;
  f.step({}, 0.02);
  auto & ekf = const_cast<motion_model::ExtendedKalmanFilter &>(f.target.ekf());
  ekf.x << 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.24, 0.0, 0.0;
  f.target.predict(0.0);
  tracker::TargetVariant in_fov_var = f.target;
  const auto hint_in = tracker::predict_roi_center_hint(in_fov_var, 0.0, solver, 1440, 1080);
  check(hint_in.has_value() && hint_in->x > 500.0f && hint_in->x < 940.0f,
        "in-FOV target must produce valid ROI hint");

  // 将目标置于 45° 离轴（world X=3.0, Y=3.0 -> 光学系 x/z ≈ -1.0，针孔 u ≈ -1680 严重出画）
  ekf.x << 3.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.24, 0.0, 0.0;
  f.target.predict(0.0);
  tracker::TargetVariant off_axis_var = f.target;
  const auto hint_off = tracker::predict_roi_center_hint(off_axis_var, 0.0, solver, 1440, 1080);
  check(!hint_off.has_value(),
        "45-deg off-axis target under strong negative-k3 lens must be rejected by pinhole FOV gate");
}
void selection_hysteresis()
{
  auto config = planner_config();
  plan::Planner planner(config);
  Fixture f;
  f.target.dual_model_enabled = false;
  // 预热跨过前 3 帧冷启动锁板期（BL-14），验证稳态多板滞回切换逻辑
  for (int i = 0; i < 4; ++i) f.step(dual(), 0.02);
  auto sample = [&](double angle, double omega = 0.0) {
    // 喂入有效观测以推进 observed_at_（空观测/全拒帧按 P1-2 契约不得伪刷新 observed_at_），随后注入受控几何。
    f.step(dual(), 0.02);
    f.target.single_plate_mode = false;
    auto & ekf = const_cast<motion_model::ExtendedKalmanFilter &>(f.target.ekf());
    ekf.x << 3.0, 0, 0, 0, 0.10, 0, angle, omega, 0.24, 0, 0;
    f.target.predict(0.0);  // Refresh the output after controlled geometry injection.
    return planner.plan(f.target, 23.0);
  };
  auto first = sample(-CV_PI / 4 + 0.01);
  check(first.control && first.aim_plate_index == 0, "initial nearer plate selected");
  for (int i = 0; i < 30; ++i) {
    const auto p = sample(-CV_PI / 4 + (i % 2 ? 0.01 : -0.01));
    check(p.aim_plate_index == 0, "near ties do not cause plate chatter");
  }
  auto p = sample(-1.0);
  check(p.aim_plate_index == 0, "one better observation cannot switch the plate");
  for (int i = 0; i < 20; ++i) planner.plan(f.target, 23.0);
  check(planner.plan(f.target, 23.0).aim_plate_index == 0,
        "repeated MPC solves cannot count as new evidence");
  for (int i = 0; i < 10; ++i) p = sample(-1.0);
  check(p.aim_plate_index == 1, "sustained range improvement permits a real switch");
  for (int i = 0; i < 100; ++i) {
    p = sample(-1.0 + i * 0.08, 4.0);
    check(p.control && p.aim_plate_index >= 0 && std::isfinite(p.yaw) && std::isfinite(p.pitch),
          "rotating target remains plannable");
  }
}
void outpost_p0_bug_guards()
{
  // 验证 OutpostTarget P0 修复：
  // 1) 120 fps 下 200 帧仅预测，Q_h 按 |dt| 缩放使 P_h 不再暴涨破坏 h_converged() (<0.05)
  // 2) 单帧超门控坏观测（1.5 m 跳变）被拒收不拉偏中心
  // 3) 连续 3 帧有效偏离后允许重捕获，防 temp_lost 恢复死锁
  const auto t0 = std::chrono::steady_clock::now();
  const Eigen::Vector3d center(4.0, 0.0, 0.5);
  const double r = 0.2765;
  auto make_outpost_pose = [&](const Eigen::Vector3d & pos, double yaw, double ts_s) {
    solver::Armor_pose p;
    p.id = armor_auto_aim::ArmorName::outpost;
    p.type = armor_auto_aim::ArmorType::small;
    p.world_position = pos;
    const auto ypd = utils::xyz2ypd(pos);
    p.world_spherical.yaw = ypd[0];
    p.world_spherical.pitch = ypd[1];
    p.world_spherical.distance = ypd[2];
    p.world_orientation.yaw = yaw;
    p.timestamp = ts_s;
    return p;
  };

  Eigen::VectorXd p0(11);
  p0 << 0.01, 1.0, 0.01, 1.0, 0.01, 1.0, 0.05, 1.0, 0.01, 0.01, 0.01;
  const Eigen::Vector3d init_armor(center.x() - r, center.y(), center.z());
  predict::OutpostTarget outpost(make_outpost_pose(init_armor, 0.0, 0.0), t0, r, p0);

  // 1) 200 帧 120 fps 预测（含正/负 dt），验证 Q_h 按 |dt| 缩放且 P_h 不暴涨
  for (int i = 0; i < 200; ++i) {
    outpost.predict(1.0 / 120.0);
  }
  outpost.predict(-0.05);  // 负 dt（Planner 回退预测路径）同样保证 Q 半正定
  check(
    outpost.ekf().P(9, 9) < 0.02 && outpost.ekf().P(10, 10) < 0.02 &&
      outpost.ekf().P(9, 9) > 0.0 && outpost.ekf().P(10, 10) > 0.0,
    "OutpostTarget Q_h must scale with |dt| (pos/neg) so P_h stays bounded and positive");

  // 2) 注入单帧 1.5 m 坏观测跳变和 NaN 观测，均应被拒收不污染状态
  const Eigen::VectorXd x_before = outpost.ekf_x();
  const int updates_before = outpost.ekf().update_count();
  outpost.update(make_outpost_pose(init_armor + Eigen::Vector3d(1.5, 1.2, 0.0), 0.8, 2.0));
  check(
    outpost.ekf().update_count() == updates_before &&
      (outpost.ekf_x() - x_before).norm() < 1e-12,
    "Single out-of-gate outlier must be rejected without corrupting OutpostTarget EKF");

  auto nan_pose = make_outpost_pose(init_armor, 0.0, 2.01);
  nan_pose.world_spherical.distance = std::numeric_limits<double>::quiet_NaN();
  outpost.update(nan_pose);
  check(
    outpost.ekf().update_count() == updates_before && outpost.ekf_x().allFinite(),
    "NaN observation must be rejected without poisoning OutpostTarget EKF");

  // 2b) 喂一帧门内正常观测，应清零 consecutive_rejects_（随后 2 帧坏观测均应再次被拒收）
  outpost.update(make_outpost_pose(init_armor, 0.0, 2.015));
  const int after_good = outpost.ekf().update_count();
  check(after_good == updates_before + 1, "In-gate observation must update OutpostTarget and reset reject streak");

  // 3) 连续给 3 帧新位置有效观测：前 2 帧拒收，第 3 帧允许重捕获不死锁
  const auto shifted = make_outpost_pose(init_armor + Eigen::Vector3d(1.5, 1.2, 0.0), 0.8, 2.02);
  outpost.update(shifted);  // 第 1 帧拒收
  outpost.update(shifted);  // 第 2 帧拒收
  check(outpost.ekf().update_count() == after_good, "1st & 2nd consecutive out-of-gate must be rejected");
  outpost.update(shifted);  // 第 3 帧重捕获
  check(
    outpost.ekf().update_count() == after_good + 1,
    "3rd consecutive out-of-gate observation must recapture to prevent recovery deadlock");
}

void uv_duplicate_slot_dedup(const app_config::AppConfig & cfg)
{
  // 同帧两块近乎重合的观测（映射到同一槽位）：经 slot_taken 去重 + 联合 8D 一次更新后，
  // 最多仅 1 块更新该槽位（恰好 +1 次 EKF update，绝不能重复更新）。
  solver::Solver solver(cfg.solver);
  solver.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
  auto * yopt = solver.getYawOptimizer();

  const auto t0 = std::chrono::steady_clock::now();
  const Eigen::Vector3d armor_pos(3.76, 0.0, 0.10);
  const auto corners = yopt->reproject_armor_out(
    armor_pos, 0.0, armor_auto_aim::ArmorType::small, armor_auto_aim::ArmorName::three);

  solver::Armor_pose obs;
  obs.id = armor_auto_aim::ArmorName::three;
  obs.type = armor_auto_aim::ArmorType::small;
  obs.world_position = armor_pos;
  const auto ypd = utils::xyz2ypd(armor_pos);
  obs.world_spherical.yaw = ypd[0];
  obs.world_spherical.pitch = ypd[1];
  obs.world_spherical.distance = ypd[2];
  obs.world_orientation.yaw = 0.0;
  obs.detected_corners = corners;
  obs.timestamp = 0.0;

  Eigen::VectorXd p0(11);
  p0 << 0.1, 4.0, 0.1, 4.0, 0.1, 4.0, 0.2, 4.0, 0.05, 0.05, 0.02;
  predict::Target target(obs, t0, 0.24, 4, p0);
  target.dual_model_enabled = false;
  // 严格匹配签名：(solver, use_uv=true, pixel_std=6.0, radius_min=0.10, radius_max=0.40, analytic=true)
  target.set_uv_context(&solver, true, 6.0, 0.10, 0.40, true);

  // 构造同槽位偏移 12 px 的劣质重复观测，验证：
  // 1) 升级为联合 8D 一次更新 + slot_taken 去重后，仅更新 1 块板（恰好 update_count +1，而非 +2/+4）；
  // 2) 按误差升序保留更优观测 obs，不被劣质 dup 拉偏水平中心。
  solver::Armor_pose dup = obs;
  for (auto & pt : dup.detected_corners) {
    pt.x += 12.0f;
  }
  const int before = target.ekf().update_count();
  target.predict(0.01);
  target.update(std::vector<solver::Armor_pose>{dup, obs});
  const int delta = target.ekf().update_count() - before;
  check(
    delta == 1,
    "UV duplicate-slot observations must deduplicate to exactly 1 joint 8D update, got " +
      std::to_string(delta));
  check(
    std::abs(target.ekf_x()[2]) < 0.01,
    "UV dedup must keep the lower-reprojection-error observation (obs) instead of shifted dup");

  // 强畸变广角画幅边缘 (k3=-1.522) 下验证去畸变针孔一致 8D UV 观测：
  // 零噪声理想畸变角点送入 update_uv 后 NIS 必须极小 (< 1.0，无畸变雅可比失配导致的虚高 NIS)
  auto dist_cfg = cfg.solver;
  dist_cfg.camera_intri.focal_length = {1200.0, 1200.0};
  dist_cfg.camera_intri.principal_point = {720.0, 540.0};
  dist_cfg.camera_intri.disto_param = {-0.148, 0.787, 0.0012, -0.0008, -1.522};
  solver::Solver dist_solver(dist_cfg);
  dist_solver.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
  const Eigen::Vector3d edge_pos(3.5, 1.35, 0.40);
  const double edge_yaw = std::atan2(edge_pos.y(), edge_pos.x()) + 0.35;
  const auto edge_corners = dist_solver.getYawOptimizer()->reproject_armor_out(
    edge_pos, edge_yaw, armor_auto_aim::ArmorType::small, armor_auto_aim::ArmorName::three);
  solver::Armor_pose edge_obs;
  edge_obs.id = armor_auto_aim::ArmorName::three;
  edge_obs.type = armor_auto_aim::ArmorType::small;
  edge_obs.world_position = edge_pos;
  const auto eypd = utils::xyz2ypd(edge_pos);
  edge_obs.world_spherical.yaw = eypd[0];
  edge_obs.world_spherical.pitch = eypd[1];
  edge_obs.world_spherical.distance = eypd[2];
  edge_obs.world_orientation.yaw = edge_yaw;
  edge_obs.detected_corners = edge_corners;
  edge_obs.timestamp = 0.0;

  predict::Target edge_target(edge_obs, t0, 0.24, 4, p0);
  edge_target.dual_model_enabled = false;
  edge_target.set_uv_context(&dist_solver, true, 6.0, 0.10, 0.40, true);
  edge_target.predict(0.01);
  edge_target.update(std::vector<solver::Armor_pose>{edge_obs});
  check(
    edge_target.ekf().update_count() == 1 && edge_target.ekf().last_nis < 0.5,
    "Undistorted pinhole 8D UV update at wide-angle distorted edge must have near-zero NIS");

  // 验证 full_model.cpp 动态 χ²(8) 95% 阈值 (=15.507)：
  // 对 8D 观测施加受控扰动使 NIS 落在 (9.488, 15.507) 内，不得误判 nis_fail。
  Eigen::VectorXd x0_chi2(11);
  x0_chi2.setZero();
  Eigen::MatrixXd P0_chi2 = 1e-6 * Eigen::MatrixXd::Identity(11, 11);
  motion_model::ExtendedKalmanFilter ekf8(x0_chi2, P0_chi2);
  Eigen::MatrixXd H8 = Eigen::MatrixXd::Zero(8, 11);
  Eigen::MatrixXd R8 = Eigen::MatrixXd::Identity(8, 8);
  Eigen::VectorXd z8 = Eigen::VectorXd::Constant(8, std::sqrt(1.5));  // NIS = 8 * 1.5 = 12.0 ∈ (9.488, 15.507)
  ekf8.update(z8, H8, R8);
  check(
    ekf8.last_nis > 9.488 && ekf8.last_nis < 15.507 && ekf8.data.at("nis_fail") == 0.0,
    "8D EKF update with NIS=12.0 must pass chi2(8)=15.507 without false nis_fail");

  // 验证 full_model.cpp 动态 χ²(9) 95% 阈值 (=16.919，用于单板 8D UV + 1D 深度差联合更新)：
  motion_model::ExtendedKalmanFilter ekf9(x0_chi2, P0_chi2);
  Eigen::MatrixXd H9 = Eigen::MatrixXd::Zero(9, 11);
  Eigen::MatrixXd R9 = Eigen::MatrixXd::Identity(9, 9);
  Eigen::VectorXd z9 = Eigen::VectorXd::Constant(9, std::sqrt(1.8));  // NIS = 9 * 1.8 = 16.2 ∈ (15.507, 16.919)
  ekf9.update(z9, H9, R9);
  check(
    ekf9.last_nis > 15.507 && ekf9.last_nis < 16.919 && ekf9.data.at("nis_fail") == 0.0,
    "9D EKF update with NIS=16.2 must pass chi2(9)=16.919 without false nis_fail");

  // 单板 9D DiffMeasure 深度差约束收敛验证：
  // 构造真实的单板深度-偏航退化态：保持槽位 0 装甲板 3D 中心完全重合于 armor_pos，
  // 仅将车体朝向与圆心绕板心旋转 +0.30 rad，验证单板 9D 联合观测能显著拉回 yaw 误差。
  predict::Target yaw_target(obs, t0, 0.24, 4, p0);
  yaw_target.dual_model_enabled = false;
  yaw_target.set_uv_context(&solver, true, 6.0, 0.10, 0.40, true);
  auto & y_ekf = const_cast<motion_model::ExtendedKalmanFilter &>(yaw_target.ekf());
  const double init_yaw_bias = 0.30;
  y_ekf.x[6] = init_yaw_bias;
  y_ekf.x[0] = armor_pos.x() + 0.24 * std::cos(init_yaw_bias);
  y_ekf.x[2] = armor_pos.y() + 0.24 * std::sin(init_yaw_bias);
  yaw_target.predict(0.0);
  const double err_before = std::abs(utils::limit_rad(yaw_target.ekf_x()[6] - 0.0));
  for (int k = 0; k < 8; ++k) {
    yaw_target.predict(0.01);
    yaw_target.update(std::vector<solver::Armor_pose>{obs});
  }
  const double err_after = std::abs(utils::limit_rad(yaw_target.ekf_x()[6] - 0.0));
  check(
    yaw_target.ekf().update_count() >= 8 && err_before > 0.25 && err_after < err_before * 0.2,
    "Single-plate 9D UV + DiffMeasure update must strongly pull biased yaw toward truth (before=" +
      std::to_string(err_before) + ", after=" + std::to_string(err_after) + ")");
}

void planner_nonfinite_recovery()
{
  auto config = planner_config();
  plan::Planner planner(config);
  Fixture f;
  f.target.dual_model_enabled = false;
  f.step({}, 0.02);

  // 1) 注入非有限状态（Target 与 OutpostTarget 路径均测）：必须 fail-closed
  auto bad_target = f.target;
  auto & bad_ekf = const_cast<motion_model::ExtendedKalmanFilter &>(bad_target.ekf());
  bad_ekf.x[0] = std::numeric_limits<double>::quiet_NaN();
  const auto bad_plan = planner.plan(bad_target, 23.0);
  check(!bad_plan.control && !bad_plan.fire, "Planner must fail-closed on non-finite Target");

  // 2) 下一帧立即传入正常 Target：不得因工作区污染而永久锁死
  const auto recovered = planner.plan(f.target, 23.0);
  check(
    recovered.control && std::isfinite(recovered.yaw) && std::isfinite(recovered.pitch) &&
      std::isfinite(recovered.yaw_vel) && std::isfinite(recovered.yaw_acc),
    "Planner must immediately recover on valid Target after a non-finite frame");

  // 3) OutpostTarget 路径同样验证 fail-closed 与恢复
  const auto t0 = Clock::now();
  solver::Armor_pose op;
  op.id = armor_auto_aim::ArmorName::outpost;
  op.type = armor_auto_aim::ArmorType::small;
  op.world_position = {4.0 - 0.2765, 0.0, 0.5};
  const auto ypd = utils::xyz2ypd(op.world_position);
  op.world_spherical.yaw = ypd[0];
  op.world_spherical.pitch = ypd[1];
  op.world_spherical.distance = ypd[2];
  op.world_orientation.yaw = 0.0;
  Eigen::VectorXd p0(11);
  p0 << 0.01, 1.0, 0.01, 1.0, 0.01, 1.0, 0.05, 1.0, 0.01, 0.01, 0.01;
  predict::OutpostTarget outpost(op, t0, 0.2765, p0);

  auto bad_outpost = outpost;
  const_cast<motion_model::ExtendedKalmanFilter &>(bad_outpost.ekf()).x[2] =
    std::numeric_limits<double>::infinity();
  const auto bad_op_plan = planner.plan(bad_outpost, 23.0);
  check(!bad_op_plan.control && !bad_op_plan.fire, "Planner must fail-closed on non-finite OutpostTarget");

  const auto rec_op = planner.plan(outpost, 23.0);
  check(
    rec_op.control && std::isfinite(rec_op.yaw) && std::isfinite(rec_op.pitch),
    "Planner must recover on valid OutpostTarget after a non-finite frame");
}

void tracker_double_buffer_smooth_switch(const app_config::AppConfig & cfg)
{
  solver::Solver solver(cfg.solver);
  solver.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
  auto * yaw_opt = solver.getYawOptimizer();
  check(yaw_opt != nullptr, "YawOptimizer must be available");

  const auto enemy_color = (cfg.tracker.enemy_color == "red")
                             ? armor_auto_aim::Color::red
                             : armor_auto_aim::Color::blue;
  auto make_armor = [&](const Eigen::Vector3d & world_pos, double yaw,
                        armor_auto_aim::ArmorName name, armor_auto_aim::ArmorType type) {
    auto pts = yaw_opt->reproject_armor_out(world_pos, yaw, type, name);
    check(pts.size() == 4, "synthetic armor projection must yield 4 corners");
    armor_auto_aim::Armor a;
    a.color = enemy_color;
    a.name = name;
    a.type = type;
    a.rank = armor_auto_aim::Armor::getRankFromName(name);
    a.points = pts;
    a.center = (pts[0] + pts[1] + pts[2] + pts[3]) * 0.25f;
    a.center_norm = {a.center.x / 1440.0f, a.center.y / 1080.0f};
    a.confidence = 0.95f;
    a.is_valid = true;
    return a;
  };

  auto target_name_of = [](const tracker::TargetVariant & tv) {
    return std::visit([](const auto & t) { return t.name; }, tv);
  };

  // 场景 1：长 temp_lost (20 帧) 下双缓冲平滑换目标（3 帧无缝热切换 + 零 lost + 备槽预热不污染 Solver）
  {
    auto tcfg = cfg.tracker;
    tcfg.min_detect_count = 3;
    tcfg.max_temp_lost_count = 20;
    tracker::Tracker trk(tcfg, solver);

    auto now = Clock::now();
    const Eigen::Vector3d pos_a(3.5, -0.35, 0.10);
    const Eigen::Vector3d pos_b0(3.6, 0.55, 0.10);

    for (int i = 0; i < 4; ++i) {
      now += std::chrono::milliseconds(15);
      std::list<armor_auto_aim::Armor> dets = {
        make_armor(pos_a, 0.0, armor_auto_aim::three, armor_auto_aim::small)};
      auto res = trk.track(dets, now, true);
      if (i >= 2) {
        check(trk.state() == "tracking" && !res.empty() &&
              target_name_of(res.front()) == armor_auto_aim::three,
              "scene1: primary target three must enter tracking");
      }
    }
    const double saved_ts = solver.getLastpose().timestamp;

    // 3 号消失，4 号（带横移速度）连续出现 3 帧：前 2 帧主槽保持 temp_lost 且不污染 Solver，第 3 帧无缝热切换
    for (int f = 0; f < 3; ++f) {
      now += std::chrono::milliseconds(15);
      const Eigen::Vector3d pos_b = pos_b0 + Eigen::Vector3d(0.0, 0.015 * f, 0.0);
      std::list<armor_auto_aim::Armor> dets = {
        make_armor(pos_b, 0.0, armor_auto_aim::four, armor_auto_aim::small)};
      auto res = trk.track(dets, now, true);
      check(!res.empty(), "scene1: double-buffer switch must NEVER drop into empty/lost gap");
      if (f < 2) {
        check(trk.state() == "temp_lost" &&
              target_name_of(res.front()) == armor_auto_aim::three,
              "scene1: before standby reaches min_detect_count, primary must stay temp_lost on three");
        check(std::abs(solver.getLastpose().timestamp - saved_ts) < 1e-9,
              "scene1: warming standby must NOT pollute solver last_armor_pose_");
      } else {
        check(trk.state() == "tracking" &&
              target_name_of(res.front()) == armor_auto_aim::four,
              "scene1: on 3rd consecutive frame, standby must seamlessly promote to tracking on four");
        const auto * normal = std::get_if<predict::Target>(&res.front());
        check(normal != nullptr && normal->ekf().update_count() >= 2,
              "scene1: promoted target must already have warmed EKF updates (not cold-started)");
        check(solver.getLastpose().id == armor_auto_aim::four,
              "scene1: solver last_armor_pose_ must commit promoted target pose on switch");
      }
    }

    // 场景 2：主目标瞬断 2 帧期间出现 5 号备槽预热，第 3 帧主目标 4 号闪回 -> 立即恢复 4 号且清零备槽
    const Eigen::Vector3d pos_b_now = pos_b0 + Eigen::Vector3d(0.0, 0.045, 0.0);
    const Eigen::Vector3d pos_c(3.5, -0.60, 0.10);
    for (int f = 0; f < 2; ++f) {
      now += std::chrono::milliseconds(15);
      std::list<armor_auto_aim::Armor> dets = {
        make_armor(pos_c, 0.0, armor_auto_aim::five, armor_auto_aim::small)};
      auto res = trk.track(dets, now, true);
      check(trk.state() == "temp_lost" && !res.empty() &&
            target_name_of(res.front()) == armor_auto_aim::four,
            "scene2: transient 2-frame dropout must keep primary four in temp_lost");
    }
    now += std::chrono::milliseconds(15);
    {
      std::list<armor_auto_aim::Armor> dets = {
        make_armor(pos_b_now, 0.0, armor_auto_aim::four, armor_auto_aim::small),
        make_armor(pos_c, 0.0, armor_auto_aim::five, armor_auto_aim::small)};
      auto res = trk.track(dets, now, true);
      check(trk.state() == "tracking" && !res.empty() &&
            target_name_of(res.front()) == armor_auto_aim::four,
            "scene2: returning primary four must immediately recover tracking and clear standby");
    }
    // 紧接着 4 号再丢 1 帧出现 5 号：若上一轮备槽未清零会立刻切 5 号，必须停留在 temp_lost(four)
    now += std::chrono::milliseconds(15);
    {
      std::list<armor_auto_aim::Armor> dets = {
        make_armor(pos_c, 0.0, armor_auto_aim::five, armor_auto_aim::small)};
      auto res = trk.track(dets, now, true);
      check(trk.state() == "temp_lost" && !res.empty() &&
            target_name_of(res.front()) == armor_auto_aim::four,
            "scene2: cleared standby must restart warming from 1 rather than switching on 1st dropout frame");
    }
  }

  // 场景 3：短 max_temp_lost_count (2) < min_detect_count (3) 时，主槽超时退场当帧备槽直接热接管
  {
    auto tcfg = cfg.tracker;
    tcfg.min_detect_count = 3;
    tcfg.max_temp_lost_count = 2;
    tracker::Tracker trk(tcfg, solver);

    auto now = Clock::now();
    const Eigen::Vector3d pos_a(3.5, -0.40, 0.10);
    const Eigen::Vector3d pos_b(3.5, 0.50, 0.10);
    for (int i = 0; i < 4; ++i) {
      now += std::chrono::milliseconds(15);
      std::list<armor_auto_aim::Armor> dets = {
        make_armor(pos_a, 0.0, armor_auto_aim::three, armor_auto_aim::small)};
      trk.track(dets, now, true);
    }
    check(trk.state() == "tracking", "scene3: primary three must be tracking");

    for (int f = 0; f < 3; ++f) {
      now += std::chrono::milliseconds(15);
      std::list<armor_auto_aim::Armor> dets = {
        make_armor(pos_b, 0.0, armor_auto_aim::four, armor_auto_aim::small)};
      auto res = trk.track(dets, now, true);
      check(!res.empty(), "scene3: standby takeover on primary timeout must avoid lost gap");
      if (f == 2) {
        check(trk.state() == "tracking" && target_name_of(res.front()) == armor_auto_aim::four,
              "scene3: on primary temp_lost timeout frame, warmed standby must take over as tracking");
      }
    }
  }

  // 场景 4：前哨站主槽保护 —— 前哨站转入背面 temp_lost 期间，路过敌方小车不得在超时前抢占前哨站
  {
    auto tcfg = cfg.tracker;
    tcfg.min_detect_count = 3;
    tcfg.outpost_min_detect_count = 3;
    tcfg.outpost_max_temp_lost_count = 20;
    tracker::Tracker trk(tcfg, solver);

    auto now = Clock::now();
    const Eigen::Vector3d pos_op(4.0, 0.25, 0.45);
    const Eigen::Vector3d pos_car(3.5, 0.65, 0.05);
    for (int i = 0; i < 4; ++i) {
      now += std::chrono::milliseconds(15);
      std::list<armor_auto_aim::Armor> dets = {
        make_armor(pos_op, 0.20, armor_auto_aim::outpost, armor_auto_aim::small)};
      trk.track(dets, now, true);
    }
    check(trk.state() == "tracking", "scene4: outpost must enter tracking");

    for (int f = 0; f < 5; ++f) {
      now += std::chrono::milliseconds(15);
      std::list<armor_auto_aim::Armor> dets = {
        make_armor(pos_car, 0.0, armor_auto_aim::three, armor_auto_aim::small)};
      auto res = trk.track(dets, now, true);
      check(trk.state() == "temp_lost" && !res.empty() &&
            target_name_of(res.front()) == armor_auto_aim::outpost,
            "scene4: passing infantry armor must NOT preempt outpost during temp_lost window");
    }
  }
}

void single_armor_brisk_reversal_and_no_false_uv_promotion(const app_config::AppConfig & cfg)
{
  // 1) 单板 100Hz 剧烈往返摆动（1.6m 处 ±0.55m @ 0.8Hz，叠加 ±28° 法向角瞬时抖动 + 偶丢 1 帧）：
  //    SingleArmorModel 必须稳定跟踪不触发拒收与 reinit 速度归零瞬跳（单帧方位角跳变 < 2.5 deg）
  {
    Fixture f;
    f.target.single_assoc_max_xy = 0.30;
    for (int i = 0; i < 40; ++i) f.step({pose(0.0)}, 0.01);
    check(f.target.active_model() == Model::SingleArmor, "brisk reversal: enters SingleArmor");
    double prev_az = 0.0;
    bool has_prev = false;
    double max_step_deg = 0.0;
    for (int i = 0; i < 300; ++i) {
      const double t_s = i * 0.01;
      const double y = 0.55 * std::sin(2.0 * CV_PI * 0.8 * t_s);
      if (i == 100 || i == 200) {
        // 模拟运动模糊偶丢 1 帧，下帧恢复不得触发 reinit 速度归零瞬跳
        f.step({}, 0.01);
        continue;
      }
      solver::Armor_pose p;
      p.id = armor_auto_aim::three;
      p.type = armor_auto_aim::small;
      p.world_position = {2.76, y, 0.10};
      const auto ypd = utils::xyz2ypd(p.world_position);
      p.world_spherical.yaw = ypd[0];
      p.world_spherical.pitch = ypd[1];
      p.world_spherical.distance = ypd[2];
      // 在第 101/201 帧叠加 0.50 rad (28.6° > 0.40) PnP 法向角翻转
      p.world_orientation.yaw = (i == 101 || i == 201) ? 0.50 : 0.0;
      f.step({p}, 0.01);
      const auto plates = f.target.armor_xyza_list();
      const auto & a = plates[f.target.last_id];
      const double az = std::atan2(a[1], a[0]);
      if (has_prev) {
        const double step_deg = std::abs(utils::limit_rad(az - prev_az)) * 180.0 / CV_PI;
        max_step_deg = std::max(max_step_deg, step_deg);
      }
      prev_az = az;
      has_prev = true;
    }
    check(f.target.active_model() == Model::SingleArmor,
          "brisk reversal: pure translating single plate stays in SingleArmor");
    check(max_step_deg < 2.5,
          "brisk reversal: SingleArmor must track smoothly without reinit teleport (max_step_deg=" +
            std::to_string(max_step_deg) + ")");
  }

  // 2) 从未观测双板/未标定几何的单板在奇数槽 (id=1) 快速晃动 (|omega|>0.8) 时，
  //    UV 观测不得因 r+l/z+h 耦合把方差压低而误触发 high_omega 假恢复 Vehicle11D
  {
    solver::Solver solver(cfg.solver);
    solver.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
    Fixture f;
    f.target.set_uv_context(&solver, true, 6.0, 0.10, 0.40);
    auto proj = [&](solver::Armor_pose p) {
      p.detected_corners = solver.getYawOptimizer()->reproject_armor_out(
        p.world_position, p.world_orientation.yaw, p.type, p.id);
      return p;
    };
    for (int i = 0; i < 66; ++i) f.step({proj(pose(-CV_PI / 4))}, 0.02);
    check(f.target.active_model() == Model::SingleArmor, "odd-slot guard: enters SingleArmor");
    f.target.last_id = 1;  // 强制置为奇数槽 (触碰 r+l 与 h)
    for (int i = 0; i < 120; ++i) {
      const double yaw = -CV_PI / 4 + 0.35 * std::sin(2.0 * CV_PI * 0.9 * (i * 0.01));  // |omega| 峰值 ~2.0 rad/s
      solver::Armor_pose p = pose(-CV_PI / 4);
      p.world_orientation.yaw = yaw;
      f.step({proj(p)}, 0.01);
    }
    check(f.target.active_model() == Model::SingleArmor && f.target.diag().model_switch_count == 1,
          "odd-slot guard: uncalibrated rotating single plate must NOT false-promote to Vehicle11D");
  }
}

void uv_cold_start_smooth_and_convergent(const app_config::AppConfig & cfg)
{
  // BL-14 回归：近距 UV 冷启动（100 Hz）防第 2 帧速度/角速度爆冲与虚构切板，同时保证真运动/真高速小陀螺快速收敛。
  solver::Solver solver(cfg.solver);
  solver.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
  auto proj_armor = [&](const Eigen::Vector3d & pos, double yaw, double px_dx = 0.0, double yaw_err = 0.0) {
    solver::Armor_pose p;
    p.id = armor_auto_aim::three;
    p.type = armor_auto_aim::small;
    p.world_position = pos;
    const auto ypd = utils::xyz2ypd(pos);
    p.world_spherical.yaw = ypd[0];
    p.world_spherical.pitch = ypd[1];
    p.world_spherical.distance = ypd[2];
    p.world_orientation.yaw = utils::limit_rad(yaw + yaw_err);
    p.detected_corners = solver.getYawOptimizer()->reproject_armor_out(pos, yaw, p.type, p.id);
    for (auto & c : p.detected_corners) c.x += static_cast<float>(px_dx);
    return p;
  };

  auto p_cfg = cfg.planner;
  p_cfg.low_speed_delay_time = 0.048;
  p_cfg.high_speed_delay_time = 0.048;
  p_cfg.max_yaw_acc = 20.0;

  // 1) 1.45 m 处单板以 1.2 m/s 横移重捕 + 第 2 帧叠加 2.0 px 角点抖动与 -8° PnP 偏航尖峰：
  //    修复前 K_v≈94 / K_w≈50 会在第 2 帧炸出 +12°~17° 指令跳变并切向虚构 1 号板；
  //    修复后首 10 帧单步规划角跳变 < 5.0°、冷启动期内严禁切向未观测侧板、且 100 ms 内速度收敛。
  {
    const auto t0 = Clock::now();
    const double dt = 0.01;
    const double v_true = 1.2;
    auto p0 = proj_armor({1.45, 0.0, 0.05}, 0.0);
    p0.timestamp = 0.0;
    Eigen::VectorXd P0(11);
    P0 << 1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1;
    predict::Target tgt(p0, t0, 0.24, 4, P0);
    tgt.set_uv_context(&solver, true, 6.0, 0.10, 0.40);
    // 验证 set_uv_context 11D 对称先验截断生效且保持对称半正定
    const double expected_caps[11] = {0.02, 9.0, 0.02, 9.0, 0.02, 9.0, 0.06, 25.0, 0.05, 0.05, 0.02};
    for (int d = 0; d < 11; ++d) {
      check(tgt.ekf().P(d, d) <= expected_caps[d] + 1e-9,
            "uv cold start: P0 prior cap failed at dim " + std::to_string(d));
    }
    check((tgt.ekf().P - tgt.ekf().P.transpose()).cwiseAbs().maxCoeff() < 1e-12,
          "uv cold start: P0 must remain symmetric");

    plan::Planner planner(p_cfg);
    planner.set_compensate_compute_time(false);
    auto prev_plan = planner.plan(std::optional<plan::TargetVariant>(tgt), 22.0, t0);
    check(prev_plan.control, "uv cold start: initial frame must plan");

    double max_step_deg = 0.0;
    double max_abs_w = 0.0;
    for (int k = 1; k <= 10; ++k) {
      const double elapsed = k * dt;
      const auto tk = t0 + std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(elapsed));
      const double px_jitter = (k == 2) ? 2.0 : 0.0;
      const double yaw_glitch = (k == 2) ? (-8.0 * CV_PI / 180.0) : 0.0;
      auto pk = proj_armor({1.45, v_true * elapsed, 0.05}, 0.0, px_jitter, yaw_glitch);
      pk.timestamp = elapsed;
      tgt.predict(tk);
      tgt.update({pk});
      check(tgt.ekf().update_count() == k,
            "uv cold start: frame " + std::to_string(k) + " update must be accepted (not NIS-rejected)");
      const auto pl = planner.plan(std::optional<plan::TargetVariant>(tgt), 22.0, tk);
      check(pl.control, "uv cold start: frame must plan");
      const double step_deg = std::abs(utils::limit_rad(pl.yaw - prev_plan.yaw)) * 180.0 / CV_PI;
      max_step_deg = std::max(max_step_deg, step_deg);
      max_abs_w = std::max(max_abs_w, std::abs(tgt.ekf_x()[7]));
      if (k <= 3) {
        check(pl.aim_plate_index == 0,
              "uv cold start: must lock onto observed plate 0 during first 3 updates");
      }
      prev_plan = pl;
    }
    check(max_step_deg < 5.0,
          "uv cold start: max single-frame cmd_yaw jump must stay < 5 deg (got " +
            std::to_string(max_step_deg) + ")");
    check(max_abs_w < 3.5,
          "uv cold start: single-frame yaw glitch must not blow up omega (got " +
            std::to_string(max_abs_w) + ")");
    check(std::abs(tgt.ekf_x()[3] - v_true) < 0.35,
          "uv cold start: true lateral velocity must converge within 100ms (got " +
            std::to_string(tgt.ekf_x()[3]) + ")");
  }

  // 2) 真实 8 rad/s 高速小陀螺（2.5 m 处双板可见）：冷启动 12 帧（120 ms）内角速度仍须快速收敛至 > 6.5 rad/s
  {
    const auto t0 = Clock::now();
    const double dt = 0.01;
    const double w_true = 8.0;
    const double r_true = 0.24;
    const Eigen::Vector3d center(2.5, 0.0, 0.05);
    auto make_visible_plates = [&](double theta, double ts) {
      std::vector<solver::Armor_pose> out;
      for (int id = 0; id < 4; ++id) {
        const double ang = utils::limit_rad(theta + id * CV_PI / 2.0);
        const Eigen::Vector3d pos(
          center.x() - r_true * std::cos(ang),
          center.y() - r_true * std::sin(ang),
          center.z());
        // 仅保留朝向相机（cos_inc > 0.25）的板
        const double cos_inc = (pos.x() * std::cos(ang) + pos.y() * std::sin(ang)) / pos.head<2>().norm();
        if (cos_inc > 0.25) {
          auto p = proj_armor(pos, ang);
          p.timestamp = ts;
          out.push_back(p);
        }
      }
      return out;
    };
    const auto init_plates = make_visible_plates(-0.3, 0.0);
    check(!init_plates.empty(), "spin cold start: init visible plate");
    Eigen::VectorXd P0(11);
    P0 << 1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1;
    predict::Target tgt(init_plates.front(), t0, 0.24, 4, P0);
    tgt.set_uv_context(&solver, true, 6.0, 0.10, 0.40);
    for (int k = 1; k <= 12; ++k) {
      const double elapsed = k * dt;
      const auto tk = t0 + std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(elapsed));
      tgt.predict(tk);
      tgt.update(make_visible_plates(-0.3 + w_true * elapsed, elapsed));
    }
    check(tgt.ekf_x()[7] > 6.5 && tgt.ekf_x()[7] < 9.5,
          "uv cold start: true 8 rad/s spinner must still converge rapidly within 120ms (got " +
            std::to_string(tgt.ekf_x()[7]) + ")");
  }

  // 3) 实车 Tracker::set_target() -> predict(33ms) -> Tracker::update_target() 再次 set_uv_context()：
  //    第二次调用不得二次截断 predict() 生成的 F*P*F^T + Q 及位置-速度互协方差。
  {
    const auto t0 = Clock::now();
    auto p0 = proj_armor({1.8, 0.0, 0.05}, 0.0);
    p0.timestamp = 0.0;
    Eigen::VectorXd P0(11);
    P0 << 1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1;
    predict::Target tgt(p0, t0, 0.24, 4, P0);
    tgt.set_uv_context(&solver, true, 6.0, 0.10, 0.40);
    const auto t1 = t0 + std::chrono::milliseconds(33);
    tgt.predict(t1);
    const Eigen::MatrixXd P_after_predict = tgt.ekf().P;
    check(P_after_predict(0, 0) > 0.02 + 1e-4 && P_after_predict(0, 1) > 1e-4,
          "uv cold start: predict(33ms) must grow P_pos and pos-vel covariance");
    tgt.set_uv_context(&solver, true, 6.0, 0.10, 0.40);
    const double max_diff = (tgt.ekf().P - P_after_predict).cwiseAbs().maxCoeff();
    check(max_diff < 1e-12,
          "uv cold start: second set_uv_context after predict must not double-cap P (diff=" +
            std::to_string(max_diff) + ")");
  }

  // 4) 斜角 55° 起跟（update_count == 0 -> 4）：第 0 帧即须锁定实测板 0，严禁先选虚构侧板再第 1 帧回抽。
  {
    const auto t0 = Clock::now();
    const double dt = 0.01;
    const double yaw_oblique = 55.0 * CV_PI / 180.0;
    auto p0 = proj_armor({1.8, 0.0, 0.05}, yaw_oblique);
    p0.timestamp = 0.0;
    Eigen::VectorXd P0(11);
    P0 << 1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1;
    predict::Target tgt(p0, t0, 0.24, 4, P0);
    tgt.set_uv_context(&solver, true, 6.0, 0.10, 0.40);

    plan::Planner planner(p_cfg);
    planner.set_compensate_compute_time(false);
    const auto pl0 = planner.plan(std::optional<plan::TargetVariant>(tgt), 22.0, t0);
    check(pl0.control && pl0.aim_plate_index == 0,
          "uv cold start oblique: frame 0 must lock onto observed plate 0 (got " +
            std::to_string(pl0.aim_plate_index) + ")");

    for (int k = 1; k <= 3; ++k) {
      const double elapsed = k * dt;
      const auto tk = t0 + std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(elapsed));
      auto pk = proj_armor({1.8, 0.0, 0.05}, yaw_oblique);
      pk.timestamp = elapsed;
      tgt.predict(tk);
      tgt.update({pk});
      const auto pl = planner.plan(std::optional<plan::TargetVariant>(tgt), 22.0, tk);
      check(pl.control && pl.aim_plate_index == 0,
            "uv cold start oblique: frame " + std::to_string(k) +
              " must stay locked on observed plate 0");
    }
  }
}

void tracker_ypda_gate_rejection_recovers_without_zombie_lock(const app_config::AppConfig & base_cfg)
{
  // 验证 YPDA 路径下持续超拒配门的观测（例如短时遮挡后目标瞬移/同号换靶）：
  // Tracker 绝不可卡死在僵尸 tracking 状态，必须正常进入 temp_lost -> lost 并在新位置干净重捕获。
  auto cfg = base_cfg;
  cfg.tracker.use_uv_observation = false;
  cfg.tracker.dual_model_enabled = false;
  cfg.tracker.min_detect_count = 3;
  cfg.tracker.max_temp_lost_count = 5;
  cfg.tracker.enemy_color = "red";

  solver::Solver solver(cfg.solver);
  solver.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
  tracker::Tracker tr(cfg.tracker, solver);

  auto make_det = [&](const Eigen::Vector3d & world_pos) -> armor_auto_aim::Armor {
    // 构造合法正对相机的小装甲板投影角点，供 Solver::processArmor 解出期望 3D 位姿
    const double half_w = 0.0675;
    const double half_h = 0.0275;
    const Eigen::Vector3d c_pts[4] = {
      {world_pos.x(), world_pos.y() + half_w, world_pos.z() + half_h},  // tl
      {world_pos.x(), world_pos.y() - half_w, world_pos.z() + half_h},  // tr
      {world_pos.x(), world_pos.y() - half_w, world_pos.z() - half_h},  // br
      {world_pos.x(), world_pos.y() + half_w, world_pos.z() - half_h},  // bl
    };
    const auto & intr = cfg.solver.camera_intri;
    const double fx = intr.focal_length[0], fy = intr.focal_length[1];
    const double cx = intr.principal_point[0], cy = intr.principal_point[1];
    std::vector<cv::Point2f> pts;
    for (int k = 0; k < 4; ++k) {
      // 相机系：z=x_w, x=-y_w, y=-z_w（与 sentry/standard3 标准 R_c2g=[0,0,1;-1,0,0;0,-1,0] 对齐）
      const double Xc = -c_pts[k].y();
      const double Yc = -c_pts[k].z();
      const double Zc = c_pts[k].x();
      pts.emplace_back(
        static_cast<float>(fx * Xc / Zc + cx),
        static_cast<float>(fy * Yc / Zc + cy));
    }
    armor_auto_aim::Armor a(0, 3, 0.95f, cv::Rect(0, 0, 100, 100), pts);
    a.color = armor_auto_aim::Color::red;
    a.name = armor_auto_aim::ArmorName::three;
    a.type = armor_auto_aim::ArmorType::small;
    a.center = (pts[0] + pts[1] + pts[2] + pts[3]) * 0.25f;
    a.center_norm = cv::Point2f(0.5f, 0.5f);
    return a;
  };

  const auto t0 = Clock::now();
  // 1) 在 (3.0, 0.0, 0.0) 稳定跟踪 10 帧（update_count >= 5，激活 YPDA 拒配门）
  for (int i = 0; i < 10; ++i) {
    const auto ti = t0 + std::chrono::milliseconds(10 * i);
    std::list<armor_auto_aim::Armor> dets{make_det({3.0, 0.0, 0.0})};
    (void)tr.track(dets, ti, true);
  }
  check(tr.state() == "tracking", "YPDA 正常跟踪 10 帧后应处于 tracking 状态");

  // 2) 目标瞬移至 1.8 m 外的 (3.0, 1.8, 0.0) 并持续出现：
  //    旧实现 update_target() 恒返回 true 会永久卡死在僵尸 tracking；修复后必须走出 temp_lost -> lost 并在新位置重捕。
  bool saw_temp_lost_or_reacquired = false;
  for (int i = 10; i < 28; ++i) {
    const auto ti = t0 + std::chrono::milliseconds(10 * i);
    std::list<armor_auto_aim::Armor> dets{make_det({3.0, 1.8, 0.0})};
    auto res = tr.track(dets, ti, true);
    if (tr.state() == "temp_lost" || tr.state() == "lost" || tr.state() == "detecting") {
      saw_temp_lost_or_reacquired = true;
    }
    if (saw_temp_lost_or_reacquired && tr.state() == "tracking" && !res.empty()) {
      const auto & x = std::visit([](const auto & t) { return t.ekf_x(); }, res.front());
      if (std::abs(x[2] - 1.8) < 0.35) {
        return;  // 成功退出僵尸状态并在新位置干净重捕！
      }
    }
  }
  check(false, "YPDA 拒配门持续拒收后 Tracker 必须在 max_temp_lost 内脱锁并在新位置重捕获，禁止僵尸卡死");
}

void single_plate_cold_start_no_phantom_switch_and_pitch_guard(const app_config::AppConfig & cfg)
{
  // 复现 2026-12-17 实车 1643 录包问题：
  // 1) 单块装甲板从遮挡后横向拉出（4~20 帧，25~167ms），Vehicle11D 未见过任何第二块板时，
  //    即使产生瞬态假 omega，Planner 也必须锁定实测板 0，严禁切向假想 1/3 号邻板（±10°~24° 甩飞）；
  //    同时冷启动前几帧轻微 Z 噪声不得经 P_vz 拉出 >1.2° 的 Pitch 瞬态尖刺；
  // 2) 一旦真出现双板同帧观测，multi_plate_observed() 立即置真并恢复正常多板规划；
  // 3) 未标定几何且近静止的单板在 SingleArmor 下遇到单帧 65° PnP yaw 跳变时，不得经 adjacent_match 误升回 Vehicle11D。
  solver::Solver solver(cfg.solver);
  solver.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
  auto proj_armor = [&](const Eigen::Vector3d & pos, double yaw) {
    solver::Armor_pose p;
    p.id = armor_auto_aim::three;
    p.type = armor_auto_aim::small;
    p.world_position = pos;
    const auto ypd = utils::xyz2ypd(pos);
    p.world_spherical.yaw = ypd[0];
    p.world_spherical.pitch = ypd[1];
    p.world_spherical.distance = ypd[2];
    p.world_orientation.yaw = utils::limit_rad(yaw);
    p.detected_corners = solver.getYawOptimizer()->reproject_armor_out(pos, yaw, p.type, p.id);
    return p;
  };

  auto p_cfg = planner_config();
  p_cfg.low_speed_delay_time = 0.048;
  p_cfg.high_speed_delay_time = 0.048;

  // (1) 单板横向平移 + 毫米级 Z 抖动，连续 18 帧（跨过原 update_count<=3 但低于 single_plate_threshold=20）
  {
    const auto t0 = Clock::now();
    const double dt = 0.01;
    auto p0 = proj_armor({2.10, -1.35, -0.03}, -0.65);
    p0.timestamp = 0.0;
    Eigen::VectorXd P0(11);
    P0 << 1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1;
    predict::Target tgt(p0, t0, 0.24, 4, P0);
    tgt.single_plate_threshold = 20;
    tgt.set_uv_context(&solver, true, 6.0, 0.10, 0.40);

    plan::Planner planner(p_cfg);
    planner.set_compensate_compute_time(false);
    double min_pitch = 1e9, max_pitch = -1e9, max_abs_vz = 0.0;
    for (int k = 1; k <= 18; ++k) {
      const double elapsed = k * dt;
      const auto tk = t0 + std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(elapsed));
      // 横向快拉 + 轻微朝向偏转 + 4mm Z 抖动
      const double x = 2.10 - 0.8 * elapsed;
      const double y = -1.35 - 0.9 * elapsed;
      const double z = -0.03 + ((k % 2 == 0) ? -0.004 : 0.002);
      const double yaw = -0.65 + 1.8 * elapsed;
      auto pk = proj_armor({x, y, z}, yaw);
      pk.timestamp = elapsed;
      tgt.predict(tk);
      tgt.update({pk});
      check(!tgt.multi_plate_observed(), "single translating plate must NOT set multi_plate_observed");
      const auto pl = planner.plan(std::optional<plan::TargetVariant>(tgt), 22.0, tk);
      check(pl.control && pl.aim_plate_index == 0,
            "unverified single plate frame " + std::to_string(k) +
              " must stay locked on plate 0 (got " + std::to_string(pl.aim_plate_index) + ")");
      min_pitch = std::min(min_pitch, static_cast<double>(pl.pitch));
      max_pitch = std::max(max_pitch, static_cast<double>(pl.pitch));
      max_abs_vz = std::max(max_abs_vz, std::abs(tgt.ekf_x()[5]));
    }
    const double pitch_pp_deg = (max_pitch - min_pitch) * 180.0 / CV_PI;
    check(pitch_pp_deg < 0.8 && max_abs_vz < 0.35,
          "cold-start pitch pp and vz on 4mm Z jitter must stay bounded (pp=" +
            std::to_string(pitch_pp_deg) + " deg, max|vz|=" + std::to_string(max_abs_vz) + ")");

    // (2) 紧接着出现真实双板同帧观测（选择朝向相机一侧的邻板槽位）：必须立即激活 multi_plate_observed()
    const double t_dual = 0.19;
    const auto tk_dual = t0 + std::chrono::milliseconds(190);
    tgt.predict(tk_dual);
    const auto pred_plates = tgt.armor_xyza_list();
    // 选出朝向原点相机的相邻槽位（slot 1 或 slot 3，外法向 (-cos a, -sin a) 点乘 (-p_x, -p_y)/|p| > 0）
    int vis_side = 1;
    double best_side_cos = -1.0;
    for (int s : {1, 3}) {
      const auto & sp = pred_plates[s];
      const double c = (sp[0] * std::cos(sp[3]) + sp[1] * std::sin(sp[3])) / sp.head<2>().norm();
      if (c > best_side_cos) { best_side_cos = c; vis_side = s; }
    }
    auto d0 = proj_armor(pred_plates[0].head<3>(), pred_plates[0][3]);
    auto d1 = proj_armor(pred_plates[vis_side].head<3>(), pred_plates[vis_side][3]);
    d0.timestamp = d1.timestamp = t_dual;
    tgt.update({d0, d1});
    check(tgt.multi_plate_observed(), "dual-plate frame must immediately unlock multi_plate_observed");
  }

  // (3) 未标定几何的近静止单板在 SingleArmor 下遇 65° PnP yaw 瞬跳，不得经 adjacent_match 误升回 Vehicle11D
  {
    Fixture f;
    for (int i = 0; i < 66; ++i) f.step({pose(0.0)}, 0.01);
    check(f.target.active_model() == Model::SingleArmor, "adjacent_match guard: enters SingleArmor");
    // 构造位置贴近假想 1 号板（距离 ~0.05m < switch_max_xy_jump=0.15）但本体角速度接近 0 的单帧 PnP yaw 跳变
    const auto synth_plates = f.target.armor_xyza_list();
    solver::Armor_pose glitch = pose(CV_PI / 2.0);
    glitch.world_position = synth_plates[1].head<3>();
    const auto ypd = utils::xyz2ypd(glitch.world_position);
    glitch.world_spherical = {ypd[0], ypd[1], ypd[2]};
    glitch.world_orientation.yaw = synth_plates[1][3];
    for (int i = 0; i < 15; ++i) f.step({glitch}, 0.01);
    check(f.target.active_model() == Model::SingleArmor,
          "uncalibrated stationary single plate must NOT false-promote via adjacent_match");
  }

  // (4) UV 门控拒收帧（超 NIS / 极端离群观测）严禁推进 last_id / update_count_ 或误置 multi_plate_observed_
  {
    const auto t0 = Clock::now();
    auto p0 = proj_armor({2.2, 0.0, 0.0}, 0.0);
    p0.timestamp = 0.0;
    Eigen::VectorXd P0(11);
    P0 << 1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1;
    predict::Target tgt(p0, t0, 0.24, 4, P0);
    tgt.set_uv_context(&solver, true, 6.0, 0.10, 0.40);
    const auto t1 = t0 + std::chrono::milliseconds(10);
    auto p1 = proj_armor({2.2, 0.0, 0.0}, 0.0);
    p1.timestamp = 0.01;
    tgt.predict(t1);
    tgt.update({p1});
    const int uc_before = tgt.update_count();
    const int lid_before = tgt.last_id;
    // 喂入严重偏离的野点（UV 重投影误差巨大必被 NIS 拒收），但可能最接近某侧槽位
    const auto t2 = t0 + std::chrono::milliseconds(20);
    auto bad = proj_armor({2.2, 0.9, 0.0}, CV_PI / 2.0);
    bad.timestamp = 0.02;
    tgt.predict(t2);
    tgt.update({bad});
    check(tgt.diag().valid_slot_count == 0, "rejected UV outlier must report valid_slot_count == 0");
    check(tgt.last_id == lid_before && tgt.update_count() == uc_before && !tgt.multi_plate_observed(),
          "rejected UV outlier must NOT mutate last_id, update_count, or multi_plate_observed");
    check(tgt.observed_at() == t1,
          "rejected UV outlier must NOT advance observed_at()");
  }

  // (5) 审查 P1-1 回归：单板横向偏移+小幅偏航抖动下，uv_associate 不得匹配到背向槽位或因单板误切解锁 multi_plate_observed；
  //     而真实单板换板（观测朝向同步跳变 ~+90°）须通过 verify_vehicle_switch 正确解锁。
  {
    const auto t0 = Clock::now();
    auto p0 = proj_armor({2.2, 0.0, 0.0}, 0.0);
    p0.timestamp = 0.0;
    Eigen::VectorXd P0(11);
    P0 << 1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1;
    predict::Target tgt(p0, t0, 0.24, 4, P0);
    tgt.single_plate_threshold = 20;
    tgt.set_uv_context(&solver, true, 6.0, 0.10, 0.40);

    // 先喂 2 帧正面微扰（无朝向 90° 跳变）
    for (int k = 1; k <= 2; ++k) {
      const auto tk = t0 + std::chrono::milliseconds(10 * k);
      auto pk = proj_armor({2.2, 0.05 * k, 0.0}, 0.12 * k);
      pk.timestamp = 0.01 * k;
      tgt.predict(tk);
      tgt.update({pk});
      check(tgt.last_id == 0 && !tgt.multi_plate_observed(),
            "single plate lateral/yaw jitter must stay on slot 0 without unlocking multi_plate_observed");
    }

    // 接着构造真实换板（车体右转，slot 3 转到正面附近，观测板朝向相对前一帧跳变 ~-90°）
    const auto t3 = t0 + std::chrono::milliseconds(80);
    tgt.predict(t3);
    const auto plates = tgt.armor_xyza_list();
    // 令车体已旋转使 slot 3 朝向相机（yaw_slot3 ≈ -0.65 rad，与前一帧 0.24 rad 差 ~-0.89 rad > 45°）
    const_cast<motion_model::ExtendedKalmanFilter &>(tgt.ekf()).x[6] = 0.95;  // slot0=+0.95, slot3=-0.62
    const auto rot_plates = tgt.armor_xyza_list();
    auto p_sw = proj_armor(rot_plates[3].head<3>(), rot_plates[3][3]);
    p_sw.timestamp = 0.08;
    tgt.update({p_sw});
    check(tgt.last_id == 3 && tgt.multi_plate_observed(),
          "genuine plate switch with ~90deg yaw jump must unlock multi_plate_observed");
  }

  // (6) 2026-12-18 实车靶车复现回归：静态起跟未标定名义几何（默认 r=0.240, nominal_valid=false）进入 SingleArmor 后，
  //     大半径 (r=0.328m) 四板靶车突然满速 (-10.2 rad/s) 起转（双板同框仅短暂出现、中间夹杂单板帧），
  //     必须经正交双板解析初始化 + 0.30s 预热续跑窗在 < 0.40 s 内恢复至 Vehicle11D，彻底杜绝 0/28 死锁。
  {
    const auto t0 = Clock::now();
    const double true_cx = 2.50, true_cy = 0.0, true_cz = 0.0, true_r = 0.328;
    auto make_plate = [&](int id, double theta, double t_sec) {
      const double a = utils::limit_rad(theta + id * (M_PI * 0.5));
      Eigen::Vector3d pos(true_cx - true_r * std::cos(a), true_cy - true_r * std::sin(a), true_cz);
      auto p = proj_armor(pos, a);
      p.timestamp = t_sec;
      return p;
    };

    Eigen::VectorXd P0(11);
    P0 << 1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1;
    predict::Target tgt(make_plate(0, 0.0, 0.0), t0, 0.24, 4, P0);
    tgt.single_plate_threshold = 15;
    tgt.model_switch_debounce_frames = 5;
    tgt.model_switch_cooldown_frames = 10;
    tgt.set_uv_context(&solver, true, 6.0, 0.10, 0.40);

    // 阶段 1：静止 0.30 s（仅板 0 可见），退入 SingleArmor，此时从未标定 nominal_valid_
    auto now = t0;
    double t_sec = 0.0;
    for (int k = 1; k <= 30; ++k) {
      t_sec += 0.01;
      now += std::chrono::milliseconds(10);
      tgt.predict(now);
      tgt.update({make_plate(0, 0.0, t_sec)});
    }
    check(tgt.active_model() == predict::TrackingModelType::SingleArmor,
          "stationary single-plate startup must settle into SingleArmor before spin onset");

    // 阶段 2：靶车突然以 -10.2 rad/s 旋转（120 fps，仅当 |delta| < 62 deg 可见，每周期双板仅同框 ~4 帧后穿插单板）
    double theta = 0.0;
    const double omega_true = -10.2;
    const double dt = 1.0 / 120.0;
    double unlock_elapsed = -1.0;
    for (int step = 1; step <= 60; ++step) {
      t_sec += dt;
      theta = utils::limit_rad(theta + omega_true * dt);
      now += std::chrono::microseconds(static_cast<int64_t>(std::llround(dt * 1e6)));
      std::vector<solver::Armor_pose> obs;
      for (int id = 0; id < 4; ++id) {
        const double a = utils::limit_rad(theta + id * (M_PI * 0.5));
        if (std::abs(a) < 62.0 * M_PI / 180.0) {
          obs.push_back(make_plate(id, theta, t_sec));
        }
      }
      tgt.predict(now);
      tgt.update(obs);
      if (tgt.active_model() == predict::TrackingModelType::Vehicle11D) {
        unlock_elapsed = step * dt;
        break;
      }
    }
    check(unlock_elapsed > 0.0 && unlock_elapsed < 0.40,
          "large-radius (0.328m) uncalibrated SingleArmor must recover to Vehicle11D within 0.40s upon -10.2 rad/s spin");
    check(std::abs(tgt.ekf_x()[8] - true_r) < 0.06,
          "recovered Vehicle11D radius must converge near true 0.328m instead of stalling at 0.240m");
    check(tgt.ekf_x()[7] < -5.0,
          "recovered Vehicle11D omega must track negative high-speed spin direction");

    // 边界回归 A：远处他车伪正交双板（> 0.80 m）绝不能触发 SingleArmor -> Vehicle11D 假恢复
    predict::Target tgt_far(make_plate(0, 0.0, 0.0), t0, 0.24, 4, P0);
    tgt_far.dual_model_enabled = true;
    tgt_far.model_switch_debounce_frames = 5;
    tgt_far.model_switch_debounce_time = 0.0;
    tgt_far.model_switch_cooldown_frames = 0;
    tgt_far.model_switch_cooldown_time = 0.0;
    tgt_far.single_plate_threshold = 15;
    tgt_far.set_uv_context(&solver, true, 6.0, 0.10, 0.40);
    auto now_far = t0;
    double tf = 0.0;
    for (int k = 1; k <= 30; ++k) {
      tf += 0.01;
      now_far += std::chrono::milliseconds(10);
      tgt_far.predict(now_far);
      tgt_far.update({make_plate(0, 0.0, tf)});
    }
    check(tgt_far.active_model() == predict::TrackingModelType::SingleArmor,
          "tgt_far must settle in SingleArmor");
    for (int k = 1; k <= 15; ++k) {
      tf += 0.01;
      now_far += std::chrono::milliseconds(10);
      // 伪造远处另一台车（整体平移 +1.5 m，自身构成合法 0.328 m 正交双板），直接覆盖 min(di, dj) > 0.80 m 邻域门控
      auto p_far0 = make_plate(0, 0.0, tf);
      auto p_far1 = make_plate(1, 0.0, tf);
      p_far0.world_position[1] += 1.50;
      p_far1.world_position[1] += 1.50;
      p_far0.world_spherical = utils::xyz2ypd(p_far0.world_position);
      p_far1.world_spherical = utils::xyz2ypd(p_far1.world_position);
      tgt_far.predict(now_far);
      tgt_far.update({p_far0, p_far1});
    }
    check(tgt_far.active_model() == predict::TrackingModelType::SingleArmor &&
          !tgt_far.diag().recovering_vehicle,
          "far-away bogus orthogonal pair (>0.80m) must never trigger Vehicle11D recovery");

    // 边界回归 B：OutpostTarget::observed_at() 仅在有效接受观测时推进，被门控拒收帧不刷新
    Eigen::VectorXd p0_outpost(11);
    p0_outpost << 1, 64, 1, 64, 1, 81, 0.4, 100, 1e-4, 0.1, 0.1;
    auto outpost_p0 = make_plate(0, 0.0, 0.0);
    outpost_p0.id = armor_auto_aim::ArmorName::outpost;
    predict::OutpostTarget outpost(outpost_p0, t0, 0.2765, p0_outpost);
    check(outpost.observed_at() == t0 && outpost.predicted_at() == t0,
          "OutpostTarget initial observed_at/predicted_at must match t0");
    const auto t1 = t0 + std::chrono::milliseconds(50);
    outpost.predict(t1);
    auto outpost_bad = outpost_p0;
    outpost_bad.world_position[0] += 5.0;  // 远超马氏门控，必被拒收
    outpost_bad.world_spherical = utils::xyz2ypd(outpost_bad.world_position);
    outpost.update(outpost_bad);
    check(outpost.predicted_at() == t1 && outpost.observed_at() == t0,
          "OutpostTarget rejected frame must advance predicted_at but NOT observed_at");
    const auto t2 = t1 + std::chrono::milliseconds(20);
    outpost.predict(t2);
    outpost.update(outpost_p0);
    check(outpost.predicted_at() == t2 && outpost.observed_at() == t2,
          "OutpostTarget accepted frame must advance observed_at");

    // 边界回归 C：正交双板极端不对称 PnP 畸变解（|r_e - r_o| > 0.15 m）须在 clamp 前被拒收；
    // 合法长方形不对称车（0.34 m x 0.22 m, 差 0.12 m）须正常恢复。
    auto make_asym_plate = [&](int id, double th, double ts, double r_even, double r_odd) {
      const double a = utils::limit_rad(th + id * (M_PI * 0.5));
      const double r_use = (id % 2 == 0) ? r_even : r_odd;
      const Eigen::Vector3d pos(
        true_cx - r_use * std::cos(a),
        true_cy - r_use * std::sin(a),
        true_cz);
      auto p = proj_armor(pos, a);
      p.timestamp = ts;
      return p;
    };

    // C1: 畸变双板 r_e=0.38, r_o=0.14 (diff=0.24 > 0.15) 不应触发恢复
    predict::Target tgt_distorted(make_asym_plate(0, 0.0, 0.0, 0.38, 0.14), t0, 0.24, 4, P0);
    tgt_distorted.dual_model_enabled = true;
    tgt_distorted.model_switch_debounce_frames = 5;
    tgt_distorted.model_switch_debounce_time = 0.0;
    tgt_distorted.model_switch_cooldown_frames = 0;
    tgt_distorted.model_switch_cooldown_time = 0.0;
    tgt_distorted.single_plate_threshold = 15;
    tgt_distorted.set_uv_context(&solver, true, 6.0, 0.10, 0.45);
    auto now_d = t0;
    double td = 0.0;
    for (int k = 1; k <= 30; ++k) {
      td += 0.01;
      now_d += std::chrono::milliseconds(10);
      tgt_distorted.predict(now_d);
      tgt_distorted.update({make_asym_plate(0, 0.0, td, 0.38, 0.14)});
    }
    check(tgt_distorted.active_model() == predict::TrackingModelType::SingleArmor,
          "tgt_distorted must settle in SingleArmor");
    for (int k = 1; k <= 10; ++k) {
      td += 0.01;
      now_d += std::chrono::milliseconds(10);
      tgt_distorted.predict(now_d);
      tgt_distorted.update({
        make_asym_plate(0, -0.7, td, 0.38, 0.14),
        make_asym_plate(1, -0.7, td, 0.38, 0.14)});
    }
    check(tgt_distorted.active_model() == predict::TrackingModelType::SingleArmor &&
          !tgt_distorted.diag().recovering_vehicle,
          "distorted orthogonal PnP pair (|r_e-r_o|=0.24m > 0.15m) must be rejected before clamp");

    // C1b: clamp 前超限、clamp 后看似合法（r_e=0.47, r_o=0.30, diff=0.17 > 0.15; 若先 clamp 到 0.42 则 diff=0.12 漏网）
    for (int k = 1; k <= 10; ++k) {
      td += 0.01;
      now_d += std::chrono::milliseconds(10);
      tgt_distorted.predict(now_d);
      tgt_distorted.update({
        make_asym_plate(0, -0.7, td, 0.47, 0.30),
        make_asym_plate(1, -0.7, td, 0.47, 0.30)});
    }
    check(tgt_distorted.active_model() == predict::TrackingModelType::SingleArmor &&
          !tgt_distorted.diag().recovering_vehicle,
          "distorted pair that looks valid only after clamp (0.47 vs 0.30) must be rejected before clamp");

    // C2: 合法不对称车 r_e=0.34, r_o=0.22 (diff=0.12 <= 0.15) 起转须正常恢复至 Vehicle11D
    predict::Target tgt_asym(make_asym_plate(0, 0.0, 0.0, 0.34, 0.22), t0, 0.24, 4, P0);
    tgt_asym.dual_model_enabled = true;
    tgt_asym.model_switch_debounce_frames = 5;
    tgt_asym.model_switch_debounce_time = 0.0;
    tgt_asym.model_switch_cooldown_frames = 0;
    tgt_asym.model_switch_cooldown_time = 0.0;
    tgt_asym.single_plate_threshold = 15;
    tgt_asym.set_uv_context(&solver, true, 6.0, 0.10, 0.45);
    auto now_a = t0;
    double ta = 0.0;
    for (int k = 1; k <= 30; ++k) {
      ta += 0.01;
      now_a += std::chrono::milliseconds(10);
      tgt_asym.predict(now_a);
      tgt_asym.update({make_asym_plate(0, 0.0, ta, 0.34, 0.22)});
    }
    check(tgt_asym.active_model() == predict::TrackingModelType::SingleArmor,
          "tgt_asym must settle in SingleArmor");
    double th_a = 0.0;
    bool asym_recovered = false;
    for (int step = 1; step <= 80; ++step) {
      ta += dt;
      th_a = utils::limit_rad(th_a - 6.0 * dt);
      now_a += std::chrono::microseconds(static_cast<int64_t>(std::llround(dt * 1e6)));
      std::vector<solver::Armor_pose> obs;
      for (int id = 0; id < 4; ++id) {
        const double a = utils::limit_rad(th_a + id * (M_PI * 0.5));
        if (std::abs(a) < 62.0 * M_PI / 180.0) {
          obs.push_back(make_asym_plate(id, th_a, ta, 0.34, 0.22));
        }
      }
      tgt_asym.predict(now_a);
      tgt_asym.update(obs);
      if (tgt_asym.active_model() == predict::TrackingModelType::Vehicle11D) {
        asym_recovered = true;
        break;
      }
    }
    check(asym_recovered,
          "valid asymmetric vehicle (0.34m x 0.22m, diff=0.12m) must recover cleanly to Vehicle11D");
  }
}

void tracker_vehicle_temp_lost_blocks_outpost_standby_takeover(const app_config::AppConfig & cfg)
{
  solver::Solver solver(cfg.solver);
  solver.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
  auto * yaw_opt = solver.getYawOptimizer();
  check(yaw_opt != nullptr, "YawOptimizer must be available");

  const auto enemy_color = (cfg.tracker.enemy_color == "red")
                             ? armor_auto_aim::Color::red
                             : armor_auto_aim::Color::blue;
  auto make_armor = [&](const Eigen::Vector3d & world_pos, double yaw,
                        armor_auto_aim::ArmorName name, armor_auto_aim::ArmorType type) {
    auto pts = yaw_opt->reproject_armor_out(world_pos, yaw, type, name);
    check(pts.size() == 4, "synthetic armor projection must yield 4 corners");
    armor_auto_aim::Armor a;
    a.color = enemy_color;
    a.name = name;
    a.type = type;
    a.rank = armor_auto_aim::Armor::getRankFromName(name);
    a.points = pts;
    a.center = (pts[0] + pts[1] + pts[2] + pts[3]) * 0.25f;
    a.center_norm = {a.center.x / 1440.0f, a.center.y / 1080.0f};
    a.confidence = 0.95f;
    a.is_valid = true;
    return a;
  };
  auto target_name_of = [](const tracker::TargetVariant & tv) {
    return std::visit([](const auto & t) { return t.name; }, tv);
  };

  auto tcfg = cfg.tracker;
  tcfg.min_detect_count = 3;
  tcfg.max_temp_lost_count = 6;
  tcfg.outpost_min_detect_count = 6;
  tracker::Tracker trk(tcfg, solver);

  auto now = Clock::now();
  const Eigen::Vector3d pos_v(3.2, 0.0, 0.0);
  const Eigen::Vector3d pos_op(3.2, 0.45, 0.0);

  // 1. 步兵 2 号稳定进入 tracking
  for (int i = 0; i < 4; ++i) {
    now += std::chrono::milliseconds(15);
    std::list<armor_auto_aim::Armor> dets = {
      make_armor(pos_v, 0.0, armor_auto_aim::two, armor_auto_aim::small)};
    auto res = trk.track(dets, now, true);
    if (i >= 2) {
      check(trk.state() == "tracking" && !res.empty() &&
            target_name_of(res.front()) == armor_auto_aim::two,
            "vehicle two must enter tracking");
    }
  }

  // 2. 步兵 2 号进入 temp_lost（连续 6 帧），期间持续喂入误分类的 outpost：
  //    禁止 standby 预热或热接管 outpost（主槽须保持 two，第 7 帧超限后干净退回 lost 而非被 outpost 篡位）
  for (int f = 0; f < 6; ++f) {
    now += std::chrono::milliseconds(15);
    std::list<armor_auto_aim::Armor> dets = {
      make_armor(pos_op, 0.0, armor_auto_aim::outpost, armor_auto_aim::small)};
    auto res = trk.track(dets, now, true);
    check(trk.state() == "temp_lost" && !res.empty() &&
          target_name_of(res.front()) == armor_auto_aim::two,
          "standby must NOT promote outpost while vehicle primary slot is in temp_lost");
  }
  // 第 7 帧：主槽 temp_lost 超限转 lost，且不得发生 two -> outpost 热接管
  {
    now += std::chrono::milliseconds(15);
    std::list<armor_auto_aim::Armor> dets = {
      make_armor(pos_op, 0.0, armor_auto_aim::outpost, armor_auto_aim::small)};
    auto res = trk.track(dets, now, true);
    check(trk.state() == "lost" && res.empty(),
          "on vehicle primary slot expiry, outpost standby takeover must remain blocked");
  }

  // 3. 主槽真正处于 lost 后，真前哨站连续 6 帧应正常由主槽建轨进入 tracking（前 5 帧保持 detecting）
  for (int f = 1; f <= 6; ++f) {
    now += std::chrono::milliseconds(15);
    std::list<armor_auto_aim::Armor> dets = {
      make_armor(pos_op, 0.0, armor_auto_aim::outpost, armor_auto_aim::small)};
    auto res = trk.track(dets, now, true);
    if (f < 6) {
      check(trk.state() == "detecting" && !res.empty() &&
            std::holds_alternative<predict::OutpostTarget>(res.front()),
            "outpost from lost must stay detecting before outpost_min_detect_count=6");
    } else {
      check(trk.state() == "tracking" && !res.empty() &&
            std::holds_alternative<predict::OutpostTarget>(res.front()),
            "outpost from lost must enter tracking cleanly on frame 6");
    }
  }
}

void calibrated_second_spinup_and_long_gap_recovery(const app_config::AppConfig & config)
{
  solver::Solver solver(config.solver);
  solver.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
  auto project_all = [&](std::vector<solver::Armor_pose> poses) {
    for (auto & p : poses) {
      p.detected_corners = solver.getYawOptimizer()->reproject_armor_out(
        p.world_position, p.world_orientation.yaw, p.type, p.id);
    }
    return poses;
  };
  auto make_car_obs = [&](double base_yaw, double r_even, double r_odd, double z_even, double z_odd,
                          double cx, double cy) {
    std::vector<solver::Armor_pose> obs;
    for (int s = 0; s < 4; ++s) {
      const double y = utils::limit_rad(base_yaw + s * CV_PI / 2.0);
      const double rad = (s % 2 == 0) ? r_even : r_odd;
      const double z = (s % 2 == 0) ? z_even : z_odd;
      // 仅保留朝向相机的板（normal = [-cos(y), -sin(y)] 对准原点方向 [-cx, -cy]）
      const double ax = cx - rad * std::cos(y);
      const double ay = cy - rad * std::sin(y);
      const double dot = (-ax) * (-std::cos(y)) + (-ay) * (-std::sin(y));
      if (dot > 0.25 * std::hypot(ax, ay)) {
        solver::Armor_pose p;
        p.id = armor_auto_aim::three;
        p.type = armor_auto_aim::small;
        p.world_position = {ax, ay, z};
        p.world_orientation = {y, 0.0, 0.0};
        obs.push_back(p);
      }
    }
    return project_all(obs);
  };

  // (1) P1-2: 已标定名义几何 (has_calibrated_geom==true) 的车辆停转降级单板后，
  // 突然跨 0.20 m 跳跃并进入 8 rad/s 高速起转（SingleArmor 飘出门限，recovery_observations_ 为空），
  // 正交双板救援路径不得被 !has_calibrated_geom 短路，必须快速恢复至 Vehicle11D。
  {
    Fixture f;
    f.target.set_uv_context(&solver, true, 6.0, 0.10, 0.45);
    f.target.single_assoc_max_xy = 0.15;  // 显式制造单板飘出门限的场景
    // 先用静态双板充分标定名义几何 (nominal_valid_[0..2] == true)
    for (int i = 0; i < 60; ++i) {
      f.step(make_car_obs(-CV_PI / 4.0, 0.24, 0.26, 0.10, 0.06, 3.0, 0.0));
    }
    check(f.target.active_model() == Model::Vehicle11D,
          "calibrated_second_spinup: must remain Vehicle11D during initial calibration");
    // 停转单板降级到 SingleArmor
    for (int i = 0; i < 66; ++i) {
      f.step(project_all({pose(-CV_PI / 4.0, 0.10)}));
    }
    check(f.target.active_model() == Model::SingleArmor,
          "calibrated_second_spinup: must downgrade to SingleArmor when stationary single-plate");
    // 突然横向偏移 0.25 m（>0.15m 单板门限）并以 8 rad/s 高速旋转：必须通过 dual_pair_found 迅速恢复
    int recovered_frame = -1;
    for (int i = 0; i < 30; ++i) {
      const double yaw = -CV_PI / 4.0 + i * (8.0 / 22.0);
      f.step(make_car_obs(yaw, 0.24, 0.26, 0.10, 0.06, 3.0, 0.25));
      if (f.target.active_model() == Model::Vehicle11D && recovered_frame < 0) {
        recovered_frame = i;
        break;
      }
    }
    check(recovered_frame >= 0 && recovered_frame <= 15,
          "calibrated_second_spinup: calibrated car sudden spin-up must recover via dual-plate rescue");
  }

  // (2) P1-3: both_seen 候选预热中途跨越 >0.30 s 长丢帧后重逢双板时，
  // 不得在检查超时前提前刷新 last_recovery_dual_t_ 导致复用陈旧 EKF 并误罚冷却，应在无额外冷却下干净重置并恢复。
  {
    Fixture f;
    f.target.set_uv_context(&solver, true, 6.0, 0.10, 0.45);
    // 先降级到 SingleArmor
    for (int i = 0; i < 66; ++i) {
      f.step(project_all({pose(-CV_PI / 4.0, 0.10)}));
    }
    check(f.target.active_model() == Model::SingleArmor,
          "long_gap_recovery: must start in SingleArmor");
    // 1 帧双板启动 both_seen 候选预热（未达防抖帧数 5）
    f.step(make_car_obs(-CV_PI / 4.0, 0.24, 0.26, 0.10, 0.06, 3.0, 0.0));
    check(f.target.active_model() == Model::SingleArmor,
          "long_gap_recovery: 1 dual frame should stay warming up");
    // 跨越 0.40 s 长断档（> kDualRecoveryHoldSec=0.30s），且车体已大幅位移/转角
    // 随后连续给 8 帧新位置的新双板观测：若未提前清零旧候选而误罚 10 帧冷却，8 帧内绝不可能恢复！
    int recovered_after_gap = -1;
    for (int i = 0; i < 8; ++i) {
      const double step_dt = (i == 0) ? 0.40 : (1.0 / 22.0);
      f.step(make_car_obs(-CV_PI / 4.0 + 0.05 * i, 0.24, 0.26, 0.10, 0.06, 3.0, 0.40), step_dt);
      if (f.target.active_model() == Model::Vehicle11D && recovered_after_gap < 0) {
        recovered_after_gap = i;
        break;
      }
    }
    check(recovered_after_gap >= 0 && recovered_after_gap < 8,
          "long_gap_recovery: stale both_seen candidate after >0.30s gap must cleanly reset without cooldown penalty");
  }
}

void ekf_ldlt_ill_conditioned_and_cold_start_denom()
{
  // 1) LDLT 病态 S（奇异/非正定/全零）安全拒收，状态不变且 P 保持严格对称
  Eigen::VectorXd x0 = Eigen::VectorXd::Zero(4);
  Eigen::MatrixXd P0 = Eigen::MatrixXd::Zero(4, 4);
  motion_model::ExtendedKalmanFilter ekf(x0, P0);
  check(ekf.recent_nis_failures.empty(), "EKF 初始 recent_nis_failures 不得含 {0} 哨兵");

  const Eigen::MatrixXd H = Eigen::MatrixXd::Identity(2, 4);
  const Eigen::MatrixXd R_zero = Eigen::MatrixXd::Zero(2, 2);
  Eigen::VectorXd z(2);
  z << 1.0, -1.0;

  double nis = 0.0;
  check(!ekf.eval_nis_ldlt(z, H, R_zero, nis), "零矩阵病态 S 必须被 eval_nis_ldlt 判为失败");
  check(
    !ekf.update_gated(
      z, H, R_zero, 50.0, /*record_rejection=*/true,
      [&](const Eigen::VectorXd & x) { return H * x; }),
    "病态 S 下 update_gated 必须拒收");
  check(ekf.update_count() == 0, "拒收后 update_count 不得递增");
  check(ekf.x.isZero(1e-12), "病态 S 拒收后状态 x 必须保持不变");
  check(ekf.recent_nis_failures.size() == 1 && ekf.recent_nis_failures.back() == 1,
        "record_rejection=true 必须把病态 S 拒收记入 recent_nis_failures");

  // 负特征值非正定 R 同样被 LDLT 拦截
  Eigen::MatrixXd R_indef(2, 2);
  R_indef << 1.0, 0.0, 0.0, -0.5;
  check(!ekf.eval_nis_ldlt(z, H, R_indef, nis), "非正定 S 必须被 eval_nis_ldlt 判为失败");

  // predict + update 后 P 严格对称
  Eigen::MatrixXd P_init = Eigen::MatrixXd::Identity(4, 4);
  P_init(0, 1) = 0.1;
  P_init(1, 0) = 0.100001;  // 人工注入微小非对称
  motion_model::ExtendedKalmanFilter ekf_sym(x0, P_init);
  const Eigen::MatrixXd F = Eigen::MatrixXd::Identity(4, 4);
  const Eigen::MatrixXd Q = 0.01 * Eigen::MatrixXd::Identity(4, 4);
  ekf_sym.predict(F, Q);
  check((ekf_sym.P - ekf_sym.P.transpose()).cwiseAbs().maxCoeff() < 1e-12,
        "predict() 后 P 必须严格对称");
  const Eigen::MatrixXd R_ok = 0.1 * Eigen::MatrixXd::Identity(2, 2);
  ekf_sym.update(z, H, R_ok);
  check((ekf_sym.P - ekf_sym.P.transpose()).cwiseAbs().maxCoeff() < 1e-12,
        "update() 后 P 必须严格对称");

  // 2) 冷启动前 5 帧 2 次失败：统一分母 max(20, size) -> 2/20 = 0.10，不误触发降级/复位
  motion_model::ExtendedKalmanFilter ekf_cold(x0, Eigen::MatrixXd::Identity(4, 4));
  const Eigen::Vector2d z_good(0.0, 0.0);
  const Eigen::Vector2d z_bad(100.0, 100.0);
  for (int i = 0; i < 3; ++i) {
    check(
      ekf_cold.update_gated(
        z_good, H, R_ok, 50.0, true, [&](const Eigen::VectorXd & x) { return H * x; }),
      "冷启动正常观测应通过门控");
  }
  for (int i = 0; i < 2; ++i) {
    check(
      !ekf_cold.update_gated(
        z_bad, H, R_ok, 50.0, true, [&](const Eigen::VectorXd & x) { return H * x; }),
      "冷启动野点应被门控拒收");
  }
  check(ekf_cold.recent_nis_failures.size() == 5, "5 帧记账后窗口大小应为 5（无 {0} 哨兵）");
  check(std::abs(ekf_cold.data.at("recent_nis_failures") - 0.10) < 1e-9,
        "冷启动 5 帧 2 次失败的 NIS 失败率应为 2/20=0.10（不误复位）");

  // ScalarCVKalmanFilter 同步统一分母
  motion_model::ScalarCVKalmanFilter skf;
  skf.init(0.0, 0.0, Eigen::Vector2d(0.01, 0.01));
  check(skf.recent_nis_failures.empty(), "ScalarCVKalmanFilter init 后不应含 {0} 哨兵");
  for (int i = 0; i < 3; ++i) skf.update(0.0, 0.01);
  for (int i = 0; i < 2; ++i) skf.update(10.0, 0.01);
  check(std::abs(skf.recent_nis_failure_rate() - 0.10) < 1e-9,
        "ScalarCVKalmanFilter 前 5 帧 2 次失败率应为 2/20=0.10");
}

void uv_consecutive_reject_degrades_and_candidate_isolated(const app_config::AppConfig & config)
{
  solver::Solver solver(config.solver);
  solver.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
  auto project_all = [&](std::vector<solver::Armor_pose> poses) {
    for (auto & p : poses) {
      p.detected_corners = solver.getYawOptimizer()->reproject_armor_out(
        p.world_position, p.world_orientation.yaw, p.type, p.id);
      p.undistorted_corners = solver.getYawOptimizer()->undistort_corners(p.detected_corners);
    }
    return poses;
  };

  Fixture f;
  f.target.set_uv_context(&solver, true, 6.0, 0.10, 0.40);
  f.target.unobs_timeout = 100.0;
  f.target.single_plate_threshold = 1000;
  // 先通过冷启动（16 帧、>0.5 s，单板记账 16 条）使整车模型健康稳定且 recent_nis_failures 处于 20 帧冷启动基准附近
  for (int i = 0; i < 16; ++i) {
    f.step(project_all({pose(-CV_PI / 4.0, 0.10)}));
  }
  check(f.target.active_model() == Model::Vehicle11D, "稳定期应保持 Vehicle11D");

  // 连续投喂 UV 野点（100 Hz 相机帧率，角点整体偏移 +250 px -> NIS >> 100 触发门控拒收）
  // 拒收计入 recent_nis_failures -> 6~8 帧即推高失败率超过 vehicle_nis_warn_rate (0.25) -> 降级至 SingleArmor
  bool degraded_by_nis = false;
  for (int i = 0; i < 15; ++i) {
    auto bad = project_all({pose(-CV_PI / 4.0, 0.10)});
    for (auto & pt : bad[0].detected_corners) pt.x += 250.0f;
    bad[0].undistorted_corners = solver.getYawOptimizer()->undistort_corners(bad[0].detected_corners);
    f.step(bad, 0.01);
    if (f.target.active_model() == Model::SingleArmor) {
      degraded_by_nis = (f.target.diag().last_switch_reason == "vehicle_nis_high");
      break;
    }
  }
  check(degraded_by_nis, "连续 UV 门控拒收必须推高 NIS 失败率并触发 vehicle_nis_high 降级");

  // 先推进直到走出切换融合过渡期，确保后续 bad_dual 真正进入 update_vehicle_candidate()
  for (int i = 0; i < 10 && f.target.transitioning(); ++i) {
    f.step(project_all({pose(-CV_PI / 4.0, 0.10)}), 0.01);
  }
  check(!f.target.transitioning(), "推进后应结束切换过渡期");
  check(f.target.active_model() == Model::SingleArmor, "推进期间应保持 SingleArmor");

  // 在 SingleArmor 状态下先 predict 再快照主 EKF，再投喂会失败回滚的候选双板观测：
  // 严禁被候选初始化/更新污染主 EKF 的 recent_nis_failures、x 与 P
  f.elapsed += 1.0 / 22.0;
  f.target.predict(
    f.start + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(f.elapsed)));
  const auto nis_before = f.target.ekf().recent_nis_failures;
  const Eigen::VectorXd x_before = f.target.ekf().x;
  const Eigen::MatrixXd P_before = f.target.ekf().P;
  auto bad_dual = project_all(dual());
  for (auto & p : bad_dual) p.timestamp = f.elapsed;
  for (auto & pt : bad_dual[1].detected_corners) pt.x += 220.0f;
  bad_dual[1].undistorted_corners = solver.getYawOptimizer()->undistort_corners(bad_dual[1].detected_corners);
  f.target.update(bad_dual);
  check(f.target.active_model() == Model::SingleArmor, "候选双板失败回滚后必须保持 SingleArmor");
  check(f.target.ekf().recent_nis_failures == nis_before,
        "SingleArmor 候选恢复回滚路径严禁把拒收或 resync 污染主 EKF recent_nis_failures");
  check(f.target.ekf().x == x_before,
        "SingleArmor 候选恢复回滚路径必须完整还原主 EKF 状态 x");
  check(f.target.ekf().P == P_before,
        "SingleArmor 候选恢复回滚路径必须完整还原主 EKF 协方差 P");
}

void uv_analytic_corner_theta_jacobian_accuracy()
{
  for (const auto type : {armor_auto_aim::ArmorType::small, armor_auto_aim::ArmorType::big}) {
    solver::Armor_pose p = pose(0.37, 0.12, 0.26);
    p.type = type;
    predict::Target t(
      p, Clock::now(), 0.26, 4,
      (Eigen::VectorXd(11) << 1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1).finished());
    auto & ekf = const_cast<motion_model::ExtendedKalmanFilter &>(t.ekf());
    ekf.x << 3.2, 0.5, -0.7, -0.3, 0.15, 0.0, 0.63, 4.2, 0.26, -0.05, 0.07;

    constexpr double kEps = 1e-6;
    for (int id = 0; id < 4; ++id) {
      for (int k = 0; k < 4; ++k) {
        const Eigen::Vector3d j_ana = t.uv_corner_state_jacobian(id, k).col(6);
        Eigen::VectorXd xp = ekf.x, xm = ekf.x;
        xp[6] = utils::limit_rad(xp[6] + kEps);
        xm[6] = utils::limit_rad(xm[6] - kEps);
        const Eigen::Vector3d j_num =
          (t.uv_armor_corner_world(xp, id, k) - t.uv_armor_corner_world(xm, id, k)) / (2.0 * kEps);
        const double err = (j_ana - j_num).norm();
        check(err < 1e-7, "解析 ∂corner/∂θ 与数值中心差分误差必须 < 1e-7");
      }
    }
  }
}

void ypda_outlier_0p6m_rejected_without_state_advance()
{
  const auto start = Clock::now();
  auto close_pose = [](double angle, double y_offset = 0.0) {
    solver::Armor_pose p;
    p.id = armor_auto_aim::three;
    p.type = armor_auto_aim::small;
    p.world_position = {1.1 - 0.24 * std::cos(angle), -0.24 * std::sin(angle) + y_offset, 0.10};
    const auto ypd = utils::xyz2ypd(p.world_position);
    p.world_spherical.yaw = ypd[0];
    p.world_spherical.pitch = ypd[1];
    p.world_spherical.distance = ypd[2];
    p.world_orientation.yaw = angle;
    return p;
  };
  predict::Target target(
    close_pose(0.0), start, 0.24, 4,
    (Eigen::VectorXd(11) << 1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1).finished());
  target.dual_model_enabled = false;

  double elapsed = 0.0;
  auto step = [&](std::vector<solver::Armor_pose> obs, double dt = 0.01) {
    elapsed += dt;
    for (auto & p : obs) p.timestamp = elapsed;
    target.predict(start + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(elapsed)));
    target.update(obs);
  };
  for (int i = 0; i < 30; ++i) {
    step({close_pose(0.0)});
  }
  const int updates_before = target.update_count();
  const int last_id_before = target.last_id;
  const auto obs_t_before = target.observed_at();
  const std::size_t nis_size_before = target.ekf().recent_nis_failures.size();

  // 构造 0.60 m 横向野点（< 0.85 m 粗关联门限，专测 4D LDLT 卡方门限 50.0）
  step({close_pose(0.0, 0.60)});
  check(target.update_count() == updates_before, "YPDA 0.6 m 野点必须被卡方门拒收且不递增 update_count");
  check(target.diag().valid_slot_count == 0, "YPDA 全拒帧 valid_slot_count 必须为 0");
  check(target.last_id == last_id_before, "YPDA 全拒帧不得改变 last_id");
  check(target.observed_at() == obs_t_before, "YPDA 全拒帧不得推进 observed_at");
  check(target.ekf().recent_nis_failures.size() == nis_size_before + 1 &&
        target.ekf().recent_nis_failures.back() == 1,
        "YPDA 卡方门拒收必须记入 recent_nis_failures");
}

void uv_corner_source_neuralnet_and_border_weighting(const app_config::AppConfig & config)
{
  solver::Solver solver(config.solver);
  solver.updateIMU(Eigen::Quaterniond::Identity(), 0.0);

  auto make_target = [&]() {
    Fixture f;
    f.target.dual_model_enabled = false;
    f.target.set_uv_context(&solver, true, 6.0, 0.10, 0.40);
    // 先跑 4 帧退出冷启动，保证 3 个目标状态完全一致
    auto clean = pose(0.0, 0.10);
    clean.detected_corners = solver.getYawOptimizer()->reproject_armor_out(
      clean.world_position, clean.world_orientation.yaw, clean.type, clean.id);
    clean.undistorted_corners = solver.getYawOptimizer()->undistort_corners(clean.detected_corners);
    for (int i = 0; i < 4; ++i) f.step({clean});
    return f;
  };

  auto f_ideal = make_target();
  auto f_rect = make_target();
  auto f_nn = make_target();
  auto f_border = make_target();

  auto obs = pose(0.0, 0.10);
  obs.detected_corners = solver.getYawOptimizer()->reproject_armor_out(
    obs.world_position, obs.world_orientation.yaw, obs.type, obs.id);
  for (auto & pt : obs.detected_corners) pt.x += 6.0f;  // 注入可控 6 px 偏移
  obs.undistorted_corners = solver.getYawOptimizer()->undistort_corners(obs.detected_corners);

  auto obs_ideal = obs;
  obs_ideal.corner_source = armor_auto_aim::CornerSource::UnknownOrIdeal;
  auto obs_rect = obs;
  obs_rect.corner_source = armor_auto_aim::CornerSource::TraditionalRect;
  auto obs_nn = obs;
  obs_nn.corner_source = armor_auto_aim::CornerSource::NeuralNet;
  auto obs_border = obs;
  obs_border.corner_source = armor_auto_aim::CornerSource::UnknownOrIdeal;
  // 仅将检测原始角点拉至贴边 < 15 px（保持去畸变观测向量一致，隔离验证贴边 1.5x R 放大）
  obs_border.detected_corners[0].x = 5.0f;

  const Eigen::VectorXd x_prior = f_ideal.target.ekf().x;
  f_ideal.step({obs_ideal});
  f_rect.step({obs_rect});
  f_nn.step({obs_nn});
  f_border.step({obs_border});

  check((f_ideal.target.ekf().x - f_rect.target.ekf().x).norm() < 1e-12 &&
        (f_ideal.target.ekf().P - f_rect.target.ekf().P).norm() < 1e-12,
        "UnknownOrIdeal 与 TraditionalRect 权重必须完全一致 (1.0x)");
  check(f_nn.target.ekf().last_nis < f_ideal.target.ekf().last_nis,
        "CornerSource::NeuralNet 放宽 R (1.45x) 后同残差 NIS 必须严格变小");
  check((f_nn.target.ekf().x - x_prior).norm() < (f_ideal.target.ekf().x - x_prior).norm(),
        "CornerSource::NeuralNet 放宽 R 后单帧状态拉扯步长必须严格更保守");
  check(f_border.target.ekf().last_nis < f_ideal.target.ekf().last_nis,
        "贴边 (<15 px) 放宽 R (1.5x) 后同残差 NIS 必须严格变小");
}

void tracker_dual_init_spatial_isolation_bounds_color_and_time(const app_config::AppConfig & config)
{
  auto make_det = [&](solver::Solver & slv, armor_auto_aim::ArmorName name,
                      armor_auto_aim::Color color, const Eigen::Vector3d & world_pos,
                      double world_yaw) {
    const auto pts = slv.getYawOptimizer()->reproject_armor_out(
      world_pos, world_yaw, armor_auto_aim::ArmorType::small, name);
    check(pts.size() == 4, "synthetic detection projection must produce 4 corners");
    armor_auto_aim::Armor a;
    a.color = color;
    a.name = name;
    a.type = armor_auto_aim::ArmorType::small;
    a.rank = armor_auto_aim::Armor::getRankFromName(name);
    a.points = pts;
    a.center = (pts[0] + pts[1] + pts[2] + pts[3]) * 0.25f;
    a.center_norm = cv::Point2f(a.center.x / 1440.0f, a.center.y / 1080.0f);
    a.confidence = 0.95f;
    a.is_valid = true;
    return a;
  };

  // 1) 同帧双板建轨（含非默认半径 0.31/0.22 m 与高度差 -0.06 m）+ standby read_only 零污染
  {
    solver::Solver slv(config.solver);
    slv.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
    auto trk_cfg = config.tracker;
    trk_cfg.enemy_color = "blue";
    trk_cfg.min_detect_count = 3;
    trk_cfg.max_temp_lost_count = 10;
    trk_cfg.use_uv_observation = true;
    tracker::Tracker trk(trk_cfg, slv);

    const double cx = 3.0, cy = 0.0, cz = 0.12;
    const double r_even = 0.31, r_odd = 0.22, h = -0.06;
    const double y0 = -CV_PI / 4.0;
    const double y1 = CV_PI / 4.0;
    const Eigen::Vector3d p0(cx - r_even * std::cos(y0), cy - r_even * std::sin(y0), cz);
    const Eigen::Vector3d p1(cx - r_odd * std::cos(y1), cy - r_odd * std::sin(y1), cz + h);

    const auto t0 = Clock::now();
    std::list<armor_auto_aim::Armor> dets = {
      make_det(slv, armor_auto_aim::three, armor_auto_aim::blue, p0, y0),
      make_det(slv, armor_auto_aim::three, armor_auto_aim::blue, p1, y1),
    };
    auto res = trk.track(dets, t0, true);
    check(!res.empty() && trk.state() == "detecting", "同帧双板建轨应进入 detecting");
    const auto * tgt = std::get_if<predict::Target>(&res.front());
    check(tgt != nullptr && tgt->multi_plate_observed(), "同帧双板建轨应置 multi_plate_observed_=true");
    const auto x = tgt->ekf().x;
    const double r_got = x[8];
    const double rl_got = x[8] + x[9];
    const bool radii_match =
      (std::abs(r_got - r_even) < 0.035 && std::abs(rl_got - r_odd) < 0.035) ||
      (std::abs(r_got - r_odd) < 0.035 && std::abs(rl_got - r_even) < 0.035);
    check(radii_match, "同帧双板建轨应直接解析出真实长短半径而非停留在默认 0.24 m");

    // 推入 tracking，再让 cur_ 进入 temp_lost 并让 standby_ 以 read_only 双板预热四号车，检查 Solver 零污染
    for (int f = 1; f <= 3; ++f) {
      std::list<armor_auto_aim::Armor> d = {
        make_det(slv, armor_auto_aim::three, armor_auto_aim::blue, p0, y0),
        make_det(slv, armor_auto_aim::three, armor_auto_aim::blue, p1, y1),
      };
      (void)trk.track(d, t0 + std::chrono::milliseconds(f * 20), true);
    }
    check(trk.state() == "tracking", "3 帧后主槽应进入 tracking");
    const Eigen::Vector3d saved_solver_pos = slv.getLastpose().world_position;

    // 仅出现四号车双板 1 帧：cur_ 进 temp_lost，standby_ 在 read_only 下双板建轨，绝不污染 Solver
    const Eigen::Vector3d q0(3.2 - 0.28 * std::cos(y0), 1.0 - 0.28 * std::sin(y0), 0.10);
    const Eigen::Vector3d q1(3.2 - 0.24 * std::cos(y1), 1.0 - 0.24 * std::sin(y1), 0.06);
    std::list<armor_auto_aim::Armor> standby_dets = {
      make_det(slv, armor_auto_aim::four, armor_auto_aim::blue, q0, y0),
      make_det(slv, armor_auto_aim::four, armor_auto_aim::blue, q1, y1),
    };
    (void)trk.track(standby_dets, t0 + std::chrono::milliseconds(80), true);
    check(trk.state() == "temp_lost", "主目标消失 1 帧应进入 temp_lost");
    check((slv.getLastpose().world_position - saved_solver_pos).norm() < 1e-9,
          "standby 只读双板建轨严禁污染 Solver::getLastpose()");
  }

  // 2) >1.2 m 同号双车隔离与 Solver 零污染（同时验证空间 exclude_slot 允许备槽预热远距同号车）
  {
    solver::Solver slv(config.solver);
    slv.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
    auto trk_cfg = config.tracker;
    trk_cfg.enemy_color = "blue";
    trk_cfg.min_detect_count = 3;
    trk_cfg.max_temp_lost_count = 10;
    trk_cfg.max_same_id_center_dist_m = 1.2;
    tracker::Tracker trk(trk_cfg, slv);

    const auto t0 = Clock::now();
    const Eigen::Vector3d car_a(3.0, -0.5, 0.10);
    const Eigen::Vector3d car_b(3.0, +1.3, 0.10);  // 距 car_a 约 1.8 m > 1.2 m
    for (int f = 0; f < 4; ++f) {
      std::list<armor_auto_aim::Armor> d = {
        make_det(slv, armor_auto_aim::three, armor_auto_aim::blue, car_a, 0.0)
      };
      (void)trk.track(d, t0 + std::chrono::milliseconds(f * 20), true);
    }
    check(trk.state() == "tracking", "car A 应进入 tracking");
    const Eigen::Vector3d solver_pos_a = slv.getLastpose().world_position;

    // car A 消失，仅出现 1.8 m 外的同号 car B：首帧主槽必进 temp_lost 且 Solver 不被 car B 污染
    std::list<armor_auto_aim::Armor> d_b1 = {
      make_det(slv, armor_auto_aim::three, armor_auto_aim::blue, car_b, 0.0)
    };
    auto res_b1 = trk.track(d_b1, t0 + std::chrono::milliseconds(80), true);
    check(trk.state() == "temp_lost", "远距 >1.2 m 同号他车不得拉走主槽，主槽应进 temp_lost");
    check((slv.getLastpose().world_position - solver_pos_a).norm() < 1e-9,
          "被隔离的远距同号车严禁污染 Solver::getLastpose()");
    check(!res_b1.empty() && std::abs(std::get<predict::Target>(res_b1.front()).ekf_x()[2] - (-0.5)) < 0.35,
          "被隔离帧主槽预测车心必须留在 car A 附近");

    // 连续再给 car B 两帧（共 3 帧 == min_detect_count）：空间 exclude_slot 放行 standby_ 预热并热切换至 car B
    for (int f = 0; f < 2; ++f) {
      std::list<armor_auto_aim::Armor> d_bn = {
        make_det(slv, armor_auto_aim::three, armor_auto_aim::blue, car_b, 0.0)
      };
      (void)trk.track(d_bn, t0 + std::chrono::milliseconds(100 + f * 20), true);
    }
    check(trk.state() == "tracking", "空间 exclude_slot 应允许备槽预热远距同号 car B 并无缝热切");
    check((slv.getLastpose().world_position - car_b).norm() < 0.15,
          "热切至 car B 后 Solver 应提交 car B 位姿");
  }

  // 3) 超距 / 高空误检拦截 + Solver 零污染
  {
    solver::Solver slv(config.solver);
    slv.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
    auto trk_cfg = config.tracker;
    trk_cfg.enemy_color = "blue";
    trk_cfg.max_init_distance_m = 5.0;
    trk_cfg.init_z_min_m = -1.0;
    trk_cfg.init_z_max_m = 1.2;
    tracker::Tracker trk(trk_cfg, slv);

    const auto t0 = Clock::now();
    // 6.5 m 超出 max_init_distance_m=5.0（但在 PnP 10 m 范围内）
    std::list<armor_auto_aim::Armor> far_det = {
      make_det(slv, armor_auto_aim::three, armor_auto_aim::blue, Eigen::Vector3d(6.5, 0.0, 0.1), 0.0)
    };
    auto r_far = trk.track(far_det, t0, true);
    check(r_far.empty() && trk.state() == "lost", "超距误检 (>max_init_distance_m) 必须拦截");
    check(!slv.getLastPnPResult().success, "被拦截的超距误检不得污染 Solver");

    // 高度 z=1.8 m 超出 init_z_max_m=1.2 m
    std::list<armor_auto_aim::Armor> high_det = {
      make_det(slv, armor_auto_aim::three, armor_auto_aim::blue, Eigen::Vector3d(3.5, 0.0, 1.8), 0.0)
    };
    auto r_high = trk.track(high_det, t0 + std::chrono::milliseconds(20), true);
    check(r_high.empty() && trk.state() == "lost", "高空误检 (z>init_z_max_m) 必须拦截");

    // 正常目标 (3.0, 0.0, 0.1) 放行
    std::list<armor_auto_aim::Armor> ok_det = {
      make_det(slv, armor_auto_aim::three, armor_auto_aim::blue, Eigen::Vector3d(3.0, 0.0, 0.1), 0.0)
    };
    auto r_ok = trk.track(ok_det, t0 + std::chrono::milliseconds(40), true);
    check(!r_ok.empty() && trk.state() == "detecting", "合法包围内目标必须正常建轨");
  }

  // 4) set_enemy_color() 动态变色强清旧目标 + 非法颜色安全忽略
  {
    solver::Solver slv(config.solver);
    slv.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
    auto trk_cfg = config.tracker;
    trk_cfg.enemy_color = "blue";
    trk_cfg.min_detect_count = 2;
    tracker::Tracker trk(trk_cfg, slv);
    const auto t0 = Clock::now();
    for (int f = 0; f < 2; ++f) {
      std::list<armor_auto_aim::Armor> d = {
        make_det(slv, armor_auto_aim::three, armor_auto_aim::blue, Eigen::Vector3d(3.0, 0.0, 0.1), 0.0)
      };
      (void)trk.track(d, t0 + std::chrono::milliseconds(f * 20), true);
    }
    check(trk.state() == "tracking", "初始蓝方应进入 tracking");

    // 非法颜色（unknown / extinguish）应被忽略且不清除旧目标
    trk.set_enemy_color(armor_auto_aim::Color::unknown);
    trk.set_enemy_color(armor_auto_aim::Color::extinguish);
    check(trk.enemy_color() == armor_auto_aim::Color::blue, "非法敌方颜色设置必须被忽略");
    {
      std::list<armor_auto_aim::Armor> d = {
        make_det(slv, armor_auto_aim::three, armor_auto_aim::blue, Eigen::Vector3d(3.0, 0.0, 0.1), 0.0)
      };
      (void)trk.track(d, t0 + std::chrono::milliseconds(40), true);
      check(trk.state() == "tracking", "忽略非法颜色后旧目标应继续稳定 tracking");
    }

    // 合法切换至 red，但若本帧仍透传顶部采样的旧帧快照 blue，则本帧沿用 blue 不发生 detect/track 变色撕裂
    trk.set_enemy_color(armor_auto_aim::Color::red);
    check(trk.enemy_color() == armor_auto_aim::Color::red, "合法切换敌方颜色后读取应立即为 red");
    {
      std::list<armor_auto_aim::Armor> d_blue = {
        make_det(slv, armor_auto_aim::three, armor_auto_aim::blue, Eigen::Vector3d(3.0, 0.0, 0.1), 0.0)
      };
      auto r_snap = trk.track(
        d_blue, t0 + std::chrono::milliseconds(50), true, Eigen::Vector3d::Zero(),
        armor_auto_aim::Color::blue);
      check(!r_snap.empty() && trk.state() == "tracking", "透传同帧快照颜色应在本帧内与 detect() 保持一致不撕裂");
    }
    // 下一帧使用新颜色（缺省读原子变量 red）：立即强清旧蓝方目标
    {
      std::list<armor_auto_aim::Armor> d_blue = {
        make_det(slv, armor_auto_aim::three, armor_auto_aim::blue, Eigen::Vector3d(3.0, 0.0, 0.1), 0.0)
      };
      auto r = trk.track(d_blue, t0 + std::chrono::milliseconds(60), true);
      check(r.empty() && trk.state() == "lost", "变色后残留旧色装甲板不得继续维持旧目标，必须立即清零至 lost");
    }
    {
      std::list<armor_auto_aim::Armor> d_red = {
        make_det(slv, armor_auto_aim::four, armor_auto_aim::red, Eigen::Vector3d(3.0, 0.0, 0.1), 0.0)
      };
      auto r = trk.track(d_red, t0 + std::chrono::milliseconds(80), true);
      check(!r.empty() && trk.state() == "detecting", "变色后新敌方颜色装甲板应正常建轨");
    }
  }

  // 5) max_temp_lost_time 时间制超时（解耦帧计数）
  {
    solver::Solver slv(config.solver);
    slv.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
    auto trk_cfg = config.tracker;
    trk_cfg.enemy_color = "blue";
    trk_cfg.min_detect_count = 2;
    trk_cfg.max_temp_lost_count = 100;  // 帧计数极大，验证按时间判超时
    trk_cfg.max_temp_lost_time = 0.20;
    tracker::Tracker trk(trk_cfg, slv);

    const auto t0 = Clock::now();
    for (int f = 0; f < 2; ++f) {
      std::list<armor_auto_aim::Armor> d = {
        make_det(slv, armor_auto_aim::three, armor_auto_aim::blue, Eigen::Vector3d(3.0, 0.0, 0.1), 0.0)
      };
      (void)trk.track(d, t0 + std::chrono::milliseconds(f * 20), true);
    }
    check(trk.state() == "tracking", "时间制超时用例应先进入 tracking");

    // t_lost0 = t0 + 70ms 进入 temp_lost；后续每 50ms 一帧空检（dt=0.05s <= 0.1s 防触发离线复位）
    auto t_cur = t0 + std::chrono::milliseconds(70);
    std::list<armor_auto_aim::Armor> empty;
    (void)trk.track(empty, t_cur, true);
    check(trk.state() == "temp_lost", "首帧丢失应进入 temp_lost");
    for (int k = 1; k <= 3; ++k) {
      t_cur += std::chrono::milliseconds(50);
      empty.clear();
      (void)trk.track(empty, t_cur, true);
      check(trk.state() == "temp_lost", "未达 0.20 s 前必须保持 temp_lost");
    }
    // 累计 0.20 s（>= max_temp_lost_time）必须转 lost，尽管仅丢失 5 帧 << 100 帧
    t_cur += std::chrono::milliseconds(50);
    empty.clear();
    auto r_lost = trk.track(empty, t_cur, true);
    check(r_lost.empty() && trk.state() == "lost", "达到 max_temp_lost_time=0.20s 必须按单调时间戳超时转 lost");
  }

  // 5b) epoch 0 进入 temp_lost 正常超时，以及单调时间戳回拨立即 fail-closed 转 lost
  {
    solver::Solver slv(config.solver);
    slv.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
    auto trk_cfg = config.tracker;
    trk_cfg.enemy_color = "blue";
    trk_cfg.min_detect_count = 2;
    trk_cfg.max_temp_lost_count = 100;
    trk_cfg.max_temp_lost_time = 0.20;
    tracker::Tracker trk(trk_cfg, slv);

    const Clock::time_point t_epoch0{};
    for (int f = 0; f < 2; ++f) {
      std::list<armor_auto_aim::Armor> d = {
        make_det(slv, armor_auto_aim::three, armor_auto_aim::blue, Eigen::Vector3d(3.0, 0.0, 0.1), 0.0)
      };
      (void)trk.track(d, t_epoch0 - std::chrono::milliseconds((2 - f) * 20), true);
    }
    check(trk.state() == "tracking", "epoch 0 超时用例应先进入 tracking");

    // 恰好在 epoch 0 时刻进入 temp_lost
    std::list<armor_auto_aim::Armor> empty;
    (void)trk.track(empty, t_epoch0, true);
    check(trk.state() == "temp_lost", "epoch 0 首帧丢失应进入 temp_lost");
    auto t_cur = t_epoch0;
    for (int k = 1; k <= 3; ++k) {
      t_cur += std::chrono::milliseconds(50);
      empty.clear();
      (void)trk.track(empty, t_cur, true);
      check(trk.state() == "temp_lost", "epoch 0 锚定后未达 0.20 s 前应保持 temp_lost");
    }
    t_cur += std::chrono::milliseconds(50);
    empty.clear();
    auto r_lost = trk.track(empty, t_cur, true);
    check(r_lost.empty() && trk.state() == "lost", "epoch 0 锚定进入 temp_lost 后达到 0.20 s 必须正常超时转 lost");

    // 重新锁定并在进入 temp_lost 后注入单调时间戳回拨：必须立即 fail-closed 转 lost
    const auto t_rb = Clock::now();
    for (int f = 0; f < 2; ++f) {
      std::list<armor_auto_aim::Armor> d = {
        make_det(slv, armor_auto_aim::three, armor_auto_aim::blue, Eigen::Vector3d(3.0, 0.0, 0.1), 0.0)
      };
      (void)trk.track(d, t_rb + std::chrono::milliseconds(f * 20), true);
    }
    check(trk.state() == "tracking", "时钟回拨用例应先进入 tracking");
    const auto t_lost_start = t_rb + std::chrono::milliseconds(40);
    empty.clear();
    (void)trk.track(empty, t_lost_start, true);
    check(trk.state() == "temp_lost", "进入 temp_lost 锚定起始时间戳");
    empty.clear();
    auto r_rollback = trk.track(empty, t_lost_start - std::chrono::milliseconds(10), true);
    check(r_rollback.empty() && trk.state() == "lost", "temp_lost 期间时间戳回拨必须立即 fail-closed 转 lost");
  }

  // 6) 异常板过粗距离筛选 (< max_same_id_center_dist_m) 但被 EKF 卡方门全拒时，solver_.getLastpose() 不得被污染
  {
    solver::Solver slv(config.solver);
    slv.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
    auto trk_cfg = config.tracker;
    trk_cfg.enemy_color = "blue";
    trk_cfg.use_uv_observation = false;
    trk_cfg.dual_model_enabled = false;
    trk_cfg.min_detect_count = 2;
    trk_cfg.max_temp_lost_count = 10;
    trk_cfg.max_same_id_center_dist_m = 1.2;
    tracker::Tracker trk(trk_cfg, slv);

    const auto t0 = Clock::now();
    for (int f = 0; f < 30; ++f) {
      std::list<armor_auto_aim::Armor> d = {
        make_det(slv, armor_auto_aim::three, armor_auto_aim::blue, Eigen::Vector3d(1.4, 0.0, 0.1), 0.0)
      };
      (void)trk.track(d, t0 + std::chrono::milliseconds(f * 10), true);
    }
    check(trk.state() == "tracking", "EKF 门控隔离用例应先稳定进入 tracking");
    const auto last_good_pose = slv.getLastpose();

    // 异常板位于 (1.4, 0.65, -0.35)：距车心 ~0.83 m < 1.2 m（通过粗距离筛选）且距预测板 ~0.79 m < 0.85 m，
    // 但角向+俯仰新息使 4D YPDA 卡方值 > 50 被 EKF 门控全拒
    std::list<armor_auto_aim::Armor> outlier = {
      make_det(slv, armor_auto_aim::three, armor_auto_aim::blue, Eigen::Vector3d(1.4, 0.65, -0.35), 0.0)
    };
    (void)trk.track(outlier, t0 + std::chrono::milliseconds(300), true);
    check(trk.state() == "temp_lost", "EKF 卡方门全拒帧必须判定为未命中并进入 temp_lost");
    const auto pose_after = slv.getLastpose();
    check(
      std::abs(pose_after.timestamp - last_good_pose.timestamp) < 1e-12 &&
      (pose_after.world_position - last_good_pose.world_position).norm() < 1e-9,
      "异常板通过粗距离筛选但被 EKF 卡方门全拒时，严禁 commit 污染 solver_.getLastpose()");
  }
}

}  // namespace
int main(int argc, char ** argv)
{
  try {
    utils::logger()->set_level(spdlog::level::err);
    static_dual(); recovery(); reject_false_recovery(); timing(); emergency(); planning();
    selection_hysteresis(); rotating_recovery();
    outpost_p0_bug_guards();
    planner_nonfinite_recovery();
    ekf_ldlt_ill_conditioned_and_cold_start_denom();
    uv_analytic_corner_theta_jacobian_accuracy();
    ypda_outlier_0p6m_rejected_without_state_advance();
    check(argc == 2, "configuration argument required");
    const auto cfg = app_config::AppConfig::load(argv[1]);
    uv_recovery(cfg);
    calibrated_second_spinup_and_long_gap_recovery(cfg);
    uv_duplicate_slot_dedup(cfg);
    tracker_mislabel_tolerance(cfg);
    tracker_double_buffer_smooth_switch(cfg);
    tracker_vehicle_temp_lost_blocks_outpost_standby_takeover(cfg);
    roi_hint_negative_k3_foldback_guard(cfg);
    single_armor_brisk_reversal_and_no_false_uv_promotion(cfg);
    uv_cold_start_smooth_and_convergent(cfg);
    tracker_ypda_gate_rejection_recovers_without_zombie_lock(cfg);
    single_plate_cold_start_no_phantom_switch_and_pitch_guard(cfg);
    uv_consecutive_reject_degrades_and_candidate_isolated(cfg);
    uv_corner_source_neuralnet_and_border_weighting(cfg);
    tracker_dual_init_spatial_isolation_bounds_color_and_time(cfg);
    std::cout << "Model switch regression scenarios passed\n";
    return 0;
  } catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
