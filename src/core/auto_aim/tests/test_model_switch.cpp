#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "planner.hpp"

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
void selection_hysteresis()
{
  auto config = planner_config();
  plan::Planner planner(config);
  Fixture f;
  f.target.dual_model_enabled = false;
  auto sample = [&](double angle, double omega = 0.0) {
    f.step({}, 0.02);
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
}  // namespace
int main(int argc, char ** argv)
{
  try {
    utils::logger()->set_level(spdlog::level::err);
    static_dual(); recovery(); reject_false_recovery(); timing(); emergency(); planning();
    selection_hysteresis(); rotating_recovery();
    check(argc == 2, "configuration argument required");
    uv_recovery(app_config::AppConfig::load(argv[1]));
    std::cout << "Model switch regression scenarios passed\n";
    return 0;
  } catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
