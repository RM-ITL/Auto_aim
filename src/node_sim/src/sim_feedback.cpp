#include "sim_feedback.hpp"

#include <cmath>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

namespace sim
{
namespace
{
constexpr std::size_t kMaxDebugArmors = 32;

Json number(double value) { return std::isfinite(value) ? Json(value) : Json(nullptr); }

template <typename Derived>
Json vector(const Eigen::MatrixBase<Derived> & value)
{
  if (!value.allFinite()) return nullptr;
  auto out = Json::array();
  for (Eigen::Index i = 0; i < value.size(); ++i) out.push_back(value[i]);
  return out;
}

Json corners(const std::vector<cv::Point2f> & points)
{
  if (points.size() != 4) return Json::array();
  auto out = Json::array();
  for (const auto & p : points) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) return Json::array();
    out.push_back({p.x, p.y});
  }
  return out;
}

Json reproject(
  solver::Solver & solver, const Eigen::Vector4d & xyza, armor_auto_aim::ArmorType type,
  armor_auto_aim::ArmorName name)
{
  if (!xyza.allFinite()) return Json::array();
  const auto camera_xyz = solver.getCoordConverter()->transform(
    xyza.head<3>(), solver::CoordinateFrame::WORLD, solver::CoordinateFrame::CAMERA);
  if (!camera_xyz.allFinite() || camera_xyz.z() < 0.1) return Json::array();
  return corners(solver.getYawOptimizer()->reproject_armor_out(xyza.head<3>(), xyza[3], type, name));
}

std::string color_name(armor_auto_aim::Color color)
{
  const auto index = static_cast<std::size_t>(color);
  return index < armor_auto_aim::COLORS.size() ? armor_auto_aim::COLORS[index] : "unknown";
}
}  // namespace

Json make_feedback(
  const std::list<armor_auto_aim::Armor> & detections, solver::Solver & debug_solver,
  double timestamp, const std::optional<tracker::TargetVariant> & target,
  const std::string & tracker_state, const app_config::TrackerConfig & config,
  const plan::Plan & plan, bool control, bool fire, bool allow_fire, bool use_enemy_color)
{
  Json out = {
    {"armors", Json::array()}, {"armors_total", detections.size()},
    {"armors_truncated", detections.size() > kMaxDebugArmors},
    {"predicted_armors", Json::array()},
    {"tracker", {{"state", tracker_state}, {"target", target.has_value()},
                 {"dual_model_enabled", config.dual_model_enabled},
                 {"single_plate_debug", config.single_plate_debug}, {"active_model", "none"},
                 {"single_plate_mode", false}, {"last_id", -1}}},
    {"plan", {{"control", control}, {"fire", control && fire}, {"allow_fire", allow_fire},
              {"fire_requested", plan.fire}, {"aim_index", plan.aim_plate_index},
              {"yaw", number(plan.yaw)}, {"pitch", number(plan.pitch)},
              {"target_yaw", number(plan.target_yaw)}, {"target_pitch", number(plan.target_pitch)},
              {"yaw_vel", number(plan.yaw_vel)}, {"pitch_vel", number(plan.pitch_vel)},
              {"yaw_acc", number(plan.yaw_acc)}, {"pitch_acc", number(plan.pitch_acc)}}}};

  for (const auto & armor : detections) {
    if (out["armors"].size() >= kMaxDebugArmors) break;
    Json entry = {
      {"name", armor.getNameString()}, {"id", static_cast<int>(armor.name)},
      {"type", armor.type == armor_auto_aim::ArmorType::big ? "big" : "small"},
      {"color", color_name(armor.color)}, {"confidence", number(armor.confidence)},
      {"corners", corners(armor.points)}, {"center", {number(armor.center.x), number(armor.center.y)}},
      {"enemy", !use_enemy_color || color_name(armor.color) == config.enemy_color},
      {"pnp", {{"success", false}}}};
    if (!entry["corners"].empty()) {
      const auto pose = debug_solver.processArmor(armor, timestamp);
      const auto pnp = debug_solver.getLastPnPResult();
      const bool valid = pnp.success && pose.world_position.allFinite() &&
                         std::isfinite(pose.world_orientation.yaw);
      entry["pnp"]["success"] = valid;
      if (valid) {
        Eigen::Vector4d xyza;
        xyza << pose.world_position, pose.world_orientation.yaw;
        entry["pnp"]["xyz"] = vector(pose.world_position);
        entry["pnp"]["yaw"] = number(pose.world_orientation.yaw);
        entry["pnp"]["distance"] = number(pose.world_position.norm());
        entry["pnp"]["reprojection_error"] = number(pnp.reprojection_error);
        entry["pnp"]["corners"] = reproject(debug_solver, xyza, armor.type, armor.name);
      }
    }
    out["armors"].push_back(std::move(entry));
  }

  if (!target) return out;
  std::visit(
    [&](const auto & t) {
      auto & info = out["tracker"];
      const auto x = t.ekf_x();
      info["name"] = armor_auto_aim::armor_name_to_string(t.name);
      info["last_id"] = t.last_id;
      info["x"] = vector(x);
      if (x.size() == 11) {
        info["center"] = {number(x[0]), number(x[2]), number(x[4])};
        info["velocity"] = {number(x[1]), number(x[3]), number(x[5])};
        info["yaw"] = number(x[6]);
        info["omega"] = number(x[7]);
        info["geometry"] = {{"r", number(x[8])}, {"l", number(x[9])}, {"h", number(x[10])}};
      }
      bool single_model = false;
      if constexpr (std::is_same_v<std::decay_t<decltype(t)>, predict::Target>) {
        single_model = t.active_model() == predict::TrackingModelType::SingleArmor;
        info["active_model"] = single_model ? "SingleArmor" : "Vehicle11D";
        info["single_plate_mode"] = t.single_plate_mode;
        info["confidence"] = number(t.active_model_confidence());
        info["healthy"] = t.active_model_healthy();
        info["nis_fail_rate"] = number(t.active_nis_failure_rate());
        const auto d = t.diag();
        info["switch_count"] = d.model_switch_count;
        info["switch_reason"] = d.last_switch_reason;
        info["time_since_other_class"] = number(d.time_since_other_class);
        info["recovering_vehicle"] = d.recovering_vehicle;
        info["recovery_good_frames"] = d.recovery_good_frames;
        info["valid_slot_count"] = d.valid_slot_count;
        info["transitioning"] = t.transitioning();
        info["switch_timing"] = {{"single_observation_time", config.single_observation_time},
          {"debounce_time", config.model_switch_debounce_time},
          {"cooldown_time", config.model_switch_cooldown_time}, {"blend_time", config.switch_blend_time}};
        info["vehicle_geometry"] = {{"r", number(d.r)}, {"l", number(d.l)}, {"h", number(d.h)},
                                    {"P_h", number(d.P_h)}, {"P_r", number(d.P_r)}, {"P_l", number(d.P_l)}};
        info["single_armor"] = {
          {"initialized", d.armor_initialized}, {"healthy", d.armor_healthy},
          {"confidence", number(d.armor_confidence)}, {"nis_fail_rate", number(d.armor_nis_fail_rate)},
          {"yaw_rate", number(d.armor_yaw_rate)}, {"xyza", vector(d.armor_xyza)},
          {"prior_xyza", vector(d.armor_prior_xyza)}, {"obs_xyza", vector(d.armor_obs_xyza)},
          {"obs_valid", d.armor_obs_valid}, {"nis", vector(d.armor_last_nis)}};
      } else {
        info["active_model"] = "Outpost11D";
      }
      const auto plates = t.armor_xyza_list();
      for (std::size_t i = 0; i < plates.size(); ++i) {
        const int index = static_cast<int>(i);
        out["predicted_armors"].push_back(
          {{"index", index}, {"xyza", vector(plates[i])},
           {"corners", reproject(debug_solver, plates[i], t.armor_type, t.name)},
           {"observed", index == t.last_id}, {"aim", index == plan.aim_plate_index},
           {"synthetic", single_model && index != t.last_id}});
      }
    },
    *target);
  return out;
}
}  // namespace sim
