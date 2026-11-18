#ifndef SIM_BRIDGE__SIM_FEEDBACK_HPP
#define SIM_BRIDGE__SIM_FEEDBACK_HPP

#include <list>
#include <optional>
#include <string>

#include "app_config/app_config.hpp"
#include "armor.hpp"
#include "planner.hpp"
#include "sim_client.hpp"
#include "solver_node.hpp"
#include "tracker.hpp"

namespace sim
{
// Diagnostic-only solver: never use the tracker-owned solver here. Keep the original
// detections (before enemy filtering), and the target at the observation time.
Json make_feedback(
  const std::list<armor_auto_aim::Armor> & detections, solver::Solver & debug_solver,
  double timestamp, const std::optional<tracker::TargetVariant> & target,
  const std::string & tracker_state, const app_config::TrackerConfig & config,
  const plan::Plan & plan, bool control, bool fire, bool allow_fire, bool use_enemy_color);
}  // namespace sim

#endif  // SIM_BRIDGE__SIM_FEEDBACK_HPP
