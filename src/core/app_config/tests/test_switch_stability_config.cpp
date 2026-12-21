#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <unistd.h>

#include "app_config/app_config.hpp"
#include "app_config/validator.hpp"

namespace
{
void check(bool ok, const char * message)
{
  if (!ok) throw std::runtime_error(message);
}
}
int main(int argc, char ** argv)
{
  const auto path = std::filesystem::temp_directory_path() /
    ("switch_config_" + std::to_string(::getpid()) + ".yaml");
  try {
    check(argc == 2, "configuration argument required");
    const auto legacy = app_config::AppConfig::load(argv[1]);
    check(legacy.tracker.model_switch_debounce_time == 0.0 &&
          legacy.tracker.model_switch_cooldown_time == 0.0 &&
          legacy.tracker.single_observation_time == 0.0 && legacy.tracker.switch_blend_time == 0.0,
          "missing seconds preserve legacy timing");
    auto root = app_config::load_merged_yaml(argv[1]);
    root["Tracker"]["single_observation_time"] = 0.9;
    root["Tracker"]["model_switch_debounce_time"] = 0.23;
    root["Tracker"]["model_switch_cooldown_time"] = 0.45;
    root["Tracker"]["switch_blend_time"] = 0.14;
    root["Tracker"]["switch_max_z_jump"] = 0.08;
    root["Tracker"]["switch_max_aim_jump"] = 0.03;
    root["Planner"]["plate_switch_margin"] = 0.04;
    root["Planner"]["plate_switch_hold_time"] = 0.2;
    root["Planner"]["max_fire_aim_jump"] = 0.03;
    { std::ofstream out(path); out << root; }
    const auto loaded = app_config::AppConfig::load(path.string());
    check(loaded.tracker.single_observation_time == 0.9 &&
          loaded.tracker.model_switch_debounce_time == 0.23 &&
          loaded.tracker.model_switch_cooldown_time == 0.45 && loaded.tracker.switch_blend_time == 0.14 &&
          loaded.tracker.switch_max_z_jump == 0.08 && loaded.tracker.switch_max_aim_jump == 0.03 &&
          loaded.planner.plate_switch_margin == 0.04 && loaded.planner.plate_switch_hold_time == 0.2 &&
          loaded.planner.max_fire_aim_jump == 0.03, "all stability options are loaded");
    check(app_config::validate_collect_errors(loaded, root).empty(), "valid overrides accepted");
    for (auto member : {&app_config::TrackerConfig::single_observation_time,
                        &app_config::TrackerConfig::model_switch_debounce_time,
                        &app_config::TrackerConfig::model_switch_cooldown_time,
                        &app_config::TrackerConfig::switch_blend_time,
                        &app_config::TrackerConfig::switch_max_z_jump,
                        &app_config::TrackerConfig::switch_max_aim_jump}) {
      for (double bad : {-0.1, std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity()}) {
        auto cfg = loaded;
        cfg.tracker.*member = bad;
        check(!app_config::validate_collect_errors(cfg, root).empty(), "invalid tracker option rejected");
      }
    }
    for (auto member : {&app_config::PlannerConfig::plate_switch_margin,
                        &app_config::PlannerConfig::plate_switch_hold_time,
                        &app_config::PlannerConfig::max_fire_aim_jump}) {
      for (double bad : {-0.1, std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity()}) {
        auto cfg = loaded;
        cfg.planner.*member = bad;
        check(!app_config::validate_collect_errors(cfg, root).empty(), "invalid planner option rejected");
      }
    }
    std::filesystem::remove(path);
    std::cout << "Switch stability configuration checks passed\n";
    return 0;
  } catch (const std::exception & e) {
    std::filesystem::remove(path);
    std::cerr << e.what() << '\n';
    return 1;
  }
}
