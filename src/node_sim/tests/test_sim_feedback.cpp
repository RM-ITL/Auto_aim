#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>

#include <sys/stat.h>
#include <unistd.h>

#include "sim_feedback.hpp"

namespace
{
void check(bool ok, const char * message)
{
  if (!ok) throw std::runtime_error(message);
}

struct Mailbox
{
  std::string channel = "feedback_test_" + std::to_string(::getpid()) + "_" +
                        std::to_string(sim::Clock::now().time_since_epoch().count());
  std::filesystem::path path = "/dev/shm/rm_aim_sim_" + channel;

  Mailbox() { check(::mkdir(path.c_str(), 0700) == 0, "create isolated mailbox"); }
  ~Mailbox() { std::filesystem::remove_all(path); }

  void write(const char * name, const sim::Json & packet) const
  {
    const auto tmp = path / (std::string(name) + ".test.tmp");
    {
      std::ofstream file(tmp);
      file << packet.dump();
    }
    std::filesystem::rename(tmp, path / name);
  }

  sim::Json read(const char * name) const
  {
    std::ifstream file(path / name);
    return sim::Json::parse(file);
  }
};

sim::Json state()
{
  return {
    {"protocol", "rm_aim_sim/2"}, {"type", "state"}, {"publisher_id", "test-publisher"},
    {"session_id", "test-session"}, {"publication", 1}, {"sim_time", 2.0}, {"tick", 480},
    {"wall_unix_sec", std::chrono::duration<double>(
                        std::chrono::system_clock::now().time_since_epoch()).count()},
    {"paused", false}, {"appearance", {{"robot", "infantry_3"}, {"team", "blue"}}},
    {"ipc", {{"enabled", true}, {"last_seq", -1}}},
    {"gimbal", {{"origin", {0.0, 0.0, 0.65}}, {"quaternion_wxyz", {1.0, 0.0, 0.0, 0.0}}}},
    {"camera", {{"width", 1440}, {"height", 1080}, {"K", {1303.675, 0, 720, 0, 1303.675, 540, 0, 0, 1}},
                {"distortion", {0, 0, 0, 0, 0}}, {"R_camera2gimbal", {0, 0, 1, -1, 0, 0, 0, -1, 0}},
                {"t_camera2gimbal", {0.08, 0, 0.04}}, {"armors", sim::Json::array()}}}};
}

void test_mailbox()
{
  Mailbox mailbox;
  {
    sim::SimClient client(mailbox.channel);
    check(!client.send_feedback(sim::Json::object(), sim::Json::object()), "no feedback without state");
    auto observation = state();
    mailbox.write("state.json", observation);
    check(client.poll_state(), "read fresh state");
    check(client.context_generation() == 1, "first state starts context generation");
    check(!client.poll_state(), "duplicate state is not fresh publication");
    check(client.send_feedback(observation, {{"mode", "ideal"}}), "publish feedback");
    auto result = mailbox.read("detection.json");
    check(result["protocol"] == "rm_aim_sim/2" && result["type"] == "detection", "feedback envelope");
    check(result["session_id"] == observation["session_id"] && result["tick"] == 480, "observation metadata");
    check(!result["camera"].contains("armors") && !result.contains("truth"), "no truth disguised as detection");
    check(result["coordinate_frame"] == "gimbal_origin_rm_axes", "coordinate frame is explicit");
    check(client.send_feedback(observation, {{"mode", "image"}}), "second feedback");
    check(mailbox.read("detection.json")["seq"] == 1, "feedback sequence increases");
    auto invalid = observation;
    invalid["session_id"] = "old-session";
    check(!client.send_feedback(invalid, sim::Json::object()), "reject old session feedback");
    invalid = observation;
    invalid["camera"]["width"] = 640;
    check(!client.send_feedback(invalid, sim::Json::object()), "reject incompatible camera");
    invalid = observation;
    invalid["sim_time"] = 1.0;
    check(!client.send_feedback(invalid, sim::Json::object()), "reject old observation");
    observation["publication"] = 2;
    observation["session_id"] = "next-session";
    mailbox.write("state.json", observation);
    check(client.poll_state() && client.context_generation() == 2, "session transition increments generation");
    std::this_thread::sleep_for(std::chrono::milliseconds(210));
    check(!client.send_feedback(observation, sim::Json::object()), "reject stale connection");
  }
  check(!std::filesystem::exists(mailbox.path / "detection.json"), "exit clears visualization");
}

void test_pipeline(const app_config::AppConfig & config, bool enabled, bool forced)
{
  auto tc = config.tracker;
  tc.dual_model_enabled = enabled;
  tc.single_plate_debug = forced;
  solver::Solver solver(config.solver), debug_solver(config.solver);
  solver.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
  debug_solver.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
  tracker::Tracker tracker(tc, solver);
  plan::Planner planner(config.planner);
  armor_auto_aim::Armor armor;
  armor.name = armor_auto_aim::ArmorName::three;
  armor.type = armor_auto_aim::ArmorType::small;
  armor.color = armor_auto_aim::Color::blue;
  armor.confidence = 0.98F;
  armor.rank = armor_auto_aim::Armor::getRankFromName(armor.name);
  armor.is_valid = true;
  armor.center = cv::Point2f(720, 660);
  armor.points = solver.getYawOptimizer()->reproject_armor_out(
    Eigen::Vector3d(3.75, 0.0, -0.39), 0.0, armor.type, armor.name);
  std::optional<tracker::TargetVariant> target;
  const auto start = sim::Clock::now();
  for (int i = 0; i < 160; ++i) {
    std::list<armor_auto_aim::Armor> armors{armor};
    const auto targets = tracker.track(armors, start + std::chrono::milliseconds(10 * i), true);
    if (!targets.empty()) target = targets.front();
  }
  check(target.has_value() && tracker.state() == "tracking", "stationary pipeline tracks");
  const auto & normal = std::get<predict::Target>(*target);
  const bool single = normal.active_model() == predict::TrackingModelType::SingleArmor;
  check(single == (enabled || forced), "single-model switch and debug override reach the core");
  const auto p = planner.plan(*target, 23.0);
  check(p.control && std::isfinite(p.yaw) && std::isfinite(p.pitch), "planner accepts active model");
  if (single) check(p.aim_plate_index == normal.last_id, "single model aims only at the observed plate");
  const auto result = sim::make_feedback(
    {armor}, debug_solver, 1.6, target, tracker.state(), tc, p, true, false, false, true);
  check(result["armors"][0]["pnp"]["success"] == true, "independent diagnostic PnP succeeds");
  check(result["predicted_armors"].size() == 4, "four-slot compatibility output");
  check(result["tracker"]["active_model"] == (single ? "SingleArmor" : "Vehicle11D"), "actual model is reported");
  if (forced) {
    check(result["tracker"]["switch_count"].get<int>() == 1,
          "forced debug does not bounce through Vehicle11D on every observation");
  }
  check(result["tracker"].contains("single_armor"), "single-model shadow diagnostics are reported");
  check(result["tracker"].contains("recovering_vehicle") &&
        result["tracker"].contains("valid_slot_count") &&
        result["tracker"]["vehicle_geometry"].contains("P_l") &&
        result["tracker"]["switch_timing"].contains("debounce_time"),
        "recovery diagnostics and effective timing are reported");
  int synthetic = 0;
  for (const auto & plate : result["predicted_armors"]) {
    if (plate["synthetic"].get<bool>()) ++synthetic;
    check(plate["corners"].size() == 4, "predicted plate reprojects into the observation");
  }
  check(synthetic == (single ? 3 : 0), "synthetic plates are explicitly marked");
  check(result.dump().size() < 65536, "feedback fits the protocol limit");

  armor.confidence = std::numeric_limits<float>::quiet_NaN();
  armor.points[0].x = std::numeric_limits<float>::infinity();
  const auto invalid = sim::make_feedback(
    {armor}, debug_solver, 1.7, std::nullopt, "lost", tc, {}, false, false, false, true);
  check(invalid["armors"][0]["confidence"].is_null(), "non-finite scalar becomes null");
  check(invalid["armors"][0]["corners"].empty(), "invalid corners are omitted");
  check(invalid["predicted_armors"].empty() && !invalid["tracker"]["target"].get<bool>(), "lost clears old predictions");
}
}  // namespace

int main(int argc, char ** argv)
{
  try {
    check(argc == 2, "usage: test_sim_feedback <sim.yaml>");
    const auto config = app_config::AppConfig::load(argv[1]);
    check(config.tracker.dual_model_enabled && !config.tracker.single_plate_debug, "sim.yaml defaults to adaptive single mode");
    test_mailbox();
    test_pipeline(config, true, false);
    test_pipeline(config, false, false);
    test_pipeline(config, false, true);
    std::cout << "PASS sim feedback: configuration, model switches, planning, JSON and lifecycle\n";
    return 0;
  } catch (const std::exception & e) {
    std::cerr << "FAIL sim feedback: " << e.what() << '\n';
    return 1;
  }
}
