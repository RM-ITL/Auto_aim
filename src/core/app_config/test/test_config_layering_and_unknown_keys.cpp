#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "app_config/app_config.hpp"
#include "app_config/validator.hpp"

namespace
{
namespace fs = std::filesystem;

void check(bool cond, const std::string & msg)
{
  if (!cond) {
    throw std::runtime_error("Check failed: " + msg);
  }
}

fs::path find_config_dir()
{
  fs::path p = fs::current_path();
  for (int i = 0; i < 6; ++i) {
    if (fs::exists(p / "src" / "config" / "standard3.yaml")) {
      return p / "src" / "config";
    }
    if (fs::exists(p / ".." / ".." / "config" / "standard3.yaml")) {
      return fs::weakly_canonical(p / ".." / ".." / "config");
    }
    if (!p.has_parent_path() || p == p.parent_path()) break;
    p = p.parent_path();
  }
  throw std::runtime_error("Cannot locate src/config directory");
}

void write_file(const fs::path & path, const std::string & content)
{
  std::ofstream ofs(path);
  check(ofs.good(), "failed to open temp file for write: " + path.string());
  ofs << content;
}

void test_zero_unknown_keys_on_all_repo_configs(const fs::path & config_dir)
{
  const std::vector<std::string> files = {
    "base_common.yaml", "sentry.yaml", "standard3.yaml", "hero.yaml", "standard4.yaml",
    "uav.yaml", "sim.yaml", "config.yaml", "dart.yaml", "usb_camera.yaml",
  };
  for (const auto & name : files) {
    const fs::path p = config_dir / name;
    check(fs::exists(p), "expected repo config missing: " + p.string());
    const YAML::Node root = app_config::load_merged_yaml(p.string());
    const auto unknown = app_config::collect_unknown_keys(root);
    if (!unknown.empty()) {
      std::string joined;
      for (const auto & k : unknown) joined += k + ", ";
      throw std::runtime_error("Unexpected unknown keys in " + name + ": " + joined);
    }
  }
}

void test_unknown_key_detection_catches_typos()
{
  const YAML::Node node = YAML::Load(R"(
TopBogusKey: 123
Planner:
  yaw_offset: 0.0
  air_drag: 0.02
Tracker:
  use_uv_obs: true
Gimbal:
  com_port: /dev/ttyACM0
  baud_rate: 115200
  q_calib:
    w: 1.0
    x: 0.0
    y: 0.0
    z: 0.0
    extra_q: 9.0
)");
  const auto unknown = app_config::collect_unknown_keys(node);
  auto has = [&](const std::string & key) {
    return std::find(unknown.begin(), unknown.end(), key) != unknown.end();
  };
  check(unknown.size() == 5, "should report exactly 5 unknown keys");
  check(has("TopBogusKey"), "must catch TopBogusKey");
  check(has("Planner.air_drag"), "must catch Planner.air_drag typo");
  check(has("Tracker.use_uv_obs"), "must catch Tracker.use_uv_obs typo");
  check(has("Gimbal.baud_rate"), "must catch Gimbal.baud_rate typo");
  check(has("Gimbal.q_calib.extra_q"), "must catch Gimbal.q_calib.extra_q typo");
}

void test_extends_layering_diamond_and_errors(const fs::path & config_dir)
{
  const fs::path tmp = fs::temp_directory_path() / "itl_app_config_layering_test";
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp);

  struct Cleanup
  {
    fs::path dir;
    ~Cleanup()
    {
      std::error_code e;
      fs::remove_all(dir, e);
    }
  } cleanup{tmp};

  // 1) 菱形继承 + 从左到右优先级（祖先 base 仅合并一次，不得被 right 携带重复覆写 left 改动！）
  //    + Map 递归深合并 + Sequence 覆写 + 子层 Null 节保留父层
  write_file(tmp / "base.yaml", R"(
Tracker:
  enemy_color: red
Planner:
  yaw_offset: 1.0
  pitch_offset: 2.0
  Q_yaw: [1.0, 2.0]
EmptySection:
)");
  write_file(tmp / "left.yaml", R"(
extends: base.yaml
Tracker:
  enemy_color: blue
Planner:
  yaw_offset: 3.0
  fire_thresh: 0.005
)");
  write_file(tmp / "right.yaml", R"(
extends: base.yaml
Planner:
  yaw_offset: 4.0
  Q_yaw: [9.0, 0.0]
)");
  write_file(tmp / "child.yaml", R"(
extends:
  - left.yaml
  - right.yaml
Tracker:
Planner:
  pitch_offset: 5.5
)");

  const YAML::Node merged = app_config::load_merged_yaml((tmp / "child.yaml").string());
  check(!merged["extends"].IsDefined(), "merged node must strip extends meta key");
  check(
    merged["Tracker"]["enemy_color"].as<std::string>() == "blue",
    "diamond base must not clobber left override & child Null section must preserve parent");
  check(std::abs(merged["Planner"]["yaw_offset"].as<double>() - 4.0) < 1e-9, "right overrides left");
  check(std::abs(merged["Planner"]["pitch_offset"].as<double>() - 5.5) < 1e-9, "child overrides parent");
  check(std::abs(merged["Planner"]["fire_thresh"].as<double>() - 0.005) < 1e-9, "left sibling preserved");
  const auto q = merged["Planner"]["Q_yaw"].as<std::vector<double>>();
  check(q.size() == 2 && std::abs(q[0] - 9.0) < 1e-9 && std::abs(q[1]) < 1e-9, "sequence overridden");

  // 1b) 非 Map 根 YAML / 空路径 / 目录路径必须明确抛错
  write_file(tmp / "seq_root.yaml", "- 1\n- 2\n");
  bool caught_non_map = false;
  try { (void)app_config::load_merged_yaml((tmp / "seq_root.yaml").string()); }
  catch (const std::runtime_error &) { caught_non_map = true; }
  check(caught_non_map, "non-map YAML root must throw");

  write_file(tmp / "empty_ext.yaml", "extends: \"\"\n");
  bool caught_empty = false;
  try { (void)app_config::load_merged_yaml((tmp / "empty_ext.yaml").string()); }
  catch (const std::runtime_error &) { caught_empty = true; }
  check(caught_empty, "empty extends path must throw");

  write_file(tmp / "dir_ext.yaml", "extends: \".\"\n");
  bool caught_dir = false;
  try { (void)app_config::load_merged_yaml((tmp / "dir_ext.yaml").string()); }
  catch (const std::runtime_error &) { caught_dir = true; }
  check(caught_dir, "directory extends path must throw");

  // 1c) CalibParam profile 拼写错误拦截（如 uncalibratd）
  const YAML::Node calib_typo = YAML::Load(R"(
CalibParam:
  INTRI:
    Camera:
      - value:
          ptr_wrapper:
            data:
              profiles:
                6mm:
                  uncalibratd: true
)");
  const auto calib_unk = app_config::collect_unknown_keys(calib_typo);
  check(
    calib_unk.size() == 1 && calib_unk[0] == "CalibParam.profiles.6mm.uncalibratd",
    "must catch typo inside CalibParam profile");

  // 2) 循环继承必须抛错
  write_file(tmp / "cyc_a.yaml", "extends: cyc_b.yaml\n");
  write_file(tmp / "cyc_b.yaml", "extends: cyc_a.yaml\n");
  bool caught_cycle = false;
  try {
    (void)app_config::load_merged_yaml((tmp / "cyc_a.yaml").string());
  } catch (const std::runtime_error &) {
    caught_cycle = true;
  }
  check(caught_cycle, "circular extends must throw std::runtime_error");

  // 3) 缺失父文件必须抛错
  write_file(tmp / "missing_parent.yaml", "extends: does_not_exist_123.yaml\n");
  bool caught_missing = false;
  try {
    (void)app_config::load_merged_yaml((tmp / "missing_parent.yaml").string());
  } catch (const std::runtime_error &) {
    caught_missing = true;
  }
  check(caught_missing, "missing extends parent must throw std::runtime_error");

  // 4) 端到端 AppConfig::load() 继承真实 standard3.yaml 并覆写子字段
  const fs::path overlay = tmp / "std3_overlay.yaml";
  write_file(
    overlay,
    "extends: \"" + (config_dir / "standard3.yaml").string() + "\"\n"
    "Shooter:\n"
    "  full_shape_mode: true\n"
    "Planner:\n"
    "  yaw_offset: 1.25\n"
    "Gimbal:\n"
    "  protocol_mode: crc16\n"
    "  rx_silence_reconnect_sec: 3.5\n"
    "  tx_heartbeat_hz: 25.0\n");
  const auto cfg = app_config::AppConfig::load(overlay.string());
  check(cfg.shooter.full_shape_mode, "overlay Shooter.full_shape_mode=true applied");
  check(
    !app_config::AppConfig::load((config_dir / "standard3.yaml").string()).shooter.full_shape_mode,
    "standard3.yaml must inherit Shooter.full_shape_mode=false by default");
  check(
    !app_config::AppConfig::load((config_dir / "sim.yaml").string()).shooter.full_shape_mode,
    "sim.yaml must keep Shooter.full_shape_mode=false by default");
  check(std::abs(cfg.planner.yaw_offset - 1.25) < 1e-9, "overlay Planner.yaw_offset applied");
  check(cfg.gimbal.protocol_mode == "crc16", "overlay Gimbal.protocol_mode applied");
  check(std::abs(cfg.gimbal.rx_silence_reconnect_sec - 3.5) < 1e-9, "overlay rx_silence applied");
  check(std::abs(cfg.gimbal.tx_heartbeat_hz - 25.0) < 1e-9, "overlay tx_heartbeat_hz applied");

  // 5) Gimbal 新字段 validator 合法性校验
  const YAML::Node root = app_config::load_merged_yaml(overlay.string());
  auto bad_proto = cfg;
  bad_proto.gimbal.protocol_mode = "bogus";
  check(!app_config::validate_collect_errors(bad_proto, root).empty(), "invalid protocol_mode rejected");

  auto bad_silence = cfg;
  bad_silence.gimbal.rx_silence_reconnect_sec = -0.5;
  check(!app_config::validate_collect_errors(bad_silence, root).empty(), "negative silence rejected");

  auto bad_hb = cfg;
  bad_hb.gimbal.tx_heartbeat_hz = 500.0;
  check(!app_config::validate_collect_errors(bad_hb, root).empty(), "excessive heartbeat rejected");
}

}  // namespace

int main()
{
  try {
    const fs::path config_dir = find_config_dir();
    test_zero_unknown_keys_on_all_repo_configs(config_dir);
    test_unknown_key_detection_catches_typos();
    test_extends_layering_diamond_and_errors(config_dir);
    std::cout << "[PASS] test_config_layering_and_unknown_keys passed\n";
    return 0;
  } catch (const std::exception & e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
