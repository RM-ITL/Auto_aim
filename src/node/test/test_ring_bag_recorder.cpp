#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <rosbag2_cpp/reader.hpp>
#include <rosbag2_storage/storage_options.hpp>

#include "debug_stream.hpp"
#include "ring_bag_recorder.hpp"

namespace
{
namespace fs = std::filesystem;

void check(bool cond, const std::string & msg)
{
  if (!cond) {
    throw std::runtime_error("Check failed: " + msg);
  }
}

void verify_bag_contents(const std::string & bag_uri, size_t min_expected_pairs)
{
  check(fs::exists(fs::path(bag_uri) / "metadata.yaml"), "metadata.yaml must exist in " + bag_uri);

  rosbag2_cpp::Reader reader;
  rosbag2_storage::StorageOptions opts;
  opts.uri = bag_uri;
  opts.storage_id = "sqlite3";
  reader.open(opts);

  const auto topics = reader.get_all_topics_and_types();
  bool has_img = false, has_imu = false, has_dbg = false, has_tgt = false;
  for (const auto & t : topics) {
    check(t.serialization_format == "cdr", "topic " + t.name + " must use cdr serialization");
    if (t.name == "/image_raw") has_img = true;
    if (t.name == "/imu/quaternion") has_imu = true;
    if (t.name == "/debug") has_dbg = true;
    if (t.name == "/target") has_tgt = true;
  }
  check(has_img && has_imu && has_dbg && has_tgt, "all 4 required topics must be registered");

  size_t img_cnt = 0;
  size_t imu_cnt = 0;
  size_t dbg_cnt = 0;
  size_t tgt_cnt = 0;
  int64_t prev_ts = 0;
  int64_t last_img_ts = -1;
  while (reader.has_next()) {
    const auto msg = reader.read_next();
    check(msg->time_stamp > prev_ts, "bag timestamps must be strictly increasing (zero same-ns collisions)");
    prev_ts = msg->time_stamp;
    if (msg->topic_name == "/image_raw") {
      ++img_cnt;
      check(last_img_ts == -1, "cannot see two /image_raw messages without intervening /imu/quaternion");
      last_img_ts = msg->time_stamp;
    } else if (msg->topic_name == "/imu/quaternion") {
      ++imu_cnt;
      check(last_img_ts >= 0 && msg->time_stamp == last_img_ts + 1,
            "every /imu/quaternion must follow /image_raw at exact +1ns for 1:1 replay_node pairing");
      last_img_ts = -1;
    } else if (msg->topic_name == "/debug") {
      ++dbg_cnt;
    } else if (msg->topic_name == "/target") {
      ++tgt_cnt;
    }
  }
  check(last_img_ts == -1, "final /image_raw must have matching /imu/quaternion");
  check(img_cnt == imu_cnt, "/image_raw and /imu/quaternion counts must match 1:1");
  check(img_cnt >= min_expected_pairs, "expected at least pre-buffer + live frames written");
  check(dbg_cnt >= 1 && tgt_cnt >= 1, "expected /debug and /target messages recorded");
}

}  // namespace

int main()
{
  try {
    const fs::path tmp = fs::temp_directory_path() / "itl_ring_bag_recorder_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);

    struct Cleanup
    {
      fs::path dir;
      ~Cleanup()
      {
        std::error_code e;
        fs::remove_all(dir, e);
      }
    } cleanup{tmp};

    // 1) Disabled mode: zero dirs created, zero crash
    {
      Application::RingBagConfig off_cfg;
      off_cfg.enabled = false;
      off_cfg.output_dir = (tmp / "should_not_exist").string();
      Application::RingBagRecorder off(off_cfg);
      check(!off.enabled(), "disabled recorder reports enabled()==false");
      cv::Mat frame(64, 64, CV_8UC3, cv::Scalar(10, 20, 30));
      off.push_frame(frame, std::chrono::steady_clock::now(), Eigen::Quaterniond::Identity(), true);
      check(!fs::exists(off_cfg.output_dir), "disabled recorder must not create output_dir");
    }

    // 2) Active mode: pre-buffer + engage + debug/target + post-hold seal + same-second 2nd bag
    std::vector<std::string> bag_dirs;
    {
      Application::RingBagConfig cfg;
      cfg.enabled = true;
      cfg.output_dir = (tmp / "bags").string();
      cfg.pre_buffer_sec = 1.0;
      cfg.post_hold_sec = 0.5;
      cfg.max_pre_buffer_mb = 32.0;
      cfg.min_free_disk_gb = 0.05;
      cfg.fps = 100.0;

      Application::RingBagRecorder rec(cfg);
      check(rec.enabled(), "enabled recorder must start cleanly");

      const auto t0 = std::chrono::steady_clock::now();
      cv::Mat img_bgr(64, 96, CV_8UC3, cv::Scalar(20, 80, 200));
      cv::Mat img_gray(64, 96, CV_8UC1, cv::Scalar(128));
      autoaim_msgs::msg::Debug dbg{};
      dbg.enable_control = true;
      dbg.fire = true;
      autoaim_msgs::msg::Target tgt{};
      tgt.x = 3.0f;

      // Bag #1: 3 帧 pre-buffer (idle) -> 2 帧 engaged -> 持续 0.6s idle 触发 post_hold 封包
      for (int i = 0; i < 3; ++i) {
        rec.push_frame(
          img_bgr, t0 + std::chrono::milliseconds(50 * i), Eigen::Quaterniond::Identity(), false);
      }
      rec.push_debug(dbg);
      rec.push_target(tgt);
      for (int i = 3; i < 5; ++i) {
        rec.push_frame(
          img_gray, t0 + std::chrono::milliseconds(50 * i), Eigen::Quaterniond::Identity(), true);
      }
      // 超过 post_hold_sec (0.5s) 的脱敌帧触发封包
      rec.push_frame(
        img_bgr, t0 + std::chrono::milliseconds(900), Eigen::Quaterniond::Identity(), false);

      // 轮询等待第 1 包完成封包（最长 3 s，替代固定 sleep 防高负载抖动）
      Application::RingBagStatus st1{};
      for (int wait_i = 0; wait_i < 150; ++wait_i) {
        st1 = rec.status();
        if (st1.total_bags == 1 && !st1.recording) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
      check(st1.total_bags == 1 && !st1.recording, "Bag #1 must open, flush, and seal after post_hold");
      bag_dirs.push_back(st1.last_bag_path);

      // 同 1 秒内触发 Bag #2 + 200 条高频遥测洪峰 + 滞后曝光戳帧，验证不挤掉相机帧且零同戳碰撞
      for (int k = 0; k < 200; ++k) {
        rec.push_debug(dbg);
        rec.push_target(tgt);
      }
      // 模拟真实相机曝光戳比当前 steady_clock::now() 滞后 20ms 且连续 4 帧与 400 条遥测交错到达
      const auto bag2_now = std::chrono::steady_clock::now();
      for (int f = 0; f < 4; ++f) {
        rec.push_frame(
          img_bgr, bag2_now - std::chrono::milliseconds(20) + std::chrono::milliseconds(15 * f),
          Eigen::Quaterniond::Identity(), true);
      }
      // 等待后台线程完成 Bag #2 开包并写入全部 4 帧，再优雅停机封包
      Application::RingBagStatus st2_mid{};
      for (int wait_i = 0; wait_i < 150; ++wait_i) {
        st2_mid = rec.status();
        if (st2_mid.total_bags == 2 && st2_mid.frames_written >= 10) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
      rec.stop_and_join();

      const auto st2 = rec.status();
      check(st2.total_bags == 2 && !st2.recording, "Bag #2 must open without collision and seal on stop");
      check(st2.last_bag_path != bag_dirs[0], "Bag #2 path must be distinct from Bag #1");
      bag_dirs.push_back(st2.last_bag_path);
    }

    verify_bag_contents(bag_dirs[0], 5);  // 3 pre + 2 engaged (+1 post)
    verify_bag_contents(bag_dirs[1], 4);  // 4 engaged frames intact despite 400 telemetry events

    // 3) Rising-edge trigger inside throttle window must bypass fps throttle, while steady engaged stays throttled
    {
      Application::RingBagConfig edge_cfg;
      edge_cfg.enabled = true;
      edge_cfg.output_dir = (tmp / "bags_edge").string();
      edge_cfg.pre_buffer_sec = 1.0;
      edge_cfg.post_hold_sec = 0.5;
      edge_cfg.max_pre_buffer_mb = 32.0;
      edge_cfg.min_free_disk_gb = 0.05;
      edge_cfg.fps = 10.0;  // 100 ms throttle interval

      Application::RingBagRecorder edge_rec(edge_cfg);
      const auto te0 = std::chrono::steady_clock::now();
      cv::Mat frame(64, 96, CV_8UC3, cv::Scalar(10, 20, 30));
      // idle 帧入队后仅 8 ms（远小于 100 ms 节流期）出现首帧 engaged=true，必须立即放行触发开包
      edge_rec.push_frame(frame, te0, Eigen::Quaterniond::Identity(), false);
      edge_rec.push_frame(frame, te0 + std::chrono::milliseconds(8), Eigen::Quaterniond::Identity(), true);
      // 紧接着的持续 engaged=true（+16 ms）应受 10 Hz 节流拦截，杜绝风暴
      edge_rec.push_frame(frame, te0 + std::chrono::milliseconds(16), Eigen::Quaterniond::Identity(), true);
      Application::RingBagStatus st_edge{};
      for (int i = 0; i < 100; ++i) {
        st_edge = edge_rec.status();
        if (st_edge.total_bags == 1 && st_edge.frames_written == 2) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
      edge_rec.stop_and_join();
      const auto st_final = edge_rec.status();
      check(st_final.total_bags == 1, "rising-edge engaged frame inside throttle window must open bag");
      check(st_final.frames_written == 2, "only idle + rising-edge frame should be written; steady engaged must remain throttled");
    }

    // 4) DebugStreamPublisher RSS helper sanity check
    check(Application::DebugStreamPublisher::read_process_rss_mb() > 0.1, "RSS MB must be positive");

    std::cout << "[PASS] test_ring_bag_recorder passed\n";
    return 0;
  } catch (const std::exception & e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
