#ifndef PIPELINE__RING_BAG_RECORDER_HPP_
#define PIPELINE__RING_BAG_RECORDER_HPP_

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include <Eigen/Geometry>
#include <opencv2/core.hpp>

#include "autoaim_msgs/msg/debug.hpp"
#include "autoaim_msgs/msg/target.hpp"

namespace rosbag2_cpp
{
class Writer;
}

namespace Application
{

struct RingBagConfig
{
  bool enabled = false;
  std::string output_dir = "bags/ring";
  double pre_buffer_sec = 3.0;
  double post_hold_sec = 3.0;
  double max_pre_buffer_mb = 256.0;
  double min_free_disk_gb = 2.0;
  double fps = 30.0;
  std::string frame_id = "camera_optical_frame";
};

struct RingBagStatus
{
  bool enabled = false;
  bool recording = false;
  uint64_t total_bags = 0;
  uint64_t frames_written = 0;
  uint64_t dropped_events = 0;
  double free_disk_gb = -1.0;
  std::string last_bag_path;
};

// 内置接敌环形预缓冲自动落盘器（直写 ROS 2 Humble sqlite3 .db3，零外部 ros2 bag 进程依赖）：
// - 严格 1:1 兼容 test_pipeline/replay_node（/image_raw bgr8 + /imu/quaternion wxyz，
//   同一 steady_clock 纳秒域且 imu_ts = img_ts + 1 保证 SQLite 顺序先图后 IMU）；
// - 同步记录 /debug 与 /target（serialization_format="cdr"），供 measure_comm_latency.py --bag 直接体检；
// - 预缓冲受 pre_buffer_sec 与 max_pre_buffer_mb 双界限约束，防车机内存爆涨；
// - 开包前与写入中校验 min_free_disk_gb，防写满车机 SSD；
// - 所有序列化与 SQLite I/O 隔离于唯一后台写盘线程，主线程 O(1) 投递绝不阻塞；
// - 停机拆为非阻塞 request_stop() 与 join 阶段的 stop_and_join()，防优雅关包阻塞可视化线程。
class RingBagRecorder
{
public:
  explicit RingBagRecorder(const RingBagConfig & config);
  ~RingBagRecorder();

  RingBagRecorder(const RingBagRecorder &) = delete;
  RingBagRecorder & operator=(const RingBagRecorder &) = delete;

  bool enabled() const { return config_.enabled; }

  // 检测主线程调用（按 fps 节流 + 非阻塞入队）
  void push_frame(
    const cv::Mat & raw_bgr_or_gray,
    std::chrono::steady_clock::time_point stamp,
    const Eigen::Quaterniond & orientation,
    bool engaged);

  // 100 Hz 规划线程调用（非阻塞入队，与 push_frame 共享 steady_clock 纳秒时钟域）
  void push_debug(const autoaim_msgs::msg::Debug & msg);
  void push_target(const autoaim_msgs::msg::Target & msg);

  // 非阻塞置停机标志并唤醒后台线程（可从信号或可视化线程调用）
  void request_stop();
  // 阻塞等待后台写盘线程完整刷盘、封包关闭并退出（须在 rclcpp::shutdown() 前调用）
  void stop_and_join();

  RingBagStatus status() const;

private:
  enum class EventKind
  {
    Frame,
    Debug,
    Target,
  };

  struct Event
  {
    EventKind kind{EventKind::Frame};
    int64_t ts_ns{0};
    cv::Mat bgr_image;
    Eigen::Quaterniond orientation{Eigen::Quaterniond::Identity()};
    bool engaged{false};
    autoaim_msgs::msg::Debug debug_msg{};
    autoaim_msgs::msg::Target target_msg{};
    size_t approx_bytes{0};
  };

  void writer_loop();
  void handle_event(Event && ev);
  void trim_pre_buffer(int64_t now_ts_ns);
  bool open_new_bag();
  void close_active_bag();
  void write_event_to_bag(const Event & ev);
  double query_free_disk_gb() const;

  RingBagConfig config_;

  mutable std::mutex queue_mutex_;
  std::condition_variable queue_cv_;
  // 独立分队列：Frame 与高频遥测 (Debug/Target) 隔离配额，绝不允许 200 Hz 遥测挤掉相机关键帧
  std::deque<Event> frame_queue_;
  std::deque<Event> telemetry_queue_;
  bool stop_requested_{false};
  std::thread writer_thread_;

  // 主线程抽帧节流（仅 push_frame 侧用）
  std::mutex throttle_mutex_;
  bool has_pushed_frame_{false};
  bool prev_engaged_seen_{false};
  std::chrono::steady_clock::time_point last_pushed_frame_{};

  // 仅后台写盘线程独占访问的状态
  std::deque<Event> pre_buffer_;
  size_t pre_buffer_bytes_{0};
  std::unique_ptr<rosbag2_cpp::Writer> writer_;
  bool recording_{false};
  int64_t last_engaged_ts_ns_{0};
  int64_t last_written_ts_ns_{0};
  int64_t next_open_retry_ts_ns_{0};
  uint64_t events_since_space_check_{0};
  uint64_t bag_seq_{0};

  // 对外可读状态
  mutable std::mutex status_mutex_;
  std::atomic<bool> status_recording_{false};
  std::atomic<uint64_t> total_bags_{0};
  std::atomic<uint64_t> frames_written_{0};
  std::atomic<uint64_t> dropped_events_{0};
  std::atomic<double> free_disk_gb_{-1.0};
  std::string last_bag_path_;
};

}  // namespace Application

#endif  // PIPELINE__RING_BAG_RECORDER_HPP_
