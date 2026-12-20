#include "ring_bag_recorder.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <sstream>

#include <opencv2/imgproc.hpp>
#include <rclcpp/time.hpp>
#include <rosbag2_cpp/converter_options.hpp>
#include <rosbag2_cpp/writer.hpp>
#include <rosbag2_storage/storage_options.hpp>
#include <rosbag2_storage/topic_metadata.hpp>
#include <sensor_msgs/msg/image.hpp>

#include "autoaim_msgs/msg/orienta.hpp"
#include "logger.hpp"

namespace Application
{
namespace
{
constexpr size_t kMaxFrameQueueSize = 64;
constexpr size_t kMaxTelemetryQueueSize = 1024;
constexpr int64_t kOpenRetryCooldownNs = 5LL * 1000000000LL;

int64_t steady_ns(std::chrono::steady_clock::time_point tp)
{
  return std::chrono::duration_cast<std::chrono::nanoseconds>(tp.time_since_epoch()).count();
}

cv::Mat normalize_to_bgr8(const cv::Mat & src)
{
  if (src.empty()) return {};
  cv::Mat u8;
  if (src.depth() == CV_8U) {
    u8 = src;
  } else {
    src.convertTo(u8, CV_8U);
  }
  cv::Mat out;
  if (u8.channels() == 3) {
    out = u8.clone();
  } else if (u8.channels() == 1) {
    cv::cvtColor(u8, out, cv::COLOR_GRAY2BGR);
  } else if (u8.channels() == 4) {
    cv::cvtColor(u8, out, cv::COLOR_BGRA2BGR);
  } else {
    return {};
  }
  if (!out.isContinuous()) out = out.clone();
  return out;
}

std::string format_wall_timestamp()
{
  const auto now = std::chrono::system_clock::now();
  const std::time_t tt = std::chrono::system_clock::to_time_t(now);
  std::tm tm_buf{};
  ::localtime_r(&tt, &tm_buf);
  std::ostringstream oss;
  oss << std::put_time(&tm_buf, "%Y%m%d_%H%M%S");
  return oss.str();
}
}  // namespace

RingBagRecorder::RingBagRecorder(const RingBagConfig & config) : config_(config)
{
  config_.pre_buffer_sec =
    std::isfinite(config_.pre_buffer_sec) ? std::clamp(config_.pre_buffer_sec, 0.5, 15.0) : 3.0;
  config_.post_hold_sec =
    std::isfinite(config_.post_hold_sec) ? std::clamp(config_.post_hold_sec, 0.5, 15.0) : 3.0;
  config_.max_pre_buffer_mb =
    std::isfinite(config_.max_pre_buffer_mb) ? std::clamp(config_.max_pre_buffer_mb, 8.0, 2048.0) : 256.0;
  config_.min_free_disk_gb =
    std::isfinite(config_.min_free_disk_gb) ? std::clamp(config_.min_free_disk_gb, 0.05, 100.0) : 2.0;
  config_.fps = std::isfinite(config_.fps) ? std::clamp(config_.fps, 1.0, 120.0) : 30.0;
  if (config_.output_dir.empty()) config_.output_dir = "bags/ring";
  if (config_.frame_id.empty()) config_.frame_id = "camera_optical_frame";

  if (!config_.enabled) return;

  std::error_code ec;
  std::filesystem::create_directories(config_.output_dir, ec);
  if (ec) {
    utils::logger()->error(
      "[RingBag] Failed to create output_dir '{}': {} (disabling RingBagRecorder)",
      config_.output_dir, ec.message());
    config_.enabled = false;
    return;
  }

  free_disk_gb_.store(query_free_disk_gb(), std::memory_order_relaxed);
  writer_thread_ = std::thread(&RingBagRecorder::writer_loop, this);
  utils::logger()->info(
    "[RingBag] Enabled: dir='{}' pre={:.1f}s post={:.1f}s max_ram={:.0f}MB min_disk={:.2f}GB fps={:.1f}",
    config_.output_dir, config_.pre_buffer_sec, config_.post_hold_sec,
    config_.max_pre_buffer_mb, config_.min_free_disk_gb, config_.fps);
}

RingBagRecorder::~RingBagRecorder()
{
  stop_and_join();
}

void RingBagRecorder::request_stop()
{
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    stop_requested_ = true;
  }
  queue_cv_.notify_all();
}

void RingBagRecorder::stop_and_join()
{
  request_stop();
  if (writer_thread_.joinable()) {
    writer_thread_.join();
  }
}

void RingBagRecorder::push_frame(
  const cv::Mat & raw_bgr_or_gray,
  std::chrono::steady_clock::time_point stamp,
  const Eigen::Quaterniond & orientation,
  bool engaged)
{
  if (!config_.enabled || raw_bgr_or_gray.empty()) return;

  // 先检查停机与独立帧队列容量，避免队列满时在检测主线程白做 4 MB 整帧深拷贝
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (stop_requested_) return;
    if (frame_queue_.size() >= kMaxFrameQueueSize) {
      dropped_events_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
  }

  {
    std::lock_guard<std::mutex> lock(throttle_mutex_);
    // 仅对 engaged 的 false->true 上升沿单帧放行（绕过 30Hz 节流防首帧接敌触发延迟/短接敌漏开包）；
    // 持续 engaged 帧仍严格受 fps 节流保护，杜绝低磁盘冷却期 120fps 整帧拷贝风暴。
    const bool engage_rising_edge = engaged && !prev_engaged_seen_;
    prev_engaged_seen_ = engaged;
    if (has_pushed_frame_ && !engage_rising_edge) {
      const double elapsed = std::chrono::duration<double>(stamp - last_pushed_frame_).count();
      if (elapsed >= 0.0 && elapsed < (1.0 / config_.fps)) {
        return;
      }
    }
    has_pushed_frame_ = true;
    last_pushed_frame_ = stamp;
  }

  cv::Mat bgr = normalize_to_bgr8(raw_bgr_or_gray);
  if (bgr.empty()) return;

  Event ev;
  ev.kind = EventKind::Frame;
  ev.ts_ns = steady_ns(stamp);
  ev.bgr_image = std::move(bgr);
  ev.orientation = orientation.normalized();
  ev.engaged = engaged;
  ev.approx_bytes = ev.bgr_image.total() * ev.bgr_image.elemSize() + 128;

  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (stop_requested_) return;
    if (frame_queue_.size() >= kMaxFrameQueueSize) {
      dropped_events_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    frame_queue_.push_back(std::move(ev));
  }
  queue_cv_.notify_one();
}

void RingBagRecorder::push_debug(const autoaim_msgs::msg::Debug & msg)
{
  if (!config_.enabled) return;

  Event ev;
  ev.kind = EventKind::Debug;
  ev.ts_ns = steady_ns(std::chrono::steady_clock::now());
  ev.debug_msg = msg;
  ev.approx_bytes = sizeof(autoaim_msgs::msg::Debug) + 64;

  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (stop_requested_) return;
    if (telemetry_queue_.size() >= kMaxTelemetryQueueSize) {
      telemetry_queue_.pop_front();
      dropped_events_.fetch_add(1, std::memory_order_relaxed);
    }
    telemetry_queue_.push_back(std::move(ev));
  }
  queue_cv_.notify_one();
}

void RingBagRecorder::push_target(const autoaim_msgs::msg::Target & msg)
{
  if (!config_.enabled) return;

  Event ev;
  ev.kind = EventKind::Target;
  ev.ts_ns = steady_ns(std::chrono::steady_clock::now());
  ev.target_msg = msg;
  ev.approx_bytes = sizeof(autoaim_msgs::msg::Target) + 64;

  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (stop_requested_) return;
    if (telemetry_queue_.size() >= kMaxTelemetryQueueSize) {
      telemetry_queue_.pop_front();
      dropped_events_.fetch_add(1, std::memory_order_relaxed);
    }
    telemetry_queue_.push_back(std::move(ev));
  }
  queue_cv_.notify_one();
}

double RingBagRecorder::query_free_disk_gb() const
{
  std::error_code ec;
  const auto info = std::filesystem::space(config_.output_dir, ec);
  if (ec) return -1.0;
  return static_cast<double>(info.available) / (1024.0 * 1024.0 * 1024.0);
}

void RingBagRecorder::trim_pre_buffer(int64_t now_ts_ns)
{
  const int64_t window_ns = static_cast<int64_t>(config_.pre_buffer_sec * 1e9);
  const size_t max_bytes = static_cast<size_t>(config_.max_pre_buffer_mb * 1024.0 * 1024.0);

  while (!pre_buffer_.empty()) {
    const bool too_old = (now_ts_ns - pre_buffer_.front().ts_ns) > window_ns;
    const bool too_big = pre_buffer_bytes_ > max_bytes;
    if (!too_old && !too_big) break;
    pre_buffer_bytes_ -= std::min(pre_buffer_bytes_, pre_buffer_.front().approx_bytes);
    pre_buffer_.pop_front();
  }
}

bool RingBagRecorder::open_new_bag()
{
  const double free_gb = query_free_disk_gb();
  free_disk_gb_.store(free_gb, std::memory_order_relaxed);
  if (free_gb >= 0.0 && free_gb < config_.min_free_disk_gb) {
    utils::logger()->warn(
      "[RingBag] Low disk space ({:.2f} GB < {:.2f} GB), skipping new bag",
      free_gb, config_.min_free_disk_gb);
    return false;
  }

  const std::string wall_ts = format_wall_timestamp();
  std::string bag_uri;
  do {
    ++bag_seq_;
    const std::string base_name = "engage_" + wall_ts + "_" + std::to_string(bag_seq_);
    bag_uri = (std::filesystem::path(config_.output_dir) / base_name).string();
  } while (std::filesystem::exists(bag_uri));

  try {
    auto w = std::make_unique<rosbag2_cpp::Writer>();
    rosbag2_storage::StorageOptions storage_opts;
    storage_opts.uri = bag_uri;
    storage_opts.storage_id = "sqlite3";
    rosbag2_cpp::ConverterOptions conv_opts;
    conv_opts.input_serialization_format = "cdr";
    conv_opts.output_serialization_format = "cdr";
    w->open(storage_opts, conv_opts);

    w->create_topic({"/image_raw", "sensor_msgs/msg/Image", "cdr", ""});
    w->create_topic({"/imu/quaternion", "autoaim_msgs/msg/Orienta", "cdr", ""});
    w->create_topic({"/debug", "autoaim_msgs/msg/Debug", "cdr", ""});
    w->create_topic({"/target", "autoaim_msgs/msg/Target", "cdr", ""});

    writer_ = std::move(w);
    recording_ = true;
    last_written_ts_ns_ = 0;
    events_since_space_check_ = 0;
    status_recording_.store(true, std::memory_order_relaxed);
    total_bags_.fetch_add(1, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lock(status_mutex_);
      last_bag_path_ = bag_uri;
    }
    utils::logger()->info("[RingBag] Opened bag: {}", bag_uri);
    return true;
  } catch (const std::exception & e) {
    utils::logger()->error("[RingBag] Failed to open bag '{}': {}", bag_uri, e.what());
    writer_.reset();
    std::error_code rm_ec;
    std::filesystem::remove_all(bag_uri, rm_ec);
    recording_ = false;
    status_recording_.store(false, std::memory_order_relaxed);
    return false;
  }
}

void RingBagRecorder::close_active_bag()
{
  if (!writer_) {
    recording_ = false;
    status_recording_.store(false, std::memory_order_relaxed);
    return;
  }
  try {
    writer_->close();
  } catch (const std::exception & e) {
    utils::logger()->warn("[RingBag] Error closing bag: {}", e.what());
  }
  writer_.reset();
  recording_ = false;
  status_recording_.store(false, std::memory_order_relaxed);
  utils::logger()->info("[RingBag] Closed bag cleanly");
}

void RingBagRecorder::write_event_to_bag(const Event & ev)
{
  if (!writer_) return;
  // 严格单调递增时间戳：保证任意相邻消息至少间隔 1 ns，杜绝跨线程曝光戳滞后引发的同戳碰撞，
  // 并保证 /image_raw(ts_ns) 与 /imu/quaternion(ts_ns + 1) 在 SQLite ORDER BY timestamp 下严格 1:1 相邻。
  const int64_t ts_ns =
    (last_written_ts_ns_ > 0) ? std::max(ev.ts_ns, last_written_ts_ns_ + 1) : ev.ts_ns;
  try {
    if (ev.kind == EventKind::Frame) {
      sensor_msgs::msg::Image img_msg;
      img_msg.header.stamp.sec = static_cast<int32_t>(ev.ts_ns / 1000000000LL);
      img_msg.header.stamp.nanosec = static_cast<uint32_t>(ev.ts_ns % 1000000000LL);
      img_msg.header.frame_id = config_.frame_id;
      img_msg.height = static_cast<uint32_t>(ev.bgr_image.rows);
      img_msg.width = static_cast<uint32_t>(ev.bgr_image.cols);
      img_msg.encoding = "bgr8";
      img_msg.is_bigendian = 0;
      img_msg.step = static_cast<uint32_t>(ev.bgr_image.cols * ev.bgr_image.elemSize());
      const size_t total_bytes = static_cast<size_t>(img_msg.step) * img_msg.height;
      img_msg.data.resize(total_bytes);
      std::memcpy(img_msg.data.data(), ev.bgr_image.data, total_bytes);

      autoaim_msgs::msg::Orienta imu_msg;
      imu_msg.w = static_cast<float>(ev.orientation.w());
      imu_msg.x = static_cast<float>(ev.orientation.x());
      imu_msg.y = static_cast<float>(ev.orientation.y());
      imu_msg.z = static_cast<float>(ev.orientation.z());
      imu_msg.dm_w = 1.0f;
      imu_msg.dm_x = 0.0f;
      imu_msg.dm_y = 0.0f;
      imu_msg.dm_z = 0.0f;

      writer_->write(img_msg, "/image_raw", rclcpp::Time(ts_ns, RCL_STEADY_TIME));
      writer_->write(imu_msg, "/imu/quaternion", rclcpp::Time(ts_ns + 1, RCL_STEADY_TIME));
      last_written_ts_ns_ = ts_ns + 1;
      frames_written_.fetch_add(1, std::memory_order_relaxed);
    } else if (ev.kind == EventKind::Debug) {
      writer_->write(ev.debug_msg, "/debug", rclcpp::Time(ts_ns, RCL_STEADY_TIME));
      last_written_ts_ns_ = ts_ns;
    } else if (ev.kind == EventKind::Target) {
      writer_->write(ev.target_msg, "/target", rclcpp::Time(ts_ns, RCL_STEADY_TIME));
      last_written_ts_ns_ = ts_ns;
    }

    ++events_since_space_check_;
    if (events_since_space_check_ >= 60) {
      events_since_space_check_ = 0;
      const double free_gb = query_free_disk_gb();
      free_disk_gb_.store(free_gb, std::memory_order_relaxed);
      if (free_gb >= 0.0 && free_gb < config_.min_free_disk_gb) {
        utils::logger()->warn(
          "[RingBag] Disk space dropped below {:.2f} GB ({:.2f} GB), sealing active bag",
          config_.min_free_disk_gb, free_gb);
        close_active_bag();
      }
    }
  } catch (const std::exception & e) {
    utils::logger()->error("[RingBag] Write error, sealing active bag: {}", e.what());
    close_active_bag();
  }
}

void RingBagRecorder::handle_event(Event && ev)
{
  if (!recording_) {
    if (ev.kind == EventKind::Frame && ev.engaged) {
      // 停机排空期间不再新开残片包；低盘/异常失败后按 5 s 冷却退避避免 30 Hz 刷盘/日志风暴
      bool shutting_down = false;
      {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        shutting_down = stop_requested_;
      }
      if (!shutting_down && ev.ts_ns >= next_open_retry_ts_ns_) {
        if (open_new_bag()) {
          // 将触发帧一并放入预缓冲再按 (ts_ns, kind) 稳定排序冲刷，
          // 保证触发帧与同期 Debug/Target 严格按时间升序落盘且不发生时间倒置。
          const int64_t trigger_ts = ev.ts_ns;
          pre_buffer_bytes_ += ev.approx_bytes;
          pre_buffer_.push_back(std::move(ev));
          std::stable_sort(
            pre_buffer_.begin(), pre_buffer_.end(),
            [](const Event & a, const Event & b) {
              if (a.ts_ns != b.ts_ns) return a.ts_ns < b.ts_ns;
              return static_cast<int>(a.kind) < static_cast<int>(b.kind);
            });
          while (!pre_buffer_.empty() && recording_) {
            write_event_to_bag(pre_buffer_.front());
            pre_buffer_bytes_ -= std::min(pre_buffer_bytes_, pre_buffer_.front().approx_bytes);
            pre_buffer_.pop_front();
          }
          if (pre_buffer_.empty()) {
            pre_buffer_bytes_ = 0;
          }
          if (recording_) {
            last_engaged_ts_ns_ = trigger_ts;
          } else {
            next_open_retry_ts_ns_ = trigger_ts + kOpenRetryCooldownNs;
          }
          return;
        }
        next_open_retry_ts_ns_ = ev.ts_ns + kOpenRetryCooldownNs;
      }
    }

    const int64_t ts = ev.ts_ns;
    pre_buffer_bytes_ += ev.approx_bytes;
    pre_buffer_.push_back(std::move(ev));
    trim_pre_buffer(ts);
    return;
  }

  // RECORDING 态
  if (ev.kind == EventKind::Frame && ev.engaged) {
    last_engaged_ts_ns_ = ev.ts_ns;
  }
  const int64_t ev_ts = ev.ts_ns;
  const bool ev_engaged_frame = (ev.kind == EventKind::Frame && ev.engaged);
  write_event_to_bag(ev);

  // 即使相机断流但遥测持续到达，也按事件时间推进 post_hold 封包，避免永不关包
  if (recording_ && !ev_engaged_frame) {
    const int64_t hold_ns = static_cast<int64_t>(config_.post_hold_sec * 1e9);
    if ((ev_ts - last_engaged_ts_ns_) >= hold_ns) {
      close_active_bag();
    }
  }
}

void RingBagRecorder::writer_loop()
{
  while (true) {
    Event ev;
    {
      std::unique_lock<std::mutex> lock(queue_mutex_);
      queue_cv_.wait(lock, [this]() {
        return stop_requested_ || !frame_queue_.empty() || !telemetry_queue_.empty();
      });
      if (frame_queue_.empty() && telemetry_queue_.empty()) {
        if (stop_requested_) break;
        continue;
      }
      // 双队列按时间戳归并出队：两队列均有数据时取时间戳更早者（同戳优先 Frame），保持时间轴自然有序
      if (!frame_queue_.empty() && !telemetry_queue_.empty()) {
        if (frame_queue_.front().ts_ns <= telemetry_queue_.front().ts_ns) {
          ev = std::move(frame_queue_.front());
          frame_queue_.pop_front();
        } else {
          ev = std::move(telemetry_queue_.front());
          telemetry_queue_.pop_front();
        }
      } else if (!frame_queue_.empty()) {
        ev = std::move(frame_queue_.front());
        frame_queue_.pop_front();
      } else {
        ev = std::move(telemetry_queue_.front());
        telemetry_queue_.pop_front();
      }
    }
    handle_event(std::move(ev));
  }
  // 退出前确保完整封包关闭 SQLite & metadata.yaml
  close_active_bag();
  pre_buffer_.clear();
  pre_buffer_bytes_ = 0;
}

RingBagStatus RingBagRecorder::status() const
{
  RingBagStatus s;
  s.enabled = config_.enabled;
  s.recording = status_recording_.load(std::memory_order_relaxed);
  s.total_bags = total_bags_.load(std::memory_order_relaxed);
  s.frames_written = frames_written_.load(std::memory_order_relaxed);
  s.dropped_events = dropped_events_.load(std::memory_order_relaxed);
  s.free_disk_gb = free_disk_gb_.load(std::memory_order_relaxed);
  std::lock_guard<std::mutex> lock(status_mutex_);
  s.last_bag_path = last_bag_path_;
  return s;
}

}  // namespace Application
