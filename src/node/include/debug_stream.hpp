#ifndef PIPELINE__DEBUG_STREAM_HPP_
#define PIPELINE__DEBUG_STREAM_HPP_

#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>

#include <opencv2/core.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <std_msgs/msg/string.hpp>

namespace Application
{

struct DebugStreamConfig
{
  bool enabled = true;
  std::string image_topic = "/debug/image/compressed";
  std::string health_topic = "/autoaim/health";
  double fps = 15.0;
  double scale = 0.5;
  int jpeg_quality = 75;
  double health_hz = 2.0;
};

struct NodeHealthSnapshot
{
  std::string node_name;
  double detect_fps = 0.0;
  double plan_fps = 0.0;
  double rss_mb = 0.0;
  uint64_t vis_dropped = 0;
  bool ring_bag_enabled = false;
  bool ring_bag_recording = false;
  uint64_t ring_bag_total_bags = 0;
  double ring_bag_free_gb = -1.0;
  bool serial_present = false;
  bool serial_connected = false;
  uint64_t serial_rx_ok = 0;
  uint64_t serial_rx_err = 0;
  uint64_t serial_tx_ok = 0;
  uint64_t serial_tx_err = 0;
  uint64_t serial_reconnects = 0;
};

// 按需压缩调试图流 + 2 Hz 轻量健康 JSON 发布器：
// - 严格零订阅零开销：无订阅者时不缩放、不编码 JPEG、不序列化 JSON；
// - 压缩图像用 BestEffort(1) 降延迟；健康 JSON 用 Reliable(1) 同时兼容 Reliable/BestEffort 订阅者；
// - 使用 steady_clock 节流，不依赖 ROS wall timer（兼容不 spin node 的 direct_app / sentry direct）。
class DebugStreamPublisher
{
public:
  DebugStreamPublisher(const rclcpp::Node::SharedPtr & node, const DebugStreamConfig & config);

  bool enabled() const { return config_.enabled; }
  bool has_image_subscribers() const;
  bool has_health_subscribers() const;
  // 非破坏性节流预检：供无头主线程在克隆/重投影/加锁采集前提前跳过未到期的帧（零额外开销）
  bool should_publish_image_now() const;
  bool should_publish_health_now() const;

  // 仅当有订阅者且满足 fps 节流时对 BGR8 画布执行缩放 + JPEG 编码并发布
  bool maybe_publish_bgr(const cv::Mat & bgr_canvas);

  // 仅当有订阅者且满足 health_hz 节流时序列化 JSON 并发布
  bool maybe_publish_health(const NodeHealthSnapshot & snap);

  static double read_process_rss_mb();

private:
  DebugStreamConfig config_;
  rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr image_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr health_pub_;

  mutable std::mutex image_mutex_;
  bool has_published_image_{false};
  std::chrono::steady_clock::time_point last_image_pub_{};

  mutable std::mutex health_mutex_;
  bool has_published_health_{false};
  std::chrono::steady_clock::time_point last_health_pub_{};
};

}  // namespace Application

#endif  // PIPELINE__DEBUG_STREAM_HPP_
