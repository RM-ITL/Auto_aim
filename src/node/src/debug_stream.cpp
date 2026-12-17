#include "debug_stream.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <locale>
#include <sstream>
#include <vector>

#include <unistd.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace Application
{
namespace
{
std::string escape_json(const std::string & s)
{
  std::string out;
  out.reserve(s.size() + 4);
  for (const char c : s) {
    if (c == '\\' || c == '"') {
      out.push_back('\\');
      out.push_back(c);
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\r') {
      out += "\\r";
    } else if (c == '\t') {
      out += "\\t";
    } else if (static_cast<unsigned char>(c) >= 0x20u) {
      out.push_back(c);
    }
  }
  return out;
}
}  // namespace

DebugStreamPublisher::DebugStreamPublisher(
  const rclcpp::Node::SharedPtr & node, const DebugStreamConfig & config)
: config_(config)
{
  config_.fps = std::isfinite(config_.fps) ? std::clamp(config_.fps, 1.0, 60.0) : 15.0;
  config_.scale = std::isfinite(config_.scale) ? std::clamp(config_.scale, 0.1, 1.0) : 0.5;
  config_.jpeg_quality = std::clamp(config_.jpeg_quality, 10, 98);
  config_.health_hz = std::isfinite(config_.health_hz) ? std::clamp(config_.health_hz, 0.2, 20.0) : 2.0;

  if (!node || !config_.enabled) return;

  if (!config_.image_topic.empty()) {
    auto img_qos = rclcpp::QoS(rclcpp::KeepLast(1)).best_effort().durability_volatile();
    image_pub_ = node->create_publisher<sensor_msgs::msg::CompressedImage>(
      config_.image_topic, img_qos);
  }
  if (!config_.health_topic.empty()) {
    // Reliable(1) 同时兼容 Reliable 与 BestEffort 订阅者（web_monitor.py 等）
    auto health_qos = rclcpp::QoS(rclcpp::KeepLast(1)).reliable().durability_volatile();
    health_pub_ = node->create_publisher<std_msgs::msg::String>(
      config_.health_topic, health_qos);
  }
}

bool DebugStreamPublisher::has_image_subscribers() const
{
  return config_.enabled && image_pub_ && image_pub_->get_subscription_count() > 0;
}

bool DebugStreamPublisher::has_health_subscribers() const
{
  return config_.enabled && health_pub_ && health_pub_->get_subscription_count() > 0;
}

bool DebugStreamPublisher::should_publish_image_now() const
{
  if (!has_image_subscribers()) return false;
  std::lock_guard<std::mutex> lock(image_mutex_);
  if (!has_published_image_) return true;
  const double elapsed =
    std::chrono::duration<double>(std::chrono::steady_clock::now() - last_image_pub_).count();
  return elapsed >= (1.0 / config_.fps);
}

bool DebugStreamPublisher::should_publish_health_now() const
{
  if (!has_health_subscribers()) return false;
  std::lock_guard<std::mutex> lock(health_mutex_);
  if (!has_published_health_) return true;
  const double elapsed =
    std::chrono::duration<double>(std::chrono::steady_clock::now() - last_health_pub_).count();
  return elapsed >= (1.0 / config_.health_hz);
}

bool DebugStreamPublisher::maybe_publish_bgr(const cv::Mat & bgr_canvas)
{
  if (!has_image_subscribers() || bgr_canvas.empty()) return false;

  const auto now = std::chrono::steady_clock::now();
  {
    std::lock_guard<std::mutex> lock(image_mutex_);
    if (has_published_image_) {
      const double elapsed = std::chrono::duration<double>(now - last_image_pub_).count();
      if (elapsed < (1.0 / config_.fps)) {
        return false;
      }
    }
    has_published_image_ = true;
    last_image_pub_ = now;
  }

  cv::Mat to_encode;
  if (config_.scale < 0.999) {
    cv::resize(bgr_canvas, to_encode, cv::Size(), config_.scale, config_.scale, cv::INTER_AREA);
  } else {
    to_encode = bgr_canvas;
  }

  std::vector<uchar> jpg_buf;
  const std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, config_.jpeg_quality};
  if (!cv::imencode(".jpg", to_encode, jpg_buf, params) || jpg_buf.empty()) {
    return false;
  }

  sensor_msgs::msg::CompressedImage msg;
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
  msg.header.stamp.sec = static_cast<int32_t>(ns / 1000000000LL);
  msg.header.stamp.nanosec = static_cast<uint32_t>(ns % 1000000000LL);
  msg.header.frame_id = "camera_optical_frame";
  msg.format = "jpeg";
  msg.data.assign(jpg_buf.begin(), jpg_buf.end());
  image_pub_->publish(msg);
  return true;
}

bool DebugStreamPublisher::maybe_publish_health(const NodeHealthSnapshot & snap)
{
  if (!has_health_subscribers()) return false;

  const auto now = std::chrono::steady_clock::now();
  {
    std::lock_guard<std::mutex> lock(health_mutex_);
    if (has_published_health_) {
      const double elapsed = std::chrono::duration<double>(now - last_health_pub_).count();
      if (elapsed < (1.0 / config_.health_hz)) {
        return false;
      }
    }
    has_published_health_ = true;
    last_health_pub_ = now;
  }

  const double rss = (snap.rss_mb > 0.0) ? snap.rss_mb : read_process_rss_mb();
  std::ostringstream oss;
  oss.imbue(std::locale::classic());
  oss << std::fixed << std::setprecision(2);
  oss << "{"
      << "\"node\":\"" << escape_json(snap.node_name) << "\","
      << "\"detect_fps\":" << (std::isfinite(snap.detect_fps) ? snap.detect_fps : 0.0) << ","
      << "\"plan_fps\":" << (std::isfinite(snap.plan_fps) ? snap.plan_fps : 0.0) << ","
      << "\"rss_mb\":" << (std::isfinite(rss) ? rss : 0.0) << ","
      << "\"vis_dropped\":" << snap.vis_dropped << ","
      << "\"ring_bag\":{"
      << "\"enabled\":" << (snap.ring_bag_enabled ? "true" : "false") << ","
      << "\"recording\":" << (snap.ring_bag_recording ? "true" : "false") << ","
      << "\"total_bags\":" << snap.ring_bag_total_bags << ","
      << "\"free_gb\":" << (std::isfinite(snap.ring_bag_free_gb) ? snap.ring_bag_free_gb : -1.0)
      << "},"
      << "\"serial\":{"
      << "\"present\":" << (snap.serial_present ? "true" : "false") << ","
      << "\"connected\":" << (snap.serial_connected ? "true" : "false") << ","
      << "\"rx_ok\":" << snap.serial_rx_ok << ","
      << "\"rx_err\":" << snap.serial_rx_err << ","
      << "\"tx_ok\":" << snap.serial_tx_ok << ","
      << "\"tx_err\":" << snap.serial_tx_err << ","
      << "\"reconnects\":" << snap.serial_reconnects
      << "}"
      << "}";

  std_msgs::msg::String msg;
  msg.data = oss.str();
  health_pub_->publish(msg);
  return true;
}

double DebugStreamPublisher::read_process_rss_mb()
{
  std::ifstream ifs("/proc/self/statm");
  uint64_t size_pages = 0;
  uint64_t resident_pages = 0;
  if (!(ifs >> size_pages >> resident_pages)) {
    return 0.0;
  }
  const long page_size = ::sysconf(_SC_PAGESIZE);
  if (page_size <= 0) return 0.0;
  return static_cast<double>(resident_pages) * static_cast<double>(page_size) / (1024.0 * 1024.0);
}

}  // namespace Application
