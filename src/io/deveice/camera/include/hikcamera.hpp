#ifndef HIKCAMERA_HPP
#define HIKCAMERA_HPP

#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <thread>

#include <opencv2/opencv.hpp>

#include "MvCameraControl.h"
#include "app_config/app_config.hpp"
#include "device_clock_mapper.hpp"
#include "hik_frame_audit.hpp"
#include "performance_monitor.hpp"
#include "thread_safe_queue.hpp"

struct libusb_context;

namespace camera
{

struct CameraData
{
  cv::Mat img;
  std::chrono::steady_clock::time_point timestamp;
};

class HikCamera
{
public:
  using OutputQueue = tools::ThreadSafeQueue<CameraData, true>;

  explicit HikCamera(const app_config::CameraHikConfig & config);
  ~HikCamera();

  HikCamera(const HikCamera &) = delete;
  HikCamera & operator=(const HikCamera &) = delete;

  void read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp);
  bool read(
    cv::Mat & img, std::chrono::steady_clock::time_point & timestamp,
    std::chrono::milliseconds timeout);
  void stop();  // 停止采集，唤醒阻塞的 read()
  const std::string & image_topic() const { return image_topic_; }

private:
  enum class ParamApplyStatus
  {
    Ok,
    TransientError,
    FatalConfigError,
  };

  void daemon_loop();
  void capture_loop();
  bool start_capture();
  void stop_capture();
  ParamApplyStatus set_camera_parameters(std::string & error_out);
  cv::Mat convert_bayer(const cv::Mat & raw, unsigned int type);
  void reset_usb() const;
  void log_frame_audit_if_needed(const HikFrameAudit::FrameDelta & delta);
  const char * describe_error(int ret) const;

  void * camera_handle_ = nullptr;
  libusb_context * usb_ctx_ = nullptr;
  unsigned int payload_size_ = 0;
  std::unique_ptr<unsigned char[]> raw_buffer_;

  std::thread daemon_thread_;
  std::thread capture_thread_;

  std::atomic<bool> daemon_quit_{false};
  std::atomic<bool> capture_quit_{false};
  std::atomic<bool> capturing_{false};
  std::atomic<bool> shutdown_{false};
  std::atomic<bool> fatal_config_error_{false};
  std::string fatal_config_error_msg_;

  OutputQueue queue_;
  HikFrameAudit frame_audit_;
  utils::PerformanceMonitor perf_monitor_;
  tools::DeviceClockMapper clock_mapper_;  // 设备硬件戳→主机 steady_clock 映射(采集线程内单线程用)
  unsigned long diag_frame_count_ = 0;     // 诊断 log 限频计数
  std::chrono::steady_clock::time_point last_audit_log_time_;
  uint32_t consecutive_capture_no_data_ = 0;
  uint32_t consecutive_capture_hard_failures_ = 0;

  double configured_exposure_us_ = 0.0;
  double effective_exposure_us_ = 0.0;
  double gain_ = 0.0;
  double fps_ = 0.0;
  cv::Size target_size_;
  bool hardware_roi_ = false;
  std::string balance_white_auto_ = "continuous";
  int balance_ratio_red_ = 0;
  int balance_ratio_green_ = 0;
  int balance_ratio_blue_ = 0;
  bool allow_aspect_distortion_ = true;
  std::string image_topic_;

  // 从 MV_CC_EnumDevices 动态捕获的真实设备元数据（0 表示尚未捕获）
  uint16_t usb_vid_ = 0;
  uint16_t usb_pid_ = 0;
  std::string model_name_;
  std::string usb_serial_;
  int sensor_max_width_ = 0;
  int sensor_max_height_ = 0;
  bool aspect_distortion_warned_ = false;
};

}  // namespace camera

#endif
