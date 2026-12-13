#ifndef MINDVISION_HPP
#define MINDVISION_HPP

#include <chrono>
#include <opencv2/opencv.hpp>
#include <thread>

#include "CameraApi.h"
// #include "io/camera.hpp"
#include "device_clock_mapper.hpp"
#include "thread_safe_queue.hpp"

namespace camera
{
class MindVision
{
public:
  MindVision(double exposure_ms, double gamma, const std::string & vid_pid);
  ~MindVision();
  void read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp);
  bool read(
    cv::Mat & img, std::chrono::steady_clock::time_point & timestamp,
    std::chrono::milliseconds timeout);
  void stop();  // 停止采集，唤醒阻塞的 read()

private:
  struct CameraData
  {
    cv::Mat img;
    std::chrono::steady_clock::time_point timestamp;
  };

  double exposure_ms_, gamma_;
  CameraHandle handle_;
  int height_, width_;
  bool quit_, ok_;
  std::thread capture_thread_;
  std::thread daemon_thread_;
  tools::ThreadSafeQueue<CameraData, true> queue_;
  int vid_, pid_;
  tools::DeviceClockMapper clock_mapper_;  // 设备硬件戳→主机 steady_clock 映射(采集线程内单线程用)
  unsigned long diag_frame_count_ = 0;

  void open();
  void try_open();
  void close();
  void set_vid_pid(const std::string & vid_pid);
  void reset_usb() const;
};

}  // namespace camera

#endif  // MINDVISION_HPP