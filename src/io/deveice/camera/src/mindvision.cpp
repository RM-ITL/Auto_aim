#include "mindvision.hpp"

#include <libusb-1.0/libusb.h>

#include <stdexcept>

#include "logger.hpp"

using namespace std::chrono_literals;

namespace camera
{
MindVision::MindVision(double exposure_ms, double gamma, const std::string & vid_pid)
: exposure_ms_(exposure_ms),
  gamma_(gamma),
  handle_(-1),
  quit_(false),
  ok_(false),
  queue_(1),
  vid_(-1),
  pid_(-1)
{
  set_vid_pid(vid_pid);
  if (libusb_init(NULL)) utils::logger()->warn("Unable to init libusb!");

  try_open();

  // 守护线程
  daemon_thread_ = std::thread{[this] {
    while (!quit_) {
      std::this_thread::sleep_for(100ms);

      if (ok_) continue;

      if (capture_thread_.joinable()) capture_thread_.join();

      close();
      reset_usb();
      try_open();
    }
  }};
}

MindVision::~MindVision()
{
  quit_ = true;
  if (daemon_thread_.joinable()) daemon_thread_.join();
  if (capture_thread_.joinable()) capture_thread_.join();
  close();
  utils::logger()->info("Mindvision destructed.");
}

void MindVision::read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp)
{
  CameraData data;
  queue_.pop(data);

  img = data.img;
  timestamp = data.timestamp;
}

bool MindVision::read(
  cv::Mat & img, std::chrono::steady_clock::time_point & timestamp,
  std::chrono::milliseconds timeout)
{
  CameraData data;
  if (!queue_.try_pop(data, timeout)) {
    return false;
  }

  img = data.img;
  timestamp = data.timestamp;
  return true;
}

void MindVision::stop()
{
  quit_ = true;
  queue_.shutdown();
}

void MindVision::open()
{
  int camera_num = 1;
  tSdkCameraDevInfo camera_info_list;
  tSdkCameraCapbility camera_capbility;
  CameraSdkInit(1);
  CameraEnumerateDevice(&camera_info_list, &camera_num);

  if (camera_num == 0) throw std::runtime_error("Not found camera!");

  if (CameraInit(&camera_info_list, -1, -1, &handle_) != CAMERA_STATUS_SUCCESS)
    throw std::runtime_error("Failed to init camera!");

  CameraGetCapability(handle_, &camera_capbility);
  width_ = camera_capbility.sResolutionRange.iWidthMax;
  height_ = camera_capbility.sResolutionRange.iHeightMax;

  CameraSetAeState(handle_, FALSE);                        // 关闭自动曝光
  CameraSetExposureTime(handle_, exposure_ms_ * 1e3);      // 设置曝光
  CameraSetGamma(handle_, gamma_ * 1e2);                   // 设置伽马
  CameraSetWbMode(handle_, FALSE);                         // 手动白平衡模式
  CameraSetGain(handle_, 150, 130, 100);                   // 手动设置RGB增益
  CameraSetIspOutFormat(handle_, CAMERA_MEDIA_TYPE_RGB8);  // 设置输出格式为RGB
  CameraSetTriggerMode(handle_, 0);                        // 设置为连续采集模式
  CameraSetFrameSpeed(handle_, 1);                         // 设置为低帧率模式

  CameraPlay(handle_);

  // 相机(重)连后 dev_tick 从新基准开始，清空映射器避免跨会话 dev_ref 错位。
  clock_mapper_.reset();

  // 取图线程
  capture_thread_ = std::thread{[this] {
    tSdkFrameHead head;
    BYTE * raw;

    ok_ = true;
    while (!quit_) {
      std::this_thread::sleep_for(1ms);

      auto img = cv::Mat(height_, width_, CV_8UC3);

      auto status = CameraGetImageBuffer(handle_, &head, &raw, 100);
      auto host_recv = std::chrono::steady_clock::now();

      if (status != CAMERA_STATUS_SUCCESS) {
        utils::logger()->warn("Camera dropped!");
        ok_ = false;
        break;
      }

      // 硬件戳映射→曝光中点。head.uiTimeStamp=该帧采集时刻(UINT,0.1ms/tick,硬件锁存)，
      // 32 位 @0.1ms ≈ 4.9 天才溢出，采集期不绕回，可作单调 dev_tick(mapper 自拟合频率无需换算单位)。
      // head.uiExpTime=该帧真实曝光(μs)，逐帧真值，对自动曝光/量化都鲁棒，优于配置成员。
      uint64_t dev_tick = static_cast<uint64_t>(head.uiTimeStamp);
      auto mapped = clock_mapper_.update(dev_tick, host_recv);
      std::chrono::steady_clock::time_point timestamp;
      if (dev_tick != 0 && mapped) {
        // uiExpTime 正常有真值；<1μs 视为无效，退回配置曝光(exposure_ms_→μs)，与 Hik 兜底一致。
        double exp_us = head.uiExpTime > 1.0 ? head.uiExpTime : exposure_ms_ * 1e3;
        timestamp = *mapped - std::chrono::microseconds(static_cast<int>(exp_us / 2.0));
        if (++diag_frame_count_ % 200 == 0) {
          utils::logger()->debug(
            "[MindVision] host-mapped={:.2f}ms exposure={:.2f}ms",
            std::chrono::duration<double, std::milli>(host_recv - *mapped).count(), exp_us / 1000.0);
        }
      } else {
        timestamp = host_recv;
      }

      CameraImageProcess(handle_, raw, img.data, &head);
      CameraReleaseImageBuffer(handle_, raw);

      queue_.push({img, timestamp});
    }
  }};

  utils::logger()->info("Mindvision opened.");
}

void MindVision::try_open()
{
  try {
    open();
  } catch (const std::exception & e) {
    utils::logger()->warn("{}", e.what());
  }
}

void MindVision::close()
{
  if (handle_ == -1) return;
  CameraUnInit(handle_);
}

void MindVision::set_vid_pid(const std::string & vid_pid)
{
  auto index = vid_pid.find(':');
  if (index == std::string::npos) {
    utils::logger()->warn("Invalid vid_pid: \"{}\"", vid_pid);
    return;
  }

  auto vid_str = vid_pid.substr(0, index);
  auto pid_str = vid_pid.substr(index + 1);

  try {
    vid_ = std::stoi(vid_str, 0, 16);
    pid_ = std::stoi(pid_str, 0, 16);
  } catch (const std::exception &) {
    utils::logger()->warn("Invalid vid_pid: \"{}\"", vid_pid);
  }
}

void MindVision::reset_usb() const
{
  if (vid_ == -1 || pid_ == -1) return;

  // https://github.com/ralight/usb-reset/blob/master/usb-reset.c
  auto handle = libusb_open_device_with_vid_pid(NULL, vid_, pid_);
  if (!handle) {
    utils::logger()->warn("Unable to open usb!");
    return;
  }

  if (libusb_reset_device(handle))
    utils::logger()->warn("Unable to reset usb!");
  else
    utils::logger()->info("Reset usb successfully :)");

  libusb_close(handle);
}

}  // namespace camera