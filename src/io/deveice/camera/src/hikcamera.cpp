#include "hikcamera.hpp"

#include <libusb-1.0/libusb.h>

#include <cstring>
#include <MvErrorDefine.h>
#include <stdexcept>
#include <unordered_map>

#include "logger.hpp"

namespace camera
{

using namespace std::chrono_literals;

namespace
{
void release_camera_handle(void *& handle)
{
  if (!handle) {
    return;
  }

  MV_CC_StopGrabbing(handle);
  MV_CC_CloseDevice(handle);
  MV_CC_DestroyHandle(handle);
  handle = nullptr;
}
}  // namespace

HikCamera::HikCamera(const app_config::CameraHikConfig & config)
: queue_(3, [this] { frame_audit_.record_queue_full(); })
{
  // 字段直接从 SubConfig 取，与原 load_config 中 yaml 字段值字节级一致。
  exposure_us_ = config.exposure_ms * 1000.0;
  gain_ = config.gain;
  fps_ = config.fps;
  target_size_ = cv::Size(config.target_width, config.target_height);
  image_topic_ = config.image_topic;

  utils::logger()->info("[HikCamera] exposure_ms       = {:.3f} ms", exposure_us_ / 1000.0);
  utils::logger()->info("[HikCamera] exposure_us       = {:.1f} us", exposure_us_);
  utils::logger()->info("[HikCamera] gain              = {:.3f}", gain_);
  utils::logger()->info("[HikCamera] fps               = {:.3f}", fps_);
  utils::logger()->info("[HikCamera] target_width      = {}", target_size_.width);
  utils::logger()->info("[HikCamera] target_height     = {}", target_size_.height);
  utils::logger()->info("[HikCamera] image_topic       = {}", image_topic_);

  if (libusb_init(nullptr) != LIBUSB_SUCCESS) {
    utils::logger()->error("[HikCamera] libusb初始化失败");
    throw std::runtime_error("Failed to initialize libusb");
  }

  utils::PerformanceMonitor::Config perf_config;
  perf_config.enable_logging = true;
  perf_config.print_interval_sec = 5.0;
  perf_config.logger_name = "hikcamera";
  perf_monitor_.set_config(perf_config);
  perf_monitor_.register_metric("capture");
  perf_monitor_.reset_all();

  shutdown_ = false;
  daemon_quit_ = false;
  capture_quit_ = false;
  last_audit_log_time_ = std::chrono::steady_clock::now();

  if (start_capture()) {
    utils::logger()->info("[HikCamera] 相机采集启动成功");
  } else {
    utils::logger()->warn("[HikCamera] 初始采集失败，守护线程将尝试恢复");
  }

  daemon_thread_ = std::thread(&HikCamera::daemon_loop, this);

  utils::logger()->info("[HikCamera] 初始化完成");
}

HikCamera::~HikCamera()
{
  shutdown_ = true;
  daemon_quit_ = true;
  capture_quit_ = true;

  queue_.clear();
  queue_.push(CameraData{});

  if (daemon_thread_.joinable()) {
    daemon_thread_.join();
  }

  stop_capture();
  libusb_exit(nullptr);
  utils::logger()->info("[HikCamera] 模块已停止");
}

void HikCamera::read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp)
{
  CameraData data;
  queue_.pop(data);

  img = data.img;
  timestamp = data.timestamp;
}

void HikCamera::stop()
{
  shutdown_ = true;
  capture_quit_ = true;
  queue_.shutdown();
}

void HikCamera::daemon_loop()
{
  while (!daemon_quit_) {
    if (!capturing_ && !shutdown_) {
      utils::logger()->warn("[HikCamera] 采集异常，尝试恢复...");
      stop_capture();
      reset_usb();
      std::this_thread::sleep_for(500ms);
      if (!start_capture()) {
        std::this_thread::sleep_for(1s);
        continue;
      }
    }

    std::this_thread::sleep_for(1s);
  }

  stop_capture();
}

void HikCamera::capture_loop()
{
  capturing_ = true;
  MV_FRAME_OUT_INFO_EX frame_info;
  std::memset(&frame_info, 0, sizeof(frame_info));

  while (!capture_quit_) {
    auto timer = perf_monitor_.create_timer("capture");
    auto get_begin = std::chrono::steady_clock::now();

    int ret = MV_CC_GetOneFrameTimeout(
      camera_handle_, raw_buffer_.get(), payload_size_, &frame_info, 1000);
    auto get_end = std::chrono::steady_clock::now();

    if (ret == MV_OK) {
      consecutive_capture_no_data_ = 0;
      consecutive_capture_hard_failures_ = 0;
      // 时间戳取在 bayer/resize 之前：CPU 处理耗时不进戳，由下游 (now - timestamp) 吸收。
      auto host_recv = std::chrono::steady_clock::now();
      uint64_t dev_tick =
        (static_cast<uint64_t>(frame_info.nDevTimeStampHigh) << 32) | frame_info.nDevTimeStampLow;
      auto mapped = clock_mapper_.update(dev_tick, host_recv);

      // 曝光中点 = 映射时刻(≈曝光结束附近) - 半个曝光。
      // 曝光优先用帧自带 fExposureTime(μs)——对自动曝光/量化裁剪鲁棒；但海康 USB 相机在
      // GetOneFrameTimeout 里默认不填该字段(需开 ChunkData)，实测恒为 0，故 <1μs 视为无效，
      // 退回配置曝光 exposure_us_(本代码自动曝光已关，配置值即真实固定曝光)。
      // dev_tick==0(不支持) 或映射未收敛 → 回退旧行为 host_recv。
      std::chrono::steady_clock::time_point timestamp;
      if (dev_tick != 0 && mapped) {
        double exp_us = frame_info.fExposureTime > 1.0 ? frame_info.fExposureTime : exposure_us_;
        timestamp = *mapped - std::chrono::microseconds(static_cast<int>(exp_us / 2.0));
        // 诊断(验证期)：host-mapped 应 ≥0 且地板贴近0，说明抖动被剥离；exposure 应≈配置值。
        if (++diag_frame_count_ % 200 == 0) {
          utils::logger()->debug(
            "[HikCamera] host-mapped={:.2f}ms exposure={:.2f}ms",
            std::chrono::duration<double, std::milli>(host_recv - *mapped).count(), exp_us / 1000.0);
        }
      } else {
        timestamp = host_recv;
      }

      cv::Mat raw_image(frame_info.nHeight, frame_info.nWidth, CV_8UC1, raw_buffer_.get());
      cv::Mat rgb_image = convert_bayer(raw_image, frame_info.enPixelType);
      cv::Mat resized;
      cv::resize(rgb_image, resized, target_size_, 0, 0, cv::INTER_LINEAR);

      queue_.push({resized.clone(), timestamp});
      HikFrameAudit::FrameSample sample;
      sample.frame_num = frame_info.nFrameNum;
      sample.dev_timestamp = dev_tick;
      sample.host_timestamp = frame_info.nHostTimeStamp;
      sample.exposure_us = frame_info.fExposureTime;
      sample.width = frame_info.nWidth;
      sample.height = frame_info.nHeight;
      sample.pixel_type = frame_info.enPixelType;
      sample.get_begin = get_begin;
      sample.get_end = get_end;
      sample.host_recv = host_recv;
      sample.t0 = timestamp;
      sample.processing_done = std::chrono::steady_clock::now();
      auto audit_delta = frame_audit_.record_frame(sample);
      log_frame_audit_if_needed(audit_delta);
      timer.set_success(true);
    } else {
      timer.set_success(false);
      const auto duration_us =
        std::chrono::duration_cast<std::chrono::microseconds>(get_end - get_begin).count();
      const auto ret_code = static_cast<unsigned int>(ret);
      if (ret_code == MV_E_NODATA || ret_code == MV_E_GC_TIMEOUT) {
        ++consecutive_capture_no_data_;
        utils::logger()->warn(
          "[HikCamera] MV_CC_GetOneFrameTimeout no frame ret=0x{:08x} ({}) "
          "duration_us={} consecutive_no_data={}",
          ret_code, describe_error(ret), duration_us, consecutive_capture_no_data_);
        if (consecutive_capture_no_data_ < 3) {
          continue;
        }
      } else {
        ++consecutive_capture_hard_failures_;
        utils::logger()->warn(
          "[HikCamera] MV_CC_GetOneFrameTimeout failed ret=0x{:08x} ({}) "
          "duration_us={} consecutive_hard_failures={}",
          ret_code, describe_error(ret), duration_us, consecutive_capture_hard_failures_);
      }
      capturing_ = false;
      break;
    }

    std::this_thread::sleep_for(1ms);
  }

  capturing_ = false;
}

void HikCamera::log_frame_audit_if_needed(const HikFrameAudit::FrameDelta & delta)
{
  auto now = std::chrono::steady_clock::now();
  if (std::chrono::duration_cast<std::chrono::seconds>(now - last_audit_log_time_).count() < 5) {
    return;
  }

  const auto & sample = frame_audit_.latest_sample();
  utils::logger()->info(
    "[HikCameraAudit] frames={} queue_full_count={} frame_num={} frame_gap={} "
    "frame_counter_reset={} "
    "dev_ts_raw={} dev_ts_delta={} host_ts_raw={} host_ts_delta={} exposure_us={:.1f} "
    "get_interval_us={} get_duration_us={} host_recv_after_get_us={} host_minus_t0_us={} "
    "post_get_processing_us={} image={}x{} pixel_type=0x{:x}",
    frame_audit_.frame_count(), frame_audit_.queue_full_count(), sample.frame_num, delta.frame_gap,
    delta.frame_counter_reset, sample.dev_timestamp, delta.dev_timestamp_delta,
    sample.host_timestamp, delta.host_timestamp_delta, sample.exposure_us,
    delta.get_interval_us, delta.get_duration_us, delta.host_recv_after_get_us,
    delta.host_minus_t0_us, delta.post_get_processing_us, sample.width, sample.height,
    sample.pixel_type);
  last_audit_log_time_ = now;
}

const char * HikCamera::describe_error(int ret) const
{
  switch (static_cast<unsigned int>(ret)) {
    case MV_E_NODATA:
      return "No data";
    case MV_E_GC_TIMEOUT:
      return "Timeout";
    case MV_E_USB_READ:
      return "USB read error";
    case MV_E_USB_DEVICE:
      return "USB device exception";
    case MV_E_USB_BANDWIDTH:
      return "USB bandwidth insufficient";
    default:
      return "Unknown";
  }
}

bool HikCamera::start_capture()
{
  capturing_ = false;
  capture_quit_ = false;

  MV_CC_DEVICE_INFO_LIST device_list;
  std::memset(&device_list, 0, sizeof(device_list));
  if (MV_CC_EnumDevices(MV_USB_DEVICE, &device_list) != MV_OK || device_list.nDeviceNum == 0) {
    utils::logger()->error("[HikCamera] 未找到可用的海康相机");
    return false;
  }

  if (MV_CC_CreateHandle(&camera_handle_, device_list.pDeviceInfo[0]) != MV_OK) {
    utils::logger()->error("[HikCamera] 创建设备句柄失败");
    camera_handle_ = nullptr;
    return false;
  }

  if (MV_CC_OpenDevice(camera_handle_) != MV_OK) {
    utils::logger()->error("[HikCamera] 打开相机失败");
    release_camera_handle(camera_handle_);
    return false;
  }

  set_camera_parameters();

  MVCC_INTVALUE payload;
  std::memset(&payload, 0, sizeof(payload));
  if (MV_CC_GetIntValue(camera_handle_, "PayloadSize", &payload) != MV_OK) {
    utils::logger()->error("[HikCamera] 获取PayloadSize失败");
    release_camera_handle(camera_handle_);
    return false;
  }
  payload_size_ = payload.nCurValue;
  raw_buffer_.reset(new unsigned char[payload_size_]);

  if (MV_CC_StartGrabbing(camera_handle_) != MV_OK) {
    utils::logger()->error("[HikCamera] 启动采集失败");
    release_camera_handle(camera_handle_);
    raw_buffer_.reset();
    return false;
  }

  if (capture_thread_.joinable()) {
    capture_thread_.join();
  }
  // 相机(重)连后 dev_tick 从新基准开始，清空映射器避免跨会话 dev_ref 错位。
  clock_mapper_.reset();
  consecutive_capture_no_data_ = 0;
  consecutive_capture_hard_failures_ = 0;
  capture_thread_ = std::thread(&HikCamera::capture_loop, this);
  utils::logger()->info("[HikCamera] 相机开始采集");
  return true;
}

void HikCamera::stop_capture()
{
  capture_quit_ = true;
  if (capture_thread_.joinable()) {
    capture_thread_.join();
  }

  release_camera_handle(camera_handle_);
  raw_buffer_.reset();
  capturing_ = false;
}

void HikCamera::set_camera_parameters()
{
  MV_CC_SetEnumValue(camera_handle_, "TriggerMode", MV_TRIGGER_MODE_OFF);
  MV_CC_SetEnumValue(camera_handle_, "BalanceWhiteAuto", MV_BALANCEWHITE_AUTO_CONTINUOUS);
  MV_CC_SetEnumValue(camera_handle_, "ExposureAuto", MV_EXPOSURE_AUTO_MODE_OFF);
  MV_CC_SetFloatValue(camera_handle_, "ExposureTime", exposure_us_);
  MV_CC_SetEnumValue(camera_handle_, "GainAuto", MV_GAIN_MODE_OFF);
  MV_CC_SetFloatValue(camera_handle_, "Gain", gain_);
  MV_CC_SetFloatValue(camera_handle_, "AcquisitionFrameRate", fps_);
}

cv::Mat HikCamera::convert_bayer(const cv::Mat & raw, unsigned int type)
{
  cv::Mat bgr;
  static const std::unordered_map<unsigned int, int> bayer_map = {
    {PixelType_Gvsp_BayerGR8, cv::COLOR_BayerGR2BGR},
    {PixelType_Gvsp_BayerRG8, cv::COLOR_BayerRG2BGR},
    {PixelType_Gvsp_BayerGB8, cv::COLOR_BayerGB2BGR},
    {PixelType_Gvsp_BayerBG8, cv::COLOR_BayerBG2BGR}};

  auto it = bayer_map.find(type);
  if (it != bayer_map.end()) {
    cv::cvtColor(raw, bgr, it->second);
  } else if (type == PixelType_Gvsp_Mono8) {
    cv::cvtColor(raw, bgr, cv::COLOR_GRAY2BGR);
  } else {
    bgr = raw.clone();
  }
  return bgr;
}

void HikCamera::reset_usb() const
{
  libusb_device_handle * handle = libusb_open_device_with_vid_pid(nullptr, vid_, pid_);
  if (handle) {
    libusb_reset_device(handle);
    libusb_close(handle);
  }
}

}  // namespace camera
