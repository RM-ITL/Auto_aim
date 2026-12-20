#include "hikcamera.hpp"

#include <libusb-1.0/libusb.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <MvErrorDefine.h>
#include <stdexcept>
#include <unordered_map>

#include "hik_roi_policy.hpp"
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

std::string safe_cstr(const unsigned char * buf, std::size_t max_len)
{
  if (!buf) {
    return {};
  }
  const auto * cbuf = reinterpret_cast<const char *>(buf);
  return std::string(cbuf, strnlen(cbuf, max_len));
}
}  // namespace

HikCamera::HikCamera(const app_config::CameraHikConfig & config)
: queue_(1, [this] { frame_audit_.record_queue_full(); })
{
  // 字段直接从 SubConfig 取，与原 load_config 中 yaml 字段值字节级一致。
  exposure_us_ = config.exposure_ms * 1000.0;
  gain_ = config.gain;
  fps_ = config.fps;
  target_size_ = cv::Size(config.target_width, config.target_height);
  hardware_roi_ = config.hardware_roi;
  image_topic_ = config.image_topic;

  utils::logger()->info("[HikCamera] exposure_ms       = {:.3f} ms", exposure_us_ / 1000.0);
  utils::logger()->info("[HikCamera] exposure_us       = {:.1f} us", exposure_us_);
  utils::logger()->info("[HikCamera] gain              = {:.3f}", gain_);
  utils::logger()->info("[HikCamera] fps               = {:.3f}", fps_);
  utils::logger()->info("[HikCamera] target_width      = {}", target_size_.width);
  utils::logger()->info("[HikCamera] target_height     = {}", target_size_.height);
  utils::logger()->info("[HikCamera] hardware_roi      = {}", hardware_roi_);
  utils::logger()->info("[HikCamera] image_topic       = {}", image_topic_);

  if (libusb_init(&usb_ctx_) != LIBUSB_SUCCESS) {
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
  } else if (fatal_config_error_.load()) {
    utils::logger()->error("[HikCamera] 不可恢复的相机 ROI 配置错误，拒绝启动: {}", fatal_config_error_msg_);
    if (usb_ctx_) {
      libusb_exit(usb_ctx_);
      usb_ctx_ = nullptr;
    }
    throw std::runtime_error("[HikCamera] " + fatal_config_error_msg_);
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
  if (usb_ctx_) {
    libusb_exit(usb_ctx_);
    usb_ctx_ = nullptr;
  }
  utils::logger()->info("[HikCamera] 模块已停止");
}

void HikCamera::read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp)
{
  CameraData data;
  queue_.pop(data);

  img = data.img;
  timestamp = data.timestamp;
}

bool HikCamera::read(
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

void HikCamera::stop()
{
  shutdown_ = true;
  capture_quit_ = true;
  queue_.shutdown();
}

void HikCamera::daemon_loop()
{
  while (!daemon_quit_ && !fatal_config_error_) {
    if (!capturing_ && !shutdown_) {
      utils::logger()->warn("[HikCamera] 采集异常，尝试恢复...");
      stop_capture();
      reset_usb();
      std::this_thread::sleep_for(500ms);
      if (!start_capture()) {
        if (fatal_config_error_) {
          utils::logger()->error(
            "[HikCamera] 检测到不可恢复的 ROI 配置错误，停止守护重试: {}", fatal_config_error_msg_);
          break;
        }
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

      const size_t frame_w = static_cast<size_t>(frame_info.nWidth);
      const size_t frame_h = static_cast<size_t>(frame_info.nHeight);
      const bool valid_raw_bounds =
        raw_buffer_ != nullptr && frame_w > 0 && frame_h > 0 &&
        frame_info.nFrameLen <= payload_size_ &&
        frame_w <= static_cast<size_t>(payload_size_) / frame_h &&
        frame_info.nFrameLen >= frame_w * frame_h;
      if (!valid_raw_bounds) {
        utils::logger()->error(
          "[HikCamera] 异常帧头越界 ({}x{}, frame_len={}, payload_size={})，中止采集并触发重配",
          frame_info.nWidth, frame_info.nHeight, frame_info.nFrameLen, payload_size_);
        timer.set_success(false);
        capturing_ = false;
        break;
      }

      cv::Mat raw_image(frame_info.nHeight, frame_info.nWidth, CV_8UC1, raw_buffer_.get());
      cv::Mat bgr_image = convert_bayer(raw_image, frame_info.enPixelType);
      if (bgr_image.size() == target_size_) {
        // 尺寸已一致：跳过 cv::resize 并直接移动独立矩阵，零拷贝、零纵横比畸变
        queue_.push({std::move(bgr_image), timestamp});
      } else if (hardware_roi_) {
        // hardware_roi=true 时严禁静默软件缩放：帧尺寸与目标不符说明 ROI 异常，中止本次采集触发重配
        utils::logger()->error(
          "[HikCamera] hardware_roi=true 但收到异常帧尺寸 {}x{} != target={}x{}，拒绝软件缩放并中止采集",
          bgr_image.cols, bgr_image.rows, target_size_.width, target_size_.height);
        timer.set_success(false);
        capturing_ = false;
        break;
      } else {
        if (!aspect_distortion_warned_ && bgr_image.cols > 0 && bgr_image.rows > 0 &&
            target_size_.width > 0 && target_size_.height > 0) {
          const double sx = static_cast<double>(target_size_.width) / bgr_image.cols;
          const double sy = static_cast<double>(target_size_.height) / bgr_image.rows;
          const double max_s = std::max(sx, sy);
          if (max_s > 0.0 && std::abs(sx - sy) / max_s > 0.01) {
            aspect_distortion_warned_ = true;
            utils::logger()->error(
              "[HikCamera] 检测到非等比软件拉伸: sensor={}x{} -> target={}x{} "
              "(sx={:.4f}, sy={:.4f})，会破坏内参 fx≈fy 与装甲板几何！请将 target 改为原生尺寸"
              "或开启 camera.parameters.hardware_roi: true 并重新标定",
              bgr_image.cols, bgr_image.rows, target_size_.width, target_size_.height, sx, sy);
          }
        }
        cv::Mat resized;
        cv::resize(bgr_image, resized, target_size_, 0, 0, cv::INTER_LINEAR);
        queue_.push({std::move(resized), timestamp});
      }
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

  const MV_CC_DEVICE_INFO * dev_info = device_list.pDeviceInfo[0];
  if (dev_info && dev_info->nTLayerType == MV_USB_DEVICE) {
    const auto & usb_info = dev_info->SpecialInfo.stUsb3VInfo;
    usb_vid_ = usb_info.idVendor;
    usb_pid_ = usb_info.idProduct;
    model_name_ = safe_cstr(usb_info.chModelName, INFO_MAX_BUFFER_SIZE);
    usb_serial_ = safe_cstr(usb_info.chSerialNumber, INFO_MAX_BUFFER_SIZE);
    utils::logger()->info(
      "[HikCamera] 检测到 USB 相机: model='{}' serial='{}' vid:pid={:04x}:{:04x}",
      model_name_, usb_serial_, usb_vid_, usb_pid_);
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

  std::string param_error;
  const auto param_status = set_camera_parameters(param_error);
  if (param_status != ParamApplyStatus::Ok) {
    utils::logger()->error("[HikCamera] 相机参数/ROI 配置失败: {}", param_error);
    release_camera_handle(camera_handle_);
    if (param_status == ParamApplyStatus::FatalConfigError) {
      fatal_config_error_msg_ = param_error;
      fatal_config_error_ = true;
    }
    return false;
  }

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
  aspect_distortion_warned_ = false;
  consecutive_capture_no_data_ = 0;
  consecutive_capture_hard_failures_ = 0;
  // 先置位 capturing_ 再拉起采集线程，杜绝 daemon_thread_ 抢先调度误判采集异常强拆 USB
  capturing_ = true;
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

HikCamera::ParamApplyStatus HikCamera::set_camera_parameters(std::string & error_out)
{
  // Step 1: 严格按 GenICam 顺序先检查并在非零时清零 OffsetX/Y（避免满画幅下只读寄存器返回 MV_E_ACCESS_DENIED）
  MVCC_INTVALUE init_ox{};
  MVCC_INTVALUE init_oy{};
  const int ret_init_ox = MV_CC_GetIntValue(camera_handle_, "OffsetX", &init_ox);
  const int ret_init_oy = MV_CC_GetIntValue(camera_handle_, "OffsetY", &init_oy);
  if (ret_init_ox != MV_OK || ret_init_oy != MV_OK) {
    error_out = "读取初始 OffsetX/Y 失败";
    utils::logger()->error(
      "[HikCamera] 读取初始 OffsetX/Y 失败 (ret_ox=0x{:08x}, ret_oy=0x{:08x})",
      static_cast<unsigned int>(ret_init_ox), static_cast<unsigned int>(ret_init_oy));
    return ParamApplyStatus::TransientError;
  }
  if (init_ox.nCurValue != 0) {
    const int ret_ox0 = MV_CC_SetIntValue(camera_handle_, "OffsetX", 0);
    if (ret_ox0 != MV_OK) {
      error_out = "清零 OffsetX 失败";
      utils::logger()->error(
        "[HikCamera] 清零 OffsetX 失败 (cur={}, ret_ox=0x{:08x})",
        init_ox.nCurValue, static_cast<unsigned int>(ret_ox0));
      return ParamApplyStatus::TransientError;
    }
  }
  if (init_oy.nCurValue != 0) {
    const int ret_oy0 = MV_CC_SetIntValue(camera_handle_, "OffsetY", 0);
    if (ret_oy0 != MV_OK) {
      error_out = "清零 OffsetY 失败";
      utils::logger()->error(
        "[HikCamera] 清零 OffsetY 失败 (cur={}, ret_oy=0x{:08x})",
        init_oy.nCurValue, static_cast<unsigned int>(ret_oy0));
      return ParamApplyStatus::TransientError;
    }
  }

  // Step 2: 查询真实满画幅上限与步进
  MVCC_INTVALUE width_info{};
  MVCC_INTVALUE height_info{};
  const int ret_get_w = MV_CC_GetIntValue(camera_handle_, "Width", &width_info);
  const int ret_get_h = MV_CC_GetIntValue(camera_handle_, "Height", &height_info);
  if (ret_get_w != MV_OK || ret_get_h != MV_OK) {
    error_out = "查询传感器 Width/Height 范围失败";
    utils::logger()->error(
      "[HikCamera] 查询传感器 Width/Height 失败 (ret_w=0x{:08x}, ret_h=0x{:08x})",
      static_cast<unsigned int>(ret_get_w), static_cast<unsigned int>(ret_get_h));
    return ParamApplyStatus::TransientError;
  }

  sensor_max_width_ = static_cast<int>(width_info.nMax);
  sensor_max_height_ = static_cast<int>(height_info.nMax);

  const RoiAxisSpec w_spec{width_info.nMin, width_info.nMax, width_info.nInc};
  const RoiAxisSpec h_spec{height_info.nMin, height_info.nMax, height_info.nInc};

  // Step 3: 规划并写入目标 Width/Height（hardware_roi=false 时显式写回满画幅；hardware_roi=true 时严格匹配步进与范围）
  RoiPlan roi_plan = plan_roi_dimensions(
    hardware_roi_, target_size_.width, target_size_.height, w_spec, h_spec);
  if (!roi_plan.ok) {
    error_out = roi_plan.error;
    return roi_plan.fatal_config_error ? ParamApplyStatus::FatalConfigError
                                       : ParamApplyStatus::TransientError;
  }

  if (width_info.nCurValue != roi_plan.width) {
    const int ret_w = MV_CC_SetIntValue(camera_handle_, "Width", roi_plan.width);
    if (ret_w != MV_OK) {
      error_out = "写入 Width 失败";
      utils::logger()->error(
        "[HikCamera] 设置 Width={} 失败 (cur={}, ret_w=0x{:08x})",
        roi_plan.width, width_info.nCurValue, static_cast<unsigned int>(ret_w));
      return ParamApplyStatus::TransientError;
    }
  }
  if (height_info.nCurValue != roi_plan.height) {
    const int ret_h = MV_CC_SetIntValue(camera_handle_, "Height", roi_plan.height);
    if (ret_h != MV_OK) {
      error_out = "写入 Height 失败";
      utils::logger()->error(
        "[HikCamera] 设置 Height={} 失败 (cur={}, ret_h=0x{:08x})",
        roi_plan.height, height_info.nCurValue, static_cast<unsigned int>(ret_h));
      return ParamApplyStatus::TransientError;
    }
  }

  // Step 4: hardware_roi=true 时重新查询 OffsetX/Y（此时 nMax 已释放）并居中写入，已匹配则跳过写入避免只读报错
  if (hardware_roi_) {
    MVCC_INTVALUE ox_info{};
    MVCC_INTVALUE oy_info{};
    const int ret_get_ox = MV_CC_GetIntValue(camera_handle_, "OffsetX", &ox_info);
    const int ret_get_oy = MV_CC_GetIntValue(camera_handle_, "OffsetY", &oy_info);
    if (ret_get_ox != MV_OK || ret_get_oy != MV_OK) {
      error_out = "查询 OffsetX/Y 范围失败";
      utils::logger()->error(
        "[HikCamera] 查询 OffsetX/Y 失败 (ret_ox=0x{:08x}, ret_oy=0x{:08x})",
        static_cast<unsigned int>(ret_get_ox), static_cast<unsigned int>(ret_get_oy));
      return ParamApplyStatus::TransientError;
    }

    roi_plan = compute_centered_offsets(
      roi_plan, w_spec, h_spec,
      RoiAxisSpec{ox_info.nMin, ox_info.nMax, ox_info.nInc},
      RoiAxisSpec{oy_info.nMin, oy_info.nMax, oy_info.nInc});
    if (!roi_plan.ok) {
      error_out = roi_plan.error;
      return ParamApplyStatus::TransientError;
    }

    if (ox_info.nCurValue != roi_plan.offset_x) {
      const int ret_ox = MV_CC_SetIntValue(camera_handle_, "OffsetX", roi_plan.offset_x);
      if (ret_ox != MV_OK) {
        error_out = "写入居中 OffsetX 失败";
        utils::logger()->error(
          "[HikCamera] 设置 OffsetX={} 失败 (cur={}, ret_ox=0x{:08x})",
          roi_plan.offset_x, ox_info.nCurValue, static_cast<unsigned int>(ret_ox));
        return ParamApplyStatus::TransientError;
      }
    }
    if (oy_info.nCurValue != roi_plan.offset_y) {
      const int ret_oy = MV_CC_SetIntValue(camera_handle_, "OffsetY", roi_plan.offset_y);
      if (ret_oy != MV_OK) {
        error_out = "写入居中 OffsetY 失败";
        utils::logger()->error(
          "[HikCamera] 设置 OffsetY={} 失败 (cur={}, ret_oy=0x{:08x})",
          roi_plan.offset_y, oy_info.nCurValue, static_cast<unsigned int>(ret_oy));
        return ParamApplyStatus::TransientError;
      }
    }
  }

  // Step 5: 读回当前生效寄存器值并与预期 ROI 严格比对
  MVCC_INTVALUE cur_w{}, cur_h{}, cur_ox{}, cur_oy{};
  const int ret_rb_w = MV_CC_GetIntValue(camera_handle_, "Width", &cur_w);
  const int ret_rb_h = MV_CC_GetIntValue(camera_handle_, "Height", &cur_h);
  const int ret_rb_ox = MV_CC_GetIntValue(camera_handle_, "OffsetX", &cur_ox);
  const int ret_rb_oy = MV_CC_GetIntValue(camera_handle_, "OffsetY", &cur_oy);
  if (ret_rb_w != MV_OK || ret_rb_h != MV_OK || ret_rb_ox != MV_OK || ret_rb_oy != MV_OK) {
    error_out = "读回生效 ROI 寄存器失败";
    utils::logger()->error(
      "[HikCamera] 读回 ROI 寄存器失败 (w=0x{:08x}, h=0x{:08x}, ox=0x{:08x}, oy=0x{:08x})",
      static_cast<unsigned int>(ret_rb_w), static_cast<unsigned int>(ret_rb_h),
      static_cast<unsigned int>(ret_rb_ox), static_cast<unsigned int>(ret_rb_oy));
    return ParamApplyStatus::TransientError;
  }

  const RoiReadback actual{cur_w.nCurValue, cur_h.nCurValue, cur_ox.nCurValue, cur_oy.nCurValue};
  if (!verify_roi_readback(roi_plan, actual, error_out)) {
    utils::logger()->error("[HikCamera] {}", error_out);
    return ParamApplyStatus::TransientError;
  }

  utils::logger()->info(
    "[HikCamera] 传感器满画幅={}x{} | 生效ROI={}x{}+({},{}) | 目标输出={}x{} | hardware_roi={}",
    sensor_max_width_, sensor_max_height_,
    actual.width, actual.height, actual.offset_x, actual.offset_y,
    target_size_.width, target_size_.height, hardware_roi_);

  MV_CC_SetEnumValue(camera_handle_, "TriggerMode", MV_TRIGGER_MODE_OFF);
  MV_CC_SetEnumValue(camera_handle_, "BalanceWhiteAuto", MV_BALANCEWHITE_AUTO_CONTINUOUS);
  MV_CC_SetEnumValue(camera_handle_, "ExposureAuto", MV_EXPOSURE_AUTO_MODE_OFF);
  MV_CC_SetFloatValue(camera_handle_, "ExposureTime", exposure_us_);
  MV_CC_SetEnumValue(camera_handle_, "GainAuto", MV_GAIN_MODE_OFF);
  MV_CC_SetFloatValue(camera_handle_, "Gain", gain_);

  // 显式开启帧率控制，并按当前曝光允许的 [fMin, fMax] 钳位写入，避免超界被静默忽略或跑飞
  const int ret_en = MV_CC_SetBoolValue(camera_handle_, "AcquisitionFrameRateEnable", true);
  if (ret_en != MV_OK) {
    utils::logger()->warn(
      "[HikCamera] 开启 AcquisitionFrameRateEnable 失败 ret=0x{:08x}",
      static_cast<unsigned int>(ret_en));
  }
  double effective_fps = fps_;
  MVCC_FLOATVALUE fps_range{};
  if (MV_CC_GetFloatValue(camera_handle_, "AcquisitionFrameRate", &fps_range) == MV_OK &&
      fps_range.fMax >= fps_range.fMin) {
    const double clamped = std::clamp(
      fps_, static_cast<double>(fps_range.fMin), static_cast<double>(fps_range.fMax));
    if (std::abs(clamped - fps_) > 1e-3) {
      utils::logger()->warn(
        "[HikCamera] 目标帧率 {:.2f} fps 超出当前曝光允许范围 [{:.2f}, {:.2f}]，已钳位至 {:.2f} fps",
        fps_, fps_range.fMin, fps_range.fMax, clamped);
    }
    effective_fps = clamped;
  }
  const int ret_fps = MV_CC_SetFloatValue(
    camera_handle_, "AcquisitionFrameRate", static_cast<float>(effective_fps));
  if (ret_fps != MV_OK) {
    utils::logger()->warn(
      "[HikCamera] 设置 AcquisitionFrameRate={:.2f} 失败 ret=0x{:08x}",
      effective_fps, static_cast<unsigned int>(ret_fps));
  }
  return ParamApplyStatus::Ok;
}

cv::Mat HikCamera::convert_bayer(const cv::Mat & raw, unsigned int type)
{
  cv::Mat bgr;
  // OpenCV 的 COLOR_Bayer*2BGR 按 2x2 阵列第 2 行第 2-3 像素命名，与 GenICam/MVS 命名互为对角翻转：
  // GenICam BayerRG8 (RG/GB) 必须用 cv::COLOR_BayerBG2BGR 才输出真实 BGR (ch0=B, ch1=G, ch2=R)。
  static const std::unordered_map<unsigned int, int> bayer_map = {
    {PixelType_Gvsp_BayerGR8, cv::COLOR_BayerGB2BGR},
    {PixelType_Gvsp_BayerRG8, cv::COLOR_BayerBG2BGR},
    {PixelType_Gvsp_BayerGB8, cv::COLOR_BayerGR2BGR},
    {PixelType_Gvsp_BayerBG8, cv::COLOR_BayerRG2BGR}};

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
  if (usb_vid_ == 0 || usb_pid_ == 0) {
    utils::logger()->warn(
      "[HikCamera] 尚未从 MV_CC_EnumDevices 捕获真实 USB VID:PID，跳过 libusb reset");
    return;
  }

  if (!usb_ctx_) {
    utils::logger()->warn("[HikCamera] 独立 libusb 上下文未初始化，跳过 USB reset");
    return;
  }

  libusb_device_handle * handle = libusb_open_device_with_vid_pid(usb_ctx_, usb_vid_, usb_pid_);
  if (!handle) {
    utils::logger()->warn(
      "[HikCamera] libusb 未能打开设备 {:04x}:{:04x} (model='{}', serial='{}')，无法执行 USB reset",
      usb_vid_, usb_pid_, model_name_, usb_serial_);
    return;
  }

  const int rc = libusb_reset_device(handle);
  if (rc != LIBUSB_SUCCESS) {
    utils::logger()->warn(
      "[HikCamera] libusb_reset_device({:04x}:{:04x}) 失败: {}",
      usb_vid_, usb_pid_, libusb_error_name(rc));
  } else {
    utils::logger()->info(
      "[HikCamera] 已执行 USB reset ({:04x}:{:04x}, serial='{}')",
      usb_vid_, usb_pid_, usb_serial_);
  }
  libusb_close(handle);
}

}  // namespace camera
