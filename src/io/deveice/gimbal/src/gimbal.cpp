#include "gimbal.hpp"

#include <cmath>

#include "logger.hpp"
#include "math_tools.hpp"

namespace io
{
Gimbal::Gimbal(const app_config::GimbalConfig & config)
{
  const std::string & com_port = config.com_port;

  utils::logger()->info("[Gimbal] com_port              = {}", com_port);
  utils::logger()->info("[Gimbal] baud                  = {} (from yaml)", config.baud);

  // q_calib: SubConfig 为 std::optional<Eigen::Quaterniond>；缺则保留 nullopt，
  // 与原 if (q_calib_node) 分支等价。
  if (config.q_calib) {
    q_calib_ = config.q_calib->normalized();
    utils::logger()->info("[Gimbal] q_calib.w             = {:.6f}", q_calib_.w());
    utils::logger()->info("[Gimbal] q_calib.x             = {:.6f}", q_calib_.x());
    utils::logger()->info("[Gimbal] q_calib.y             = {:.6f}", q_calib_.y());
    utils::logger()->info("[Gimbal] q_calib.z             = {:.6f}", q_calib_.z());
  } else {
    // 默认单位四元数（不校正）
    q_calib_ = Eigen::Quaterniond::Identity();
    utils::logger()->warn("[Gimbal] q_calib               = identity (missing q_calib)");
  }

  try {
    serial_.setPort(com_port);
    auto timeout = serial::Timeout::simpleTimeout(50);
    serial_.setTimeout(timeout);
    serial_.open();
    serial_.setBaudrate(config.baud);
  } catch (const std::exception & e) {
    utils::logger()->error("[Gimbal] Failed to open serial: {}", e.what());
    throw;
  }

  // 图像<->IMU 偏移 Δt(秒) → duration。默认 0，标定后写入 config。
  image_imu_offset_ = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
    std::chrono::duration<double>(config.image_imu_offset));
  utils::logger()->info("[Gimbal] image_imu_offset      = {:.6f} s", config.image_imu_offset);

  thread_ = std::thread(&Gimbal::read_thread, this);
  utils::logger()->info("[Gimbal] Gimbal initialized.");
}

Gimbal::~Gimbal()
{
  stop();
  if (thread_.joinable()) thread_.join();
  serial_.close();
}

void Gimbal::stop()
{
  quit_ = true;  // read_thread 在 read_serial 超时(≤50ms)后退出；q() 不再阻塞，无需唤醒队列。
}

GimbalMode Gimbal::mode() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return mode_;
}

GimbalState Gimbal::state() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return state_;
}

bool Gimbal::has_fresh_state(double timeout_s) const
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (!has_rx_state_ || reconnecting_.load()) {
    return false;
  }
  const double age =
    std::chrono::duration<double>(std::chrono::steady_clock::now() - last_rx_time_).count();
  return std::isfinite(age) && age >= 0.0 && age <= timeout_s;
}

std::string Gimbal::str(GimbalMode mode) const
{
  switch (mode) {
    case GimbalMode::IDLE:
      return "IDLE";
    case GimbalMode::AUTO_AIM:
      return "AUTO_AIM";
    case GimbalMode::SMALL_BUFF:
      return "SMALL_BUFF";
    case GimbalMode::BIG_BUFF:
      return "BIG_BUFF";
    default:
      return "INVALID";
  }
}

Eigen::Quaterniond Gimbal::q(std::chrono::steady_clock::time_point t)
{
  // 遗留接口(供 now 查询等非 EKF 路径)：二分插值，失败退到最近样本(而非 identity)。
  auto o = imu_buffer_.interpolate(t);
  return o ? *o : imu_buffer_.newest_or_identity();
}

std::optional<Eigen::Quaterniond> Gimbal::q_for_image(std::chrono::steady_clock::time_point image_t)
{
  // 把图像戳回退 Δt(图像<->IMU 偏移校正)，再二分插值到该曝光时刻。
  // 无有效样本 → 返回 nullopt(不注入 identity)，并计数 + 限频告警，让上层丢帧。
  auto o = imu_buffer_.interpolate(image_t - image_imu_offset_);
  if (!o) {
    interp_fail_count_++;
    auto now = std::chrono::steady_clock::now();
    if (now - last_interp_warn_ > std::chrono::seconds(1)) {
      utils::logger()->warn(
        "[Gimbal] q_for_image 无有效 IMU 样本，丢帧(累计 {} 次)——检查 IMU 是否迟到/断流或时钟偏移",
        interp_fail_count_);
      last_interp_warn_ = now;
    }
  }
  return o;
}


void Gimbal::push_quaternion(const Eigen::Quaterniond& q, std::chrono::steady_clock::time_point t)
{
  imu_buffer_.push(q, t);
}

// size_t Gimbal::queue_size() const
// {
//   return queue_.size();  // ThreadSafeQueue需要有size()方法
// }

void Gimbal::send(io::VisionToGimbal VisionToGimbal)
{
  tx_data_.mode = VisionToGimbal.mode;
  tx_data_.yaw = VisionToGimbal.yaw;
  tx_data_.yaw_vel = VisionToGimbal.yaw_vel;
  tx_data_.yaw_acc = VisionToGimbal.yaw_acc;
  tx_data_.pitch = VisionToGimbal.pitch;
  tx_data_.pitch_vel = VisionToGimbal.pitch_vel;
  tx_data_.pitch_acc = VisionToGimbal.pitch_acc;

  if (reconnecting_ || !serial_.isOpen()) return;  // 重连中或串口未打开时直接返回

  std::lock_guard<std::mutex> lock(serial_mutex_);  // 加锁保护串口写
  try {
    serial_.write(reinterpret_cast<uint8_t *>(&tx_data_), sizeof(tx_data_));
  } catch (const std::exception & e) {
    utils::logger()->warn("[Gimbal] Failed to write serial: {}", e.what());
  }
}

void Gimbal::send(
  bool control, bool fire, float yaw, float yaw_vel, float yaw_acc, float pitch, float pitch_vel,
  float pitch_acc)
{
  tx_data_.mode = control ? (fire ? 2 : 1) : 0;
  tx_data_.yaw = yaw;
  tx_data_.yaw_vel = yaw_vel;
  tx_data_.yaw_acc = yaw_acc;
  tx_data_.pitch = pitch;
  tx_data_.pitch_vel = pitch_vel;
  tx_data_.pitch_acc = pitch_acc;

  if (reconnecting_ || !serial_.isOpen()) return;  // 重连中或串口未打开时直接返回

  std::lock_guard<std::mutex> lock(serial_mutex_);  // 加锁保护串口写
  try {
    serial_.write(reinterpret_cast<uint8_t *>(&tx_data_), sizeof(tx_data_));
  } catch (const std::exception & e) {
    utils::logger()->warn("[Gimbal] Failed to write serial: {}", e.what());
  }
}

int Gimbal::read_serial(uint8_t * buffer, size_t size)
{
  try {
    return serial_.read(buffer, size) == size ? 1 : 0;  // 1=成功, 0=超时无数据
  } catch (const std::exception & e) {
    return -1;  // 设备异常（拔掉、断开等）
  }
}

void Gimbal::read_thread()
{
  utils::logger()->info("[Gimbal] read_thread started.");
  int error_count = 0;

  while (!quit_) {
    if (error_count > 100) {  // 降低阈值，只有真正的错误才累加
      error_count = 0;
      utils::logger()->warn("[Gimbal] Too many errors, attempting to reconnect...");
      reconnect();
      continue;
    }

    // 读取帧头
    int ret = read_serial(reinterpret_cast<uint8_t *>(&rx_data_), sizeof(rx_data_.head));
    if (ret == -1) {
      error_count++;  // 设备异常（拔掉、断开），累加错误触发重连
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      continue;
    }
    if (ret == 0) {
      // 超时无数据是正常的（电控未发送），不累加错误
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      continue;
    }

    // 验证帧头为 'G', 'V'
    if (rx_data_.head[0] != 'G' || rx_data_.head[1] != 'V') {
      error_count++;  // 收到错误数据，累加错误
      continue;
    }

    // 读取除帧头外的剩余数据
    if (read_serial(
          reinterpret_cast<uint8_t *>(&rx_data_) + sizeof(rx_data_.head),
          sizeof(rx_data_) - sizeof(rx_data_.head)) != 1) {
      error_count++;  // 帧头对了但读不到后续数据，累加错误
      continue;
    }

    // 验证帧尾为 'G'
    if (rx_data_.tail != 'G') {
      error_count++;  // 帧尾校验失败，累加错误
      // utils::logger()->debug(
      //   "[Gimbal] Frame tail check failed. Expected 'G'(0x47), got 0x{:02X}. "
      //   "Received data size: {} bytes. Data: mode={}",
      //   static_cast<unsigned char>(rx_data_.tail), sizeof(rx_data_),
      //   rx_data_.mode);
      continue;
    }

    // 校验数值有限性与非零四元数，防止损坏串口帧污染 EKF 与姿态缓冲
    const float q0 = rx_data_.q[0];
    const float q1 = rx_data_.q[1];
    const float q2 = rx_data_.q[2];
    const float q3 = rx_data_.q[3];
    const double q_norm_sq =
      static_cast<double>(q0) * q0 + static_cast<double>(q1) * q1 +
      static_cast<double>(q2) * q2 + static_cast<double>(q3) * q3;
    if (
      !std::isfinite(rx_data_.yaw) || !std::isfinite(rx_data_.yaw_vel) ||
      !std::isfinite(rx_data_.pitch) || !std::isfinite(rx_data_.pitch_vel) ||
      !std::isfinite(rx_data_.bullet_speed) || !std::isfinite(q_norm_sq) ||
      q_norm_sq < 1e-6) {
      error_count++;
      continue;
    }

    // 数据包有效，清空错误计数
    error_count = 0;

    // 更新云台状态
    const auto rx_now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(mutex_);

    state_.yaw = rx_data_.yaw;
    state_.yaw_vel = rx_data_.yaw_vel;
    state_.pitch = rx_data_.pitch;
    state_.pitch_vel = rx_data_.pitch_vel;
    state_.bullet_speed = rx_data_.bullet_speed;
    state_.bullet_count = rx_data_.bullet_count;
    has_rx_state_ = true;
    last_rx_time_ = rx_now;

    Eigen::Quaterniond q_converted(q0, q1, q2, q3);

    // 使用标定四元数校正下位机IMU四元数
    Eigen::Quaterniond q_corrected = (q_calib_ * q_converted).normalized();

    // 推入校正后的四元数供 q()/q_for_image() 插值使用
    imu_buffer_.push(q_corrected, rx_now);

    // utils::logger()->debug(
    //     "[Gimbal] 原始: w:{:.3f}, x:{:.3f}, y:{:.3f}, z:{:.3f} -> 校正后: w:{:.3f}, x:{:.3f}, y:{:.3f}, z:{:.3f}",
    //     q0, q1, q2, q3,
    //     q_corrected.w(), q_corrected.x(), q_corrected.y(), q_corrected.z());
    

    switch (rx_data_.mode) {
      case 0:
        mode_ = GimbalMode::IDLE;
        break;
      case 1:
        mode_ = GimbalMode::AUTO_AIM;
        break;
      case 2:
        mode_ = GimbalMode::SMALL_BUFF;
        break;
      case 3:
        mode_ = GimbalMode::BIG_BUFF;
        break;
      default:
        mode_ = GimbalMode::IDLE;
        utils::logger()->warn("[Gimbal] Invalid mode: {}", rx_data_.mode);
        break;
    }
  }

  utils::logger()->info("[Gimbal] read_thread stopped.");
}

void Gimbal::reconnect()
{
  reconnecting_ = true;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    has_rx_state_ = false;
    imu_buffer_.clear();
  }

  while (!quit_) {
    utils::logger()->warn("[Gimbal] 尝试重连: {} ...", serial_.getPort());
    try {
      std::lock_guard<std::mutex> lock(serial_mutex_);
      serial_.close();
    } catch (...) {
    }

    std::this_thread::sleep_for(std::chrono::seconds(2));
    if (quit_) break;

    try {
      std::lock_guard<std::mutex> lock(serial_mutex_);
      serial_.open();
      utils::logger()->info("[Gimbal] 重连成功: {}", serial_.getPort());
      reconnecting_ = false;
      return;
    } catch (const std::exception & e) {
      utils::logger()->warn("[Gimbal] 重连失败: {}", e.what());
    }
  }

  reconnecting_ = false;
}

}  // namespace Gimbal
