#ifndef IO__GIMBAL_HPP
#define IO__GIMBAL_HPP

#include <Eigen/Geometry>
#include <atomic>
#include <chrono>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <tuple>

#include "app_config/app_config.hpp"
#include "imu_snapshot_buffer.hpp"
#include "serial/serial.h"
#include "thread_safe_queue.hpp"

namespace io
{


struct GimbalCommand
{
  bool control;
  bool shoot;
  float yaw;
  float pitch;
};

struct __attribute__((packed)) GimbalToVision
{
  uint8_t head[2] = {'G', 'V'};
  uint8_t mode ;  // 0: 空闲, 1: 自瞄, 2: 小符, 3: 大符
  float q[4];    // wxyz顺序
  float yaw;      // 绝对弧度值
  float yaw_vel;
  float pitch;    // 绝对弧度值
  float pitch_vel;
  float bullet_speed;
  uint16_t bullet_count;  // 子弹累计发送次数
  uint8_t tail = 'G';
};


static_assert(sizeof(GimbalToVision) <= 64);


struct __attribute__((packed)) VisionToGimbal
{
  uint8_t head[2] = {'V', 'G'};
  uint8_t mode;  // 0: 不控制, 1: 控制云台但不开火，2: 控制云台且开火
  float yaw;    // 绝对弧度值
  float yaw_vel;
  float yaw_acc;
  float pitch;    // 绝对弧度值
  float pitch_vel;
  float pitch_acc;
  uint8_t tail= 'V';
};


static_assert(sizeof(VisionToGimbal) <= 64);

enum class GimbalMode
{
  IDLE,        // 空闲
  AUTO_AIM,    // 自瞄
  SMALL_BUFF,  // 小符
  BIG_BUFF     // 大符
};

struct GimbalState
{
  float yaw;
  float yaw_vel;
  float pitch;
  float pitch_vel;
  float bullet_speed;
  uint16_t bullet_count;
};

class Gimbal
{
public:
  Gimbal(const app_config::GimbalConfig & config);

  ~Gimbal();

  /// 停止 gimbal，唤醒阻塞在 q() 中的线程
  void stop();

  GimbalMode mode() const;
  GimbalState state() const;
  bool has_fresh_state(double timeout_s = 0.3) const;
  std::string str(GimbalMode mode) const;
  Eigen::Quaterniond q(std::chrono::steady_clock::time_point t);

  /// 用图像时间戳查询曝光时刻姿态：内部按 (t - image_imu_offset_) 二分插值。
  /// 无有效包围/clamp 样本时返回 std::nullopt —— 调用方应丢弃该帧，不要用错误姿态更新 EKF。
  std::optional<Eigen::Quaterniond> q_for_image(std::chrono::steady_clock::time_point image_t);

  void send(
    bool control, bool fire, float yaw, float yaw_vel, float yaw_acc, float pitch, float pitch_vel,
    float pitch_acc);

  void send(io::VisionToGimbal VisionToGimbal);

  void push_quaternion(const Eigen::Quaterniond& q, std::chrono::steady_clock::time_point t);

  // size_t queue_size() const;

private:
  serial::Serial serial_;
  std::mutex serial_mutex_;  // 保护串口读写操作
  std::atomic<bool> reconnecting_ = false;  // 重连标志

  std::thread thread_;
  std::atomic<bool> quit_ = false;
  mutable std::mutex mutex_;

  GimbalToVision rx_data_;
  VisionToGimbal tx_data_;

  GimbalMode mode_{GimbalMode::IDLE};
  GimbalState state_{};
  bool has_rx_state_{false};
  std::chrono::steady_clock::time_point last_rx_time_{};
  // 姿态插值缓冲：非破坏性二分查找 + 小间隙 clamp，取代旧的破坏性队列 + identity 兜底。
  tools::ImuSnapshotBuffer imu_buffer_{1000, 0.010};

  // IMU外参标定四元数：q_corrected = q_calib_ * q_lower
  Eigen::Quaterniond q_calib_;

  // 图像<->IMU 相对时间偏移 Δt，q_for_image 查询时从图像戳里减去。
  std::chrono::steady_clock::duration image_imu_offset_{std::chrono::steady_clock::duration::zero()};

  // q_for_image 插值失败(丢帧)统计与限频告警（仅检测线程访问，无需加锁）。
  uint64_t interp_fail_count_{0};
  std::chrono::steady_clock::time_point last_interp_warn_{};

  // 返回值: 1=成功, 0=超时无数据, -1=设备异常
  int read_serial(uint8_t * buffer, size_t size);
  void read_thread();
  void reconnect();
};

}  // namespace io

#endif  // IO__GIMBAL_HPP
