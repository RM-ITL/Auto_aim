#ifndef IO__GIMBAL_HPP
#define IO__GIMBAL_HPP

#include <Eigen/Geometry>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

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


static_assert(sizeof(GimbalToVision) == 42);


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


static_assert(sizeof(VisionToGimbal) == 28);

enum class GimbalProtocolMode
{
  Legacy,  // 默认：42B RX / 28B TX，与现役下位机 100% 字节级兼容
  Crc16,   // 可选 v2：尾字节前附 2B 小端 CRC16（44B RX / 30B TX）
};

struct GimbalStats
{
  uint64_t rx_ok = 0;
  uint64_t rx_err = 0;
  uint64_t tx_ok = 0;
  uint64_t tx_err = 0;
  uint64_t reconnect_count = 0;
  bool connected = false;
};

// 纯字节编解码与安全消毒工具（供 Gimbal 主链与离线单元测试共用，无串口硬件依赖）
VisionToGimbal sanitize_tx_packet(VisionToGimbal pkt);
std::vector<uint8_t> encode_tx_frame(const VisionToGimbal & pkt, GimbalProtocolMode mode);
bool decode_rx_frame(
  const uint8_t * frame, size_t len, GimbalProtocolMode mode, GimbalToVision & out);
// 1 字节滑动窗口帧同步读取器：read_bytes(buf, n) 返回 1=成功, 0=超时, -1=设备异常。
// 返回值：1=解出合法帧, 0=超时无数据, -1=设备异常, -2=帧校验/CRC/尾字节/有限性失败。
int read_synced_rx_frame(
  const std::function<int(uint8_t *, size_t)> & read_bytes,
  GimbalProtocolMode mode,
  GimbalToVision & out);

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

  /// 连发 mode=0 安全停控帧（须在规划线程退出后或退出前调用，确保下位机释放控制权）
  void send_safe_stop(int repeat = 3, float hold_yaw = 0.0f, float hold_pitch = 0.0f);

  GimbalStats stats() const;
  double tx_heartbeat_hz() const { return tx_heartbeat_hz_; }

  void push_quaternion(const Eigen::Quaterniond& q, std::chrono::steady_clock::time_point t);

  // size_t queue_size() const;

private:
  serial::Serial serial_;
  std::mutex serial_mutex_;  // 保护串口读写操作
  std::atomic<bool> reconnecting_ = false;  // 重连标志

  std::thread thread_;
  std::atomic<bool> quit_ = false;
  mutable std::mutex mutex_;

  GimbalProtocolMode protocol_mode_{GimbalProtocolMode::Legacy};
  double rx_silence_reconnect_sec_{2.0};
  double tx_heartbeat_hz_{20.0};

  std::atomic<uint64_t> rx_ok_{0};
  std::atomic<uint64_t> rx_err_{0};
  std::atomic<uint64_t> tx_ok_{0};
  std::atomic<uint64_t> tx_err_{0};
  std::atomic<uint64_t> reconnect_count_{0};
  std::atomic<bool> safe_stop_sent_{false};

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
