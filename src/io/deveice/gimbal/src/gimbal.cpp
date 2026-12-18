#include "gimbal.hpp"

#include <cmath>
#include <cstring>

#include "crc.hpp"
#include "logger.hpp"
#include "math_tools.hpp"

namespace io
{
namespace
{
constexpr size_t kLegacyRxSize = sizeof(GimbalToVision);      // 42
constexpr size_t kCrc16RxSize = sizeof(GimbalToVision) + 2;   // 44
constexpr size_t kLegacyTxSize = sizeof(VisionToGimbal);      // 28
constexpr size_t kCrc16TxSize = sizeof(VisionToGimbal) + 2;   // 30

bool rx_fields_valid(const GimbalToVision & pkt)
{
  const double q_norm_sq =
    static_cast<double>(pkt.q[0]) * pkt.q[0] + static_cast<double>(pkt.q[1]) * pkt.q[1] +
    static_cast<double>(pkt.q[2]) * pkt.q[2] + static_cast<double>(pkt.q[3]) * pkt.q[3];
  return std::isfinite(pkt.yaw) && std::isfinite(pkt.yaw_vel) &&
         std::isfinite(pkt.pitch) && std::isfinite(pkt.pitch_vel) &&
         std::isfinite(pkt.bullet_speed) && std::isfinite(q_norm_sq) &&
         q_norm_sq >= 1e-6;
}
}  // namespace

VisionToGimbal sanitize_tx_packet(VisionToGimbal pkt)
{
  pkt.head[0] = 'V';
  pkt.head[1] = 'G';
  pkt.tail = 'V';
  const bool finite =
    std::isfinite(pkt.yaw) && std::isfinite(pkt.yaw_vel) && std::isfinite(pkt.yaw_acc) &&
    std::isfinite(pkt.pitch) && std::isfinite(pkt.pitch_vel) && std::isfinite(pkt.pitch_acc);
  if (!finite || pkt.mode > 2) {
    pkt.mode = 0;
    pkt.yaw = 0.0f;
    pkt.yaw_vel = 0.0f;
    pkt.yaw_acc = 0.0f;
    pkt.pitch = 0.0f;
    pkt.pitch_vel = 0.0f;
    pkt.pitch_acc = 0.0f;
  }
  return pkt;
}

std::vector<uint8_t> encode_tx_frame(const VisionToGimbal & raw_pkt, GimbalProtocolMode mode)
{
  const VisionToGimbal pkt = sanitize_tx_packet(raw_pkt);
  if (mode == GimbalProtocolMode::Legacy) {
    std::vector<uint8_t> buf(kLegacyTxSize);
    std::memcpy(buf.data(), &pkt, kLegacyTxSize);
    return buf;
  }
  // Crc16 v2: [0..26] payload (无尾字节) + [27..28] 小端 CRC16 + [29] 尾字节 'V'
  constexpr size_t kPayloadLen = kLegacyTxSize - 1;  // 27
  std::vector<uint8_t> buf(kCrc16TxSize);
  std::memcpy(buf.data(), &pkt, kPayloadLen);
  const uint16_t crc = utils::get_crc16(buf.data(), static_cast<uint32_t>(kPayloadLen));
  buf[kPayloadLen] = static_cast<uint8_t>(crc & 0xFFu);
  buf[kPayloadLen + 1] = static_cast<uint8_t>((crc >> 8) & 0xFFu);
  buf[kPayloadLen + 2] = 'V';
  return buf;
}

bool decode_rx_frame(
  const uint8_t * frame, size_t len, GimbalProtocolMode mode, GimbalToVision & out)
{
  if (!frame) return false;
  GimbalToVision tmp{};
  if (mode == GimbalProtocolMode::Legacy) {
    if (len != kLegacyRxSize) return false;
    if (frame[0] != 'G' || frame[1] != 'V' || frame[kLegacyRxSize - 1] != 'G') return false;
    std::memcpy(static_cast<void *>(&tmp), frame, kLegacyRxSize);
    if (!rx_fields_valid(tmp)) return false;
    out = tmp;
    return true;
  }
  // Crc16 v2: [0..40] payload (41B) + [41..42] 小端 CRC16 + [43] 尾字节 'G'
  constexpr size_t kPayloadLen = kLegacyRxSize - 1;  // 41
  if (len != kCrc16RxSize) return false;
  if (frame[0] != 'G' || frame[1] != 'V' || frame[kCrc16RxSize - 1] != 'G') return false;
  if (!utils::check_crc16(frame, static_cast<uint32_t>(kPayloadLen + 2))) return false;
  std::memcpy(static_cast<void *>(&tmp), frame, kPayloadLen);
  tmp.tail = 'G';
  if (!rx_fields_valid(tmp)) return false;
  out = tmp;
  return true;
}

int read_synced_rx_frame(
  const std::function<int(uint8_t *, size_t)> & read_bytes,
  GimbalProtocolMode mode,
  GimbalToVision & out)
{
  const size_t frame_size = (mode == GimbalProtocolMode::Legacy) ? kLegacyRxSize : kCrc16RxSize;
  uint8_t buf[kCrc16RxSize];

  // 单字节滑动窗口同步 'G', 'V'：奇数字节偏移 1 帧自愈，且遇到 'G','G','V' 时不丢步
  constexpr int kMaxSyncScan = 128;
  uint8_t b = 0;
  bool have_g = false;
  for (int scan = 0; scan < kMaxSyncScan; ++scan) {
    const int r = read_bytes(&b, 1);
    if (r <= 0) return r;  // 0=超时, -1=设备异常
    if (!have_g) {
      if (b == 'G') have_g = true;
    } else {
      if (b == 'V') {
        buf[0] = 'G';
        buf[1] = 'V';
        break;
      }
      have_g = (b == 'G');
    }
    if (scan + 1 == kMaxSyncScan) return -2;
  }

  size_t filled = 2;
  // 遇到伪帧头 'G','V'（或截断残帧）时，在已读入缓冲 buf[1..frame_size-1] 内回扫下一个 'G','V'，
  // 仅补读差额尾字节（最多重同步 3 次），防止伪帧头吞噬紧邻其后的合法真实帧。
  constexpr int kMaxResyncAttempts = 3;
  for (int attempt = 0; attempt <= kMaxResyncAttempts; ++attempt) {
    if (filled < frame_size) {
      const int r_rest = read_bytes(buf + filled, frame_size - filled);
      if (r_rest <= 0) return (r_rest < 0) ? -1 : -2;
      filled = frame_size;
    }
    if (decode_rx_frame(buf, frame_size, mode, out)) {
      return 1;
    }
    if (attempt == kMaxResyncAttempts) {
      return -2;
    }
    // 在 buf[1 .. frame_size-1] 中寻找内嵌的新帧头 'G','V'（或末尾残余 'G'）
    size_t shift = frame_size;
    for (size_t i = 1; i + 1 < frame_size; ++i) {
      if (buf[i] == 'G' && buf[i + 1] == 'V') {
        shift = i;
        break;
      }
    }
    if (shift < frame_size) {
      const size_t keep = frame_size - shift;
      std::memmove(buf, buf + shift, keep);
      filled = keep;
      continue;
    }
    if (buf[frame_size - 1] == 'G') {
      // 处理末尾连续 'G','G','V' 边界，防止吞掉紧随其后合法帧的首字节 'G'。
      bool found_gv = false;
      for (int g_run = 0; g_run < 8; ++g_run) {
        uint8_t next_b = 0;
        const int r_next = read_bytes(&next_b, 1);
        if (r_next <= 0) return (r_next < 0) ? -1 : -2;
        if (next_b == 'V') {
          buf[0] = 'G';
          buf[1] = 'V';
          filled = 2;
          found_gv = true;
          break;
        }
        if (next_b != 'G') break;
      }
      if (found_gv) continue;
    }
    return -2;
  }
  return -2;
}

Gimbal::Gimbal(const app_config::GimbalConfig & config)
{
  const std::string & com_port = config.com_port;
  if (config.protocol_mode == "crc16") {
    protocol_mode_ = GimbalProtocolMode::Crc16;
  } else {
    if (config.protocol_mode != "legacy") {
      utils::logger()->warn(
        "[Gimbal] Unknown protocol_mode '{}', falling back to 'legacy'", config.protocol_mode);
    }
    protocol_mode_ = GimbalProtocolMode::Legacy;
  }
  rx_silence_reconnect_sec_ =
    std::isfinite(config.rx_silence_reconnect_sec) ? std::max(0.0, config.rx_silence_reconnect_sec) : 2.0;
  tx_heartbeat_hz_ =
    std::isfinite(config.tx_heartbeat_hz) ? std::max(0.0, config.tx_heartbeat_hz) : 20.0;

  utils::logger()->info("[Gimbal] com_port              = {}", com_port);
  utils::logger()->info("[Gimbal] baud                  = {} (from yaml)", config.baud);
  utils::logger()->info(
    "[Gimbal] protocol_mode         = {} (rx_silence={:.1f}s, tx_hb={:.1f}Hz)",
    protocol_mode_ == GimbalProtocolMode::Crc16 ? "crc16" : "legacy",
    rx_silence_reconnect_sec_, tx_heartbeat_hz_);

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
    serial_.setBaudrate(config.baud);
    auto timeout = serial::Timeout::simpleTimeout(50);
    serial_.setTimeout(timeout);
    serial_.open();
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
  // 若上层尚未发送停控包，按最后有限姿态补发 3 帧 mode=0 安全停控包，并留 10ms 排空 UART 缓冲
  if (!safe_stop_sent_.load(std::memory_order_relaxed)) {
    float hold_yaw = 0.0f;
    float hold_pitch = 0.0f;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (has_rx_state_) {
        hold_yaw = std::isfinite(state_.yaw) ? state_.yaw : 0.0f;
        hold_pitch = std::isfinite(state_.pitch) ? state_.pitch : 0.0f;
      }
    }
    send_safe_stop(3, hold_yaw, hold_pitch);
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  std::lock_guard<std::mutex> lock(serial_mutex_);
  if (serial_.isOpen()) {
    try {
      serial_.close();
    } catch (...) {
    }
  }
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

void Gimbal::send(io::VisionToGimbal pkt)
{
  const VisionToGimbal clean = sanitize_tx_packet(pkt);
  if (clean.mode != 0) {
    safe_stop_sent_.store(false, std::memory_order_relaxed);
  }
  const auto frame = encode_tx_frame(clean, protocol_mode_);

  std::lock_guard<std::mutex> lock(serial_mutex_);
  if (reconnecting_.load() || !serial_.isOpen()) return;
  try {
    const size_t written = serial_.write(frame.data(), frame.size());
    if (written == frame.size()) {
      tx_ok_.fetch_add(1, std::memory_order_relaxed);
    } else {
      tx_err_.fetch_add(1, std::memory_order_relaxed);
    }
  } catch (const std::exception & e) {
    tx_err_.fetch_add(1, std::memory_order_relaxed);
    utils::logger()->warn("[Gimbal] Failed to write serial: {}", e.what());
  }
}

void Gimbal::send(
  bool control, bool fire, float yaw, float yaw_vel, float yaw_acc, float pitch, float pitch_vel,
  float pitch_acc)
{
  VisionToGimbal pkt{};
  pkt.mode = control ? (fire ? 2 : 1) : 0;
  pkt.yaw = yaw;
  pkt.yaw_vel = yaw_vel;
  pkt.yaw_acc = yaw_acc;
  pkt.pitch = pitch;
  pkt.pitch_vel = pitch_vel;
  pkt.pitch_acc = pitch_acc;
  send(pkt);
}

void Gimbal::send_safe_stop(int repeat, float hold_yaw, float hold_pitch)
{
  VisionToGimbal pkt{};
  pkt.mode = 0;
  pkt.yaw = std::isfinite(hold_yaw) ? hold_yaw : 0.0f;
  pkt.yaw_vel = 0.0f;
  pkt.yaw_acc = 0.0f;
  pkt.pitch = std::isfinite(hold_pitch) ? hold_pitch : 0.0f;
  pkt.pitch_vel = 0.0f;
  pkt.pitch_acc = 0.0f;
  const int n = std::max(1, repeat);
  for (int i = 0; i < n; ++i) {
    send(pkt);
  }
  safe_stop_sent_.store(true, std::memory_order_relaxed);
}

GimbalStats Gimbal::stats() const
{
  GimbalStats s;
  s.rx_ok = rx_ok_.load(std::memory_order_relaxed);
  s.rx_err = rx_err_.load(std::memory_order_relaxed);
  s.tx_ok = tx_ok_.load(std::memory_order_relaxed);
  s.tx_err = tx_err_.load(std::memory_order_relaxed);
  s.reconnect_count = reconnect_count_.load(std::memory_order_relaxed);
  s.connected = has_fresh_state(0.5);
  return s;
}

int Gimbal::read_serial(uint8_t * buffer, size_t size)
{
  if (quit_.load(std::memory_order_relaxed)) return 0;
  try {
    return serial_.read(buffer, size) == size ? 1 : 0;  // 1=成功, 0=超时无数据
  } catch (const std::exception & e) {
    return -1;  // 设备异常（拔掉、断开等）
  }
}

void Gimbal::read_thread()
{
  utils::logger()->info("[Gimbal] read_thread started.");
  int io_error_count = 0;
  int proto_error_count = 0;
  bool ever_received = false;
  auto last_valid_rx = std::chrono::steady_clock::now();
  auto last_proto_warn = std::chrono::steady_clock::time_point{};

  auto reader = [this](uint8_t * buf, size_t n) -> int {
    return read_serial(buf, n);
  };

  while (!quit_) {
    if (io_error_count > 20 || (ever_received && proto_error_count > 100)) {
      io_error_count = 0;
      proto_error_count = 0;
      utils::logger()->warn("[Gimbal] Too many serial errors, attempting to reconnect...");
      reconnect();
      ever_received = false;
      continue;
    }

    GimbalToVision rx_pkt{};
    const int status = read_synced_rx_frame(reader, protocol_mode_, rx_pkt);
    if (status == -1) {
      rx_err_.fetch_add(1, std::memory_order_relaxed);
      io_error_count++;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      continue;
    }
    if (status == 0) {
      // 仅在“曾建连收包后”才启用 RX 静默看门狗主动重连，防止视觉先上电或桌面无下位机模式下重连风暴。
      if (ever_received && rx_silence_reconnect_sec_ > 0.0) {
        const double silence_s =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - last_valid_rx).count();
        if (silence_s >= rx_silence_reconnect_sec_) {
          utils::logger()->warn(
            "[Gimbal] RX 建连后持续静默 {:.2f}s >= {:.2f}s，触发主动重连",
            silence_s, rx_silence_reconnect_sec_);
          io_error_count = 0;
          proto_error_count = 0;
          reconnect();
          ever_received = false;
          continue;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      continue;
    }
    if (status == -2) {
      rx_err_.fetch_add(1, std::memory_order_relaxed);
      proto_error_count++;
      // 未建连时出现解码/CRC 错（如波特率/protocol_mode 错配或浮空噪声）不触发重连风暴，限频告警提示排查
      if (!ever_received) {
        const auto now = std::chrono::steady_clock::now();
        if (
          last_proto_warn.time_since_epoch().count() == 0 ||
          std::chrono::duration<double>(now - last_proto_warn).count() >= 2.0) {
          utils::logger()->warn(
            "[Gimbal] RX decode/CRC mismatch before sync (proto_err={}) — check baud/protocol_mode",
            proto_error_count);
          last_proto_warn = now;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      continue;
    }

    // 数据包有效，清空错误计数
    io_error_count = 0;
    proto_error_count = 0;
    ever_received = true;
    const auto rx_now = std::chrono::steady_clock::now();
    last_valid_rx = rx_now;
    rx_ok_.fetch_add(1, std::memory_order_relaxed);

    // 更新云台状态
    std::lock_guard<std::mutex> lock(mutex_);

    state_.yaw = rx_pkt.yaw;
    state_.yaw_vel = rx_pkt.yaw_vel;
    state_.pitch = rx_pkt.pitch;
    state_.pitch_vel = rx_pkt.pitch_vel;
    state_.bullet_speed = rx_pkt.bullet_speed;
    state_.bullet_count = rx_pkt.bullet_count;
    has_rx_state_ = true;
    last_rx_time_ = rx_now;

    Eigen::Quaterniond q_converted(rx_pkt.q[0], rx_pkt.q[1], rx_pkt.q[2], rx_pkt.q[3]);

    // 使用标定四元数校正下位机IMU四元数
    Eigen::Quaterniond q_corrected = (q_calib_ * q_converted).normalized();

    // 推入校正后的四元数供 q()/q_for_image() 插值使用
    imu_buffer_.push(q_corrected, rx_now);

    switch (rx_pkt.mode) {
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
        utils::logger()->warn("[Gimbal] Invalid mode: {}", rx_pkt.mode);
        break;
    }
  }

  utils::logger()->info("[Gimbal] read_thread stopped.");
}

void Gimbal::reconnect()
{
  reconnecting_ = true;
  reconnect_count_.fetch_add(1, std::memory_order_relaxed);
  {
    std::lock_guard<std::mutex> lock(mutex_);
    has_rx_state_ = false;
    mode_ = GimbalMode::IDLE;
    imu_buffer_.clear();
  }

  while (!quit_) {
    utils::logger()->warn("[Gimbal] 尝试重连: {} ...", serial_.getPort());
    try {
      std::lock_guard<std::mutex> lock(serial_mutex_);
      serial_.close();
    } catch (const std::exception & e) {
      utils::logger()->warn("[Gimbal] 重连关闭旧句柄异常 (已继续): {}", e.what());
    }

    // 50ms 分片休眠（总 2s），确保 Ctrl-C / stop() 瞬时退出不阻塞 2s
    for (int i = 0; i < 40 && !quit_; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (quit_) break;

    try {
      std::lock_guard<std::mutex> lock(serial_mutex_);
      serial_.open();
      serial_.flushInput();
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
