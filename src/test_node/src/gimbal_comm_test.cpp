#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "logger.hpp"
#include "serial/serial.h"

namespace
{

std::atomic<bool> g_stop_requested{false};

void handle_signal(int)
{
  g_stop_requested.store(true);
}

enum class RunMode
{
  Comm,
  Sine
};

enum class SineAxis
{
  Yaw,
  Pitch
};

enum class Protocol
{
  V1,
  V2
};

// 实车现役 legacy 协议（与 src/io/deveice/gimbal/include/gimbal.hpp 逐字节一致：42B RX / 28B TX）
struct __attribute__((packed)) LegacyGimbalFeedback
{
  uint8_t head[2] = {'G', 'V'};
  uint8_t mode = 0;
  float q[4] = {1.0f, 0.0f, 0.0f, 0.0f};
  float yaw = 0.0f;
  float yaw_vel = 0.0f;
  float pitch = 0.0f;
  float pitch_vel = 0.0f;
  float bullet_speed = 0.0f;
  uint16_t bullet_count = 0;
  uint8_t tail = 'G';
};

struct __attribute__((packed)) LegacyGimbalCommand
{
  uint8_t head[2] = {'V', 'G'};
  uint8_t mode = 0;
  float yaw = 0.0f;
  float yaw_vel = 0.0f;
  float yaw_acc = 0.0f;
  float pitch = 0.0f;
  float pitch_vel = 0.0f;
  float pitch_acc = 0.0f;
  uint8_t tail = 'V';
};

static_assert(sizeof(LegacyGimbalFeedback) == 42);
static_assert(offsetof(LegacyGimbalFeedback, tail) == 41);
static_assert(sizeof(LegacyGimbalCommand) == 28);
static_assert(offsetof(LegacyGimbalCommand, tail) == 27);

struct __attribute__((packed)) GimbalFeedbackV1
{
  uint8_t head[2] = {'G', 'V'};
  uint8_t mode;
  float q[4];
  float yaw;
  float yaw_vel;
  float pitch;
  float pitch_vel;
  float bullet_speed;
  uint16_t bullet_count;
  uint16_t feedback_seq;
  uint8_t tail = 'G';
};

struct __attribute__((packed)) GimbalCommandWithSeq
{
  uint8_t head[2] = {'V', 'G'};
  uint8_t mode = 0;
  float yaw = 0.0f;
  float yaw_vel = 0.0f;
  float yaw_acc = 0.0f;
  float pitch = 0.0f;
  float pitch_vel = 0.0f;
  float pitch_acc = 0.0f;
  uint16_t command_seq = 0;
  uint8_t tail = 'V';
};

struct __attribute__((packed)) GimbalFeedbackV2
{
  uint8_t head[2] = {'G', 'V'};
  uint8_t mode;
  float q[4];
  float yaw;
  float yaw_vel;
  float pitch;
  float pitch_vel;
  float bullet_speed;
  uint16_t bullet_count;
  uint16_t feedback_seq;
  uint16_t echo_command_seq;
  uint32_t command_rx_count;
  uint32_t command_lost_count;
  uint16_t command_max_gap;
  uint8_t tail = 'G';
};

static_assert(sizeof(GimbalFeedbackV1) == 44);
static_assert(offsetof(GimbalFeedbackV1, feedback_seq) == 41);
static_assert(offsetof(GimbalFeedbackV1, tail) == 43);
static_assert(sizeof(GimbalCommandWithSeq) == 30);
static_assert(offsetof(GimbalCommandWithSeq, command_seq) == 27);
static_assert(offsetof(GimbalCommandWithSeq, tail) == 29);
static_assert(sizeof(GimbalFeedbackV2) == 56);
static_assert(offsetof(GimbalFeedbackV2, feedback_seq) == 41);
static_assert(offsetof(GimbalFeedbackV2, echo_command_seq) == 43);
static_assert(offsetof(GimbalFeedbackV2, command_rx_count) == 45);
static_assert(offsetof(GimbalFeedbackV2, command_lost_count) == 49);
static_assert(offsetof(GimbalFeedbackV2, command_max_gap) == 53);
static_assert(offsetof(GimbalFeedbackV2, tail) == 55);

struct Options
{
  RunMode mode = RunMode::Comm;
  std::string port = "/dev/gimbal";
  uint32_t baud = 115200;
  bool baud_explicit = false;
  double duration_sec = 30.0;
  double log_period_sec = 1.0;
  Protocol protocol = Protocol::V1;
  double tx_rate_hz = 100.0;
  // --mode sine 前馈 A/B 验收参数（严格使用实车 legacy 42B/28B 协议）
  SineAxis sine_axis = SineAxis::Yaw;
  double amp_deg = 10.0;
  double freq_hz = 0.5;
  std::optional<double> center_yaw_deg;
  std::optional<double> center_pitch_deg;
  bool ff_vel = true;
  std::string csv_path;
};

struct FeedbackStats
{
  bool seq_inited = false;
  uint16_t last_seq = 0;

  uint64_t rx_unique_total = 0;
  uint64_t lost_total = 0;
  uint64_t duplicate_total = 0;
  uint64_t reset_total = 0;
  uint64_t parse_error_total = 0;

  uint64_t rx_unique_window = 0;
  uint64_t lost_window = 0;
  uint64_t parse_error_window = 0;
  uint16_t max_gap_window = 0;
  double max_dt_ms_window = 0.0;

  std::chrono::steady_clock::time_point last_rx_time;
  std::chrono::steady_clock::time_point window_start_time;
};

struct CommandStats
{
  uint16_t next_seq = 0;
  uint64_t tx_total = 0;
  uint64_t tx_window = 0;
  uint64_t write_fail_total = 0;
  std::array<std::chrono::steady_clock::time_point, 65536> send_time{};
  std::array<bool, 65536> send_time_valid{};

  bool lower_counter_inited = false;
  bool lower_counter_reset_detected = false;
  uint32_t lower_rx_baseline = 0;
  uint32_t lower_lost_baseline = 0;
  uint32_t last_lower_rx_count = 0;
  uint32_t last_lower_lost_count = 0;
  uint32_t lower_rx_window = 0;
  uint32_t lower_lost_window = 0;
  uint32_t lower_rx_total = 0;
  uint32_t lower_lost_total = 0;
  uint16_t lower_max_gap_total = 0;

  uint64_t rtt_count_total = 0;
  double rtt_sum_total_ms = 0.0;
  double rtt_min_total_ms = std::numeric_limits<double>::infinity();
  double rtt_max_total_ms = 0.0;
  std::vector<double> rtt_window_ms;
};

bool parse_arg_value(int argc, char ** argv, int & i, std::string & out)
{
  if (i + 1 >= argc) {
    return false;
  }
  out = argv[++i];
  return true;
}

bool parse_protocol(const std::string & value, Protocol & protocol)
{
  if (value == "v1") {
    protocol = Protocol::V1;
    return true;
  }
  if (value == "v2") {
    protocol = Protocol::V2;
    return true;
  }
  return false;
}

const char * protocol_name(Protocol protocol)
{
  return protocol == Protocol::V1 ? "v1" : "v2";
}

bool parse_options(int argc, char ** argv, Options & options)
{
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];

    if (arg == "--help" || arg == "-h") {
      return false;
    }

    std::string value;
    if (arg == "--port") {
      if (!parse_arg_value(argc, argv, i, value)) return false;
      options.port = value;
    } else if (arg == "--mode") {
      if (!parse_arg_value(argc, argv, i, value)) return false;
      if (value == "comm") {
        options.mode = RunMode::Comm;
      } else if (value == "sine") {
        options.mode = RunMode::Sine;
      } else {
        utils::logger()->error("Invalid --mode '{}', expected comm or sine", value);
        return false;
      }
    } else if (arg == "--baud") {
      if (!parse_arg_value(argc, argv, i, value)) return false;
      options.baud = static_cast<uint32_t>(std::stoul(value));
      options.baud_explicit = true;
    } else if (arg == "--duration") {
      if (!parse_arg_value(argc, argv, i, value)) return false;
      options.duration_sec = std::stod(value);
    } else if (arg == "--log-period") {
      if (!parse_arg_value(argc, argv, i, value)) return false;
      options.log_period_sec = std::stod(value);
    } else if (arg == "--protocol") {
      if (!parse_arg_value(argc, argv, i, value)) return false;
      if (!parse_protocol(value, options.protocol)) {
        utils::logger()->error("Invalid --protocol '{}', expected v1 or v2", value);
        return false;
      }
    } else if (arg == "--tx-rate") {
      if (!parse_arg_value(argc, argv, i, value)) return false;
      options.tx_rate_hz = std::stod(value);
    } else if (arg == "--axis") {
      if (!parse_arg_value(argc, argv, i, value)) return false;
      if (value == "yaw") {
        options.sine_axis = SineAxis::Yaw;
      } else if (value == "pitch") {
        options.sine_axis = SineAxis::Pitch;
      } else {
        utils::logger()->error("Invalid --axis '{}', expected yaw or pitch", value);
        return false;
      }
    } else if (arg == "--amp-deg") {
      if (!parse_arg_value(argc, argv, i, value)) return false;
      options.amp_deg = std::stod(value);
    } else if (arg == "--freq-hz") {
      if (!parse_arg_value(argc, argv, i, value)) return false;
      options.freq_hz = std::stod(value);
    } else if (arg == "--center-yaw-deg") {
      if (!parse_arg_value(argc, argv, i, value)) return false;
      options.center_yaw_deg = std::stod(value);
    } else if (arg == "--center-pitch-deg") {
      if (!parse_arg_value(argc, argv, i, value)) return false;
      options.center_pitch_deg = std::stod(value);
    } else if (arg == "--ff-vel") {
      if (!parse_arg_value(argc, argv, i, value)) return false;
      if (value == "1" || value == "true") {
        options.ff_vel = true;
      } else if (value == "0" || value == "false") {
        options.ff_vel = false;
      } else {
        utils::logger()->error("Invalid --ff-vel '{}', expected 0 or 1", value);
        return false;
      }
    } else if (arg == "--csv") {
      if (!parse_arg_value(argc, argv, i, value)) return false;
      options.csv_path = value;
    } else {
      utils::logger()->error("Unknown argument: {}", arg);
      return false;
    }
  }

  if (!std::isfinite(options.duration_sec) || options.duration_sec <= 0.0 ||
      !std::isfinite(options.log_period_sec) || options.log_period_sec <= 0.0) {
    return false;
  }
  if (options.mode == RunMode::Sine) {
    if (!options.baud_explicit) {
      options.baud = 921600;
    }
    if (!std::isfinite(options.tx_rate_hz) || options.tx_rate_hz <= 0.0 || options.tx_rate_hz > 500.0) {
      utils::logger()->error("--tx-rate must be in (0, 500] in sine mode");
      return false;
    }
    constexpr double kMaxAmpDeg = 30.0;
    constexpr double kMaxFreqHz = 2.0;
    constexpr double kMaxPeakVelRadS = 8.0;
    if (!std::isfinite(options.amp_deg) || options.amp_deg < 0.0 || options.amp_deg > kMaxAmpDeg) {
      utils::logger()->error("--amp-deg must be in [0, {}] for hardware safety", kMaxAmpDeg);
      return false;
    }
    if (!std::isfinite(options.freq_hz) || options.freq_hz <= 0.0 || options.freq_hz > kMaxFreqHz) {
      utils::logger()->error("--freq-hz must be in (0, {}] for hardware safety", kMaxFreqHz);
      return false;
    }
    if (options.center_yaw_deg.has_value() && !std::isfinite(*options.center_yaw_deg)) {
      utils::logger()->error("--center-yaw-deg must be finite");
      return false;
    }
    if (options.center_pitch_deg.has_value() &&
        (!std::isfinite(*options.center_pitch_deg) || std::abs(*options.center_pitch_deg) > 25.0)) {
      utils::logger()->error("--center-pitch-deg must be finite and within [-25, 25] deg");
      return false;
    }
    if (options.sine_axis == SineAxis::Pitch && options.center_pitch_deg.has_value() &&
        std::abs(*options.center_pitch_deg) + options.amp_deg > 35.0) {
      utils::logger()->error(
        "Pitch excursion |center|+amp = {:.1f} deg exceeds 35 deg safety limit",
        std::abs(*options.center_pitch_deg) + options.amp_deg);
      return false;
    }
    const double peak_vel =
      (options.amp_deg * M_PI / 180.0) * (2.0 * M_PI * options.freq_hz);
    if (peak_vel > kMaxPeakVelRadS) {
      utils::logger()->error(
        "Peak sine velocity A*w = {:.2f} rad/s exceeds hardware safety limit {:.1f} rad/s",
        peak_vel, kMaxPeakVelRadS);
      return false;
    }
  } else if (options.protocol == Protocol::V2 &&
             (!std::isfinite(options.tx_rate_hz) || options.tx_rate_hz <= 0.0)) {
    utils::logger()->error("--tx-rate must be > 0 in protocol v2");
    return false;
  }
  return true;
}

void print_usage()
{
  utils::logger()->info(
    "Usage:\n"
    "  Comm throughput mode (default):\n"
    "    ros2 run test_pipeline gimbal_comm_test [--mode comm] [--port /dev/gimbal] [--baud 115200]\n"
    "      [--duration 30] [--log-period 1] [--protocol v1|v2] [--tx-rate 100]\n"
    "  Feedforward sine A/B mode (legacy 42B RX / 28B TX, default baud 921600):\n"
    "    ros2 run test_pipeline gimbal_comm_test --mode sine [--port /dev/gimbal] [--baud 921600]\n"
    "      [--axis yaw|pitch] [--amp-deg 10] [--freq-hz 0.5]\n"
    "      [--center-yaw-deg <deg>] [--center-pitch-deg <deg>] (omit to zero-jump anchor current angle; explicit offset <=15deg yaw / <=10deg pitch)\n"
    "      [--ff-vel 1|0] [--tx-rate 100] [--duration 15] [--csv /tmp/ff_ab.csv]");
}

bool read_exact(serial::Serial & port, uint8_t * buffer, size_t size)
{
  size_t offset = 0;
  while (offset < size) {
    size_t n = 0;
    try {
      n = port.read(buffer + offset, size - offset);
    } catch (const std::exception & e) {
      utils::logger()->error("[GimbalCommTest] Serial read failed: {}", e.what());
      return false;
    }
    if (n == 0) {
      return false;
    }
    offset += n;
  }
  return true;
}

template<typename FrameT>
bool read_frame(serial::Serial & port, FrameT & frame, FeedbackStats & stats)
{
  constexpr size_t kMaxHeaderScanBytes = 256;
  bool have_prev = false;
  bool skipped_bytes = false;
  uint8_t prev = 0;
  uint8_t byte = 0;
  size_t scanned = 0;
  FrameT tmp{};

  while (!g_stop_requested.load() && scanned < kMaxHeaderScanBytes) {
    if (!read_exact(port, &byte, 1)) {
      return false;
    }
    ++scanned;

    if (have_prev && prev == 'G' && byte == 'V') {
      tmp.head[0] = 'G';
      tmp.head[1] = 'V';
      if (skipped_bytes) {
        stats.parse_error_total++;
        stats.parse_error_window++;
      }
      break;
    }

    if (!have_prev) {
      skipped_bytes = byte != 'G';
    } else if (prev != 'G' || byte != 'G') {
      skipped_bytes = true;
    }

    prev = byte;
    have_prev = true;
  }

  if (tmp.head[0] != 'G' || tmp.head[1] != 'V') {
    if (skipped_bytes) {
      stats.parse_error_total++;
      stats.parse_error_window++;
    }
    return false;
  }

  auto * body = reinterpret_cast<uint8_t *>(&tmp) + sizeof(tmp.head);
  const size_t body_size = sizeof(tmp) - sizeof(tmp.head);
  if (!read_exact(port, body, body_size)) {
    return false;
  }

  if (tmp.tail != 'G') {
    stats.parse_error_total++;
    stats.parse_error_window++;
    return false;
  }

  frame = tmp;
  return true;
}

void update_feedback_stats(uint16_t seq, FeedbackStats & stats)
{
  const auto now = std::chrono::steady_clock::now();

  if (!stats.seq_inited) {
    stats.seq_inited = true;
    stats.last_seq = seq;
    stats.rx_unique_total++;
    stats.rx_unique_window++;
    stats.last_rx_time = now;
    stats.window_start_time = now;
    return;
  }

  const double dt_ms =
    std::chrono::duration<double, std::milli>(now - stats.last_rx_time).count();
  if (dt_ms > stats.max_dt_ms_window) {
    stats.max_dt_ms_window = dt_ms;
  }
  stats.last_rx_time = now;

  const uint16_t diff = static_cast<uint16_t>(seq - stats.last_seq);

  if (diff == 0) {
    stats.duplicate_total++;
    return;
  }

  if (diff > 30000) {
    stats.reset_total++;
    stats.last_seq = seq;
    stats.rx_unique_total++;
    stats.rx_unique_window++;
    return;
  }

  if (diff > 1) {
    const uint16_t lost = static_cast<uint16_t>(diff - 1);
    stats.lost_total += lost;
    stats.lost_window += lost;
    if (diff > stats.max_gap_window) {
      stats.max_gap_window = diff;
    }
  } else if (stats.max_gap_window == 0) {
    stats.max_gap_window = 1;
  }

  stats.last_seq = seq;
  stats.rx_unique_total++;
  stats.rx_unique_window++;
}

bool write_command(serial::Serial & port, CommandStats & stats)
{
  GimbalCommandWithSeq command{};
  command.command_seq = stats.next_seq;

  try {
    const size_t written = port.write(reinterpret_cast<uint8_t *>(&command), sizeof(command));
    if (written != sizeof(command)) {
      utils::logger()->warn(
        "[GimbalCommTest] Short command write: {} / {} bytes", written, sizeof(command));
      stats.write_fail_total++;
      return false;
    }
  } catch (const std::exception & e) {
    utils::logger()->error("[GimbalCommTest] Serial write failed: {}", e.what());
    stats.write_fail_total++;
    return false;
  }

  stats.send_time[command.command_seq] = std::chrono::steady_clock::now();
  stats.send_time_valid[command.command_seq] = true;
  stats.next_seq = static_cast<uint16_t>(stats.next_seq + 1);
  stats.tx_total++;
  stats.tx_window++;
  return true;
}

void update_command_feedback(const GimbalFeedbackV2 & frame, CommandStats & stats)
{
  const auto now = std::chrono::steady_clock::now();
  const uint16_t echo_seq = frame.echo_command_seq;

  if (stats.send_time_valid[echo_seq]) {
    const double rtt_ms =
      std::chrono::duration<double, std::milli>(now - stats.send_time[echo_seq]).count();
    if (rtt_ms >= 0.0 && rtt_ms < 10000.0) {
      stats.rtt_count_total++;
      stats.rtt_sum_total_ms += rtt_ms;
      stats.rtt_min_total_ms = std::min(stats.rtt_min_total_ms, rtt_ms);
      stats.rtt_max_total_ms = std::max(stats.rtt_max_total_ms, rtt_ms);
      stats.rtt_window_ms.push_back(rtt_ms);
    }
    stats.send_time_valid[echo_seq] = false;
  }

  if (!stats.lower_counter_inited) {
    stats.lower_counter_inited = true;
    stats.lower_rx_baseline = frame.command_rx_count;
    stats.lower_lost_baseline = frame.command_lost_count;
    stats.last_lower_rx_count = frame.command_rx_count;
    stats.last_lower_lost_count = frame.command_lost_count;
    stats.lower_rx_total = 0;
    stats.lower_lost_total = 0;
    stats.lower_max_gap_total = frame.command_max_gap;
    return;
  }

  if (
    frame.command_rx_count < stats.last_lower_rx_count ||
    frame.command_lost_count < stats.last_lower_lost_count ||
    frame.command_rx_count < stats.lower_rx_baseline ||
    frame.command_lost_count < stats.lower_lost_baseline) {
    stats.lower_counter_reset_detected = true;
    stats.last_lower_rx_count = frame.command_rx_count;
    stats.last_lower_lost_count = frame.command_lost_count;
    return;
  }

  stats.lower_rx_window += frame.command_rx_count - stats.last_lower_rx_count;
  stats.lower_lost_window += frame.command_lost_count - stats.last_lower_lost_count;

  stats.last_lower_rx_count = frame.command_rx_count;
  stats.last_lower_lost_count = frame.command_lost_count;
  stats.lower_rx_total = frame.command_rx_count - stats.lower_rx_baseline;
  stats.lower_lost_total = frame.command_lost_count - stats.lower_lost_baseline;
  stats.lower_max_gap_total = frame.command_max_gap;
}

double percentile(std::vector<double> values, double ratio)
{
  if (values.empty()) {
    return 0.0;
  }
  std::sort(values.begin(), values.end());
  const auto index = static_cast<size_t>(ratio * static_cast<double>(values.size() - 1));
  return values[index];
}

void log_v1_window(FeedbackStats & feedback_stats, double elapsed_sec)
{
  const uint64_t expected_window = feedback_stats.rx_unique_window + feedback_stats.lost_window;
  const uint64_t expected_total = feedback_stats.rx_unique_total + feedback_stats.lost_total;

  const double feedback_rx_hz = elapsed_sec > 0.0 ?
    static_cast<double>(feedback_stats.rx_unique_window) / elapsed_sec : 0.0;
  const double loss_window = expected_window > 0 ?
    static_cast<double>(feedback_stats.lost_window) * 100.0 /
    static_cast<double>(expected_window) : 0.0;
  const double loss_total = expected_total > 0 ?
    static_cast<double>(feedback_stats.lost_total) * 100.0 /
    static_cast<double>(expected_total) : 0.0;

  utils::logger()->info(
    "[GimbalCommTest] protocol=v1 feedback_rx_hz={:.1f}, feedback_lost_window={}, "
    "feedback_expected_window={}, feedback_loss_window={:.3f}%, "
    "feedback_loss_total={:.3f}%, max_gap={}, max_dt={:.2f}ms, "
    "parse_error_window={}, parse_error_total={}, duplicate_total={}, reset_total={}",
    feedback_rx_hz,
    feedback_stats.lost_window,
    expected_window,
    loss_window,
    loss_total,
    feedback_stats.max_gap_window,
    feedback_stats.max_dt_ms_window,
    feedback_stats.parse_error_window,
    feedback_stats.parse_error_total,
    feedback_stats.duplicate_total,
    feedback_stats.reset_total);
}

void log_v2_window(FeedbackStats & feedback_stats, CommandStats & command_stats, double elapsed_sec)
{
  const uint64_t feedback_expected_window =
    feedback_stats.rx_unique_window + feedback_stats.lost_window;
  const uint64_t feedback_expected_total = feedback_stats.rx_unique_total + feedback_stats.lost_total;
  const uint64_t cmd_expected_window =
    static_cast<uint64_t>(command_stats.lower_rx_window) + command_stats.lower_lost_window;
  const uint64_t cmd_expected_total =
    static_cast<uint64_t>(command_stats.lower_rx_total) + command_stats.lower_lost_total;

  const double tx_hz = elapsed_sec > 0.0 ?
    static_cast<double>(command_stats.tx_window) / elapsed_sec : 0.0;
  const double cmd_rx_hz = elapsed_sec > 0.0 ?
    static_cast<double>(command_stats.lower_rx_window) / elapsed_sec : 0.0;
  const double feedback_rx_hz = elapsed_sec > 0.0 ?
    static_cast<double>(feedback_stats.rx_unique_window) / elapsed_sec : 0.0;
  const double cmd_loss_window = cmd_expected_window > 0 ?
    static_cast<double>(command_stats.lower_lost_window) * 100.0 /
    static_cast<double>(cmd_expected_window) : 0.0;
  const double cmd_loss_total = cmd_expected_total > 0 ?
    static_cast<double>(command_stats.lower_lost_total) * 100.0 /
    static_cast<double>(cmd_expected_total) : 0.0;
  const double feedback_loss_total = feedback_expected_total > 0 ?
    static_cast<double>(feedback_stats.lost_total) * 100.0 /
    static_cast<double>(feedback_expected_total) : 0.0;
  const double feedback_loss_window = feedback_expected_window > 0 ?
    static_cast<double>(feedback_stats.lost_window) * 100.0 /
    static_cast<double>(feedback_expected_window) : 0.0;
  const double rtt_avg_window = command_stats.rtt_window_ms.empty() ? 0.0 :
    std::accumulate(
      command_stats.rtt_window_ms.begin(), command_stats.rtt_window_ms.end(), 0.0) /
    static_cast<double>(command_stats.rtt_window_ms.size());
  const double rtt_min_window = command_stats.rtt_window_ms.empty() ? 0.0 :
    *std::min_element(command_stats.rtt_window_ms.begin(), command_stats.rtt_window_ms.end());
  const double rtt_max_window = command_stats.rtt_window_ms.empty() ? 0.0 :
    *std::max_element(command_stats.rtt_window_ms.begin(), command_stats.rtt_window_ms.end());
  const double rtt_p95_window = percentile(command_stats.rtt_window_ms, 0.95);
  const double rtt_avg_total = command_stats.rtt_count_total > 0 ?
    command_stats.rtt_sum_total_ms / static_cast<double>(command_stats.rtt_count_total) : 0.0;

  utils::logger()->info(
    "[GimbalCommTest] protocol=v2 tx_hz={:.1f}, cmd_rx_hz={:.1f}, "
    "cmd_loss_window={:.3f}%, cmd_loss_total={:.3f}%, cmd_max_gap={}, "
    "feedback_rx_hz={:.1f}, feedback_loss_window={:.3f}%, "
    "feedback_loss_total={:.3f}%, rtt_avg={:.2f}ms, rtt_min={:.2f}ms, "
    "rtt_max={:.2f}ms, rtt_p95={:.2f}ms, rtt_avg_total={:.2f}ms, "
    "write_fail={}, lower_counter_reset={}, parse_error_window={}, parse_error_total={}",
    tx_hz,
    cmd_rx_hz,
    cmd_loss_window,
    cmd_loss_total,
    command_stats.lower_max_gap_total,
    feedback_rx_hz,
    feedback_loss_window,
    feedback_loss_total,
    rtt_avg_window,
    rtt_min_window,
    rtt_max_window,
    rtt_p95_window,
    rtt_avg_total,
    command_stats.write_fail_total,
    command_stats.lower_counter_reset_detected,
    feedback_stats.parse_error_window,
    feedback_stats.parse_error_total);
}

void reset_window(FeedbackStats & feedback_stats, CommandStats * command_stats)
{
  feedback_stats.window_start_time = std::chrono::steady_clock::now();
  feedback_stats.rx_unique_window = 0;
  feedback_stats.lost_window = 0;
  feedback_stats.parse_error_window = 0;
  feedback_stats.max_gap_window = 0;
  feedback_stats.max_dt_ms_window = 0.0;

  if (command_stats) {
    command_stats->tx_window = 0;
    command_stats->lower_rx_window = 0;
    command_stats->lower_lost_window = 0;
    command_stats->rtt_window_ms.clear();
  }
}

void maybe_log_window(
  FeedbackStats & feedback_stats, CommandStats * command_stats, Protocol protocol,
  double log_period_sec)
{
  if (!feedback_stats.seq_inited) {
    return;
  }

  const auto now = std::chrono::steady_clock::now();
  const double elapsed_sec =
    std::chrono::duration<double>(now - feedback_stats.window_start_time).count();

  if (elapsed_sec < log_period_sec) {
    return;
  }

  if (protocol == Protocol::V1) {
    log_v1_window(feedback_stats, elapsed_sec);
  } else if (command_stats) {
    log_v2_window(feedback_stats, *command_stats, elapsed_sec);
  }

  reset_window(feedback_stats, command_stats);
}

bool open_serial(serial::Serial & port, const Options & options)
{
  try {
    port.setPort(options.port);
    auto timeout = serial::Timeout::simpleTimeout(10);
    port.setTimeout(timeout);
    port.open();
    port.setBaudrate(options.baud);
  } catch (const std::exception & e) {
    utils::logger()->error("[GimbalCommTest] Failed to open serial: {}", e.what());
    return false;
  }

  if (!port.isOpen()) {
    utils::logger()->error("[GimbalCommTest] Serial is not open: {}", options.port);
    return false;
  }

  return true;
}

template<typename FrameT>
bool run_rx_loop(serial::Serial & port, const Options & options)
{
  FeedbackStats feedback_stats;
  FrameT frame{};
  const auto start_time = std::chrono::steady_clock::now();

  while (!g_stop_requested.load()) {
    const auto now = std::chrono::steady_clock::now();
    const double elapsed_sec = std::chrono::duration<double>(now - start_time).count();
    if (elapsed_sec >= options.duration_sec) {
      break;
    }

    if (read_frame(port, frame, feedback_stats)) {
      update_feedback_stats(frame.feedback_seq, feedback_stats);
    }

    maybe_log_window(feedback_stats, nullptr, Protocol::V1, options.log_period_sec);
  }

  if (!feedback_stats.seq_inited || feedback_stats.rx_unique_total == 0) {
    utils::logger()->error(
      "[GimbalCommTest] No valid v1 feedback frame decoded. Test invalid: check port, baud, "
      "exclusive serial ownership, and lower feedback_seq protocol.");
    return false;
  }

  const uint64_t expected_total = feedback_stats.rx_unique_total + feedback_stats.lost_total;
  const double loss_total = expected_total > 0 ?
    static_cast<double>(feedback_stats.lost_total) * 100.0 / static_cast<double>(expected_total) : 0.0;

  utils::logger()->info(
    "[GimbalCommTest] FINAL protocol=v1 rx_unique={}, lost={}, expected={}, "
    "feedback_loss={:.3f}%, parse_error={}, duplicate={}, reset={}",
    feedback_stats.rx_unique_total,
    feedback_stats.lost_total,
    expected_total,
    loss_total,
    feedback_stats.parse_error_total,
    feedback_stats.duplicate_total,
    feedback_stats.reset_total);
  return true;
}

bool run_v2_loop(serial::Serial & port, const Options & options)
{
  FeedbackStats feedback_stats;
  CommandStats command_stats;
  GimbalFeedbackV2 frame{};
  auto next_send_time = std::chrono::steady_clock::now();
  const auto start_time = next_send_time;
  command_stats.next_seq = static_cast<uint16_t>(
    std::chrono::duration_cast<std::chrono::microseconds>(
      start_time.time_since_epoch()).count() & 0xFFFF);
  if (command_stats.next_seq == 0) {
    command_stats.next_seq = 1;
  }
  const auto tx_period = std::chrono::duration<double>(1.0 / options.tx_rate_hz);

  while (!g_stop_requested.load()) {
    const auto now = std::chrono::steady_clock::now();
    const double elapsed_sec = std::chrono::duration<double>(now - start_time).count();
    if (elapsed_sec >= options.duration_sec) {
      break;
    }

    if (now >= next_send_time) {
      write_command(port, command_stats);
      next_send_time = now + std::chrono::duration_cast<std::chrono::steady_clock::duration>(tx_period);
    }

    if (read_frame(port, frame, feedback_stats)) {
      update_feedback_stats(frame.feedback_seq, feedback_stats);
      update_command_feedback(frame, command_stats);
    }

    maybe_log_window(feedback_stats, &command_stats, Protocol::V2, options.log_period_sec);
  }

  if (!feedback_stats.seq_inited || feedback_stats.rx_unique_total == 0) {
    utils::logger()->error(
      "[GimbalCommTest] No valid v2 feedback frame decoded. Test invalid: check port, baud, "
      "exclusive serial ownership, and lower v2 protocol size/layout.");
    return false;
  }

  const uint64_t feedback_expected_total = feedback_stats.rx_unique_total + feedback_stats.lost_total;
  const uint64_t cmd_expected_total =
    static_cast<uint64_t>(command_stats.lower_rx_total) + command_stats.lower_lost_total;
  const double feedback_loss_total = feedback_expected_total > 0 ?
    static_cast<double>(feedback_stats.lost_total) * 100.0 /
    static_cast<double>(feedback_expected_total) : 0.0;
  const double cmd_loss_total = cmd_expected_total > 0 ?
    static_cast<double>(command_stats.lower_lost_total) * 100.0 /
    static_cast<double>(cmd_expected_total) : 0.0;
  const double rtt_avg_total = command_stats.rtt_count_total > 0 ?
    command_stats.rtt_sum_total_ms / static_cast<double>(command_stats.rtt_count_total) : 0.0;
  const double rtt_min_total = command_stats.rtt_count_total > 0 ? command_stats.rtt_min_total_ms : 0.0;

  utils::logger()->info(
    "[GimbalCommTest] FINAL protocol=v2 tx_total={}, lower_cmd_rx={}, lower_cmd_lost={}, "
    "cmd_loss={:.3f}%, feedback_rx_unique={}, feedback_lost={}, feedback_loss={:.3f}%, "
    "rtt_count={}, rtt_avg={:.2f}ms, rtt_min={:.2f}ms, rtt_max={:.2f}ms, "
    "write_fail={}, lower_counter_reset={}, parse_error={}",
    command_stats.tx_total,
    command_stats.lower_rx_total,
    command_stats.lower_lost_total,
    cmd_loss_total,
    feedback_stats.rx_unique_total,
    feedback_stats.lost_total,
    feedback_loss_total,
    command_stats.rtt_count_total,
    rtt_avg_total,
    rtt_min_total,
    command_stats.rtt_max_total_ms,
    command_stats.write_fail_total,
    command_stats.lower_counter_reset_detected,
    feedback_stats.parse_error_total);

  if (command_stats.write_fail_total > 0) {
    utils::logger()->error("[GimbalCommTest] Command write failures occurred; v2 test invalid.");
    return false;
  }
  if (command_stats.lower_counter_reset_detected) {
    utils::logger()->error("[GimbalCommTest] Lower command counters reset/wrapped; v2 test invalid.");
    return false;
  }
  if (command_stats.tx_total == 0 || command_stats.lower_rx_total == 0) {
    utils::logger()->error(
      "[GimbalCommTest] No command reception confirmed by lower counters; v2 test invalid.");
    return false;
  }
  if (command_stats.rtt_count_total == 0) {
    utils::logger()->error(
      "[GimbalCommTest] No echo_command_seq matched this test session; RTT invalid.");
    return false;
  }

  return true;
}

bool send_legacy_stop_burst(serial::Serial & port, float hold_yaw, float hold_pitch)
{
  LegacyGimbalCommand stop_pkt{};
  stop_pkt.mode = 0;
  stop_pkt.yaw = std::isfinite(hold_yaw) ? hold_yaw : 0.0f;
  stop_pkt.pitch = std::isfinite(hold_pitch) ? hold_pitch : 0.0f;
  stop_pkt.yaw_vel = 0.0f;
  stop_pkt.yaw_acc = 0.0f;
  stop_pkt.pitch_vel = 0.0f;
  stop_pkt.pitch_acc = 0.0f;
  bool all_ok = true;
  for (int i = 0; i < 5; ++i) {
    try {
      const size_t n = port.write(reinterpret_cast<const uint8_t *>(&stop_pkt), sizeof(stop_pkt));
      if (n != sizeof(stop_pkt)) all_ok = false;
    } catch (const std::exception &) {
      all_ok = false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return all_ok;
}

bool valid_legacy_feedback_angles(const LegacyGimbalFeedback & fb)
{
  constexpr double kMaxPitchRad = 35.0 * M_PI / 180.0;
  return std::isfinite(fb.yaw) && std::isfinite(fb.pitch) &&
         std::isfinite(fb.yaw_vel) && std::isfinite(fb.pitch_vel) &&
         std::abs(fb.yaw) <= 2.0 * M_PI + 0.1 &&
         std::abs(fb.pitch) <= kMaxPitchRad;
}

bool run_sine_ab_loop(serial::Serial & port, const Options & options)
{
  std::ofstream csv;
  if (!options.csv_path.empty()) {
    csv.open(options.csv_path);
    if (!csv.is_open()) {
      utils::logger()->error("[GimbalCommTest] Failed to open CSV output: {}", options.csv_path);
      return false;
    }
    csv << "t,cmd_yaw,cmd_yaw_vel,fb_yaw,fb_yaw_vel,cmd_pitch,cmd_pitch_vel,fb_pitch,fb_pitch_vel\n";
    csv << std::fixed << std::setprecision(6);
  }

  constexpr double kDeg2Rad = M_PI / 180.0;
  constexpr double kRampSec = 0.5;
  constexpr double kAnchorTimeoutSec = 2.0;
  constexpr double kMaxPeakVelRadS = 8.0;
  const double amp_rad = options.amp_deg * kDeg2Rad;
  const double omega = 2.0 * M_PI * options.freq_hz;

  FeedbackStats fb_stats{};
  LegacyGimbalFeedback rx_frame{};
  bool have_fb = false;
  uint64_t tx_ok = 0;
  uint64_t tx_fail = 0;
  uint64_t rx_ok = 0;

  // 启动前无条件等待连续 2 帧一致且在物理合法区间内的 42B 反馈：
  // 1) 验证 RX 链路畅通（断线/波特率错配时 fail-closed 拒启，绝不盲发 mode=1）；
  // 2) 捕获当前物理角 (fb_yaw, fb_pitch) 用于零跳变默认锚定及显式 center 安全偏差门控。
  try {
    port.flushInput();
  } catch (const std::exception &) {
  }
  const auto wait_t0 = std::chrono::steady_clock::now();
  bool have_first = false;
  double prev_yaw = 0.0;
  double prev_pitch = 0.0;
  while (!g_stop_requested.load() && !have_fb) {
    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - wait_t0).count() >
        kAnchorTimeoutSec) {
      utils::logger()->error(
        "[GimbalCommTest][SINE] Timed out waiting {:.1f}s for consistent legacy 42B feedback to verify RX & anchor center angle.",
        kAnchorTimeoutSec);
      return false;
    }
    size_t avail = 0;
    try {
      avail = port.available();
    } catch (const std::exception & e) {
      utils::logger()->error("[GimbalCommTest][SINE] Serial available() failed: {}", e.what());
      return false;
    }
    if (avail >= sizeof(LegacyGimbalFeedback)) {
      LegacyGimbalFeedback tmp{};
      if (read_frame(port, tmp, fb_stats) && valid_legacy_feedback_angles(tmp)) {
        if (have_first &&
            std::abs(std::remainder(tmp.yaw - prev_yaw, 2.0 * M_PI)) < 0.15 &&
            std::abs(tmp.pitch - prev_pitch) < 0.15) {
          rx_frame = tmp;
          have_fb = true;
          ++rx_ok;
        } else {
          have_first = true;
          prev_yaw = tmp.yaw;
          prev_pitch = tmp.pitch;
        }
      }
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  if (g_stop_requested.load()) {
    return false;
  }

  const double fb_yaw0 = static_cast<double>(rx_frame.yaw);
  const double fb_pitch0 = static_cast<double>(rx_frame.pitch);
  const double c_yaw =
    options.center_yaw_deg.has_value() ? (*options.center_yaw_deg * kDeg2Rad) : fb_yaw0;
  const double c_pitch =
    options.center_pitch_deg.has_value() ? (*options.center_pitch_deg * kDeg2Rad) : fb_pitch0;

  constexpr double kMaxExplicitCenterYawJumpDeg = 15.0;
  constexpr double kMaxExplicitCenterPitchJumpDeg = 10.0;
  const double center_yaw_delta = std::remainder(c_yaw - fb_yaw0, 2.0 * M_PI);
  const double center_pitch_delta = c_pitch - fb_pitch0;
  if (options.center_yaw_deg.has_value() &&
      std::abs(center_yaw_delta / kDeg2Rad) > kMaxExplicitCenterYawJumpDeg) {
    utils::logger()->error(
      "[GimbalCommTest][SINE] Explicit --center-yaw-deg {:.2f} differs from current gimbal yaw {:.2f} by {:.2f} deg (>{:.1f} deg safety limit); aborting.",
      *options.center_yaw_deg, fb_yaw0 / kDeg2Rad, std::abs(center_yaw_delta / kDeg2Rad),
      kMaxExplicitCenterYawJumpDeg);
    return false;
  }
  if (options.center_pitch_deg.has_value() &&
      std::abs(center_pitch_delta / kDeg2Rad) > kMaxExplicitCenterPitchJumpDeg) {
    utils::logger()->error(
      "[GimbalCommTest][SINE] Explicit --center-pitch-deg {:.2f} differs from current gimbal pitch {:.2f} by {:.2f} deg (>{:.1f} deg safety limit); aborting.",
      *options.center_pitch_deg, fb_pitch0 / kDeg2Rad, std::abs(center_pitch_delta / kDeg2Rad),
      kMaxExplicitCenterPitchJumpDeg);
    return false;
  }
  if (std::abs(c_pitch / kDeg2Rad) > 35.0) {
    utils::logger()->error(
      "[GimbalCommTest][SINE] Center pitch {:.2f} deg exceeds 35 deg safety limit; aborting.",
      c_pitch / kDeg2Rad);
    return false;
  }
  if (options.sine_axis == SineAxis::Pitch &&
      std::abs(c_pitch / kDeg2Rad) + options.amp_deg > 35.0) {
    utils::logger()->error(
      "[GimbalCommTest][SINE] Center pitch {:.2f} deg + amp {:.2f} deg exceeds 35 deg limit; aborting.",
      c_pitch / kDeg2Rad, options.amp_deg);
    return false;
  }
  utils::logger()->info(
    "[GimbalCommTest][SINE] Anchored fb=(yaw={:.2f}deg, pitch={:.2f}deg) -> center=(yaw={:.2f}deg, pitch={:.2f}deg)",
    fb_yaw0 / kDeg2Rad, fb_pitch0 / kDeg2Rad, c_yaw / kDeg2Rad, c_pitch / kDeg2Rad);

  double last_cmd_yaw = fb_yaw0;
  double last_cmd_pitch = fb_pitch0;
  bool stop_burst_sent = false;
  bool stop_burst_ok = true;

  // RAII 停控守卫：无论正常结束、SIGINT/SIGTERM 还是串口异常，只要尝试发过 mode=1 必补发 mode=0 停控尾包
  struct SafeStopGuard
  {
    serial::Serial & port;
    const uint64_t & tx_ok_ref;
    const uint64_t & tx_fail_ref;
    const bool & have_fb_ref;
    const LegacyGimbalFeedback & rx_ref;
    const double & yaw_ref;
    const double & pitch_ref;
    bool & sent_ref;
    bool & ok_ref;
    ~SafeStopGuard()
    {
      if (!sent_ref && (tx_ok_ref > 0 || tx_fail_ref > 0) && port.isOpen()) {
        const float hold_y = have_fb_ref ? rx_ref.yaw : static_cast<float>(yaw_ref);
        const float hold_p = have_fb_ref ? rx_ref.pitch : static_cast<float>(pitch_ref);
        ok_ref = send_legacy_stop_burst(port, hold_y, hold_p);
        sent_ref = true;
      }
    }
  } stop_guard{
    port, tx_ok, tx_fail, have_fb, rx_frame, last_cmd_yaw, last_cmd_pitch,
    stop_burst_sent, stop_burst_ok};

  const auto start_time = std::chrono::steady_clock::now();
  auto next_tx = start_time;
  auto last_log = start_time;
  const auto tx_period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
    std::chrono::duration<double>(1.0 / options.tx_rate_hz));

  while (!g_stop_requested.load()) {
    // 先排空最新 RX 反馈再发包与写 CSV，消除先写 CSV 后收包引入的 ~1 TX 周期（10 ms）采样相位偏置
    int drained = 0;
    const auto drain_t0 = std::chrono::steady_clock::now();
    while (!g_stop_requested.load() && drained < 16) {
      if (std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - drain_t0).count() > 5.0) {
        break;
      }
      size_t avail = 0;
      try {
        avail = port.available();
      } catch (const std::exception & e) {
        utils::logger()->error("[GimbalCommTest][SINE] Serial available() failed: {}", e.what());
        return false;
      }
      if (avail < sizeof(LegacyGimbalFeedback)) {
        break;
      }
      LegacyGimbalFeedback tmp{};
      if (read_frame(port, tmp, fb_stats) && valid_legacy_feedback_angles(tmp)) {
        rx_frame = tmp;
        have_fb = true;
        ++rx_ok;
      }
      ++drained;
    }

    const auto now = std::chrono::steady_clock::now();
    const double t = std::chrono::duration<double>(now - start_time).count();
    if (t >= options.duration_sec) {
      break;
    }

    if (now >= next_tx) {
      // 0.5 s 余弦平方软启动包络 e(t) = 0.5*(1 - cos(pi*u))，同时平滑小偏差 center 过渡与正弦振幅，严格求导保证速度连续零跳变
      double env = 1.0;
      double env_dot = 0.0;
      if (t < kRampSec) {
        const double u = std::clamp(t / kRampSec, 0.0, 1.0);
        env = 0.5 * (1.0 - std::cos(M_PI * u));
        env_dot = 0.5 * (M_PI / kRampSec) * std::sin(M_PI * u);
      }
      const double s = std::sin(omega * t);
      const double c = std::cos(omega * t);
      const double pos_off = amp_rad * env * s;
      const double cur_center_yaw = std::remainder(fb_yaw0 + env * center_yaw_delta, 2.0 * M_PI);
      const double cur_center_pitch = fb_pitch0 + env * center_pitch_delta;
      const double raw_yaw_vel =
        (options.sine_axis == SineAxis::Yaw ? amp_rad * (env_dot * s + env * omega * c) : 0.0) +
        env_dot * center_yaw_delta;
      const double raw_pitch_vel =
        (options.sine_axis == SineAxis::Pitch ? amp_rad * (env_dot * s + env * omega * c) : 0.0) +
        env_dot * center_pitch_delta;
      const double yaw_vel_safe = std::isfinite(raw_yaw_vel)
        ? std::clamp(raw_yaw_vel, -kMaxPeakVelRadS, kMaxPeakVelRadS)
        : 0.0;
      const double pitch_vel_safe = std::isfinite(raw_pitch_vel)
        ? std::clamp(raw_pitch_vel, -kMaxPeakVelRadS, kMaxPeakVelRadS)
        : 0.0;

      LegacyGimbalCommand cmd{};
      cmd.mode = 1;  // TRACK_ANGLE, no fire
      cmd.yaw = static_cast<float>(std::remainder(
        cur_center_yaw + (options.sine_axis == SineAxis::Yaw ? pos_off : 0.0), 2.0 * M_PI));
      cmd.pitch = static_cast<float>(std::clamp(
        cur_center_pitch + (options.sine_axis == SineAxis::Pitch ? pos_off : 0.0),
        -35.0 * kDeg2Rad, 35.0 * kDeg2Rad));
      cmd.yaw_vel = static_cast<float>(
        (options.ff_vel && options.sine_axis == SineAxis::Yaw) ? yaw_vel_safe : 0.0);
      cmd.pitch_vel = static_cast<float>(
        (options.ff_vel && options.sine_axis == SineAxis::Pitch) ? pitch_vel_safe : 0.0);
      cmd.yaw_acc = 0.0f;    // BL-16 明确不送加速度前馈
      cmd.pitch_acc = 0.0f;

      last_cmd_yaw = cmd.yaw;
      last_cmd_pitch = cmd.pitch;

      try {
        const size_t w = port.write(reinterpret_cast<const uint8_t *>(&cmd), sizeof(cmd));
        if (w == sizeof(cmd)) {
          ++tx_ok;
        } else {
          ++tx_fail;
        }
      } catch (const std::exception & e) {
        utils::logger()->error("[GimbalCommTest] Sine TX failed: {}", e.what());
        ++tx_fail;
      }

      if (csv.is_open() && have_fb) {
        csv << t << "," << cmd.yaw << "," << cmd.yaw_vel << ","
            << rx_frame.yaw << "," << rx_frame.yaw_vel << ","
            << cmd.pitch << "," << cmd.pitch_vel << ","
            << rx_frame.pitch << "," << rx_frame.pitch_vel << "\n";
      }

      next_tx += tx_period;
      if (next_tx < now) {
        next_tx = now + tx_period;
      }
    }

    if (drained == 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    if (std::chrono::duration<double>(now - last_log).count() >= options.log_period_sec) {
      utils::logger()->info(
        "[GimbalCommTest][SINE] t={:.1f}s axis={} ff_vel={} tx_ok={} rx_ok={} parse_err={} "
        "cmd=({:.2f}deg,{:.2f}deg) fb=({:.2f}deg,{:.2f}deg)",
        t, options.sine_axis == SineAxis::Yaw ? "yaw" : "pitch",
        options.ff_vel ? 1 : 0, tx_ok, rx_ok, fb_stats.parse_error_total,
        last_cmd_yaw / kDeg2Rad, last_cmd_pitch / kDeg2Rad,
        have_fb ? rx_frame.yaw / kDeg2Rad : 0.0,
        have_fb ? rx_frame.pitch / kDeg2Rad : 0.0);
      last_log = now;
    }
  }

  // 正常/信号结束立即发送 mode=0 保持当前反馈角 + 零速停控尾包，避免重复触发 RAII 守卫
  const float final_hold_yaw = have_fb ? rx_frame.yaw : static_cast<float>(last_cmd_yaw);
  const float final_hold_pitch = have_fb ? rx_frame.pitch : static_cast<float>(last_cmd_pitch);
  stop_burst_ok = send_legacy_stop_burst(port, final_hold_yaw, final_hold_pitch);
  stop_burst_sent = true;
  if (csv.is_open()) {
    csv.flush();
  }
  utils::logger()->info(
    "[GimbalCommTest][SINE] FINAL tx_ok={}, tx_fail={}, rx_ok={}, parse_err={}, stop_burst_ok={}",
    tx_ok, tx_fail, rx_ok, fb_stats.parse_error_total, stop_burst_ok);
  return tx_ok > 0 && tx_fail == 0 && rx_ok > 0 && stop_burst_ok;
}

}  // namespace

int main(int argc, char ** argv)
{
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);

  Options options;
  try {
    if (!parse_options(argc, argv, options)) {
      print_usage();
      return 1;
    }
  } catch (const std::exception & e) {
    utils::logger()->error("[GimbalCommTest] Invalid argument: {}", e.what());
    print_usage();
    return 1;
  }

  if (options.mode == RunMode::Sine) {
    utils::logger()->info(
      "[GimbalCommTest][SINE] port={}, baud={}, axis={}, amp={:.2f}deg, freq={:.2f}Hz, "
      "center=({},{})deg, ff_vel={}, tx_rate={:.1f}Hz, duration={:.1f}s, "
      "legacy_rx={}B, legacy_tx={}B",
      options.port, options.baud,
      options.sine_axis == SineAxis::Yaw ? "yaw" : "pitch",
      options.amp_deg, options.freq_hz,
      options.center_yaw_deg.has_value() ? fmt::format("{:.2f}", *options.center_yaw_deg) : "auto",
      options.center_pitch_deg.has_value() ? fmt::format("{:.2f}", *options.center_pitch_deg) : "auto",
      options.ff_vel ? 1 : 0, options.tx_rate_hz, options.duration_sec,
      sizeof(LegacyGimbalFeedback), sizeof(LegacyGimbalCommand));
    utils::logger()->warn(
      "[GimbalCommTest][SINE] 云台将主动按正弦波运动（mode=1, 不开火），请确认周界安全！Ctrl+C 会自动发 mode=0 停控尾包。");
    serial::Serial port;
    if (!open_serial(port, options)) {
      return 1;
    }
    bool ok = false;
    try {
      ok = run_sine_ab_loop(port, options);
    } catch (const std::exception & e) {
      utils::logger()->error("[GimbalCommTest][SINE] Unhandled exception: {}", e.what());
      ok = false;
    }
    if (port.isOpen()) {
      port.close();
    }
    return ok ? 0 : 2;
  }

  utils::logger()->info(
    "[GimbalCommTest] port={}, baud={}, duration={:.1f}s, log_period={:.1f}s, "
    "protocol={}, tx_rate={:.1f}Hz, v1_frame={} bytes, v2_cmd={} bytes, "
    "v2_feedback={} bytes",
    options.port,
    options.baud,
    options.duration_sec,
    options.log_period_sec,
    protocol_name(options.protocol),
    options.tx_rate_hz,
    sizeof(GimbalFeedbackV1),
    sizeof(GimbalCommandWithSeq),
    sizeof(GimbalFeedbackV2));
  utils::logger()->warn(
    "[GimbalCommTest] Stop deep_node/cv_node/aimer_node/standard3_node/hero_node before "
    "running this test; Linux TTY bytes are not broadcast to multiple readers.");
  if (options.protocol == Protocol::V1) {
    utils::logger()->warn(
      "[GimbalCommTest] protocol=v1 requires lower feedback layout: bullet_count, "
      "feedback_seq(uint16_t), tail. It only measures feedback loss/frequency.");
  } else {
    utils::logger()->warn(
      "[GimbalCommTest] protocol=v2 sends mode=0 test commands with command_seq and "
      "requires lower 56-byte feedback with echo_command_seq and command counters.");
  }

  serial::Serial port;
  if (!open_serial(port, options)) {
    return 1;
  }

  const bool ok = options.protocol == Protocol::V1 ?
    run_rx_loop<GimbalFeedbackV1>(port, options) : run_v2_loop(port, options);

  port.close();
  return ok ? 0 : 2;
}
