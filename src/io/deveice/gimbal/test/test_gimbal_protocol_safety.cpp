#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "crc.hpp"
#include "gimbal.hpp"

namespace
{
void check(bool cond, const std::string & msg)
{
  if (!cond) {
    throw std::runtime_error("Check failed: " + msg);
  }
}

io::GimbalToVision make_sample_rx()
{
  io::GimbalToVision rx{};
  rx.head[0] = 'G';
  rx.head[1] = 'V';
  rx.mode = 1;
  rx.q[0] = 1.0f;
  rx.q[1] = 0.0f;
  rx.q[2] = 0.0f;
  rx.q[3] = 0.0f;
  rx.yaw = 0.42f;
  rx.yaw_vel = -0.35f;
  rx.pitch = -0.12f;
  rx.pitch_vel = 0.08f;
  rx.bullet_speed = 23.8f;
  rx.bullet_count = 17;
  rx.tail = 'G';
  return rx;
}

std::vector<uint8_t> encode_rx_for_test(const io::GimbalToVision & rx, io::GimbalProtocolMode mode)
{
  if (mode == io::GimbalProtocolMode::Legacy) {
    std::vector<uint8_t> buf(sizeof(io::GimbalToVision));
    std::memcpy(buf.data(), &rx, sizeof(io::GimbalToVision));
    return buf;
  }
  constexpr size_t kPayloadLen = sizeof(io::GimbalToVision) - 1;  // 41
  std::vector<uint8_t> buf(kPayloadLen + 3);
  std::memcpy(buf.data(), &rx, kPayloadLen);
  const uint16_t crc = utils::get_crc16(buf.data(), static_cast<uint32_t>(kPayloadLen));
  buf[kPayloadLen] = static_cast<uint8_t>(crc & 0xFFu);
  buf[kPayloadLen + 1] = static_cast<uint8_t>((crc >> 8) & 0xFFu);
  buf[kPayloadLen + 2] = 'G';
  return buf;
}

void test_legacy_wire_compatibility()
{
  io::VisionToGimbal tx{};
  tx.mode = 2;
  tx.yaw = 0.5f;
  tx.yaw_vel = 1.2f;
  tx.yaw_acc = -3.4f;
  tx.pitch = -0.15f;
  tx.pitch_vel = 0.2f;
  tx.pitch_acc = 0.8f;

  const auto frame = io::encode_tx_frame(tx, io::GimbalProtocolMode::Legacy);
  check(frame.size() == 28, "Legacy TX must be exact 28 bytes");
  check(frame[0] == 'V' && frame[1] == 'G' && frame[27] == 'V', "Legacy TX framing bytes exact");
  check(std::memcmp(frame.data(), &tx, 28) == 0, "Legacy TX byte-for-byte identical to VisionToGimbal");

  const auto rx_src = make_sample_rx();
  const auto rx_bytes = encode_rx_for_test(rx_src, io::GimbalProtocolMode::Legacy);
  check(rx_bytes.size() == 42, "Legacy RX must be exact 42 bytes");
  io::GimbalToVision rx_dec{};
  check(
    io::decode_rx_frame(rx_bytes.data(), rx_bytes.size(), io::GimbalProtocolMode::Legacy, rx_dec),
    "Legacy RX decode must succeed");
  check(std::abs(rx_dec.yaw - rx_src.yaw) < 1e-6f && rx_dec.bullet_count == 17, "Legacy RX fields exact");
}

void test_tx_nan_inf_and_invalid_mode_sanitizer()
{
  io::VisionToGimbal bad{};
  bad.mode = 2;
  bad.yaw = std::numeric_limits<float>::quiet_NaN();
  bad.pitch = 0.2f;
  const auto safe1 = io::sanitize_tx_packet(bad);
  check(
    safe1.mode == 0 && safe1.yaw == 0.0f && safe1.pitch == 0.0f && safe1.head[0] == 'V' &&
      safe1.head[1] == 'G' && safe1.tail == 'V',
    "NaN TX must fail-closed to mode=0 all-zero");

  io::VisionToGimbal bad_mode{};
  bad_mode.mode = 9;
  bad_mode.yaw = 0.5f;
  const auto safe2 = io::sanitize_tx_packet(bad_mode);
  check(safe2.mode == 0 && safe2.yaw == 0.0f, "Out-of-range TX mode must fail-closed to mode=0");
}

void test_crc16_framing_and_bit_flip_rejection()
{
  io::VisionToGimbal tx{};
  tx.mode = 1;
  tx.yaw = -0.75f;
  tx.pitch = 0.11f;
  const auto tx_frame = io::encode_tx_frame(tx, io::GimbalProtocolMode::Crc16);
  check(tx_frame.size() == 30, "CRC16 TX must be 30 bytes");
  check(tx_frame[0] == 'V' && tx_frame[1] == 'G' && tx_frame[29] == 'V', "CRC16 TX framing exact");
  check(utils::check_crc16(tx_frame.data(), 29), "CRC16 TX checksum must verify (little-endian)");

  const auto rx_src = make_sample_rx();
  const auto rx_frame = encode_rx_for_test(rx_src, io::GimbalProtocolMode::Crc16);
  check(rx_frame.size() == 44, "CRC16 RX must be 44 bytes");
  io::GimbalToVision rx_dec{};
  check(
    io::decode_rx_frame(rx_frame.data(), rx_frame.size(), io::GimbalProtocolMode::Crc16, rx_dec),
    "CRC16 RX decode must succeed");
  check(std::abs(rx_dec.bullet_speed - 23.8f) < 1e-6f, "CRC16 RX payload exact");

  // 逐字节翻转任意 1 bit，必须 100% 被拒收
  for (size_t i = 0; i < rx_frame.size(); ++i) {
    auto corrupted = rx_frame;
    corrupted[i] ^= 0x01u;
    io::GimbalToVision tmp{};
    check(
      !io::decode_rx_frame(corrupted.data(), corrupted.size(), io::GimbalProtocolMode::Crc16, tmp),
      "CRC16 must reject single-bit flip at byte " + std::to_string(i));
  }
}

void test_single_byte_sliding_sync_resyncs_odd_offset_and_fake_g()
{
  const auto rx_src = make_sample_rx();
  for (const auto mode : {io::GimbalProtocolMode::Legacy, io::GimbalProtocolMode::Crc16}) {
    const auto frame = encode_rx_for_test(rx_src, mode);
    // 注入奇数字节噪声 + 假帧头 'G','X' + 紧邻重复 'G','G','V' 边界
    std::vector<uint8_t> stream = {0xAA, 0x55, 'G', 'X', 0x13, 'G'};
    stream.insert(stream.end(), frame.begin(), frame.end());

    size_t pos = 0;
    auto reader = [&](uint8_t * buf, size_t n) -> int {
      if (pos + n > stream.size()) return 0;
      std::memcpy(buf, stream.data() + pos, n);
      pos += n;
      return 1;
    };

    io::GimbalToVision dec{};
    const int status = io::read_synced_rx_frame(reader, mode, dec);
    check(status == 1, "1-byte sliding sync must recover from odd offset & consecutive 'G','G','V'");
    check(std::abs(dec.yaw - rx_src.yaw) < 1e-6f && dec.mode == 1, "Synced RX payload intact");

    // 伪帧头 'G','V' + 10 字节截断残帧后紧跟真实帧：内嵌回扫必须直接找回真实帧，绝不可吞帧！
    std::vector<uint8_t> fake_gv = {'G', 'V', 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A};
    fake_gv.insert(fake_gv.end(), frame.begin(), frame.end());
    size_t pos2 = 0;
    auto reader2 = [&](uint8_t * buf, size_t n) -> int {
      if (pos2 + n > fake_gv.size()) return 0;
      std::memcpy(buf, fake_gv.data() + pos2, n);
      pos2 += n;
      return 1;
    };
    io::GimbalToVision dec2{};
    check(
      io::read_synced_rx_frame(reader2, mode, dec2) == 1 && std::abs(dec2.yaw - rx_src.yaw) < 1e-6f,
      "fake 'G','V' truncated prefix must resync onto immediately following valid frame without swallowing it");

    // 伪帧头 'G','V' 填充恰好 (frame_size - 1) 字节且尾字节为 'G'，紧跟真实帧 'G','V'...（即连续 'G','G','V' 边界）
    const size_t fsz = (mode == io::GimbalProtocolMode::Crc16) ? 44u : 42u;
    std::vector<uint8_t> fake_tail_g(fsz, 0x11);
    fake_tail_g[0] = 'G';
    fake_tail_g[1] = 'V';
    fake_tail_g[fsz - 1] = 'G';
    fake_tail_g.insert(fake_tail_g.end(), frame.begin(), frame.end());
    size_t pos3 = 0;
    auto reader3 = [&](uint8_t * buf, size_t n) -> int {
      if (pos3 + n > fake_tail_g.size()) return 0;
      std::memcpy(buf, fake_tail_g.data() + pos3, n);
      pos3 += n;
      return 1;
    };
    io::GimbalToVision dec3{};
    check(
      io::read_synced_rx_frame(reader3, mode, dec3) == 1 && std::abs(dec3.yaw - rx_src.yaw) < 1e-6f,
      "tail 'G' immediately followed by valid frame 'G','V' must resync without swallowing frame");

    // RX 含 NaN / 零四元数拒收且不得污染输出参数 out
    auto bad_rx = rx_src;
    bad_rx.q[0] = bad_rx.q[1] = bad_rx.q[2] = bad_rx.q[3] = 0.0f;
    const auto bad_bytes = encode_rx_for_test(bad_rx, mode);
    io::GimbalToVision sentinel{};
    sentinel.yaw = 1.234f;
    check(
      !io::decode_rx_frame(bad_bytes.data(), bad_bytes.size(), mode, sentinel),
      "zero quaternion RX must be rejected");
    check(std::abs(sentinel.yaw - 1.234f) < 1e-6f, "failed decode_rx_frame must not dirty out");
  }
}

}  // namespace

int main()
{
  try {
    test_legacy_wire_compatibility();
    test_tx_nan_inf_and_invalid_mode_sanitizer();
    test_crc16_framing_and_bit_flip_rejection();
    test_single_byte_sliding_sync_resyncs_odd_offset_and_fake_g();
    std::cout << "[PASS] test_gimbal_protocol_safety passed\n";
    return 0;
  } catch (const std::exception & e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
