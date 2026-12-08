#ifndef TOOLS__BRIDGE_TIME_SYNC_HPP
#define TOOLS__BRIDGE_TIME_SYNC_HPP

#include <chrono>
#include <cstdint>

namespace tools
{

// 将同机 bridge 在串口收帧瞬间写入的 ROS system_clock 时间戳（msg_stamp_ns）
// 映射回本进程的 steady_clock 时间轴，以剥离 DDS 传输与线程唤醒引入的随机抖动。
//
// 约束与防御：
//  - 若 msg_stamp_ns <= 0（未打标）、transport_delay < 0（系统时钟回调/不同步）
//    或 transport_delay > max_transport_delay（如 use_sim_time 仿真时钟或极端卡顿），
//    安全回退为接收时刻 rx_steady。
inline std::chrono::steady_clock::time_point resolve_bridge_sample_time(
  std::chrono::steady_clock::time_point rx_steady,
  std::chrono::system_clock::time_point rx_sys,
  int64_t msg_stamp_ns,
  std::chrono::nanoseconds max_transport_delay = std::chrono::milliseconds(200))
{
  if (msg_stamp_ns <= 0 || max_transport_delay.count() < 0) {
    return rx_steady;
  }
  const auto rx_sys_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
    rx_sys.time_since_epoch()).count();
  const auto transport_delay_ns = rx_sys_ns - msg_stamp_ns;
  if (transport_delay_ns < 0 || transport_delay_ns > max_transport_delay.count()) {
    return rx_steady;
  }
  return rx_steady - std::chrono::duration_cast<std::chrono::steady_clock::duration>(
    std::chrono::nanoseconds(transport_delay_ns));
}

}  // namespace tools

#endif  // TOOLS__BRIDGE_TIME_SYNC_HPP
