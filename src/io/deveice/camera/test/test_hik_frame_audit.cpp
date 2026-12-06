#include "hikcamera.hpp"

#include <chrono>
#include <cstdint>
#include <iostream>
#include <string>

namespace
{

using namespace std::chrono_literals;

void expect(bool condition, const std::string & message)
{
  if (!condition) {
    std::cerr << message << std::endl;
    std::exit(1);
  }
}

void test_first_frame_has_no_delta()
{
  camera::HikFrameAudit audit;

  camera::HikFrameAudit::FrameSample sample;
  sample.frame_num = 10;
  sample.dev_timestamp = 1000;
  sample.host_timestamp = 5000;
  sample.exposure_us = 3000.0F;
  sample.get_begin = std::chrono::steady_clock::time_point{} + 100ms;
  sample.get_end = sample.get_begin + 8ms;
  sample.host_recv = sample.get_end + 20us;
  sample.t0 = sample.host_recv - 4500us;
  sample.processing_done = sample.host_recv + 2ms;

  const auto result = audit.record_frame(sample);

  expect(!result.has_previous, "first frame should not have previous sample");
  expect(result.frame_gap == 0, "first frame gap should be zero");
  expect(result.dev_timestamp_delta == 0, "first device timestamp delta should be zero");
  expect(result.host_timestamp_delta == 0, "first host timestamp delta should be zero");
  expect(result.get_interval_us == 0, "first get interval should be zero");
  expect(result.get_duration_us == 8000, "get duration should be 8000us");
  expect(result.host_recv_after_get_us == 20, "host-recv-after-get should be 20us");
  expect(result.host_minus_t0_us == 4500, "host-minus-t0 should be 4500us");
  expect(result.post_get_processing_us == 2000, "post-get processing should be 2000us");
}

void test_second_frame_reports_deltas()
{
  camera::HikFrameAudit audit;

  camera::HikFrameAudit::FrameSample first;
  first.frame_num = 10;
  first.dev_timestamp = 1000;
  first.host_timestamp = 5000;
  first.exposure_us = 3000.0F;
  first.get_begin = std::chrono::steady_clock::time_point{} + 100ms;
  first.get_end = first.get_begin + 8ms;
  first.host_recv = first.get_end + 20us;
  first.t0 = first.host_recv - 4500us;
  first.processing_done = first.host_recv + 2ms;
  audit.record_frame(first);

  camera::HikFrameAudit::FrameSample second;
  second.frame_num = 12;
  second.dev_timestamp = 2600;
  second.host_timestamp = 6600;
  second.exposure_us = 3000.0F;
  second.get_begin = std::chrono::steady_clock::time_point{} + 120ms;
  second.get_end = second.get_begin + 7ms;
  second.host_recv = second.get_end + 30us;
  second.t0 = second.host_recv - 4200us;
  second.processing_done = second.host_recv + 3ms;

  const auto result = audit.record_frame(second);

  expect(result.has_previous, "second frame should have previous sample");
  expect(result.frame_gap == 2, "frame gap should be two");
  expect(result.dev_timestamp_delta == 1600, "device timestamp delta should be 1600");
  expect(result.host_timestamp_delta == 1600, "host timestamp delta should be 1600");
  expect(result.get_interval_us == 20000, "get interval should be 20000us");
  expect(result.get_duration_us == 7000, "get duration should be 7000us");
  expect(result.host_recv_after_get_us == 30, "host-recv-after-get should be 30us");
  expect(result.host_minus_t0_us == 4200, "host-minus-t0 should be 4200us");
  expect(result.post_get_processing_us == 3000, "post-get processing should be 3000us");
}

void test_frame_counter_reset_is_reported_as_signed_gap()
{
  camera::HikFrameAudit audit;

  camera::HikFrameAudit::FrameSample first;
  first.frame_num = 120;
  first.dev_timestamp = 5000;
  first.host_timestamp = 5000;
  first.get_begin = std::chrono::steady_clock::time_point{} + 100ms;
  first.get_end = first.get_begin + 8ms;
  first.host_recv = first.get_end;
  first.t0 = first.host_recv;
  first.processing_done = first.host_recv + 2ms;
  audit.record_frame(first);

  camera::HikFrameAudit::FrameSample second;
  second.frame_num = 3;
  second.dev_timestamp = 2000;
  second.host_timestamp = 6000;
  second.get_begin = std::chrono::steady_clock::time_point{} + 120ms;
  second.get_end = second.get_begin + 8ms;
  second.host_recv = second.get_end;
  second.t0 = second.host_recv;
  second.processing_done = second.host_recv + 2ms;

  const auto result = audit.record_frame(second);

  expect(result.has_previous, "reset frame should have previous sample");
  expect(result.frame_gap == -117, "frame reset should keep signed negative frame gap");
  expect(result.frame_counter_reset, "frame reset should be explicitly marked");
  expect(
    result.dev_timestamp_delta == -3000,
    "设备时间戳回退时 delta 应保留有符号负值");
}

void test_queue_full_count_is_tracked()
{
  camera::HikFrameAudit audit;

  audit.record_queue_full();
  audit.record_queue_full();

  expect(audit.queue_full_count() == 2, "queue full count should be two");
}

void test_camera_output_queue_drops_oldest_when_full()
{
  int full_count = 0;
  camera::HikCamera::OutputQueue queue(2, [&full_count] { ++full_count; });
  const auto t0 = std::chrono::steady_clock::time_point{};

  queue.push(camera::CameraData{cv::Mat{}, t0 + 10ms});
  queue.push(camera::CameraData{cv::Mat{}, t0 + 20ms});
  queue.push(camera::CameraData{cv::Mat{}, t0 + 30ms});

  camera::CameraData first;
  camera::CameraData second;
  queue.pop(first);
  queue.pop(second);

  expect(
    first.timestamp == t0 + 20ms,
    "camera output queue should discard the oldest frame when full");
  expect(
    second.timestamp == t0 + 30ms,
    "camera output queue should keep the newest frame when full");
  expect(full_count == 1, "camera output queue should call full handler when full");
}

}  // namespace

int main()
{
  test_first_frame_has_no_delta();
  test_second_frame_reports_deltas();
  test_frame_counter_reset_is_reported_as_signed_gap();
  test_queue_full_count_is_tracked();
  test_camera_output_queue_drops_oldest_when_full();
  return 0;
}
