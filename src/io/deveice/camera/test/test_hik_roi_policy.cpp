#include "hik_roi_policy.hpp"
#include "hikcamera.hpp"

#include <chrono>
#include <iostream>
#include <string>

namespace
{

using namespace std::chrono_literals;

void expect(bool condition, const std::string & message)
{
  if (!condition) {
    std::cerr << "[FAIL] " << message << std::endl;
    std::exit(1);
  }
}

void test_full_frame_mode_expects_sensor_max_and_zero_offset()
{
  const camera::RoiAxisSpec w_spec{64, 1440, 4};
  const camera::RoiAxisSpec h_spec{64, 1080, 2};

  // hardware_roi=false 允许老车配置 target=1280x1024，但寄存器必须严格恢复满画幅 (1440x1080+(0,0))
  const auto plan = camera::plan_roi_dimensions(false, 1280, 1024, w_spec, h_spec);
  expect(plan.ok, "full-frame mode should succeed");
  expect(!plan.fatal_config_error, "full-frame mode should not be fatal");
  expect(plan.width == 1440 && plan.height == 1080, "full-frame mode should target sensor max");
  expect(plan.offset_x == 0 && plan.offset_y == 0, "full-frame mode should expect zero offset");

  std::string err;
  expect(
    camera::verify_roi_readback(plan, camera::RoiReadback{1440, 1080, 0, 0}, err),
    "exact full-frame readback should pass");
  expect(
    !camera::verify_roi_readback(plan, camera::RoiReadback{1280, 1024, 80, 28}, err),
    "stale hardware ROI readback must fail verification in full-frame mode");
  expect(
    !camera::verify_roi_readback(plan, camera::RoiReadback{1440, 1080, 4, 0}, err),
    "non-zero offset readback must fail verification in full-frame mode");
}

void test_hardware_roi_centered_success_and_offset_mismatch_detection()
{
  const camera::RoiAxisSpec w_spec{64, 1440, 4};
  const camera::RoiAxisSpec h_spec{64, 1080, 2};
  const camera::RoiAxisSpec ox_spec{0, 160, 4};
  const camera::RoiAxisSpec oy_spec{0, 56, 2};

  auto plan = camera::plan_roi_dimensions(true, 1280, 1024, w_spec, h_spec);
  expect(plan.ok, "aligned 1280x1024 hardware ROI should succeed");
  plan = camera::compute_centered_offsets(plan, w_spec, h_spec, ox_spec, oy_spec);
  expect(plan.ok, "centered offsets computation should succeed");
  expect(plan.width == 1280 && plan.height == 1024, "ROI size should match target");
  expect(plan.offset_x == 80 && plan.offset_y == 28, "ROI offset should be centered (80, 28)");

  std::string err;
  expect(
    camera::verify_roi_readback(plan, camera::RoiReadback{1280, 1024, 80, 28}, err),
    "exact hardware ROI readback should pass");
  expect(
    !camera::verify_roi_readback(plan, camera::RoiReadback{1280, 1024, 0, 0}, err),
    "silent OffsetX/Y write failure (readback 0,0) must fail verification");
  expect(
    !camera::verify_roi_readback(plan, camera::RoiReadback{1276, 1024, 80, 28}, err),
    "width mismatch readback must fail verification");
}

void test_hardware_roi_out_of_range_is_fatal_config_error()
{
  const camera::RoiAxisSpec w_spec{64, 1440, 4};
  const camera::RoiAxisSpec h_spec{64, 1080, 2};

  const auto over = camera::plan_roi_dimensions(true, 1920, 1080, w_spec, h_spec);
  expect(!over.ok && over.fatal_config_error, "oversized hardware ROI must be fatal config error");

  const auto non_positive = camera::plan_roi_dimensions(true, 0, 1080, w_spec, h_spec);
  expect(
    !non_positive.ok && non_positive.fatal_config_error,
    "non-positive hardware ROI must be fatal config error");
}

void test_hardware_roi_unaligned_inc_is_fatal_config_error()
{
  const camera::RoiAxisSpec w_spec{64, 1440, 4};
  const camera::RoiAxisSpec h_spec{64, 1080, 4};

  // 1282 - 64 = 1218，不能被 4 整除，禁止静默向下对齐缩尺
  const auto unaligned_w = camera::plan_roi_dimensions(true, 1282, 1024, w_spec, h_spec);
  expect(
    !unaligned_w.ok && unaligned_w.fatal_config_error,
    "unaligned width must be rejected as fatal config error");

  const auto unaligned_h = camera::plan_roi_dimensions(true, 1280, 1022, w_spec, h_spec);
  expect(
    !unaligned_h.ok && unaligned_h.fatal_config_error,
    "unaligned height must be rejected as fatal config error");
}

void test_invalid_sensor_spec_is_transient_error()
{
  const camera::RoiAxisSpec bad_w{0, 0, 1};
  const camera::RoiAxisSpec ok_h{64, 1080, 2};

  const auto plan = camera::plan_roi_dimensions(true, 1280, 1024, bad_w, ok_h);
  expect(
    !plan.ok && !plan.fatal_config_error,
    "invalid sensor capability query should be transient error, not fatal config error");
}

void test_output_queue_try_pop_times_out_when_empty_and_wakes_on_shutdown()
{
  camera::HikCamera::OutputQueue queue(2);
  camera::CameraData data;

  const auto t0 = std::chrono::steady_clock::now();
  const bool got_empty = queue.try_pop(data, 30ms);
  const auto elapsed = std::chrono::steady_clock::now() - t0;
  expect(!got_empty, "try_pop on empty queue must return false on timeout");
  expect(elapsed < 500ms, "try_pop must not block indefinitely when no frames arrive");

  const auto frame_ts = std::chrono::steady_clock::now();
  queue.push(camera::CameraData{cv::Mat::zeros(4, 4, CV_8UC3), frame_ts});
  const bool got_frame = queue.try_pop(data, 50ms);
  expect(got_frame && data.timestamp == frame_ts && !data.img.empty(), "try_pop should return pushed frame");

  queue.shutdown();
  const bool got_after_shutdown = queue.try_pop(data, 500ms);
  expect(!got_after_shutdown, "try_pop after shutdown must return false immediately");
}

void test_aspect_distortion_guard()
{
  std::string err;
  // 1440x1080 -> 1280x1024: sx=0.8889, sy=0.9481 -> 相对差异 ~6.25% > 1%
  expect(
    !camera::check_aspect_distortion_allowed(false, false, 1440, 1080, 1280, 1024, err),
    "non-uniform scaling >1% must be rejected when hardware_roi=false and allow_aspect_distortion=false");
  expect(!err.empty(), "rejection must populate error message");

  err.clear();
  expect(
    camera::check_aspect_distortion_allowed(false, true, 1440, 1080, 1280, 1024, err),
    "allow_aspect_distortion=true must permit non-uniform scaling for legacy compatibility");

  expect(
    camera::check_aspect_distortion_allowed(true, false, 1440, 1080, 1280, 1024, err),
    "hardware_roi=true performs sensor crop without distortion, must pass");

  // 等比缩放 (1440x1080 -> 720x540) 即使 allow_aspect_distortion=false 也必须放行
  expect(
    camera::check_aspect_distortion_allowed(false, false, 1440, 1080, 720, 540, err),
    "uniform scaling must pass even when allow_aspect_distortion=false");
}

}  // namespace

int main()
{
  test_full_frame_mode_expects_sensor_max_and_zero_offset();
  test_hardware_roi_centered_success_and_offset_mismatch_detection();
  test_hardware_roi_out_of_range_is_fatal_config_error();
  test_hardware_roi_unaligned_inc_is_fatal_config_error();
  test_invalid_sensor_spec_is_transient_error();
  test_output_queue_try_pop_times_out_when_empty_and_wakes_on_shutdown();
  test_aspect_distortion_guard();
  return 0;
}
