#ifndef HIK_ROI_POLICY_HPP
#define HIK_ROI_POLICY_HPP

#include <algorithm>
#include <cmath>
#include <string>

namespace camera
{

struct RoiAxisSpec
{
  unsigned int min{0};
  unsigned int max{0};
  unsigned int inc{1};
};

struct RoiPlan
{
  bool ok{false};
  bool fatal_config_error{false};
  unsigned int width{0};
  unsigned int height{0};
  unsigned int offset_x{0};
  unsigned int offset_y{0};
  std::string error;
};

struct RoiReadback
{
  unsigned int width{0};
  unsigned int height{0};
  unsigned int offset_x{0};
  unsigned int offset_y{0};
};

inline unsigned int align_down_to_inc(
  unsigned int desired, unsigned int min_val, unsigned int max_val, unsigned int inc)
{
  const unsigned int clamped = std::clamp(desired, min_val, max_val);
  if (inc <= 1) {
    return clamped;
  }
  return min_val + ((clamped - min_val) / inc) * inc;
}

inline RoiPlan plan_roi_dimensions(
  bool hardware_roi, int target_w, int target_h,
  const RoiAxisSpec & w_spec, const RoiAxisSpec & h_spec)
{
  RoiPlan plan;
  if (w_spec.max == 0 || h_spec.max == 0 || w_spec.min > w_spec.max || h_spec.min > h_spec.max) {
    plan.error = "传感器 Width/Height 能力范围无效";
    return plan;
  }

  if (!hardware_roi) {
    plan.ok = true;
    plan.width = w_spec.max;
    plan.height = h_spec.max;
    plan.offset_x = 0;
    plan.offset_y = 0;
    return plan;
  }

  if (target_w <= 0 || target_h <= 0) {
    plan.fatal_config_error = true;
    plan.error = "hardware_roi=true 但目标尺寸非正: " +
      std::to_string(target_w) + "x" + std::to_string(target_h);
    return plan;
  }

  const unsigned int req_w = static_cast<unsigned int>(target_w);
  const unsigned int req_h = static_cast<unsigned int>(target_h);
  if (req_w < w_spec.min || req_w > w_spec.max || req_h < h_spec.min || req_h > h_spec.max) {
    plan.fatal_config_error = true;
    plan.error = "hardware_roi=true 但目标尺寸 " +
      std::to_string(req_w) + "x" + std::to_string(req_h) +
      " 超出传感器允许范围 [" + std::to_string(w_spec.min) + "," + std::to_string(w_spec.max) +
      "]x[" + std::to_string(h_spec.min) + "," + std::to_string(h_spec.max) + "]";
    return plan;
  }

  const unsigned int w_inc = (w_spec.inc == 0) ? 1u : w_spec.inc;
  const unsigned int h_inc = (h_spec.inc == 0) ? 1u : h_spec.inc;
  if (((req_w - w_spec.min) % w_inc) != 0 || ((req_h - h_spec.min) % h_inc) != 0) {
    plan.fatal_config_error = true;
    plan.error = "hardware_roi=true 但目标尺寸 " +
      std::to_string(req_w) + "x" + std::to_string(req_h) +
      " 不满足传感器步进约束 (width_min=" + std::to_string(w_spec.min) +
      ", width_inc=" + std::to_string(w_inc) +
      ", height_min=" + std::to_string(h_spec.min) +
      ", height_inc=" + std::to_string(h_inc) + ")，拒绝静默缩尺";
    return plan;
  }

  plan.ok = true;
  plan.width = req_w;
  plan.height = req_h;
  plan.offset_x = 0;
  plan.offset_y = 0;
  return plan;
}

inline RoiPlan compute_centered_offsets(
  const RoiPlan & dim_plan,
  const RoiAxisSpec & w_spec, const RoiAxisSpec & h_spec,
  const RoiAxisSpec & ox_spec, const RoiAxisSpec & oy_spec)
{
  RoiPlan plan = dim_plan;
  if (!dim_plan.ok) {
    return plan;
  }
  if (ox_spec.min > ox_spec.max || oy_spec.min > oy_spec.max) {
    plan.ok = false;
    plan.error = "传感器 OffsetX/OffsetY 能力范围无效";
    return plan;
  }

  const unsigned int raw_ox = (w_spec.max > dim_plan.width) ? ((w_spec.max - dim_plan.width) / 2) : 0;
  const unsigned int raw_oy = (h_spec.max > dim_plan.height) ? ((h_spec.max - dim_plan.height) / 2) : 0;
  plan.offset_x = align_down_to_inc(raw_ox, ox_spec.min, ox_spec.max, ox_spec.inc);
  plan.offset_y = align_down_to_inc(raw_oy, oy_spec.min, oy_spec.max, oy_spec.inc);
  return plan;
}

inline bool verify_roi_readback(
  const RoiPlan & expected, const RoiReadback & actual, std::string & error)
{
  if (!expected.ok) {
    error = "预期 ROI 计划无效";
    return false;
  }
  if (
    actual.width != expected.width || actual.height != expected.height ||
    actual.offset_x != expected.offset_x || actual.offset_y != expected.offset_y)
  {
    error = "ROI 读回值与预期不符: actual=" +
      std::to_string(actual.width) + "x" + std::to_string(actual.height) +
      "+(" + std::to_string(actual.offset_x) + "," + std::to_string(actual.offset_y) + ")" +
      " != expected=" +
      std::to_string(expected.width) + "x" + std::to_string(expected.height) +
      "+(" + std::to_string(expected.offset_x) + "," + std::to_string(expected.offset_y) + ")";
    return false;
  }
  return true;
}

inline bool check_aspect_distortion_allowed(
  bool hardware_roi, bool allow_aspect_distortion,
  int sensor_w, int sensor_h, int target_w, int target_h,
  std::string & error)
{
  if (hardware_roi || allow_aspect_distortion) {
    return true;
  }
  if (sensor_w <= 0 || sensor_h <= 0 || target_w <= 0 || target_h <= 0) {
    return true;
  }
  const double sx = static_cast<double>(target_w) / static_cast<double>(sensor_w);
  const double sy = static_cast<double>(target_h) / static_cast<double>(sensor_h);
  const double max_s = std::max(sx, sy);
  if (max_s > 0.0 && std::abs(sx - sy) / max_s > 0.01) {
    error = "hardware_roi=false 且 allow_aspect_distortion=false，检测到非等比拉伸 (>1%): sensor=" +
      std::to_string(sensor_w) + "x" + std::to_string(sensor_h) +
      " -> target=" + std::to_string(target_w) + "x" + std::to_string(target_h) +
      "，拒绝启动（请改用原生尺寸、开启 hardware_roi: true 或显式设置 allow_aspect_distortion: true）";
    return false;
  }
  return true;
}

}  // namespace camera

#endif  // HIK_ROI_POLICY_HPP
