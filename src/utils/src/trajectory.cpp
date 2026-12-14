#include "trajectory.hpp"

#include <algorithm>
#include <cmath>

namespace utils
{
namespace
{
constexpr double g = 9.7833;
constexpr double kMaxPitchRad = 1.48;   // ~84.8 deg（防 tan(pitch) 奇异）
constexpr double kMinVx = 1e-2;         // m/s，水平分速过小视为不可达
constexpr int kRk4Steps = 25;           // 7 m 内每步 <=0.28 m，4 阶精度达 <0.05 mm / <0.01 ms
constexpr int kMaxShootIters = 14;
constexpr double kHeightTolM = 1e-4;    // 0.1 mm 早停
constexpr double kAcceptTolM = 1e-3;    // 1.0 mm 最终验收线

struct Rk4Sample
{
  bool ok = false;
  double y = 0.0;
  double t = 0.0;
};

// 2D 耦合二次空气阻力（以水平位移 x 为自变量，四维状态 [u=vx, p=tan(theta), y, t]）：
//   du/dx = -k * u * sqrt(1 + p^2)
//   dp/dx = -g / u^2   (水平/竖直二次阻力项在 d(vy/vx)/dx 中精确消去)
//   dy/dx = p
//   dt/dx = 1 / u
Rk4Sample integrate_drag_rk4(double v0, double pitch_rad, double d, double k)
{
  if (!std::isfinite(pitch_rad) || std::abs(pitch_rad) >= kMaxPitchRad) {
    return {};
  }
  const double cos_p = std::cos(pitch_rad);
  if (cos_p <= 1e-4) return {};

  double u = v0 * cos_p;
  double p = std::tan(pitch_rad);
  double y = 0.0;
  double t = 0.0;
  const double dx = d / static_cast<double>(kRk4Steps);

  auto deriv = [k](double u_val, double p_val, double & du, double & dp, double & dy, double & dt) -> bool {
    if (!std::isfinite(u_val) || !std::isfinite(p_val) || u_val <= kMinVx || std::abs(p_val) > 1e3) {
      return false;
    }
    const double sec = std::hypot(1.0, p_val);
    du = -k * u_val * sec;
    dp = -g / (u_val * u_val);
    dy = p_val;
    dt = 1.0 / u_val;
    return std::isfinite(du) && std::isfinite(dp) && std::isfinite(dy) && std::isfinite(dt);
  };

  for (int i = 0; i < kRk4Steps; ++i) {
    double du1, dp1, dy1, dt1;
    if (!deriv(u, p, du1, dp1, dy1, dt1)) return {};

    double du2, dp2, dy2, dt2;
    if (!deriv(u + 0.5 * dx * du1, p + 0.5 * dx * dp1, du2, dp2, dy2, dt2)) return {};

    double du3, dp3, dy3, dt3;
    if (!deriv(u + 0.5 * dx * du2, p + 0.5 * dx * dp2, du3, dp3, dy3, dt3)) return {};

    double du4, dp4, dy4, dt4;
    if (!deriv(u + dx * du3, p + dx * dp3, du4, dp4, dy4, dt4)) return {};

    u += (dx / 6.0) * (du1 + 2.0 * du2 + 2.0 * du3 + du4);
    p += (dx / 6.0) * (dp1 + 2.0 * dp2 + 2.0 * dp3 + dp4);
    y += (dx / 6.0) * (dy1 + 2.0 * dy2 + 2.0 * dy3 + dy4);
    t += (dx / 6.0) * (dt1 + 2.0 * dt2 + 2.0 * dt3 + dt4);

    if (!std::isfinite(u) || !std::isfinite(p) || !std::isfinite(y) || !std::isfinite(t) || u <= kMinVx) {
      return {};
    }
  }

  return {true, y, t};
}
}  // namespace

Trajectory::Trajectory(const double v0, const double d, const double h, const double air_drag_k)
: unsolvable(true), fly_time(0.0), pitch(0.0)
{
  if (
    !std::isfinite(v0) || !std::isfinite(d) || !std::isfinite(h) ||
    !std::isfinite(air_drag_k) || v0 <= 0.0 || d <= 1e-6 || air_drag_k < 0.0) {
    return;
  }

  // 1) 真空闭式解（k == 0 时即最终解；k > 0 时作为低弧打靶初值，真空无解则有阻力更必然无解）
  const double a = g * d * d / (2.0 * v0 * v0);
  const double b = -d;
  const double c = a + h;
  const double delta = b * b - 4.0 * a * c;

  if (!std::isfinite(a) || a <= 0.0 || !std::isfinite(delta) || delta < 0.0) {
    return;
  }

  const double tan_pitch_1 = (-b + std::sqrt(delta)) / (2.0 * a);
  const double tan_pitch_2 = (-b - std::sqrt(delta)) / (2.0 * a);
  const double pitch_1 = std::atan(tan_pitch_1);
  const double pitch_2 = std::atan(tan_pitch_2);
  const double t_1 = d / (v0 * std::cos(pitch_1));
  const double t_2 = d / (v0 * std::cos(pitch_2));

  const double vac_pitch = (t_1 < t_2) ? pitch_1 : pitch_2;
  const double vac_time = (t_1 < t_2) ? t_1 : t_2;
  if (!std::isfinite(vac_pitch) || !std::isfinite(vac_time) || vac_time < 0.0) {
    return;
  }

  if (air_drag_k == 0.0) {
    unsolvable = false;
    pitch = vac_pitch;
    fly_time = vac_time;
    return;
  }

  // 2) 2D 耦合二次阻力 RK4 + 低弧支单调括号保护的割线/虚拟目标高度打靶（绝不误跳高弧）
  double cur_pitch = std::clamp(vac_pitch, -kMaxPitchRad + 0.05, kMaxPitchRad - 0.05);
  Rk4Sample cur = integrate_drag_rk4(v0, cur_pitch, d, air_drag_k);
  if (!cur.ok) {
    return;
  }
  double cur_err = cur.y - h;

  double best_pitch = cur_pitch;
  double best_time = cur.t;
  double best_abs_err = std::abs(cur_err);

  bool have_prev = false;
  double prev_pitch = cur_pitch;
  double prev_err = cur_err;
  // 动态记录已探明的低弧上界（跨过射程峰顶 theta* 后钳死在峰顶左侧）
  double peak_upper_bound = kMaxPitchRad - 0.02;

  for (int iter = 0; iter < kMaxShootIters && best_abs_err > kHeightTolM; ++iter) {
    double step = 0.0;
    // 虚拟目标高度一阶几何映射：atan(tan(theta) - err / d) - theta，天然带 cos^2(theta) 缩放防陡仰角过冲
    const double geom_step = std::atan(std::tan(cur_pitch) - cur_err / d) - cur_pitch;
    if (have_prev && std::abs(cur_pitch - prev_pitch) > 1e-9) {
      const double slope = (cur_err - prev_err) / (cur_pitch - prev_pitch);
      // 仅在低弧严格单调递增支 (dy/dtheta > 0) 使用割线步；靠近峰顶时退回阻尼几何步
      if (std::isfinite(slope) && slope > 1e-3 * d) {
        step = -cur_err / slope;
      } else {
        step = 0.5 * geom_step;
      }
    } else {
      step = geom_step;
    }

    step = std::clamp(step, -0.35, 0.35);
    if (std::abs(step) < 1e-9) break;

    double next_pitch = std::clamp(cur_pitch + step, -kMaxPitchRad + 0.02, peak_upper_bound);
    step = next_pitch - cur_pitch;
    if (std::abs(step) < 1e-9) break;
    Rk4Sample next = integrate_drag_rk4(v0, next_pitch, d, air_drag_k);
    // 步长回溯：若跨出可达域，或向增角方向迈步后高度不升反降（越过射程峰顶 theta*），收缩步长并压低上界
    for (int shrink = 0; shrink < 5; ++shrink) {
      const bool crossed_peak =
        next.ok && (next_pitch > cur_pitch + 1e-7) && (next.y <= cur.y);
      if (next.ok && !crossed_peak) break;
      if (crossed_peak) {
        peak_upper_bound = std::min(peak_upper_bound, next_pitch);
      }
      step *= 0.5;
      if (std::abs(step) < 1e-8) {
        next.ok = false;
        break;
      }
      next_pitch = std::clamp(cur_pitch + step, -kMaxPitchRad + 0.02, peak_upper_bound);
      next = integrate_drag_rk4(v0, next_pitch, d, air_drag_k);
    }
    if (!next.ok) break;
    if ((next_pitch > cur_pitch + 1e-7) && (next.y <= cur.y)) break;

    prev_pitch = cur_pitch;
    prev_err = cur_err;
    have_prev = true;

    cur_pitch = next_pitch;
    cur = next;
    cur_err = cur.y - h;

    if (std::abs(cur_err) < best_abs_err) {
      best_abs_err = std::abs(cur_err);
      best_pitch = cur_pitch;
      best_time = cur.t;
    }
  }

  if (
    !std::isfinite(best_pitch) || !std::isfinite(best_time) ||
    best_time <= 0.0 || best_abs_err > kAcceptTolM) {
    return;
  }

  // 低弧支最终验收：确认解点处 dy/dtheta > 0，彻底杜绝高弧解逃逸
  const double probe_eps = 1e-4;
  const Rk4Sample probe_hi = integrate_drag_rk4(v0, best_pitch + probe_eps, d, air_drag_k);
  const Rk4Sample probe_lo = integrate_drag_rk4(v0, best_pitch - probe_eps, d, air_drag_k);
  if (!probe_hi.ok || !probe_lo.ok || probe_hi.y <= probe_lo.y) {
    return;
  }

  unsolvable = false;
  pitch = best_pitch;
  fly_time = best_time;
}

}  // namespace utils