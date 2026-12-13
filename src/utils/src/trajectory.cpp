#include "trajectory.hpp"

#include <cmath>

namespace utils
{
constexpr double g = 9.7833;

Trajectory::Trajectory(const double v0, const double d, const double h)
{
  if (!std::isfinite(v0) || !std::isfinite(d) || !std::isfinite(h) || v0 <= 0.0 || d <= 1e-6) {
    unsolvable = true;
    return;
  }

  auto a = g * d * d / (2 * v0 * v0);
  auto b = -d;
  auto c = a + h;
  auto delta = b * b - 4 * a * c;

  if (!std::isfinite(a) || a <= 0.0 || !std::isfinite(delta) || delta < 0.0) {
    unsolvable = true;
    return;
  }

  auto tan_pitch_1 = (-b + std::sqrt(delta)) / (2 * a);
  auto tan_pitch_2 = (-b - std::sqrt(delta)) / (2 * a);
  auto pitch_1 = std::atan(tan_pitch_1);
  auto pitch_2 = std::atan(tan_pitch_2);
  auto t_1 = d / (v0 * std::cos(pitch_1));
  auto t_2 = d / (v0 * std::cos(pitch_2));

  const double chosen_pitch = (t_1 < t_2) ? pitch_1 : pitch_2;
  const double chosen_time = (t_1 < t_2) ? t_1 : t_2;
  if (!std::isfinite(chosen_pitch) || !std::isfinite(chosen_time) || chosen_time < 0.0) {
    unsolvable = true;
    return;
  }

  unsolvable = false;
  pitch = chosen_pitch;
  fly_time = chosen_time;
}

}  // namespace utils