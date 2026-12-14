#ifndef TOOLS__TRAJECTORY_HPP
#define TOOLS__TRAJECTORY_HPP

namespace utils
{
struct Trajectory
{
  bool unsolvable;
  double fly_time;
  double pitch;  // 抬头为正

  // 2D 弹道解算（支持真空闭式解与耦合二次空气阻力 RK4 解算）：
  // v0 子弹初速度大小，单位：m/s
  // d 目标水平距离，单位：m
  // h 目标竖直高度，单位：m
  // air_drag_k 单位质量二次阻力系数 (1/m)，默认 0.0 走真空闭式解（17 mm 典型实测值约 0.01903）
  Trajectory(const double v0, const double d, const double h, const double air_drag_k = 0.0);
};

}  // namespace utils

#endif  // TOOLS__TRAJECTORY_HPP