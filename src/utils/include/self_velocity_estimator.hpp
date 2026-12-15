#ifndef TOOLS__SELF_VELOCITY_ESTIMATOR_HPP
#define TOOLS__SELF_VELOCITY_ESTIMATOR_HPP

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>

namespace utils
{

/// 哨兵自车速度前馈估计与安全门控器（纯 C++，无 ROS 依赖，线程安全）。
///
/// 坐标变换契约（对齐 ROS 2 标准 nav_msgs/Odometry 与 ITL_SentryNav pose_adapter）：
/// - Odometry.twist.twist.linear 表达在 child_frame_id（如 fake_yaw_base）系下；
/// - Odometry.pose.orientation 为 R_{child -> odom}；
/// - 因而自车在大地水平 odom 系下的线速度为：v_odom = R(q_child_to_odom) * v_child；
/// - 再经水平 Z 轴外参偏角 yaw_offset_rad（odom -> 自瞄云台 IMU 世界系）旋转：
///     v_world = R_z(yaw_offset_rad) * v_odom。
///
/// Fail-Closed 安全护栏：
/// - 任意输入非有限、四元数退化、速度模长超 max_speed_mps、或距最近有效更新超时 timeout_s，
///   均自动返回 Eigen::Vector3d::Zero()，绝不将发散里程计速度注入跟踪或弹道。
class SelfVelocityEstimator
{
public:
  struct Config
  {
    double timeout_s = 0.35;         // 超时后自动归零（s），兼容 10 Hz Point-LIO /odom 与单帧抖动
    double max_future_skew_s = 0.12; // 允许的合法负 age_s 偏置（s），覆盖 image_imu_offset(<=0.1s)+读出耗时
    double max_speed_mps = 5.0;      // 物理速度上限（m/s），超限视为发散拒用
    double max_angular_speed_rad_s = 25.0;  // 物理底盘角速度上限（rad/s），超限视为发散拒用
    double max_accel_mps2 = 6.0;     // 物理加速度上限（m/s^2），用于低频 /odom 滞后外推限幅
    double max_extrap_s = 0.15;      // 最大线性外推时长（s），防止断流期间发散
    double yaw_offset_rad = 0.0;     // odom -> gimbal_world 的 Z 轴水平偏角（rad）
    double lpf_alpha = 0.6;          // 50 Hz 参考基准下的等效低通系数 [0.05, 1.0]，按真实 dt 连续化
    // 云台旋转中心相对 Odometry child_frame_id 原点的偏心杠杆臂（m，child 系下）：
    // 用于补全哨兵小陀螺时底盘角速度产生的切向速度 ω_child × r_gimbal/child。默认 Zero 100% 兼容。
    Eigen::Vector3d gimbal_lever_arm_child = Eigen::Vector3d::Zero();
  };

  using Clock = std::chrono::steady_clock;

  SelfVelocityEstimator() : SelfVelocityEstimator(Config{}) {}

  explicit SelfVelocityEstimator(const Config & config)
  {
    config_.timeout_s =
      (std::isfinite(config.timeout_s) && config.timeout_s > 0.0) ? config.timeout_s : 0.35;
    config_.max_future_skew_s =
      (std::isfinite(config.max_future_skew_s) && config.max_future_skew_s >= 0.0)
        ? config.max_future_skew_s
        : 0.12;
    config_.max_speed_mps =
      (std::isfinite(config.max_speed_mps) && config.max_speed_mps > 0.0)
        ? config.max_speed_mps
        : 5.0;
    config_.max_angular_speed_rad_s =
      (std::isfinite(config.max_angular_speed_rad_s) && config.max_angular_speed_rad_s > 0.0)
        ? config.max_angular_speed_rad_s
        : 25.0;
    config_.gimbal_lever_arm_child =
      config.gimbal_lever_arm_child.allFinite()
        ? config.gimbal_lever_arm_child
        : Eigen::Vector3d::Zero();
    config_.max_accel_mps2 =
      (std::isfinite(config.max_accel_mps2) && config.max_accel_mps2 >= 0.0)
        ? config.max_accel_mps2
        : 6.0;
    config_.max_extrap_s =
      (std::isfinite(config.max_extrap_s) && config.max_extrap_s >= 0.0)
        ? config.max_extrap_s
        : 0.15;
    config_.yaw_offset_rad = std::isfinite(config.yaw_offset_rad) ? config.yaw_offset_rad : 0.0;
    config_.lpf_alpha = std::isfinite(config.lpf_alpha)
                          ? std::clamp(config.lpf_alpha, 0.05, 1.0)
                          : 0.6;
    // 将 50 Hz (dt_ref = 0.02 s) 基准 alpha 转为连续时间常数 tau，消除 10 Hz /odom 下的人为群延迟放大
    if (config_.lpf_alpha < 1.0 - 1e-9) {
      constexpr double kRefDtS = 0.02;
      lpf_tau_s_ = -kRefDtS / std::log(1.0 - config_.lpf_alpha);
    } else {
      lpf_tau_s_ = 0.0;
    }
    const double c = std::cos(config_.yaw_offset_rad);
    const double s = std::sin(config_.yaw_offset_rad);
    R_odom_to_world_ << c, -s, 0.0,
                        s,  c, 0.0,
                        0.0, 0.0, 1.0;
  }

  /// 输入 Odometry 姿态与 child 系线速度（默认角速度为零，100% 向后兼容）。
  bool update_from_child_twist(
    const Eigen::Quaterniond & q_child_to_odom,
    const Eigen::Vector3d & v_child,
    Clock::time_point stamp)
  {
    return update_from_child_twist(q_child_to_odom, v_child, Eigen::Vector3d::Zero(), stamp);
  }

  /// 输入 Odometry 姿态、child 系线速度与角速度；若配置了非零云台偏心臂 r_gimbal/child，
  /// 自动叠加切向速度 ω_child × r_gimbal/child；任意校验失败时 fail-closed 清零并返回 false。
  bool update_from_child_twist(
    const Eigen::Quaterniond & q_child_to_odom,
    const Eigen::Vector3d & v_child,
    const Eigen::Vector3d & omega_child,
    Clock::time_point stamp)
  {
    if (!q_child_to_odom.coeffs().allFinite() || !v_child.allFinite()) {
      invalidate();
      return false;
    }
    const double q_norm = q_child_to_odom.norm();
    if (!std::isfinite(q_norm) || q_norm < 1e-6) {
      invalidate();
      return false;
    }
    Eigen::Vector3d v_eff_child = v_child;
    if (config_.gimbal_lever_arm_child.squaredNorm() > 1e-12) {
      if (!omega_child.allFinite()) {
        invalidate();
        return false;
      }
      const double w_norm = omega_child.norm();
      if (!std::isfinite(w_norm) || w_norm > config_.max_angular_speed_rad_s) {
        invalidate();
        return false;
      }
      v_eff_child += omega_child.cross(config_.gimbal_lever_arm_child);
    }
    const Eigen::Quaterniond q_unit = q_child_to_odom.normalized();
    const Eigen::Vector3d v_world = R_odom_to_world_ * (q_unit.toRotationMatrix() * v_eff_child);
    return update_world_velocity(v_world, stamp);
  }

  /// 计算云台旋转产生的枪口杠杆臂世界系切向速度（pitch 向下为正，与云台/仿真约定严格一致）：
  /// u_muzzle = [cos(p)cos(y), cos(p)sin(y), -sin(p)]^T，v_muzzle = L * du_muzzle/dt。
  /// 任意非有限或超幅值时 fail-closed 返回零向量。
  static Eigen::Vector3d muzzle_tangential_velocity(
    double yaw, double pitch_down_pos, double yaw_vel, double pitch_vel_down_pos,
    double barrel_length_m, double max_speed_mps = 3.0)
  {
    if (
      !std::isfinite(yaw) || !std::isfinite(pitch_down_pos) ||
      !std::isfinite(yaw_vel) || !std::isfinite(pitch_vel_down_pos) ||
      !std::isfinite(barrel_length_m) || barrel_length_m <= 0.0 ||
      !std::isfinite(max_speed_mps) || max_speed_mps <= 0.0) {
      return Eigen::Vector3d::Zero();
    }
    const double cy = std::cos(yaw);
    const double sy = std::sin(yaw);
    const double cp = std::cos(pitch_down_pos);
    const double sp = std::sin(pitch_down_pos);
    const Eigen::Vector3d v(
      barrel_length_m * (-pitch_vel_down_pos * sp * cy - yaw_vel * cp * sy),
      barrel_length_m * (-pitch_vel_down_pos * sp * sy + yaw_vel * cp * cy),
      barrel_length_m * (-pitch_vel_down_pos * cp));
    if (!v.allFinite() || v.norm() > max_speed_mps) {
      return Eigen::Vector3d::Zero();
    }
    return v;
  }

  /// 直接输入已对齐自瞄世界系的自车速度（供仿真/单元测试使用）。
  bool update_world_velocity(const Eigen::Vector3d & v_world, Clock::time_point stamp)
  {
    if (!v_world.allFinite()) {
      invalidate();
      return false;
    }
    const double speed = v_world.norm();
    if (!std::isfinite(speed) || speed > config_.max_speed_mps) {
      invalidate();
      return false;
    }

    std::lock_guard<std::mutex> lk(mutex_);
    if (valid_) {
      const double dt_s = std::chrono::duration<double>(stamp - last_stamp_).count();
      if (!std::isfinite(dt_s)) {
        valid_ = false;
        last_dt_s_ = 0.0;
        prev_vel_.setZero();
        curr_vel_.setZero();
        accel_.setZero();
        return false;
      }
      // 乱序/重复旧帧或大幅时钟回拨保护：大回拨（< -timeout_s）立刻失效重置，
      // 其余非单调或重复戳（<= 1 us）直接丢弃，防止 last_dt_s_ 归零、误步进 LPF 或倒拨 last_stamp_
      if (dt_s < -config_.timeout_s) {
        valid_ = false;
        last_dt_s_ = 0.0;
        prev_vel_.setZero();
        curr_vel_.setZero();
        accel_.setZero();
        return false;
      }
      if (dt_s <= 1e-6) {
        return false;
      }
      // 断流超时后恢复的首帧按冷启动重置，杜绝把陈旧速度通过 LPF/prev_vel_ 注入当前估计
      if (dt_s > config_.timeout_s) {
        prev_vel_ = v_world;
        curr_vel_ = v_world;
        accel_.setZero();
        last_dt_s_ = 0.0;
        last_stamp_ = stamp;
        return true;
      }
      prev_vel_ = curr_vel_;
      last_dt_s_ = dt_s;
      double alpha_eff = config_.lpf_alpha;
      if (lpf_tau_s_ <= 0.0) {
        alpha_eff = 1.0;
      } else {
        alpha_eff = 1.0 - std::exp(-last_dt_s_ / lpf_tau_s_);
      }
      curr_vel_ = alpha_eff * v_world + (1.0 - alpha_eff) * curr_vel_;
      // 静止死区与刹车跨零残差保护：
      // 1) 观测与滤波速度均落入静止噪底（< 0.08 m/s）时清零加速度；
      // 2) 减速跨零且残余速度 < 0.15 m/s 时清零加速度，杜绝刹车叠加 1.7σ–2σ 过零噪声被误当反向起步加速度
      if ((v_world.norm() < 0.08 && curr_vel_.norm() < 0.08) ||
          (prev_vel_.dot(curr_vel_) <= 0.0 && curr_vel_.norm() < 0.15)) {
        accel_.setZero();
      } else if (last_dt_s_ >= 0.005 && config_.max_accel_mps2 > 0.0) {
        // 在有效采样间隔（>= 5 ms）上估计有界加速度，用于消除低频 10 Hz /odom 的阶梯保持与传输滞后
        Eigen::Vector3d a_raw = (curr_vel_ - prev_vel_) / last_dt_s_;
        const double a_norm = a_raw.norm();
        if (std::isfinite(a_norm) && a_norm > config_.max_accel_mps2) {
          a_raw *= (config_.max_accel_mps2 / a_norm);
        }
        if (a_raw.allFinite()) {
          // 低频（>= 40 ms）直接响应急加急刹；高频轻度平滑抑制差分噪声
          const double a_alpha = (last_dt_s_ >= 0.04) ? 0.85 : 0.4;
          accel_ = a_alpha * a_raw + (1.0 - a_alpha) * accel_;
        }
      }
    } else {
      prev_vel_ = v_world;
      curr_vel_ = v_world;
      accel_.setZero();
      last_dt_s_ = 0.0;
      valid_ = true;
    }
    last_stamp_ = stamp;
    return true;
  }

  /// 获取当前有效瞬时自车世界系速度（含对低频/延迟 /odom 的有界线性前推）；过期或无效时 fail-closed 返回 Zero。
  Eigen::Vector3d velocity(Clock::time_point now) const
  {
    std::lock_guard<std::mutex> lk(mutex_);
    if (!is_fresh_locked(now)) {
      return Eigen::Vector3d::Zero();
    }
    return extrapolate_locked(now);
  }

  /// 获取对齐至 now 时刻的自车速度：当查询时刻落入高频 /odom（<= 35 ms 间隔）最近采样区间
  /// [last_stamp - last_dt, last_stamp] 时返回区间线性插值（在 age_s=0 处精确连续衔接 curr_vel_）；
  /// 当 age_s > 0 或低频 /odom 时统一连续返回对齐至 now 时刻的有界外推速度，实现全时域 C0 连续无跳变。
  Eigen::Vector3d step_average_velocity(Clock::time_point now) const
  {
    std::lock_guard<std::mutex> lk(mutex_);
    if (!is_fresh_locked(now)) {
      return Eigen::Vector3d::Zero();
    }
    const double age_s = std::chrono::duration<double>(now - last_stamp_).count();
    constexpr double kHighRateMaxDtS = 0.035;
    if (last_dt_s_ > 0.0 && last_dt_s_ <= kHighRateMaxDtS && age_s <= 1e-6) {
      const double alpha = std::clamp(1.0 + age_s / last_dt_s_, 0.0, 1.0);
      return prev_vel_ + alpha * (curr_vel_ - prev_vel_);
    }
    return extrapolate_locked(now);
  }

  bool is_valid(Clock::time_point now) const
  {
    std::lock_guard<std::mutex> lk(mutex_);
    return is_fresh_locked(now);
  }

  void invalidate()
  {
    std::lock_guard<std::mutex> lk(mutex_);
    valid_ = false;
    last_dt_s_ = 0.0;
    prev_vel_.setZero();
    curr_vel_.setZero();
    accel_.setZero();
  }

private:
  Eigen::Vector3d extrapolate_locked(Clock::time_point now) const
  {
    const double age_s = std::chrono::duration<double>(now - last_stamp_).count();
    if (!std::isfinite(age_s) || age_s <= 1e-6 || config_.max_extrap_s <= 0.0 ||
        config_.max_accel_mps2 <= 0.0) {
      return curr_vel_;
    }
    const double curr_speed = curr_vel_.norm();
    // 已处于静止噪底：禁止从近零速度向外推出假速度（防止过零微噪声叠加历史加速度反向暴走）
    if (curr_speed < 0.05) {
      return curr_vel_;
    }
    double effective_dt = std::clamp(age_s, 0.0, config_.max_extrap_s);
    const double v_dot_a = curr_vel_.dot(accel_);
    // 减速段按沿速度方向的预计刹停时长 t_stop 统一截断外推步长，
    // 确保直线/曲线/颠簸刹停到停点后全轴同步止步，杜绝正交轴残留反向假速度
    if (v_dot_a < 0.0) {
      const double a_proj = v_dot_a / curr_speed;  // < 0
      if (a_proj < -1e-6) {
        const double t_stop = -curr_speed / a_proj;
        effective_dt = std::min(effective_dt, std::max(0.0, t_stop));
      }
    }
    Eigen::Vector3d v = curr_vel_ + accel_ * effective_dt;
    const double speed = v.norm();
    if (!std::isfinite(speed)) {
      return curr_vel_;
    }
    if (speed > config_.max_speed_mps) {
      v *= (config_.max_speed_mps / speed);
    }
    return v;
  }

  bool is_fresh_locked(Clock::time_point now) const
  {
    if (!valid_) return false;
    const double age_s = std::chrono::duration<double>(now - last_stamp_).count();
    return std::isfinite(age_s) && age_s >= -config_.max_future_skew_s &&
           age_s <= config_.timeout_s;
  }

  Config config_;
  double lpf_tau_s_ = 0.0;
  Eigen::Matrix3d R_odom_to_world_ = Eigen::Matrix3d::Identity();

  mutable std::mutex mutex_;
  bool valid_ = false;
  double last_dt_s_ = 0.0;
  Clock::time_point last_stamp_{};
  Eigen::Vector3d prev_vel_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d curr_vel_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d accel_ = Eigen::Vector3d::Zero();
};

}  // namespace utils

#endif  // TOOLS__SELF_VELOCITY_ESTIMATOR_HPP
