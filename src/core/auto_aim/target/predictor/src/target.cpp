#include "target.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

#include "math_tools.hpp"

namespace predict
{
namespace
{
constexpr double kMinArmorRadius = 0.05;  // diverged() 半径下界
constexpr double kMaxArmorRadius = 0.5;   // diverged() 半径上界

double clamp01(double value) { return std::max(0.0, std::min(1.0, value)); }

double lerp_angle(double from, double to, double alpha)
{
  return utils::limit_rad(from + alpha * utils::limit_rad(to - from));
}

motion_model::ExtendedKalmanFilter make_vehicle_ekf(const Eigen::VectorXd & x0, const Eigen::MatrixXd & P0)
{
  // 防止夹角求和出现异常值
  auto x_add = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a + b;
    c[6] = utils::limit_rad(c[6]);
    return c;
  };
  return motion_model::ExtendedKalmanFilter(x0, P0, x_add);
}
}  // namespace

Target::Target(
  const solver::Armor_pose & armor_pose,
  std::chrono::steady_clock::time_point t,
  double radius,
  int armor_num,
  Eigen::VectorXd P0_dig)
: name(armor_pose.id),
  armor_type(armor_pose.type),
  priority(armor_auto_aim::ArmorPriority::fifth),
  jumped(false),
  last_id(0),
  armor_num_(armor_num),
  switch_count_(0),
  update_count_(0),
  is_switch_(false),
  is_converged_(false),
  t_(t)
{
  auto r = radius;
  const Eigen::Vector3d & xyz = armor_pose.world_position;
  // 使用 world_orientation 的 yaw
  double yaw = armor_pose.world_orientation.yaw;

  // 旋转中心的坐标
  auto center_x = xyz[0] + r * std::cos(yaw);
  auto center_y = xyz[1] + r * std::sin(yaw);
  auto center_z = xyz[2];

  // x vx y vy z vz a w r l h
  Eigen::VectorXd x0(11);
  x0 << center_x, 0, center_y, 0, center_z, 0, yaw, 0, r, 0, 0;
  
  Eigen::MatrixXd P0 = P0_dig.asDiagonal();

  // 防止夹角求和出现异常值
  auto x_add = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a + b;
    c[6] = utils::limit_rad(c[6]);
    return c;
  };

  vehicle_ekf_ = motion_model::ExtendedKalmanFilter(x0, P0, x_add);
  p0_diag_ = P0_dig;

  started_at_ = observed_at_ = t;
  has_track_timestamp_ = true;
  prev_primary_obs_yaw_ = yaw;
  prev_primary_obs_t_ = t;
  prev_primary_obs_valid_ = true;
  nominal_geometry_t_ = t;
  nominal_r_ = radius;
  nominal_l_ = 0.0;
  nominal_h_ = 0.0;
  frames_since_last_switch_ = model_switch_cooldown_frames;
  last_main_seen_t_ = t;
  last_side_seen_t_ = t;

  // 单板模型与整车模型同时起步：整车模型激活期间它照常 predict/update（影子运行），切换时无需冷启动。
  armor_model_.init(armor_pose, last_id, std::chrono::duration<double>(t.time_since_epoch()).count());
  update_model_health();
  refresh_output_cache();
}

Target::Target(double x, double vyaw, double radius, double h) : armor_num_(4)
{
  Eigen::VectorXd x0(11);
  x0 << x, 0, 0, 0, 0, 0, 0, vyaw, radius, 0, h;
  
  Eigen::VectorXd P0_dig(11);
  P0_dig.setZero();
  Eigen::MatrixXd P0 = P0_dig.asDiagonal();

  // 防止夹角求和出现异常值
  auto x_add = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a + b;
    c[6] = utils::limit_rad(c[6]);
    return c;
  };

  vehicle_ekf_ = motion_model::ExtendedKalmanFilter(x0, P0, x_add);  // 初始化滤波器（预测量、预测量协方差）
  p0_diag_ = P0_dig;
  nominal_r_ = radius;
  nominal_h_ = h;
  update_model_health();
  refresh_output_cache();
}

void Target::predict(
  std::chrono::steady_clock::time_point t, const Eigen::Vector3d & self_vel)
{
  auto dt = utils::delta_time(t, t_);
  predict(dt, self_vel);
  t_ = t;
}

void Target::predict(double dt, const Eigen::Vector3d & self_vel)
{
  const Eigen::Vector3d safe_self_vel =
    self_vel.allFinite() ? self_vel : Eigen::Vector3d::Zero();
  // 状态转移矩阵
  Eigen::MatrixXd F(11, 11);
  F << 1, dt,  0,  0,  0,  0,  0,  0,  0,  0,  0,
       0,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0,
       0,  0,  1, dt,  0,  0,  0,  0,  0,  0,  0,
       0,  0,  0,  1,  0,  0,  0,  0,  0,  0,  0,
       0,  0,  0,  0,  1, dt,  0,  0,  0,  0,  0,
       0,  0,  0,  0,  0,  1,  0,  0,  0,  0,  0,
       0,  0,  0,  0,  0,  0,  1, dt,  0,  0,  0,
       0,  0,  0,  0,  0,  0,  0,  1,  0,  0,  0,
       0,  0,  0,  0,  0,  0,  0,  0,  1,  0,  0,
       0,  0,  0,  0,  0,  0,  0,  0,  0,  1,  0,
       0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  1;

  // Piecewise White Noise Model
  double v1 = 100;   // 水平 X/Y 加速度方差
  double v_z = 25;   // 垂直 Z 加速度方差（抑制冷启动/单目 Z 噪声拉飞 vz 导致 Pitch 瞬态尖刺）
  double v2 = 400;   // 角加速度方差
  
  auto a = dt * dt * dt * dt / 4;
  auto b = dt * dt * dt / 2;
  auto c = dt * dt;
  
  // 预测过程噪声协方差的方差
  Eigen::MatrixXd Q(11, 11);
  Q << a * v1, b * v1,      0,      0,       0,       0,      0,      0, 0, 0, 0,
       b * v1, c * v1,      0,      0,       0,       0,      0,      0, 0, 0, 0,
            0,      0, a * v1, b * v1,       0,       0,      0,      0, 0, 0, 0,
            0,      0, b * v1, c * v1,       0,       0,      0,      0, 0, 0, 0,
            0,      0,      0,      0, a * v_z, b * v_z,      0,      0, 0, 0, 0,
            0,      0,      0,      0, b * v_z, c * v_z,      0,      0, 0, 0, 0,
            0,      0,      0,      0,       0,       0, a * v2, b * v2, 0, 0, 0,
            0,      0,      0,      0,       0,       0, b * v2, c * v2, 0, 0, 0,
            0,      0,      0,      0,       0,       0,      0,      0, 0, 0, 0,
            0,      0,      0,      0,       0,       0,      0,      0, 0, 0, 0,
            0,      0,      0,      0,       0,       0,      0,      0, 0, 0, 0;
  
  // h高低差的过程噪声，允许缓慢的纠正。按 dt 缩放：原每帧固定 0.001，120fps 下等价于 0.12 m²/s。
  Q(10, 10) = q_h * std::abs(dt);  // Planner 会传负 dt 反向预测，方差增量取绝对值
  // Q(8, 8) = 0.001;
  // Q(9, 9) = 0.01;
  // 防止夹角求和出现异常值；同步以已知自车速度 -v_self * dt 作为确定性控制输入，
  // 使 EKF 速度状态始终估计敌方大地绝对速度，免疫自车加减速与拐弯导致的 NIS 飙升。
  auto f = [&](const Eigen::VectorXd & x) -> Eigen::VectorXd {
    Eigen::VectorXd x_prior = F * x;
    if (safe_self_vel.squaredNorm() > 0.0) {
      x_prior[0] -= safe_self_vel.x() * dt;
      x_prior[2] -= safe_self_vel.y() * dt;
      x_prior[4] -= safe_self_vel.z() * dt;
    }
    x_prior[6] = utils::limit_rad(x_prior[6]);
    return x_prior;
  };

  if (vehicle_ekf_.x.size() == 11) vehicle_ekf_.predict(F, Q, f);

  // P_h 上限：长期只看到同一类板时 h 不可观，P_h 会无界增长，首次看到侧板时 h 被整段残差拉飞。
  // 按行列同比缩放（等价 S·P·S），保持 P 半正定。
  if (vehicle_ekf_.P.rows() == 11 && vehicle_ekf_.P(10, 10) > max_var_h) {
    double s = std::sqrt(max_var_h / vehicle_ekf_.P(10, 10));
    vehicle_ekf_.P.row(10) *= s;
    vehicle_ekf_.P.col(10) *= s;
  }

  armor_model_.predict(dt, safe_self_vel);  // 未初始化时内部直接返回

  // 只有正向的跟踪预测推进切换计数；Planner/Aimer 在副本上做的超前/回退预测不计入。
  if (dt > 0.0) frames_since_last_switch_++;
  refresh_output_cache();
}

int Target::match_armor_id(const solver::Armor_pose & armor_pose) const
{
  // 纯关联：把观测匹配到某个装甲板槽位（按距离取最近 3 个，选 angle_error 最小者）。无副作用。
  int id = 0;
  auto min_error = 1e10;
  const std::vector<Eigen::Vector4d> xyza_list = vehicle_armor_xyza_list();

  std::vector<std::pair<Eigen::Vector4d, int>> xyza_i_list;
  for (int i = 0; i < armor_num_; i++) {
    xyza_i_list.push_back({xyza_list[i], i});
  }

  std::sort(
    xyza_i_list.begin(), xyza_i_list.end(),
    [](const std::pair<Eigen::Vector4d, int> & a, const std::pair<Eigen::Vector4d, int> & b) {
      Eigen::Vector3d ypd1 = utils::xyz2ypd(a.first.head(3));
      Eigen::Vector3d ypd2 = utils::xyz2ypd(b.first.head(3));
      return ypd1[2] < ypd2[2];
    });

  for (int i = 0; i < 3 && i < static_cast<int>(xyza_i_list.size()); i++) {
    const auto & xyza = xyza_i_list[i].first;
    Eigen::Vector3d ypd = utils::xyz2ypd(xyza.head(3));

    double angle_error = std::abs(utils::limit_rad(armor_pose.world_orientation.yaw - xyza[3])) +
                         std::abs(utils::limit_rad(armor_pose.world_spherical.yaw - ypd[0]));

    double total_error = angle_error;

    if (std::abs(total_error) < std::abs(min_error)) {
      id = xyza_i_list[i].second;
      min_error = total_error;
    }
  }

  return id;
}

void Target::update_frame_bookkeeping(int primary_id)
{
  // 每帧调一次：以 primary_id 判断是否板切换，维护单板模式与各计数。
  if (primary_id != 0) jumped = true;

  is_switch_ = (primary_id != last_id);

  if (is_switch_) switch_count_++;

  last_id = primary_id;
  update_count_++;

  // 维护单板观测模式
  if (is_switch_) {
    no_switch_count_ = 0;
    single_plate_mode = false;  // 发生板切换，退出单板模式
  } else {
    no_switch_count_++;
  }
  // 进入条件：长时间无切换 且 角速度低（排除高速旋转恰好看同一面的情况）
  if (no_switch_count_ > single_plate_threshold &&
      std::abs(vehicle_ekf_.x[7]) < omega_threshold) {
    single_plate_mode = true;
  }
}

void Target::set_uv_context(
  solver::Solver * solver, bool use_uv, double pixel_std, double radius_min, double radius_max,
  bool jacobian_analytic)
{
  solver_ = solver;
  use_uv_ = use_uv;
  uv_pixel_std_ = pixel_std;
  radius_min_ = radius_min;
  radius_max_ = radius_max;
  uv_jacobian_analytic_ = jacobian_analytic;
  // UV 像素观测精度高、初始线性化误差大：将刚起跟时的运动学与几何先验方差统一限制在物理合理上限（BL-14），
  // 消除原 YPDA 时代 P_pos=1.0 vs P_vel=64 / P_omega=100 失配导致的「第1帧憋死、第2帧 K_v≈1/dt 速度/角速度爆冲」，
  // 同时几何上限动态高于 geom_var_threshold 与 max_var_h（确保必须经真实后验观测才判收敛）。
  // 采用对称行列缩放 S*P*S 保证任意情况下均维持半正定，且仅上限截断，不抬高测试/特殊目标的更紧先验。
  // 用一次性标志 uv_prior_capped_ 保护，避免 Tracker::update_target() 在第 1 帧 predict() 之后
  // 再次注入 UV 上下文时二次截断已生成的 F*P*F^T + Q 及位置-速度互协方差。
  if (
    use_uv_ && !uv_prior_capped_ && update_count_ == 0 && vehicle_ekf_.P.rows() == 11 &&
    vehicle_ekf_.P.cols() == 11)
  {
    const double r_cap = std::max(0.05, geom_var_threshold * 1.25);
    const double h_cap = std::max(0.02, max_var_h * 2.0);
    const double caps[11] = {
      0.02, 9.0, 0.02, 9.0, 0.02, 1.0,
      0.06, 25.0,
      r_cap, r_cap, h_cap};
    for (int idx = 0; idx < 11; ++idx) {
      const double cur = vehicle_ekf_.P(idx, idx);
      if (std::isfinite(cur) && cur > caps[idx] && caps[idx] > 0.0) {
        const double s = std::sqrt(caps[idx] / cur);
        vehicle_ekf_.P.row(idx) *= s;
        vehicle_ekf_.P.col(idx) *= s;
        vehicle_ekf_.P(idx, idx) = caps[idx];
      }
      if (p0_diag_.size() == 11 && p0_diag_[idx] > caps[idx]) {
        p0_diag_[idx] = caps[idx];
      }
    }
    uv_prior_capped_ = true;
  }
}

void Target::update(const solver::Armor_pose & armor_pose)
{
  // 单观测委托到多观测路径，保证单块场景与多块场景逐位一致。
  update(std::vector<solver::Armor_pose>{armor_pose});
}

void Target::update(const std::vector<solver::Armor_pose> & armor_poses)
{
  observation_dt_ = std::max(0.0, utils::delta_time(t_, observed_at_));
  const int last_id_before = last_id;
  is_switch_ = false;
  switch_verified_ = false;
  armor_obs_valid_ = false;
  adjacent_match_ = false;
  frame_slots_.clear();
  recovery_observations_.clear();
  // Do not accumulate supposedly continuous evidence across lost observations.
  if (observation_dt_ > 0.1) {
    single_obs_frames_ = both_seen_frames_ = low_omega_frames_ = high_omega_frames_ = 0;
    single_obs_time_ = both_seen_time_ = low_omega_time_ = high_omega_time_ = 0.0;
    // both_seen 候选在高速起转下由其自身 last_recovery_dual_t_ (0.30s) 管理超时，
    // 避免 SingleArmor 自身因高速拉偏拒收观测导致 observed_at_ 停滞而误杀正在收敛的 Vehicle11D 候选。
    if (recovery_reason_ != "both_seen") {
      recovering_vehicle_ = false;
      recovery_steps_ = 0;
      recovery_good_frames_ = 0;
      recovery_good_time_ = 0.0;
      last_recovery_step_t_ = std::chrono::steady_clock::time_point{};
    }
  }
  std::vector<solver::Armor_pose> valid;
  for (const auto & pose : armor_poses) {
    if (pose.id == name && pose.type == armor_type && pose.world_position.allFinite() &&
        std::isfinite(pose.world_orientation.yaw) &&
        std::isfinite(pose.world_spherical.yaw) && std::isfinite(pose.world_spherical.pitch) &&
        std::isfinite(pose.world_spherical.distance)) valid.push_back(pose);
  }
  int vehicle_primary_idx = -1;
  if (active_model_ == TrackingModelType::SingleArmor) update_single(valid);
  else if (!valid.empty()) vehicle_primary_idx = update_vehicle(valid);
  verify_vehicle_switch(valid, vehicle_primary_idx, last_id_before);
  // 仅在至少接受 1 块有效观测时推进 observed_at_（2026-12-17 审查 P1-2），
  // 避免连续野点全拒帧伪刷新观测时间戳、破坏 observation_dt_>0.1 清零与 Planner settling 判定。
  const bool obs_accepted = !frame_slots_.empty() || armor_obs_valid_;
  if (obs_accepted) {
    observed_at_ = t_;
  }
  mark_slots_seen(frame_slots_);

  if (blend_remaining_frames_ > 0) blend_remaining_frames_--;
  if (obs_accepted) blend_elapsed_ += observation_dt_;
  if (recovery_retry_frames_ > 0) recovery_retry_frames_--;
  if (active_model_ == TrackingModelType::SingleArmor && dual_model_enabled && !forced_single_ && !transitioning()) {
    update_vehicle_candidate(valid);
  }
  update_model_health();
  update_nominal_geometry();
  evaluate_model_switch();
  refresh_output_cache();
}

int Target::update_vehicle(const std::vector<solver::Armor_pose> & armor_poses)
{
  // uv 路径：§9-D 索引递推关联 + 槽位唯一性去重 + 逐块 update_uv（YPDA 路径完全不变，仅在 use_uv 且有重投影能力时进入）。
  if (use_uv_ && solver_ != nullptr) {
    int primary_id = 0;
    const std::vector<int> slots = uv_associate(armor_poses, primary_id);

    // 按各观测在其分配槽位的重投影误差升序去重，确保同帧最多只有一块观测板更新同一槽位（与 YPDA 路径同口径）。
    struct UvAssoc {
      std::size_t idx;
      int slot;
      double err;
    };
    std::vector<UvAssoc> uv_assocs;
    uv_assocs.reserve(armor_poses.size());
    for (std::size_t i = 0; i < armor_poses.size(); ++i) {
      const double raw_err = uv_reproj_error(armor_poses[i], slots[i]);
      const double safe_err = std::isfinite(raw_err) ? raw_err : 1e18;
      uv_assocs.push_back({i, slots[i], safe_err});
    }
    std::sort(uv_assocs.begin(), uv_assocs.end(),
              [](const UvAssoc & a, const UvAssoc & b) { return a.err < b.err; });

    std::vector<bool> slot_taken(std::max(1, armor_num_), false);
    std::vector<UvAssoc> unique_assocs;
    unique_assocs.reserve(uv_assocs.size());
    for (const auto & a : uv_assocs) {
      if (a.slot < 0 || a.slot >= armor_num_ || slot_taken[a.slot]) continue;
      slot_taken[a.slot] = true;
      unique_assocs.push_back(a);
    }
    if (unique_assocs.empty()) return -1;

    int primary_idx = -1;
    for (const auto & a : unique_assocs) {
      if (a.slot == primary_id) {
        primary_idx = static_cast<int>(a.idx);
        break;
      }
    }
    if (primary_idx < 0) {
      primary_idx = static_cast<int>(unique_assocs.front().idx);
      primary_id = unique_assocs.front().slot;
    }

    const bool single_plate_frame = (unique_assocs.size() == 1);
    std::vector<UvAssoc> accepted_assocs;
    accepted_assocs.reserve(unique_assocs.size());
    for (const auto & a : unique_assocs) {
      const int updates_before = vehicle_ekf_.update_count();
      if (armor_poses[a.idx].detected_corners.size() >= 4) {
        (void)update_uv(armor_poses[a.idx], a.slot, single_plate_frame, /*record_rejection=*/true);
      } else {
        (void)update_ypda(armor_poses[a.idx], a.slot, /*record_rejection=*/true);
      }
      if (vehicle_ekf_.update_count() > updates_before) {
        frame_slots_.push_back(a.slot);
        accepted_assocs.push_back(a);
      }
    }
    // 全拒帧严禁推进 last_id / is_switch_ / update_count_ 或污染单板影子模型，
    // 防止 temp_lost 拒收帧把 last_id 轮转到虚构槽位并误置 multi_plate_observed_。
    if (accepted_assocs.empty()) return -1;

    const UvAssoc * accepted_primary = &accepted_assocs.front();
    for (const auto & a : accepted_assocs) {
      if (a.slot == last_id) {
        accepted_primary = &a;
        break;
      }
    }
    primary_id = accepted_primary->slot;
    primary_idx = static_cast<int>(accepted_primary->idx);
    update_frame_bookkeeping(primary_id);
    feed_armor_model(armor_poses[primary_idx], primary_id);
    return primary_idx;
  }

  // 1. 每个观测算候选槽位；按匹配误差升序做无冲突贪心分配（两观测不占同一槽位）。
  struct Assoc {
    const solver::Armor_pose * pose;
    int id;
    double error;
  };
  std::vector<Assoc> assocs;
  assocs.reserve(armor_poses.size());
  const std::vector<Eigen::Vector4d> xyza_list = vehicle_armor_xyza_list();

  const bool converged_gate = vehicle_ekf_.update_count() >= 5;
  constexpr double kYpdaGateMaxPosM = 0.85;
  constexpr double kYpdaGateMaxOriRad = 1.35;

  for (const auto & pose : armor_poses) {
    int id = match_armor_id(pose);
    if (id < 0 || id >= static_cast<int>(xyza_list.size())) continue;
    // 记录该观测对其候选槽位的匹配误差（用于冲突时优先级排序 / primary 选择）。
    const auto & xyza = xyza_list[id];
    const double pos_err = (pose.world_position - xyza.head<3>()).norm();
    const double ori_err = std::abs(utils::limit_rad(pose.world_orientation.yaw - xyza[3]));
    if (converged_gate && (!std::isfinite(pos_err) || !std::isfinite(ori_err) ||
        pos_err > kYpdaGateMaxPosM || ori_err > kYpdaGateMaxOriRad)) {
      continue;
    }
    Eigen::Vector3d ypd = utils::xyz2ypd(xyza.head(3));
    double error = ori_err + std::abs(utils::limit_rad(pose.world_spherical.yaw - ypd[0]));
    assocs.push_back({&pose, id, error});
  }

  std::sort(assocs.begin(), assocs.end(),
            [](const Assoc & a, const Assoc & b) { return a.error < b.error; });

  std::vector<bool> slot_taken(std::max(1, armor_num_), false);
  std::vector<Assoc> final_assocs;
  for (auto & a : assocs) {
    int id = a.id;
    // A conflicting association is rejected; inventing a free slot creates false observability.
    if (id >= 0 && id < armor_num_ && slot_taken[id]) continue;
    if (id < 0 || id >= armor_num_) continue;
    slot_taken[id] = true;
    a.id = id;
    final_assocs.push_back(a);
  }

  if (final_assocs.empty()) return -1;

  // 2. 序贯 EKF：先逐块走卡方门控更新并收集已接受观测（与 UV 路径对齐：全拒帧不推进记账或污染单板影子模型）。
  std::vector<Assoc> accepted_assocs;
  accepted_assocs.reserve(final_assocs.size());
  for (const auto & a : final_assocs) {
    if (update_ypda(*a.pose, a.id, /*record_rejection=*/true)) {
      frame_slots_.push_back(a.id);
      accepted_assocs.push_back(a);
    }
  }
  if (accepted_assocs.empty()) return -1;

  // 3. primary id：优先选槽位 == last_id 的已接受观测（视为未切换）；否则选误差最小者。
  const Assoc * primary = &accepted_assocs.front();
  for (const auto & a : accepted_assocs) {
    if (a.id == last_id) { primary = &a; break; }
  }

  // 4. 每帧记账一次。
  update_frame_bookkeeping(primary->id);

  // 5. 单板模型影子更新：整车模型激活期间也用主观测板跟踪，切换时无需冷启动。
  feed_armor_model(*primary->pose, primary->id);
  return static_cast<int>(primary->pose - armor_poses.data());
}

void Target::update_single(const std::vector<solver::Armor_pose> & armor_poses)
{
  // 单板模式：不再用（可能已发散的）四板几何做槽位匹配，改为与单板模型预测比较位置和朝向。
  if (armor_poses.empty()) return;
  const Eigen::Vector4d prior = armor_model_.xyza();
  const double slot_angle = 2.0 * CV_PI / std::max(1, armor_num_);

  // 单板同槽匹配放宽法向角门限至 <0.45*slot_angle（4板约 40.5°），避免近正面 IPPE/运动模糊
  // 造成 23°~35° 法向角抖动误拒同一块板并触发 reinit 速度归零瞬跳；相邻板/二号板仍严守 single_assoc_max_yaw。
  const double same_plate_yaw_gate = std::max(single_assoc_max_yaw, 0.45 * slot_angle);
  // 短暂偶丢 1~3 帧（如高速摆动运动模糊）适当放宽位置门限，直接平滑更新而不清零速度。
  const bool brief_miss = armor_model_.stale_frames() > 1 && armor_model_.stale_frames() <= 4;
  const double same_plate_xy_gate = brief_miss ? (1.5 * single_assoc_max_xy) : single_assoc_max_xy;

  int best = -1;
  double best_cost = 1e18;
  for (std::size_t i = 0; i < armor_poses.size(); ++i) {
    const auto & pose = armor_poses[i];
    const double dxy = (pose.world_position.head<2>() - prior.head<2>()).norm();
    const double dyaw = std::abs(utils::limit_rad(pose.world_orientation.yaw - prior[3]));
    if (dxy > same_plate_xy_gate || dyaw > same_plate_yaw_gate) continue;
    const double cost = dxy / same_plate_xy_gate + dyaw / same_plate_yaw_gate;
    if (cost < best_cost) { best_cost = cost; best = static_cast<int>(i); }
  }

  // 其余观测按与参考板的朝向差换算成相邻槽位（槽位 i 的朝向 = base_yaw + i·2π/n）。
  auto slot_offset = [&](const solver::Armor_pose & pose, double ref_yaw) {
    return static_cast<int>(std::lround(utils::limit_rad(pose.world_orientation.yaw - ref_yaw) / slot_angle));
  };
  auto wrap_slot = [&](int s) { return ((s % armor_num_) + armor_num_) % armor_num_; };

  if (best >= 0) {
    single_reject_frames_ = 0;
    const auto & main_pose = armor_poses[best];
    update_frame_bookkeeping(last_id);
    feed_armor_model(main_pose, last_id);
    frame_slots_ = {last_id};
    recovery_observations_.push_back({best, last_id});
    const auto synth = raw_output_for_model(TrackingModelType::SingleArmor);
    const bool has_calibrated_geom =
      (armor_num_ == 4) ? (nominal_valid_[0] && nominal_valid_[1] && nominal_valid_[2])
                        : nominal_valid_[0];
    for (std::size_t i = 0; i < armor_poses.size(); ++i) {
      if (static_cast<int>(i) == best) continue;
      const int k = slot_offset(armor_poses[i], main_pose.world_orientation.yaw);
      const int slot = wrap_slot(last_id + k);
      const double yaw_error = std::abs(utils::limit_rad(
        armor_poses[i].world_orientation.yaw - main_pose.world_orientation.yaw - k * slot_angle));
      if (k == 0 || yaw_error > single_assoc_max_yaw ||
          std::find(frame_slots_.begin(), frame_slots_.end(), slot) != frame_slots_.end()) continue;
      if (has_calibrated_geom) {
        // 已标定名义几何：严格沿用缓存几何校验，防误配他车。
        if ((synth.armor_xyza[slot].head<2>() - armor_poses[i].world_position.head<2>()).norm() >
              2.0 * switch_max_xy_jump ||
            std::abs(synth.armor_xyza[slot][2] - armor_poses[i].world_position[2]) >
              2.0 * switch_max_z_jump) continue;
      } else if (armor_num_ == 4 && (last_id % 2) != (slot % 2)) {
        // 未标定名义几何（如静止起转）：改用正交双板解析半径区间检验，避免默认 nominal_r=0.240m 误杀大半径靶车。
        double r_e = 0.0, r_o = 0.0, base_th = 0.0, h_val = 0.0;
        Eigen::Vector2d c_xy = Eigen::Vector2d::Zero();
        if (!solve_orthogonal_pair_radii(
              main_pose, last_id, armor_poses[i], slot, r_e, r_o, c_xy, base_th, h_val)) {
          continue;
        }
      } else {
        if ((synth.armor_xyza[slot].head<2>() - armor_poses[i].world_position.head<2>()).norm() >
              2.0 * switch_max_xy_jump ||
            std::abs(synth.armor_xyza[slot][2] - armor_poses[i].world_position[2]) >
              2.0 * switch_max_z_jump) continue;
      }
      frame_slots_.push_back(slot);
      recovery_observations_.push_back({static_cast<int>(i), slot});
    }
    return;
  }

  // 门限内没有同一块板：取离预测最近的观测。朝向差约为 k·2π/n（k≠0）视为目标转到了相邻板。
  // 朝向相近但位置跳出门限：刚丢过帧（temp_lost 期间单板模型按旧速度外推会漂出门限）
  // 或连续多帧被拒，视为单板模型自身漂了，在该观测上重新初始化；否则当作单帧坏观测丢弃。
  single_reject_frames_++;
  int nearest = -1;
  double nearest_dxy = 1e18;
  for (std::size_t i = 0; i < armor_poses.size(); ++i) {
    const double dxy = (armor_poses[i].world_position.head<2>() - prior.head<2>()).norm();
    if (dxy < nearest_dxy) { nearest_dxy = dxy; nearest = static_cast<int>(i); }
  }
  if (nearest < 0) return;
  const auto & pose = armor_poses[nearest];
  const int k = slot_offset(pose, prior[3]);
  if (k == 0) {
    const bool prolonged_miss = armor_model_.stale_frames() > 4;  // 连续丢 >=4 帧才立即重捕获
    if (!prolonged_miss && single_reject_frames_ < model_switch_debounce_frames) return;
    single_reject_frames_ = 0;
    frame_slots_ = {last_id};
    update_frame_bookkeeping(last_id);
    recovery_observations_.push_back({nearest, last_id});
    recovering_vehicle_ = false;
    if (nearest_dxy <= 0.60) {
      // 中等偏移（非跨车瞬移）：直接平滑滤波拉回，避免 reinit 硬瞬移 + 速度归零抽动云台。
      feed_armor_model(pose, last_id);
      utils::logger()->debug("[Target] SingleArmor 平滑拉回 id={} dxy={:.3f}", last_id, nearest_dxy);
    } else {
      armor_prior_xyza_ = prior;
      armor_obs_xyza_ << pose.world_position, utils::limit_rad(pose.world_orientation.yaw);
      armor_obs_valid_ = true;
      // 真正大幅漂移（>0.60m）：清零旧速度重新捕获。
      armor_model_.reinit(pose, last_id, Eigen::Vector3d::Zero(), armor_model_.yaw_rate());
      utils::logger()->debug("[Target] SingleArmor 重新捕获 id={} dxy={:.3f}", last_id, nearest_dxy);
    }
    return;
  }
  single_reject_frames_ = 0;

  if (std::abs(utils::limit_rad(pose.world_orientation.yaw - prior[3] - k * slot_angle)) >
      single_assoc_max_yaw) return;
  const int new_slot = wrap_slot(last_id + k);
  // 新板位置与缓存几何的预测吻合，说明几何仍可信，可以回到整车模型（evaluate_model_switch 处理）。
  const TargetOutput synth = raw_output_for_model(TrackingModelType::SingleArmor);
  if (new_slot < static_cast<int>(synth.armor_xyza.size())) {
    const double jump = (synth.armor_xyza[new_slot].head<2>() - pose.world_position.head<2>()).norm();
    adjacent_match_ = jump <= switch_max_xy_jump;
  }

  frame_slots_ = {new_slot};
  update_frame_bookkeeping(new_slot);
  armor_prior_xyza_ = prior;
  armor_obs_xyza_ << pose.world_position, utils::limit_rad(pose.world_orientation.yaw);
  armor_obs_valid_ = true;
  // 低速换板：沿用单板模型自己的平移速度与角速度，只把位置/朝向换到新板。
  armor_model_.reinit(pose, new_slot, armor_model_.velocity(), armor_model_.yaw_rate());
  recovery_observations_.push_back({nearest, new_slot});
}

void Target::feed_armor_model(const solver::Armor_pose & pose, int slot)
{
  armor_prior_xyza_ = armor_model_.initialized() ? armor_model_.xyza() : Eigen::Vector4d::Zero();
  armor_obs_xyza_ << pose.world_position, utils::limit_rad(pose.world_orientation.yaw);
  armor_obs_valid_ = true;

  if (!armor_model_.initialized()) {
    armor_model_.init(pose, slot, pose.timestamp);
    return;
  }

  // 主观测换了槽位，或单板模型陈旧（temp_lost 后恢复）：在观测位置重新初始化。
  // 速度优先取健康整车模型在该槽位的板速度，否则沿用单板模型自己的估计。
  if (slot != armor_model_.observed_id() ||
      armor_model_.stale_frames() > inactive_resync_interval_frames) {
    Eigen::Vector3d v = armor_model_.velocity();
    double w = armor_model_.yaw_rate();
    if (vehicle_ready()) {
      const Eigen::VectorXd & x = vehicle_ekf_.x;
      const bool use_l_h = armor_num_ == 4 && (slot == 1 || slot == 3);
      const double r_id = use_l_h ? x[8] + x[9] : x[8];
      const double yaw = utils::limit_rad(x[6] + slot * 2.0 * CV_PI / armor_num_);
      w = x[7];
      v << x[1] + r_id * std::sin(yaw) * w, x[3] - r_id * std::cos(yaw) * w, x[5];
    }
    armor_model_.reinit(pose, slot, v, w);
    return;
  }

  armor_model_.update(pose, slot);
}

void Target::mark_slots_seen(const std::vector<int> & slots)
{
  bool main_seen = false, side_seen = false;
  std::vector<int> distinct;
  for (int s : slots) {
    if (std::find(distinct.begin(), distinct.end(), s) == distinct.end()) distinct.push_back(s);
    if (s % 2 == 0) main_seen = true; else side_seen = true;
  }
  if (main_seen) last_main_seen_t_ = t_;
  if (side_seen) last_side_seen_t_ = t_;

  const bool single = distinct.size() == 1 && !is_switch_;
  single_obs_frames_ = single ? single_obs_frames_ + 1 : 0;
  single_obs_time_ = single ? single_obs_time_ + observation_dt_ : 0.0;
  frame_both_classes_ = armor_num_ == 4 ? main_seen && side_seen : distinct.size() >= 2;
  // 多板证据只认：同帧 >=2 块不同槽位板，或通过物理朝向校验的 Vehicle11D 真实换板。
  // 单板被 uv_associate 错配到假想邻板（is_switch_ 但观测朝向连续）不得解锁，否则 Planner
  // unverified_single_plate 防线被一次误关联永久击穿（2026-12-17 审查 P1-1，1643 全包 9.4% 帧甩飞）。
  if (distinct.size() >= 2 || (!distinct.empty() && switch_verified_)) {
    multi_plate_observed_ = true;
  }
  const bool both = active_model_ == TrackingModelType::SingleArmor && frame_both_classes_;
  both_seen_frames_ = both ? both_seen_frames_ + 1 : 0;
  both_seen_time_ = both ? both_seen_time_ + observation_dt_ : 0.0;

}

void Target::verify_vehicle_switch(
  const std::vector<solver::Armor_pose> & poses, int primary_idx, int last_id_before)
{
  // 真实换板时观测板（PnP）世界朝向会同步跳变约 d·slot_angle（4 板 ±90°）；单板平移/遮挡后被错配到
  // 假想邻板时观测朝向是连续的（Δyaw≈0）。全拒帧（primary_idx<0）不刷新参考，靠 0.2 s 时间窗防陈旧。
  switch_verified_ = false;
  if (active_model_ != TrackingModelType::Vehicle11D || primary_idx < 0 ||
      primary_idx >= static_cast<int>(poses.size()) || armor_num_ <= 0) {
    return;
  }
  const double obs_yaw = poses[primary_idx].world_orientation.yaw;
  if (is_switch_ && prev_primary_obs_valid_ &&
      utils::delta_time(t_, prev_primary_obs_t_) <= 0.2) {
    const double slot_angle = 2.0 * CV_PI / armor_num_;
    int d = ((last_id - last_id_before) % armor_num_ + armor_num_) % armor_num_;
    if (d > armor_num_ / 2) d -= armor_num_;
    const double dyaw = utils::limit_rad(obs_yaw - prev_primary_obs_yaw_);
    switch_verified_ = d != 0 && std::abs(dyaw) >= 0.5 * slot_angle &&
                       std::abs(utils::limit_rad(dyaw - d * slot_angle)) <= 0.4 * slot_angle;
  }
  prev_primary_obs_yaw_ = obs_yaw;
  prev_primary_obs_t_ = t_;
  prev_primary_obs_valid_ = true;
}

double Target::update_uv(
  const solver::Armor_pose & armor_pose, int id, bool single_plate_obs, bool record_rejection)
{
  // uv 像素观测：去畸变针孔一致联合 8D 一次更新（tl/tr/br/bl 四角点），复用 YawOptimizer 针孔投影作 h(x)；
  // 单板观测且非极端斜视时叠加 1D 相机系左右灯条中点深度差约束（DiffMeasure，升为 9D 联合更新），
  // 有效抑制单目单板深度/偏航耦合退化（对标 awakening DiffMeasure）。
  solver::YawOptimizer * yopt = solver_->getYawOptimizer();
  if (yopt == nullptr) {
    (void)update_ypda(armor_pose, id, record_rejection);
    return uv_nis_reject_;
  }

  const auto & corners = armor_pose.detected_corners;  // PW_SMALL 序：左上/右上/右下/左下
  const auto type = armor_pose.type;
  const auto armor_name = armor_pose.id;

  // §9-B 可见性门控：若该槽位装甲板背向相机（多为快转时关联错到远侧槽位/极端斜视），
  //   其重投影与检测角点严重不符，用像素紧 R 会喷出巨大 innovation → 跳过该观测，防污染 EKF。
  if (!uv_slot_faces_camera(id)) return 2.0 * uv_nis_reject_;

  // 优先复用 Solver 已缓存的去畸变角点（空时 fallback 调一次 undistort_corners），消除重复 cv::undistortPoints。
  std::vector<cv::Point2f> fallback_undist;
  const std::vector<cv::Point2f> * undist_ptr = nullptr;
  if (armor_pose.undistorted_corners.size() >= 4) {
    undist_ptr = &armor_pose.undistorted_corners;
  } else {
    fallback_undist = yopt->undistort_corners(corners);
    if (fallback_undist.size() < 4) return 2.0 * uv_nis_reject_;
    undist_ptr = &fallback_undist;
  }
  const auto & undist_corners = *undist_ptr;
  for (int i = 0; i < 4; ++i) {
    if (!std::isfinite(undist_corners[i].x) || !std::isfinite(undist_corners[i].y)) {
      return 2.0 * uv_nis_reject_;
    }
  }

  // h_pinhole(x)：状态 -> 槽位 id 装甲板世界中心 + 世界 yaw -> 无畸变针孔 4 角点像素（零堆分配栈数组重载）。
  auto project_pinhole = [&](const Eigen::VectorXd & x, std::array<cv::Point2f, 4> & out) -> bool {
    const Eigen::Vector3d c = h_armor_xyz(x, id);
    const double yaw = utils::limit_rad(x[6] + id * 2.0 * CV_PI / armor_num_);
    return yopt->project_armor_pinhole(c, yaw, type, armor_name, out);
  };

  // 先验角点必须在相机前方，避免任一背面角点污染联合更新；同时直接构造 zp_prior 避免重复投影。
  std::array<cv::Point2f, 4> prior_pts{};
  if (!project_pinhole(vehicle_ekf_.x, prior_pts)) return 2.0 * uv_nis_reject_;
  Eigen::VectorXd zp_prior8(8);
  for (int k = 0; k < 4; ++k) {
    zp_prior8[2 * k] = prior_pts[k].x;
    zp_prior8[2 * k + 1] = prior_pts[k].y;
  }
  if (!zp_prior8.allFinite()) return 2.0 * uv_nis_reject_;

  Eigen::VectorXd z8(8);
  for (int k = 0; k < 4; ++k) {
    z8[2 * k] = undist_corners[k].x;
    z8[2 * k + 1] = undist_corners[k].y;
  }

  auto h8 = [&](const Eigen::VectorXd & x) -> Eigen::VectorXd {
    std::array<cv::Point2f, 4> pts{};
    Eigen::VectorXd zp(8);
    if (!project_pinhole(x, pts)) {
      zp.setConstant(std::numeric_limits<double>::quiet_NaN());
      return zp;
    }
    for (int k = 0; k < 4; ++k) {
      zp[2 * k] = pts[k].x;
      zp[2 * k + 1] = pts[k].y;
    }
    return zp;
  };

  static const int kGeoDims[] = {0, 2, 4, 6, 8, 9, 10};
  constexpr double kEps = 1e-4;
  Eigen::MatrixXd H8 = Eigen::MatrixXd::Zero(8, 11);
  std::array<Eigen::Matrix<double, 3, 11>, 4> corner_jacs{};
  bool have_corner_jacs = false;
  if (uv_jacobian_analytic_) {
    for (int k = 0; k < 4; ++k) {
      const Eigen::Vector3d cw = uv_armor_corner_world(vehicle_ekf_.x, id, k);
      const Eigen::Matrix<double, 2, 3> Jpix = yopt->pixel_jacobian(cw);
      if (Jpix.isZero(0.0)) return 2.0 * uv_nis_reject_;  // 角点深度过小，安全跳过本板
      corner_jacs[k] = uv_corner_state_jacobian(id, k);
      H8.block<2, 11>(2 * k, 0) = Jpix * corner_jacs[k];
    }
    have_corner_jacs = true;
  } else {
    const Eigen::VectorXd x0 = vehicle_ekf_.x;
    for (int d : kGeoDims) {
      Eigen::VectorXd xp = x0, xm = x0;
      xp[d] += kEps;
      xm[d] -= kEps;
      if (d == 6) { xp[6] = utils::limit_rad(xp[6]); xm[6] = utils::limit_rad(xm[6]); }
      const Eigen::VectorXd hp = h8(xp);
      const Eigen::VectorXd hm = h8(xm);
      if (!hp.allFinite() || !hm.allFinite()) return 2.0 * uv_nis_reject_;
      H8.col(d) = (hp - hm) / (2.0 * kEps);
    }
  }

  // 尺度、入射角、角点来源与贴边自适应观测协方差 R（保持 uv_pixel_std_ 作为正面精修下限）：
  // - 仅近距超大灯条 (L_px > 24 px) 温和放宽 [1.0, 1.6]；
  // - 入射余弦 cos_inc 越斜噪声越大（1 / sqrt(clamp(cos_inc, 0.35, 1.0))），抑制极斜畸变板污染；
  // - CornerSource::NeuralNet 未经传统精修时温和放宽 1.45×（UnknownOrIdeal / Traditional* 保持 1.0）；
  // - 角点贴近已知合法画幅边缘 < 15 px 时温和放宽 1.5× 抑制截断污染。
  const double left_len = cv::norm(undist_corners[3] - undist_corners[0]);
  const double right_len = cv::norm(undist_corners[2] - undist_corners[1]);
  const double mean_bar_len = 0.5 * (left_len + right_len);
  const double scale_factor =
    (std::isfinite(mean_bar_len) && mean_bar_len > 1.0)
      ? std::clamp(mean_bar_len / 24.0, 1.0, 1.6)
      : 1.0;

  double cos_inc = 1.0;
  solver::CoordConverter * cc = solver_->getCoordConverter();
  if (cc != nullptr) {
    const Eigen::Vector3d p = h_armor_xyz(vehicle_ekf_.x, id);
    const double yaw = utils::limit_rad(vehicle_ekf_.x[6] + id * 2.0 * CV_PI / armor_num_);
    const double pitch =
      (armor_name == armor_auto_aim::ArmorName::outpost) ? -15.0 * CV_PI / 180.0 : 15.0 * CV_PI / 180.0;
    const Eigen::Vector3d normal_world = -utils::rotation_matrix_zyx(yaw, pitch, 0.0).col(0);
    const Eigen::Vector3d cam_world = cc->transform(
      Eigen::Vector3d::Zero(), solver::CoordinateFrame::CAMERA, solver::CoordinateFrame::WORLD);
    const Eigen::Vector3d to_cam = cam_world - p;
    const double dist = to_cam.norm();
    if (std::isfinite(dist) && dist > 1e-6) {
      const double c = normal_world.dot(to_cam / dist);
      if (std::isfinite(c)) cos_inc = c;
    }
  }
  const double angle_factor = 1.0 / std::sqrt(std::clamp(cos_inc, 0.35, 1.0));
  // 冷启动前 3 次有效观测更新线性放宽 UV 观测标准差（2.5x -> 2.0x -> 1.5x -> 1.0x，BL-14）。
  constexpr int kUvColdStartUpdates = 3;
  const int next_update = update_count_ + 1;
  const double cold_start_factor =
    (next_update <= kUvColdStartUpdates)
      ? (1.0 + 0.5 * static_cast<double>(kUvColdStartUpdates + 1 - next_update))
      : 1.0;
  const double corner_source_factor =
    (armor_pose.corner_source == armor_auto_aim::CornerSource::NeuralNet) ? 1.45 : 1.0;
  double border_factor = 1.0;
  const int img_w = solver_->getImageWidth();
  const int img_h = solver_->getImageHeight();
  if (img_w > 0 && img_h > 0 && corners.size() >= 4) {
    constexpr float kBorderMarginPx = 15.0f;
    const float max_x = static_cast<float>(img_w) - kBorderMarginPx;
    const float max_y = static_cast<float>(img_h) - kBorderMarginPx;
    for (int i = 0; i < 4; ++i) {
      if (
        corners[i].x < kBorderMarginPx || corners[i].x > max_x ||
        corners[i].y < kBorderMarginPx || corners[i].y > max_y)
      {
        border_factor = 1.5;
        break;
      }
    }
  }
  const double eff_std =
    uv_pixel_std_ * scale_factor * angle_factor * cold_start_factor * corner_source_factor * border_factor;

  // 单板 1D 左右灯条中点深度差约束（DiffMeasure）：
  // 仅当本帧为单板观测且入射较正 (cos_inc >= 0.45) 时启用，利用已消歧的 world_orientation.yaw
  // 构造相机光轴方向左右灯条深度差 z_diff = (e_z_cam^W)^T · (w_L - w_R)，打破单板深度-偏航退化。
  const bool use_depth_diff =
    single_plate_obs && cc != nullptr && cos_inc >= 0.45 &&
    std::isfinite(armor_pose.world_orientation.yaw);

  if (use_depth_diff) {
    const Eigen::Vector3d cam_origin_w = cc->transform(
      Eigen::Vector3d::Zero(), solver::CoordinateFrame::CAMERA, solver::CoordinateFrame::WORLD);
    const Eigen::Vector3d cam_z_axis_w = cc->transform(
      Eigen::Vector3d(0.0, 0.0, 1.0), solver::CoordinateFrame::CAMERA, solver::CoordinateFrame::WORLD) -
      cam_origin_w;
    const double ez_norm = cam_z_axis_w.norm();
    if (std::isfinite(ez_norm) && ez_norm > 1e-6) {
      const Eigen::Vector3d ez_w = cam_z_axis_w / ez_norm;
      const double pitch =
        (armor_name == armor_auto_aim::ArmorName::outpost) ? -15.0 * CV_PI / 180.0 : 15.0 * CV_PI / 180.0;
      const auto & PW = (type == armor_auto_aim::ArmorType::big) ? solver::PW_BIG : solver::PW_SMALL;
      // 左右灯条中点在装甲板本体系下的差向量（m）：(tl+bl)/2 - (tr+br)/2
      const Eigen::Vector3d off_l(
        0.5 * (PW[0].x + PW[3].x) / 1000.0,
        0.5 * (PW[0].y + PW[3].y) / 1000.0,
        0.5 * (PW[0].z + PW[3].z) / 1000.0);
      const Eigen::Vector3d off_r(
        0.5 * (PW[1].x + PW[2].x) / 1000.0,
        0.5 * (PW[1].y + PW[2].y) / 1000.0,
        0.5 * (PW[1].z + PW[2].z) / 1000.0);
      const Eigen::Vector3d lr_local = off_l - off_r;
      const Eigen::Matrix3d R_obs =
        utils::rotation_matrix_zyx(armor_pose.world_orientation.yaw, pitch, 0.0);
      const double z_diff = ez_w.dot(R_obs * lr_local);

      const Eigen::Vector3d w_l = 0.5 * (
        uv_armor_corner_world(vehicle_ekf_.x, id, 0) +
        uv_armor_corner_world(vehicle_ekf_.x, id, 3));
      const Eigen::Vector3d w_r = 0.5 * (
        uv_armor_corner_world(vehicle_ekf_.x, id, 1) +
        uv_armor_corner_world(vehicle_ekf_.x, id, 2));
      const double h_diff = ez_w.dot(w_l - w_r);

      if (std::isfinite(z_diff) && std::isfinite(h_diff)) {
        if (!have_corner_jacs) {
          for (int k = 0; k < 4; ++k) {
            corner_jacs[k] = uv_corner_state_jacobian(id, k);
          }
        }
        const Eigen::Matrix<double, 3, 11> J_lr =
          0.5 * (corner_jacs[0] + corner_jacs[3]) - 0.5 * (corner_jacs[1] + corner_jacs[2]);
        const Eigen::Matrix<double, 1, 11> H_diff = ez_w.transpose() * J_lr;

        Eigen::VectorXd z9(9);
        z9.head<8>() = z8;
        z9[8] = z_diff;

        Eigen::VectorXd zp_prior9(9);
        zp_prior9.head<8>() = zp_prior8;
        zp_prior9[8] = h_diff;

        Eigen::MatrixXd H9 = Eigen::MatrixXd::Zero(9, 11);
        H9.topRows<8>() = H8;
        H9.row(8) = H_diff;

        constexpr double kDepthDiffBaseStdM = 0.045;  // 45 mm 温和软约束
        const double diff_std =
          kDepthDiffBaseStdM * angle_factor * cold_start_factor * corner_source_factor * border_factor;
        Eigen::MatrixXd R9 = Eigen::MatrixXd::Zero(9, 9);
        R9.topLeftCorner<8, 8>() = (eff_std * eff_std) * Eigen::MatrixXd::Identity(8, 8);
        R9(8, 8) = diff_std * diff_std;

        const double nis_limit_9d = 2.25 * uv_nis_reject_;
        if (vehicle_ekf_.update_gated(
              z9, H9, R9, nis_limit_9d, record_rejection,
              [&](const Eigen::VectorXd &) { return zp_prior9; })) {
          clamp_state();
        }
        return nis_limit_9d;
      }
    }
  }

  const Eigen::MatrixXd R8 = (eff_std * eff_std) * Eigen::MatrixXd::Identity(8, 8);

  // 8D 观测级对称化 LDLT 卡方门控（按维度比例 2× uv_nis_reject_，与原单灯条 4D 门控宽严口径对齐）
  const double nis_limit_8d = 2.0 * uv_nis_reject_;
  if (vehicle_ekf_.update_gated(
        z8, H8, R8, nis_limit_8d, record_rejection,
        [&](const Eigen::VectorXd &) { return zp_prior8; })) {
    clamp_state();
  }
  return nis_limit_8d;
}

void Target::clamp_state()
{
  // §9-F 状态 clamp：防半径穿负 / 速度爆炸。仅在 uv 路径调用，不影响 YPDA 半径发散检出语义。
  const double raw_r = vehicle_ekf_.x[8];
  vehicle_ekf_.x[8] = std::clamp(raw_r, radius_min_, radius_max_);  // r 前板半径
  const double raw_l = vehicle_ekf_.x[9];
  vehicle_ekf_.x[9] = std::clamp(
    raw_l, radius_min_ - vehicle_ekf_.x[8], radius_max_ - vehicle_ekf_.x[8]);  // l：保证 r+l∈[min,max]
  // 若状态撞上硬边界，维持合理几何不确定度，避免 EKF 以极小 P 将错误边界半径永久锁死。
  if (vehicle_ekf_.x[8] != raw_r && vehicle_ekf_.P.rows() == 11) {
    vehicle_ekf_.P(8, 8) = std::max(vehicle_ekf_.P(8, 8), 0.05);
  }
  if (vehicle_ekf_.x[9] != raw_l && vehicle_ekf_.P.rows() == 11) {
    vehicle_ekf_.P(9, 9) = std::max(vehicle_ekf_.P(9, 9), 0.05);
  }
  vehicle_ekf_.x[10] = std::clamp(vehicle_ekf_.x[10], -0.2, 0.2);    // h 高度差
  vehicle_ekf_.x[1] = std::clamp(vehicle_ekf_.x[1], -10.0, 10.0);    // vx
  vehicle_ekf_.x[3] = std::clamp(vehicle_ekf_.x[3], -10.0, 10.0);    // vy
  vehicle_ekf_.x[5] = std::clamp(vehicle_ekf_.x[5], -3.0, 3.0);      // vz
  vehicle_ekf_.x[7] = std::clamp(vehicle_ekf_.x[7], -25.0, 25.0);    // vyaw
}

bool Target::uv_slot_faces_camera(int id) const
{
  // §9-B：槽位 id 的装甲板外法向与「装甲板→相机」视线夹角 < 门限则朝相机（喂），否则背向（跳）。
  if (solver_ == nullptr) return true;
  solver::CoordConverter * cc = solver_->getCoordConverter();
  const Eigen::Vector3d p = h_armor_xyz(vehicle_ekf_.x, id);
  const double yaw = utils::limit_rad(vehicle_ekf_.x[6] + id * 2.0 * CV_PI / armor_num_);
  const double pitch =
    (name == armor_auto_aim::ArmorName::outpost) ? -15.0 * CV_PI / 180.0 : 15.0 * CV_PI / 180.0;
  const Eigen::Matrix3d R = utils::rotation_matrix_zyx(yaw, pitch, 0.0);
  const Eigen::Vector3d normal_world = -R.col(0);  // 外法向（面朝外，指向相机侧为正）
  const Eigen::Vector3d cam_world = cc->transform(
    Eigen::Vector3d::Zero(), solver::CoordinateFrame::CAMERA, solver::CoordinateFrame::WORLD);
  const Eigen::Vector3d view_dir = (cam_world - p).normalized();
  return normal_world.dot(view_dir) >= uv_gate_cos_;
}

Eigen::Vector3d Target::uv_armor_corner_world(const Eigen::VectorXd & x, int id, int k) const
{
  // 世界角点 = 装甲板世界中心 + R_armor_world(yaw,±15°) · (PW[k]/1000)，与 reproject_armor_out 同源。
  const Eigen::Vector3d center = h_armor_xyz(x, id);
  const double yaw = utils::limit_rad(x[6] + id * 2.0 * CV_PI / armor_num_);
  const double pitch =
    (name == armor_auto_aim::ArmorName::outpost) ? -15.0 * CV_PI / 180.0 : 15.0 * CV_PI / 180.0;
  const Eigen::Matrix3d R = utils::rotation_matrix_zyx(yaw, pitch, 0.0);
  const auto & PW = (armor_type == armor_auto_aim::ArmorType::big) ? solver::PW_BIG : solver::PW_SMALL;
  const Eigen::Vector3d off(PW[k].x / 1000.0, PW[k].y / 1000.0, PW[k].z / 1000.0);
  return center + R * off;
}

Eigen::Matrix<double, 3, 11> Target::uv_corner_state_jacobian(int id, int k) const
{
  // 纯解析 ∂世界角点/∂状态 (3×11)：包含 ∂center/∂θ + e_z × (R_armor_world * off)，零中心差分开销。
  Eigen::Matrix<double, 3, 11> J = Eigen::Matrix<double, 3, 11>::Zero();
  const double angle = utils::limit_rad(vehicle_ekf_.x[6] + id * 2.0 * CV_PI / armor_num_);
  const bool use_l_h = (armor_num_ == 4) && (id == 1 || id == 3);
  const double cos_a = std::cos(angle);
  const double sin_a = std::sin(angle);
  const double r = use_l_h ? (vehicle_ekf_.x[8] + vehicle_ekf_.x[9]) : vehicle_ekf_.x[8];

  J(0, 0) = 1.0;  J(1, 2) = 1.0;  J(2, 4) = 1.0;             // 中心平移
  J(0, 8) = -cos_a;  J(1, 8) = -sin_a;                        // r
  if (use_l_h) { J(0, 9) = -cos_a;  J(1, 9) = -sin_a;  J(2, 10) = 1.0; }  // l,h

  const double pitch =
    (name == armor_auto_aim::ArmorName::outpost) ? -15.0 * CV_PI / 180.0 : 15.0 * CV_PI / 180.0;
  const Eigen::Matrix3d R_armor_world = utils::rotation_matrix_zyx(angle, pitch, 0.0);
  const auto & PW = (armor_type == armor_auto_aim::ArmorType::big) ? solver::PW_BIG : solver::PW_SMALL;
  const Eigen::Vector3d off(PW[k].x / 1000.0, PW[k].y / 1000.0, PW[k].z / 1000.0);
  const Eigen::Vector3d rot_off = R_armor_world * off;
  // ∂corner/∂θ = ∂center/∂θ + e_z × (R_armor_world * off)
  J(0, 6) = r * sin_a - rot_off.y();
  J(1, 6) = -r * cos_a + rot_off.x();
  J(2, 6) = 0.0;
  return J;
}

double Target::uv_reproj_error(const solver::Armor_pose & pose, int id) const
{
  // 槽位 id 预测四角点 vs 观测去畸变角点的平均像素误差（纯 Eigen 去畸变针孔投影，零堆分配）。
  solver::YawOptimizer * yopt = solver_ ? solver_->getYawOptimizer() : nullptr;
  if (yopt == nullptr) return 1e18;

  std::vector<cv::Point2f> fallback_undist;
  const std::vector<cv::Point2f> * obs_pts = nullptr;
  if (pose.undistorted_corners.size() >= 4) {
    obs_pts = &pose.undistorted_corners;
  } else if (pose.detected_corners.size() >= 4) {
    fallback_undist = yopt->undistort_corners(pose.detected_corners);
    if (fallback_undist.size() < 4) return 1e18;
    obs_pts = &fallback_undist;
  } else {
    return 1e18;
  }

  const Eigen::Vector3d c = h_armor_xyz(vehicle_ekf_.x, id);
  const double yaw = utils::limit_rad(vehicle_ekf_.x[6] + id * 2.0 * CV_PI / armor_num_);
  std::array<cv::Point2f, 4> pts{};
  if (!yopt->project_armor_pinhole(c, yaw, pose.type, pose.id, pts)) return 1e18;
  double e = 0.0;
  for (int i = 0; i < 4; ++i) {
    if (!std::isfinite((*obs_pts)[i].x) || !std::isfinite((*obs_pts)[i].y)) return 1e18;
    const double dx = static_cast<double>(pts[i].x) - static_cast<double>((*obs_pts)[i].x);
    const double dy = static_cast<double>(pts[i].y) - static_cast<double>((*obs_pts)[i].y);
    e += std::sqrt(dx * dx + dy * dy);
  }
  return e / 4.0;
}

bool Target::try_init_from_dual_obs(const solver::Armor_pose & a, const solver::Armor_pose & b)
{
  if (armor_num_ != 4) return false;
  if (a.id != name || a.type != armor_type || b.id != name || b.type != armor_type) return false;
  if (
    !a.world_position.allFinite() || !b.world_position.allFinite() ||
    !std::isfinite(a.world_orientation.yaw) || !std::isfinite(b.world_orientation.yaw)) {
    return false;
  }
  const double planar_dist = (b.world_position.head<2>() - a.world_position.head<2>()).norm();
  if (!std::isfinite(planar_dist) || planar_dist > 2.0 * radius_max_) {
    return false;
  }

  constexpr double kSlotAngle = CV_PI * 0.5;
  const int k = static_cast<int>(
    std::lround(utils::limit_rad(b.world_orientation.yaw - a.world_orientation.yaw) / kSlotAngle));
  if (std::abs(k) != 1) return false;
  const int slot_a = 0;
  const int slot_b = ((k % 4) + 4) % 4;

  double r_e = 0.0, r_o = 0.0, base_theta = 0.0, h_val = 0.0;
  Eigen::Vector2d center_xy = Eigen::Vector2d::Zero();
  if (!solve_orthogonal_pair_radii(a, slot_a, b, slot_b, r_e, r_o, center_xy, base_theta, h_val)) {
    return false;
  }

  const double l_val = r_o - r_e;
  const double cz = a.world_position[2];
  Eigen::VectorXd x0(11);
  x0 << center_xy[0], 0.0, center_xy[1], 0.0, cz, 0.0,
        base_theta, 0.0, r_e, l_val, h_val;
  if (!x0.allFinite()) return false;

  Eigen::VectorXd P0_dig(11);
  if (p0_diag_.size() == 11) {
    P0_dig = p0_diag_;
  } else if (vehicle_ekf_.P.rows() == 11) {
    P0_dig = vehicle_ekf_.P.diagonal();
  } else {
    P0_dig << 0.02, 9.0, 0.02, 9.0, 0.02, 1.0, 0.06, 25.0, 0.05, 0.05, std::min(0.02, max_var_h);
  }
  P0_dig[0] = std::min(P0_dig[0], 0.05);
  P0_dig[2] = std::min(P0_dig[2], 0.05);
  P0_dig[4] = std::min(P0_dig[4], 0.05);
  P0_dig[8] = std::min(P0_dig[8], std::max(0.05, geom_var_threshold * 1.25));
  P0_dig[9] = std::min(P0_dig[9], std::max(0.05, geom_var_threshold * 1.25));
  P0_dig[10] = std::min(P0_dig[10], std::max(0.02, max_var_h * 2.0));

  vehicle_ekf_ = make_vehicle_ekf(x0, P0_dig.asDiagonal());
  last_id = slot_a;
  prev_primary_obs_yaw_ = base_theta;
  nominal_r_ = r_e;
  nominal_l_ = l_val;
  nominal_h_ = h_val;
  // 严禁提前置 nominal_valid_=true：须由后续真实多帧后验方差收敛后经 update_nominal_geometry() 确认
  multi_plate_observed_ = true;
  armor_model_.init(a, last_id, std::chrono::duration<double>(t_.time_since_epoch()).count());
  update_model_health();
  refresh_output_cache();
  utils::logger()->debug(
    "[Target] 首次建轨同帧双板解析初始化成功: r={:.3f} l={:.3f} h={:.3f} center=({:.3f},{:.3f})",
    r_e, l_val, h_val, center_xy[0], center_xy[1]);
  return true;
}

void Target::disambiguate_pi()
{
  // §9-E：初始观测板(slot0)应朝相机。若模型判其背向，说明初始 yaw 选反 π —— 翻转 yaw 并镜像中心。
  if (solver_ == nullptr) return;
  if (uv_slot_faces_camera(0)) return;
  const double yaw = vehicle_ekf_.x[6];
  const double r = vehicle_ekf_.x[8];
  vehicle_ekf_.x[0] -= 2.0 * r * std::cos(yaw);  // slot0 armor 位置不变，中心镜像到另一侧
  vehicle_ekf_.x[2] -= 2.0 * r * std::sin(yaw);
  vehicle_ekf_.x[6] = utils::limit_rad(yaw + CV_PI);
  prev_primary_obs_yaw_ = vehicle_ekf_.x[6];
  armor_model_.init_from_vehicle(
    vehicle_ekf_.x, vehicle_armor_xyza_list(), last_id,
    std::chrono::duration<double>(t_.time_since_epoch()).count());
  refresh_output_cache();
}

std::vector<int> Target::uv_associate(
  const std::vector<solver::Armor_pose> & poses, int & primary_id, int ref_slot) const
{
  // §9-D 索引递推关联：锚点(最小重投影误差) + 按检测中心像素横坐标排序 + ±1 mod armor_num_ 递推。
  const int n = static_cast<int>(poses.size());
  std::vector<int> slot(std::max(1, n), 0);
  const int anchor_ref = (ref_slot >= 0 && ref_slot < armor_num_) ? ref_slot : last_id;
  if (n == 0) { primary_id = 0; return slot; }

  // 0. 可见性掩码：只让朝向相机的槽位参与关联（对标 rmcs_auto_aim_v2 robot.cpp visible 掩码），
  //    背向槽位的重投影可能碰巧贴近单板角点而被误选；全部不可见时（几何发散）兜底全槽位。
  std::vector<char> visible(std::max(1, armor_num_), 0);
  bool any_visible = false;
  for (int s = 0; s < armor_num_; ++s) {
    visible[s] = uv_slot_faces_camera(s) ? 1 : 0;
    any_visible = any_visible || visible[s];
  }
  if (!any_visible) std::fill(visible.begin(), visible.end(), 1);
  // 离开参考槽位的像素滞回：anchor_ref 可见且误差不比最优槽位差超过该值时保持不切。
  constexpr double kKeepLastIdPx = 4.0;
  const bool ref_visible = anchor_ref >= 0 && anchor_ref < armor_num_ && visible[anchor_ref];
  const double slot_angle = 2.0 * CV_PI / std::max(1, armor_num_);
  // 朝向一致性门控：排除与观测 PnP 朝向相差 > 0.60*slot_angle（4 板约 54°）的假想侧板，
  // 防止单板横向平移进相邻虚构槽位投影区域时被纯 2D 重投影误吸到擦边侧板；全槽超限时回退全部可见槽位。
  const double max_ori_err = 0.60 * slot_angle;
  auto slot_ori_ok = [&](const solver::Armor_pose & pose, int s) -> bool {
    if (!std::isfinite(pose.world_orientation.yaw)) return true;
    const double slot_yaw = utils::limit_rad(vehicle_ekf_.x[6] + s * slot_angle);
    return std::abs(utils::limit_rad(pose.world_orientation.yaw - slot_yaw)) <= max_ori_err;
  };

  // 1. 每个观测的最优槽位与误差；全局最小者为锚点。
  std::vector<int> best_slot(n, 0);
  std::vector<double> best_err(n, 1e18);
  std::vector<char> ori_gated(n, 0);
  int anchor = 0;
  double anchor_err = 1e18;
  for (int i = 0; i < n; ++i) {
    bool any_ori_ok = false;
    for (int s = 0; s < armor_num_; ++s) {
      if (!visible[s] || !slot_ori_ok(poses[i], s)) continue;
      any_ori_ok = true;
      const double e = uv_reproj_error(poses[i], s);
      if (e < best_err[i]) { best_err[i] = e; best_slot[i] = s; }
    }
    ori_gated[i] = any_ori_ok ? 1 : 0;
    if (!any_ori_ok) {
      for (int s = 0; s < armor_num_; ++s) {
        if (!visible[s]) continue;
        const double e = uv_reproj_error(poses[i], s);
        if (e < best_err[i]) { best_err[i] = e; best_slot[i] = s; }
      }
    }
    if (ref_visible && best_slot[i] != anchor_ref && (!any_ori_ok || slot_ori_ok(poses[i], anchor_ref))) {
      const double e_ref = uv_reproj_error(poses[i], anchor_ref);
      if (e_ref <= best_err[i] + kKeepLastIdPx) { best_err[i] = e_ref; best_slot[i] = anchor_ref; }
    }
    if (best_err[i] < anchor_err) { anchor_err = best_err[i]; anchor = i; }
  }

  // 2. 按检测角点中心像素横坐标升序排序观测索引。
  auto cx = [&](int i) {
    if (poses[i].detected_corners.empty()) return 0.0;
    double s = 0.0;
    for (const auto & p : poses[i].detected_corners) s += p.x;
    return s / static_cast<double>(poses[i].detected_corners.size());
  };
  std::vector<int> order(n);
  for (int i = 0; i < n; ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](int a, int b) { return cx(a) < cx(b); });

  // 3. 从锚点在排序序列中的位置向两侧 ±1 mod armor_num_ 递推分配槽位。
  int anchor_pos = 0;
  for (int k = 0; k < n; ++k) if (order[k] == anchor) { anchor_pos = k; break; }
  slot[anchor] = best_slot[anchor];
  for (int k = anchor_pos + 1; k < n; ++k)
    slot[order[k]] = ((slot[order[k - 1]] + 1) % armor_num_ + armor_num_) % armor_num_;
  for (int k = anchor_pos; k > 0; --k)
    slot[order[k - 1]] = ((slot[order[k]] - 1) % armor_num_ + armor_num_) % armor_num_;

  // 4. 兜底：递推槽位若不可见、朝向失配或明显劣于自身最优（递推方向/锚点误判），退回最优槽位。
  for (int i = 0; i < n; ++i) {
    if (!visible[slot[i]] || (ori_gated[i] && !slot_ori_ok(poses[i], slot[i])) ||
        uv_reproj_error(poses[i], slot[i]) > best_err[i] + 5.0) {
      slot[i] = best_slot[i];
    }
  }

  // primary：优先命中参考槽位（视为未切换），否则锚点槽位。
  primary_id = slot[anchor];
  for (int i = 0; i < n; ++i) if (slot[i] == anchor_ref) { primary_id = anchor_ref; break; }
  return slot;
}

bool Target::update_ypda(const solver::Armor_pose & armor_pose, int id, bool record_rejection)
{
  // 观测jacobi
  Eigen::MatrixXd H = h_jacobian(vehicle_ekf_.x, id);
  
  auto center_yaw = std::atan2(armor_pose.world_position[1], armor_pose.world_position[0]);
  auto delta_angle = utils::limit_rad(armor_pose.world_orientation.yaw - center_yaw);
  
  // 观测噪声，对应四个观测向量 ypda = [方位yaw, 俯仰pitch, 距离distance, 装甲板朝向angle]。
  // 修复：原先第3项(距离)误用了 delta_angle 公式、第4项(朝向)误用了 distance 公式，二者对调。
  // 正确语义：距离噪声随距离增大；朝向噪声随装甲板偏角(delta_angle)增大。
  Eigen::VectorXd R_dig(4);
  R_dig << 4e-3, 4e-3,
           log(std::abs(armor_pose.world_spherical.distance) + 1) / 200 + 9e-2,  // distance
           log(std::abs(delta_angle) + 1) + 1;                                    // angle(装甲板朝向)

  // 测量过程噪声协方差的方差
  Eigen::MatrixXd R = R_dig.asDiagonal();

  // 定义非线性转换函数h: x -> z
  auto h = [&](const Eigen::VectorXd & x) -> Eigen::Vector4d {
    Eigen::VectorXd xyz = h_armor_xyz(x, id);
    Eigen::VectorXd ypd = utils::xyz2ypd(xyz);
    auto angle = utils::limit_rad(x[6] + id * 2 * CV_PI / armor_num_);
    return Eigen::Vector4d(ypd[0], ypd[1], ypd[2], angle);
  };

  // 防止夹角求差出现异常值
  auto z_subtract = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a - b;
    c[0] = utils::limit_rad(c[0]);
    c[1] = utils::limit_rad(c[1]);
    c[3] = utils::limit_rad(c[3]);
    return c;
  };

  // 定义观测值，即实际解算得到的ypda
  Eigen::VectorXd z(4);
  z << armor_pose.world_spherical.yaw,
       armor_pose.world_spherical.pitch,
       armor_pose.world_spherical.distance,
       armor_pose.world_orientation.yaw;

  if (!z.allFinite() || !H.allFinite() || !R.allFinite()) {
    return false;
  }

  constexpr double kYpdaNisGate4D = 50.0;
  if (update_count_ == 0) {
    // 首帧跳过卡方门控，避免初始线性化偏差导致建轨死锁
    vehicle_ekf_.update(z, H, R, h, z_subtract);
  } else {
    if (!vehicle_ekf_.update_gated(z, H, R, kYpdaNisGate4D, record_rejection, h, z_subtract)) {
      return false;
    }
  }

  // 同步做运动学 + h 限幅（保留非 UV 模式下 r / r+l 的 diverged() 检出语义不被掩盖）
  vehicle_ekf_.x[1] = std::clamp(vehicle_ekf_.x[1], -10.0, 10.0);
  vehicle_ekf_.x[3] = std::clamp(vehicle_ekf_.x[3], -10.0, 10.0);
  vehicle_ekf_.x[5] = std::clamp(vehicle_ekf_.x[5], -3.0, 3.0);
  vehicle_ekf_.x[7] = std::clamp(vehicle_ekf_.x[7], -25.0, 25.0);
  vehicle_ekf_.x[10] = std::clamp(vehicle_ekf_.x[10], -0.2, 0.2);
  return true;
}

Eigen::VectorXd Target::ekf_x() const
{
  return output_.x11.size() == 11 ? output_.x11 : vehicle_ekf_.x;
}

const motion_model::ExtendedKalmanFilter & Target::ekf() const { return vehicle_ekf_; }

std::vector<Eigen::Vector4d> Target::armor_xyza_list() const
{
  if (static_cast<int>(output_.armor_xyza.size()) == armor_num_) return output_.armor_xyza;
  return vehicle_armor_xyza_list();
}

std::vector<Eigen::Vector4d> Target::vehicle_armor_xyza_list() const
{
  std::vector<Eigen::Vector4d> _armor_xyza_list;
  if (armor_num_ <= 0 || vehicle_ekf_.x.size() < 11) return _armor_xyza_list;

  for (int i = 0; i < armor_num_; i++) {
    auto angle = utils::limit_rad(vehicle_ekf_.x[6] + i * 2 * CV_PI / armor_num_);
    Eigen::Vector3d xyz = h_armor_xyz(vehicle_ekf_.x, i);
    _armor_xyza_list.push_back(Eigen::Vector4d(xyz[0], xyz[1], xyz[2], angle));
  }
  return _armor_xyza_list;
}

TrackingModelType Target::active_model() const { return active_model_; }

double Target::active_model_confidence() const
{
  return active_model_ == TrackingModelType::SingleArmor ? armor_health_.confidence :
                                                           vehicle_health_.confidence;
}

double Target::active_nis_failure_rate() const
{
  return active_model_ == TrackingModelType::SingleArmor ? armor_health_.recent_nis_failure_rate :
                                                           vehicle_health_.recent_nis_failure_rate;
}

bool Target::active_model_healthy() const
{
  return active_model_ == TrackingModelType::SingleArmor ? armor_health_.healthy :
                                                           vehicle_health_.healthy;
}

void Target::force_single_armor_model_debug()
{
  forced_single_ = true;
  single_plate_mode = true;
  if (!armor_model_.initialized()) return;
  if (active_model_ != TrackingModelType::SingleArmor) {
    switch_active_model(TrackingModelType::SingleArmor, "single_plate_debug", false);
    single_plate_mode = true;
    refresh_output_cache();
  }
}

TargetDiag Target::diag() const
{
  TargetDiag d;
  d.active_model = active_model_;
  d.last_id = last_id;
  d.recovering_vehicle = recovering_vehicle_;
  d.recovery_good_frames = recovery_good_frames_;
  d.valid_slot_count = static_cast<int>(frame_slots_.size());
  if (vehicle_ekf_.P.rows() == 11) {
    d.P_r = vehicle_ekf_.P(8, 8);
    d.P_l = vehicle_ekf_.P(9, 9);
  }
  d.model_switch_count = model_switch_count_;
  d.last_switch_reason = last_switch_reason_;
  d.armor_initialized = armor_health_.initialized;
  d.armor_healthy = armor_health_.healthy;
  d.armor_confidence = armor_health_.confidence;
  d.armor_nis_fail_rate = armor_health_.recent_nis_failure_rate;
  d.armor_yaw_rate = armor_model_.yaw_rate();
  d.armor_xyza = armor_model_.xyza();
  d.armor_prior_xyza = armor_prior_xyza_;
  d.armor_obs_xyza = armor_obs_xyza_;
  d.armor_last_nis = armor_model_.last_nis();
  d.armor_obs_valid = armor_obs_valid_;
  if (vehicle_ekf_.x.size() == 11) {
    d.r = vehicle_ekf_.x[8];
    d.l = vehicle_ekf_.x[9];
    d.h = vehicle_ekf_.x[10];
    d.P_h = vehicle_ekf_.P(10, 10);
  }
  d.vehicle_nis_fail_rate = vehicle_health_.recent_nis_failure_rate;
  d.time_since_other_class = time_since_other_class();
  return d;
}

bool Target::vehicle_geometry_diverged() const
{
  if (vehicle_ekf_.x.size() < 11 || !vehicle_ekf_.x.allFinite()) return true;

  // 获取当前状态的关键参数
  double r = vehicle_ekf_.x[8];           // 半径
  double l = vehicle_ekf_.x[9];           // 长短轴差
  double r_plus_l = r + l;        // 长轴半径

  // 发散判定逻辑（与参考程序一致）
  auto r_ok = r > kMinArmorRadius && r < kMaxArmorRadius;
  auto l_ok = r_plus_l > kMinArmorRadius && r_plus_l < kMaxArmorRadius;
  return !(r_ok && l_ok);
}

bool Target::vehicle_geometry_near_bound() const
{
  if (vehicle_ekf_.x.size() < 11) return true;
  double lo = kMinArmorRadius + radius_margin;
  double hi = kMaxArmorRadius - radius_margin;
  if (use_uv_) {
    // 与 update_nominal_geometry() 保持单一真源：避免 clamp_state() 顶死在 [radius_min_, radius_max_] 时成为盲区
    lo = std::max(lo, radius_min_ + 0.02);
    hi = std::min(hi, radius_max_ - 0.02);
  }
  const double r = vehicle_ekf_.x[8];
  const double r_plus_l = r + vehicle_ekf_.x[9];
  return r < lo || r > hi || r_plus_l < lo || r_plus_l > hi;
}

bool Target::diverged() const
{
  if (active_model_ == TrackingModelType::SingleArmor) {
    if (armor_ready()) return false;
    utils::logger()->debug(
      "[Target] 单装甲板模型失效: confidence={:.3f}, nis_fail_rate={:.3f}, stale={}",
      armor_health_.confidence, armor_health_.recent_nis_failure_rate, armor_health_.stale_frames);
    return true;
  }

  if (!vehicle_geometry_diverged()) return false;
  utils::logger()->debug("[Target] 发散检测: r={:.3f}, l={:.3f}", vehicle_ekf_.x[8], vehicle_ekf_.x[9]);
  return true;
}

bool Target::convergened()
{
  if (active_model_ == TrackingModelType::SingleArmor) {
    is_converged_ = update_count_ > 3 && armor_health_.healthy &&
                    armor_health_.confidence >= armor_model_min_confidence;
    return is_converged_;
  }

  if (update_count_ > 3 && !this->diverged()) {
    is_converged_ = true;
  }

  return is_converged_;
}

double Target::ekf_nis_failure_rate(const motion_model::ExtendedKalmanFilter & ekf)
{
  if (ekf.window_size == 0) return 1.0;
  const int failures =
    std::accumulate(ekf.recent_nis_failures.begin(), ekf.recent_nis_failures.end(), 0);
  // 统一失败率分母为 max(20, recent_nis_failures.size())：
  // 既防冷启动前 5 帧 2 次失败误复位，又让连续拒收更快推高失败率触发降级。
  const std::size_t denom = std::max<std::size_t>(20, ekf.recent_nis_failures.size());
  return static_cast<double>(failures) / static_cast<double>(denom);
}

const char * Target::model_name(TrackingModelType model)
{
  return model == TrackingModelType::SingleArmor ? "SingleArmor" : "Vehicle11D";
}

double Target::model_omega(TrackingModelType model) const
{
  if (model == TrackingModelType::SingleArmor) return armor_model_.yaw_rate();
  return vehicle_ekf_.x.size() > 7 ? vehicle_ekf_.x[7] : 0.0;
}

bool Target::cooldown_ready() const
{
  return last_switch_t_ == std::chrono::steady_clock::time_point{} ||
    (model_switch_cooldown_time > 0.0 ?
      utils::delta_time(t_, last_switch_t_) >= model_switch_cooldown_time :
      frames_since_last_switch_ >= model_switch_cooldown_frames);
}

double Target::time_since_other_class() const
{
  return std::max(utils::delta_time(t_, last_main_seen_t_), utils::delta_time(t_, last_side_seen_t_));
}

bool Target::vehicle_ready() const
{
  return vehicle_health_.initialized && vehicle_health_.healthy &&
         vehicle_health_.confidence >= vehicle_model_min_confidence &&
         vehicle_health_.recent_nis_failure_rate <= vehicle_nis_fail_rate_threshold;
}

bool Target::armor_ready() const
{
  return armor_health_.initialized && armor_health_.healthy &&
         armor_health_.confidence >= armor_model_min_confidence &&
         armor_health_.recent_nis_failure_rate <= armor_nis_fail_rate_threshold &&
         armor_health_.stale_frames <= inactive_max_stale_frames;
}

TargetOutput Target::raw_output_for_model(TrackingModelType model) const
{
  TargetOutput out;

  if (model == TrackingModelType::SingleArmor && armor_model_.initialized() && armor_num_ > 0) {
    const int obs_id =
      (armor_model_.observed_id() >= 0 && armor_model_.observed_id() < armor_num_)
        ? armor_model_.observed_id()
        : last_id;
    out.x11 = armor_model_.synthetic_vehicle_x(armor_num_, obs_id, nominal_r_, nominal_l_, nominal_h_);
    for (int i = 0; i < armor_num_; i++) {
      const auto angle = utils::limit_rad(out.x11[6] + i * 2 * CV_PI / armor_num_);
      const Eigen::Vector3d xyz = h_armor_xyz(out.x11, i);
      out.armor_xyza.push_back(Eigen::Vector4d(xyz[0], xyz[1], xyz[2], angle));
    }
    // 当前观测板直接取单板滤波结果；其余槽位由缓存几何推导，仅供可视化（single_plate_mode 下不会被选中）。
    if (obs_id >= 0 && obs_id < armor_num_) out.armor_xyza[obs_id] = armor_model_.xyza();
    return out;
  }

  out.x11 = vehicle_ekf_.x;
  out.armor_xyza = vehicle_armor_xyza_list();
  return out;
}

TargetOutput Target::blend_outputs(
  const TargetOutput & from, const TargetOutput & to, double alpha) const
{
  if (from.x11.size() != 11 || to.x11.size() != 11 ||
      from.armor_xyza.size() != to.armor_xyza.size()) {
    return to;
  }

  TargetOutput out;
  out.x11 = from.x11 + alpha * (to.x11 - from.x11);
  out.x11[6] = lerp_angle(from.x11[6], to.x11[6], alpha);

  out.armor_xyza.reserve(to.armor_xyza.size());
  for (std::size_t i = 0; i < to.armor_xyza.size(); i++) {
    Eigen::Vector4d xyza = from.armor_xyza[i] + alpha * (to.armor_xyza[i] - from.armor_xyza[i]);
    xyza[3] = lerp_angle(from.armor_xyza[i][3], to.armor_xyza[i][3], alpha);
    out.armor_xyza.push_back(xyza);
  }
  return out;
}

bool Target::switch_jump_ok(TrackingModelType from_model, TrackingModelType to_model) const
{
  const auto from = raw_output_for_model(from_model);
  const auto to = raw_output_for_model(to_model);
  if (last_id < 0 || last_id >= static_cast<int>(from.armor_xyza.size()) ||
      last_id >= static_cast<int>(to.armor_xyza.size())) {
    return false;
  }

  const double xy_jump = (from.armor_xyza[last_id].head<2>() - to.armor_xyza[last_id].head<2>()).norm();
  const double yaw_jump = std::abs(utils::limit_rad(from.armor_xyza[last_id][3] - to.armor_xyza[last_id][3]));
  const auto & a = from.armor_xyza[last_id];
  const auto & b = to.armor_xyza[last_id];
  const double z_jump = std::abs(a[2] - b[2]);
  const double aim_yaw = std::abs(utils::limit_rad(std::atan2(a[1], a[0]) - std::atan2(b[1], b[0])));
  const double aim_pitch = std::abs(std::atan2(a[2], a.head<2>().norm()) -
                                    std::atan2(b[2], b.head<2>().norm()));
  return a.allFinite() && b.allFinite() && xy_jump <= switch_max_xy_jump &&
         yaw_jump <= switch_max_yaw_jump && z_jump <= switch_max_z_jump &&
         aim_yaw <= switch_max_aim_jump && aim_pitch <= switch_max_aim_jump;
}

void Target::resync_vehicle_model_from_armor()
{
  if (!armor_model_.initialized()) return;

  Eigen::VectorXd x0 =
    armor_model_.synthetic_vehicle_x(armor_num_, last_id, nominal_r_, nominal_l_, nominal_h_);
  if (x0.size() != 11 || !x0.allFinite()) return;

  // 位置/朝向来自单板滤波，给中等协方差；r/l/h 恢复构造时的 P0，让几何在整车观测下重新收敛。
  Eigen::VectorXd P0_dig(11);
  P0_dig << 0.05, 16.0, 0.05, 16.0, 0.05, 16.0, 0.2, 25.0, 1.0, 1.0, 1.0;
  if (p0_diag_.size() == 11) P0_dig.tail<3>() = p0_diag_.tail<3>();
  const double age = std::max(0.0, utils::delta_time(t_, nominal_geometry_t_));
  for (int i = 0; i < 3; ++i) {
    if (nominal_valid_[i]) {
      // Retain calibrated geometry confidence; inflate only the time-varying height.
      P0_dig[8 + i] = nominal_variances_[i] + (i == 2 ? q_h * age : 0.0);
    }
  }
  P0_dig[10] = std::min(P0_dig[10], max_var_h);
  vehicle_ekf_ = make_vehicle_ekf(x0, P0_dig.asDiagonal());

  utils::logger()->debug("[Target] resync Vehicle11D from SingleArmor, id={}", last_id);
}

bool Target::solve_orthogonal_pair_radii(
  const solver::Armor_pose & pose_a, int slot_a,
  const solver::Armor_pose & pose_b, int slot_b,
  double & out_r_even, double & out_r_odd,
  Eigen::Vector2d & out_center_xy, double & out_base_theta, double & out_h) const
{
  if (armor_num_ != 4) return false;
  if ((slot_a % 2) == (slot_b % 2)) return false;

  // 统一把偶数槽记为 e，奇数槽记为 o
  const solver::Armor_pose & pe = (slot_a % 2 == 0) ? pose_a : pose_b;
  const solver::Armor_pose & po = (slot_a % 2 == 0) ? pose_b : pose_a;
  const int se = (slot_a % 2 == 0) ? slot_a : slot_b;
  const int so = (slot_a % 2 == 0) ? slot_b : slot_a;

  // 高度差物理合理性检查
  const double dh = po.world_position[2] - pe.world_position[2];
  if (!std::isfinite(dh) || std::abs(dh) > 0.20) return false;

  // 确定 o 相对 e 的有向正交角 (+π/2 或 -π/2)
  const int diff = ((so - se) % 4 + 4) % 4;
  if (diff != 1 && diff != 3) return false;
  const double sgn = (diff == 1) ? 1.0 : -1.0;
  const double expected_dyaw = sgn * (CV_PI * 0.5);
  const double yaw_residual =
    utils::limit_rad(po.world_orientation.yaw - pe.world_orientation.yaw - expected_dyaw);
  if (!std::isfinite(yaw_residual) || std::abs(yaw_residual) > single_assoc_max_yaw) return false;

  // 取平均正交基 (u_e ⊥ u_o)，u_i = (cos α_i, sin α_i) 由装甲板指向车心：
  // p_o - p_e = r_e * u_e - r_o * u_o  =>  r_e = Δp·u_e, r_o = -Δp·u_o。
  const double alpha_e = utils::limit_rad(pe.world_orientation.yaw + 0.5 * yaw_residual);
  const double alpha_o = utils::limit_rad(alpha_e + expected_dyaw);
  const Eigen::Vector2d ue(std::cos(alpha_e), std::sin(alpha_e));
  const Eigen::Vector2d uo(std::cos(alpha_o), std::sin(alpha_o));
  const Eigen::Vector2d dp = po.world_position.head<2>() - pe.world_position.head<2>();

  const double r_e = dp.dot(ue);
  const double r_o = -dp.dot(uo);
  const double lo = std::max(0.05, radius_min_ - 0.05);
  const double hi = std::min(0.50, radius_max_ + 0.05);
  // 拒收单帧斜角 PnP 畸变解：必须在 clamp 之前校验 |r_e - r_o| <= 0.15 m
  // （RM 常规长方形底盘差值 <= 0.12 m；17:28 实包单帧畸变解达 0.19~0.24 m 会反复重启预热窗）。
  constexpr double kMaxDualRadiusAsymmetry = 0.15;
  if (!std::isfinite(r_e) || !std::isfinite(r_o) ||
      r_e < lo || r_e > hi || r_o < lo || r_o > hi ||
      std::abs(r_e - r_o) > kMaxDualRadiusAsymmetry) {
    return false;
  }

  // 与 vehicle_geometry_near_bound() 保持单一真源：先取物理发散安全界与 UV clamp 内缩界的交集，
  // 再统一向内留出 0.01 m 缓冲（避免非 UV 重复内缩或 radius_margin>0.07 时初值压线被当帧踢回单板）。
  double safe_lo = kMinArmorRadius + radius_margin;
  double safe_hi = kMaxArmorRadius - radius_margin;
  if (use_uv_) {
    safe_lo = std::max(safe_lo, radius_min_ + 0.02);
    safe_hi = std::min(safe_hi, radius_max_ - 0.02);
  }
  if (!std::isfinite(safe_lo) || !std::isfinite(safe_hi) || safe_lo >= safe_hi) {
    return false;
  }
  const double inner_lo = (safe_lo + 0.02 < safe_hi) ? (safe_lo + 0.01) : safe_lo;
  const double inner_hi = (safe_lo + 0.02 < safe_hi) ? (safe_hi - 0.01) : safe_hi;
  out_r_even = std::clamp(r_e, inner_lo, inner_hi);
  out_r_odd = std::clamp(r_o, inner_lo, inner_hi);
  const Eigen::Vector2d c_e = pe.world_position.head<2>() + out_r_even * ue;
  const Eigen::Vector2d c_o = po.world_position.head<2>() + out_r_odd * uo;
  out_center_xy = 0.5 * (c_e + c_o);
  out_base_theta = utils::limit_rad(alpha_e - se * (CV_PI * 0.5));
  out_h = std::clamp(dh, -0.15, 0.15);
  return out_center_xy.allFinite() && std::isfinite(out_base_theta) && std::isfinite(out_h);
}

bool Target::resync_vehicle_model_from_dual_obs(
  const solver::Armor_pose & pose_a, int slot_a,
  const solver::Armor_pose & pose_b, int slot_b)
{
  double r_e = 0.0, r_o = 0.0, base_theta = 0.0, h_val = 0.0;
  Eigen::Vector2d center_xy = Eigen::Vector2d::Zero();
  if (!solve_orthogonal_pair_radii(
        pose_a, slot_a, pose_b, slot_b, r_e, r_o, center_xy, base_theta, h_val)) {
    return false;
  }

  const solver::Armor_pose & pe = (slot_a % 2 == 0) ? pose_a : pose_b;
  const double l_val = r_o - r_e;
  const double cz = pe.world_position[2];

  // 车心位置与几何由当帧正交双板直接解析初算，平移速度置零防单板拉扯脏速度污染；
  // 角速度承接单板当前角速率初值（限幅至 ±12 rad/s）并给充足先验方差，避免高速起转下第 2 帧相位落后爆 NIS。
  const double init_omega =
    (armor_model_.initialized() && std::isfinite(armor_model_.yaw_rate()))
      ? std::clamp(armor_model_.yaw_rate(), -12.0, 12.0)
      : 0.0;
  Eigen::VectorXd x0(11);
  x0 << center_xy[0], 0.0, center_xy[1], 0.0, cz, 0.0,
        base_theta, init_omega, r_e, l_val, h_val;
  if (!x0.allFinite()) return false;

  Eigen::VectorXd P0_dig(11);
  P0_dig << 0.02, 9.0, 0.02, 9.0, 0.02, 1.0, 0.06, 36.0, 0.04, 0.04, std::min(0.01, max_var_h);
  vehicle_ekf_ = make_vehicle_ekf(x0, P0_dig.asDiagonal());

  utils::logger()->debug(
    "[Target] resync Vehicle11D from dual orthogonal obs: r={:.3f} l={:.3f} h={:.3f} slots=({},{})",
    r_e, l_val, h_val, slot_a, slot_b);
  return true;
}

void Target::switch_active_model(TrackingModelType next_model, const std::string & reason, bool blend)
{
  if (active_model_ == next_model) return;

  const auto from_model = active_model_;
  const bool jump_ok = switch_jump_ok(from_model, next_model);

  // 融合期间每帧按当前状态重新计算两模型输出再插值（不存快照），
  // 这样 Planner/Aimer 在副本上超前预测时，融合结果也跟着预测走。
  if (blend && jump_ok && (switch_blend_frames > 0 || switch_blend_time > 0.0)) {
    blend_from_model_ = from_model;
    blend_total_frames_ = std::max(1, switch_blend_frames);
    blend_remaining_frames_ = blend_total_frames_;
  } else {
    blend_total_frames_ = 0;
    blend_remaining_frames_ = 0;
  }

  active_model_ = next_model;
  if (
    next_model == TrackingModelType::Vehicle11D &&
    (reason == "both_seen" || reason == "adjacent_match" || reason == "high_omega"))
  {
    multi_plate_observed_ = true;
  }
  recovering_vehicle_ = false;
  recovery_good_frames_ = 0;
  recovery_steps_ = 0;
  recovery_good_time_ = 0.0;
  last_recovery_dual_t_ = std::chrono::steady_clock::time_point{};
  last_recovery_step_t_ = std::chrono::steady_clock::time_point{};
  last_switch_t_ = t_;
  blend_elapsed_ = 0.0;
  single_obs_frames_ = 0;
  single_obs_time_ = both_seen_time_ = low_omega_time_ = high_omega_time_ = 0.0;
  frames_since_last_switch_ = 0;
  low_omega_frames_ = 0;
  high_omega_frames_ = 0;
  both_seen_frames_ = 0;
  single_reject_frames_ = 0;
  model_switch_count_++;
  last_switch_reason_ = reason;
  single_plate_mode = active_model_ == TrackingModelType::SingleArmor;

  const double r = vehicle_ekf_.x.size() == 11 ? vehicle_ekf_.x[8] : 0.0;
  const double l = vehicle_ekf_.x.size() == 11 ? vehicle_ekf_.x[9] : 0.0;
  const double h = vehicle_ekf_.x.size() == 11 ? vehicle_ekf_.x[10] : 0.0;
  const double P_h = vehicle_ekf_.P.rows() == 11 ? vehicle_ekf_.P(10, 10) : 0.0;
  const auto msg = fmt::format(
    "[Target] {} -> {} reason={} r={:.3f} l={:.3f} h={:.3f} P_h={:.4f} t_other={:.2f}s "
    "omega_armor={:.2f} omega_vehicle={:.2f} vehicle_nis={:.2f} armor_conf={:.2f} id={} blend={}",
    model_name(from_model), model_name(next_model), reason, r, l, h, P_h, time_since_other_class(),
    model_omega(TrackingModelType::SingleArmor), model_omega(TrackingModelType::Vehicle11D),
    vehicle_health_.recent_nis_failure_rate, armor_health_.confidence, last_id,
    blend_total_frames_ > 0);
  if (jump_ok) {
    utils::logger()->info(msg);
  } else {
    utils::logger()->warn("{} (输出跳变超过 switch_max_xy_jump/switch_max_yaw_jump)", msg);
  }
}

void Target::update_nominal_geometry()
{
  // 只在整车模型权威时记录：单板模式下整车模型只预测不更新，其几何不再可信。
  if (active_model_ != TrackingModelType::Vehicle11D) return;
  if (vehicle_ekf_.x.size() != 11 || !vehicle_ekf_.x.allFinite()) return;
  if (vehicle_geometry_near_bound()) return;

  const double r = vehicle_ekf_.x[8];
  const double l = vehicle_ekf_.x[9];
  const double h = vehicle_ekf_.x[10];
  const double r_plus_l = r + l;
  // 拒绝将贴近硬边界的退化半径写入名义缓存，避免 resync_vehicle_model_from_armor() 永久锁死恢复。
  if (use_uv_) {
    const double safe_lo = radius_min_ + 0.02;
    const double safe_hi = radius_max_ - 0.02;
    if (r <= safe_lo || r >= safe_hi || r_plus_l <= safe_lo || r_plus_l >= safe_hi) return;
  }

  if (!vehicle_ready() || !frame_both_classes_) return;
  const double values[] = {r, l, h};
  double * cache[] = {&nominal_r_, &nominal_l_, &nominal_h_};
  for (int i = 0; i < (armor_num_ == 4 ? 3 : 1); ++i) {
    const double variance = vehicle_ekf_.P(8 + i, 8 + i);
    const double threshold = i == 2 ? max_var_h : geom_var_threshold;
    if (variance >= 0.0 && variance < threshold) {
      *cache[i] = values[i];
      nominal_variances_[i] = variance;
      nominal_valid_[i] = true;
    }
  }
  nominal_geometry_t_ = t_;
}

void Target::update_model_health()
{
  const bool vehicle_initialized = vehicle_ekf_.x.size() == 11 && vehicle_ekf_.P.rows() == 11 &&
                                   vehicle_ekf_.x.allFinite() && vehicle_ekf_.P.allFinite();

  vehicle_health_.initialized = vehicle_initialized;
  vehicle_health_.recent_nis_failure_rate = vehicle_initialized ? ekf_nis_failure_rate(vehicle_ekf_) : 1.0;
  vehicle_health_.stale_frames = 0;
  if (vehicle_initialized) {
    const double geometry_covariance = vehicle_ekf_.P(8, 8) + vehicle_ekf_.P(9, 9) + vehicle_ekf_.P(10, 10);
    const double covariance_penalty = std::min(0.3, geometry_covariance / 10.0);
    vehicle_health_.healthy = !vehicle_geometry_diverged() && vehicle_health_.recent_nis_failure_rate < 0.8;
    vehicle_health_.confidence =
      clamp01(1.0 - clamp01(vehicle_health_.recent_nis_failure_rate) * 0.5 - covariance_penalty);
  } else {
    vehicle_health_.healthy = false;
    vehicle_health_.confidence = 0.0;
  }

  armor_health_.initialized = armor_model_.initialized();
  armor_health_.healthy = armor_model_.healthy();
  armor_health_.confidence = armor_model_.confidence();
  armor_health_.recent_nis_failure_rate = armor_model_.recent_nis_failure_rate();
  armor_health_.stale_frames = armor_model_.stale_frames();
}

bool Target::debounce_ready(int frames, double seconds) const
{
  return model_switch_debounce_time > 0.0 ? seconds >= model_switch_debounce_time :
    frames >= model_switch_debounce_frames;
}

bool Target::transitioning() const
{
  return blend_total_frames_ > 0 && (switch_blend_time > 0.0 ?
    blend_elapsed_ < switch_blend_time : blend_remaining_frames_ > 0);
}

bool Target::observation_matches_vehicle(const solver::Armor_pose & pose, int slot) const
{
  const auto plates = vehicle_armor_xyza_list();
  if (slot < 0 || slot >= static_cast<int>(plates.size())) return false;
  const auto & p = plates[slot];
  return p.allFinite() && (p.head<2>() - pose.world_position.head<2>()).norm() <= switch_max_xy_jump &&
    std::abs(p[2] - pose.world_position[2]) <= switch_max_z_jump &&
    std::abs(utils::limit_rad(p[3] - pose.world_orientation.yaw)) <= single_assoc_max_yaw;
}

void Target::update_vehicle_candidate(const std::vector<solver::Armor_pose> & poses)
{
  // 检查当前帧 poses 是否包含物理正交双板（即便 SingleArmor 预测飘出门限未收录进 recovery_observations_，
  // 只要同帧检测到满足正交几何且归属当前目标的两块装甲板，就构成确凿双板证据，单板物理上永不可伪造）。
  int dual_idx_a = -1, dual_idx_b = -1, dual_slot_a = -1, dual_slot_b = -1;
  bool dual_pair_found = false;
  if (armor_num_ == 4 && poses.size() >= 2 && armor_model_.initialized()) {
    const Eigen::Vector4d prior = armor_model_.xyza();
    const double slot_angle = CV_PI * 0.5;
    auto wrap_slot = [](int s) { return ((s % 4) + 4) % 4; };
    for (std::size_t i = 0; i < poses.size() && !dual_pair_found; ++i) {
      for (std::size_t j = i + 1; j < poses.size(); ++j) {
        // 至少一块板位于当前单板模型 0.80 m 邻域内，防误拼远处另一台敌车。
        const double di = (poses[i].world_position.head<2>() - prior.head<2>()).norm();
        const double dj = (poses[j].world_position.head<2>() - prior.head<2>()).norm();
        if (std::min(di, dj) > 0.80) continue;
        const int ki = static_cast<int>(
          std::lround(utils::limit_rad(poses[j].world_orientation.yaw - poses[i].world_orientation.yaw) / slot_angle));
        if (std::abs(ki) != 1) continue;
        const int sa = last_id;
        const int sb = wrap_slot(sa + ki);
        double r_e = 0.0, r_o = 0.0, base_th = 0.0, h_val = 0.0;
        Eigen::Vector2d c_xy = Eigen::Vector2d::Zero();
        if (solve_orthogonal_pair_radii(poses[i], sa, poses[j], sb, r_e, r_o, c_xy, base_th, h_val)) {
          dual_idx_a = static_cast<int>(i);
          dual_idx_b = static_cast<int>(j);
          dual_slot_a = sa;
          dual_slot_b = sb;
          dual_pair_found = true;
          break;
        }
      }
    }
  }

  constexpr double kDualRecoveryHoldSec = 0.30;
  constexpr double kDualRecoveryMaxStepGapSec = 0.15;
  // 先判定既有的 both_seen 候选是否已跨过长断档/超时，再刷新 last_recovery_dual_t_；
  // 防止长丢帧后重逢双板时把旧候选时间戳刷活，导致复用已漂移的旧 EKF 并误罚重试冷却。
  if (recovering_vehicle_ && recovery_reason_ == "both_seen") {
    const auto zero_tp = std::chrono::steady_clock::time_point{};
    const double prev_dual_age =
      (last_recovery_dual_t_ == zero_tp) ? 1e9 : utils::delta_time(t_, last_recovery_dual_t_);
    const bool step_gap_expired =
      (last_recovery_step_t_ != zero_tp) &&
      (utils::delta_time(t_, last_recovery_step_t_) > kDualRecoveryMaxStepGapSec);
    if (prev_dual_age > kDualRecoveryHoldSec || step_gap_expired) {
      recovering_vehicle_ = false;
      recovery_good_frames_ = 0;
      recovery_steps_ = 0;
      recovery_good_time_ = 0.0;
      last_recovery_step_t_ = zero_tp;
    }
  }

  const bool has_dual_evidence = frame_both_classes_ || dual_pair_found;
  if (has_dual_evidence) {
    last_recovery_dual_t_ = t_;
  }

  std::string evidence;
  // 仅靠单板角速度 (high_omega) 无法从零观测四板车的 r/l/h：
  // 若此前从未在多板观测中标定过可信名义几何，严禁仅凭单板晃动强行恢复 Vehicle11D（防止奇数槽 1/3
  // 通过 r+l / z+h 耦合把方差压低导致假恢复与 10°~28° 闪切跳变）。
  const bool has_calibrated_geom =
    (armor_num_ == 4) ? (nominal_valid_[0] && nominal_valid_[1] && nominal_valid_[2])
                      : nominal_valid_[0];
  if (has_dual_evidence) evidence = "both_seen";
  else if (
    adjacent_match_ &&
    (has_calibrated_geom || std::abs(armor_model_.yaw_rate()) > model_switch_high_omega))
    evidence = "adjacent_match";
  else if (
    has_calibrated_geom && armor_obs_valid_ &&
    std::abs(armor_model_.yaw_rate()) > model_switch_high_omega)
    evidence = "high_omega";

  if (poses.empty()) {
    // both_seen 预热期间偶发 1~2 帧漏检 (temp_lost)：只要仍在保持窗内（双板 <=0.30s 且连续步进断档 <=0.15s，
    // 后者已在上方入口检查），保留候选 EKF 进度，不因单帧空检一刀清零导致起转死锁。
    if (recovering_vehicle_ && recovery_reason_ == "both_seen") {
      const double dual_age = (last_recovery_dual_t_ == std::chrono::steady_clock::time_point{})
                                ? 1e9
                                : utils::delta_time(t_, last_recovery_dual_t_);
      if (dual_age <= kDualRecoveryHoldSec) {
        return;
      }
    }
    recovering_vehicle_ = false;
    recovery_good_frames_ = 0;
    recovery_steps_ = 0;
    recovery_good_time_ = 0.0;
    last_recovery_step_t_ = std::chrono::steady_clock::time_point{};
    return;
  }
  if (!recovering_vehicle_ && evidence.empty()) {
    recovering_vehicle_ = false;
    recovery_good_frames_ = 0;
    recovery_steps_ = 0;
    recovery_good_time_ = 0.0;
    last_recovery_step_t_ = std::chrono::steady_clock::time_point{};
    return;
  }

  // 构建本帧供候选 Vehicle11D 更新的 (pose_idx, slot) 列表：
  // - 新启动 both_seen 恢复：优先用物理正交双板解析初始化（摆脱默认 nominal_r=0.240m 绑架）；
  // - both_seen 续跑阶段 (recovery_steps_ >= 1)：直接用候选 vehicle_ekf_ 自身做关联，
  //   摆脱 SingleArmor 在高速旋转下失真的 last_id 干扰；
  // - 其余路径 (adjacent_match / high_omega)：沿用 recovery_observations_。
  std::vector<std::pair<int, int>> cand_obs;
  int cand_primary_slot = last_id;
  bool just_started = false;
  const auto before = vehicle_ekf_;

  if (!recovering_vehicle_) {
    const bool retry = model_switch_cooldown_time > 0.0 ? t_ >= recovery_retry_after_ :
      recovery_retry_frames_ == 0;
    if (!retry) return;
    bool dual_inited = false;
    // 对未标定几何、或已标定几何但 SingleArmor 飘出门限未收录双板 (<2) 的二次高速起转场景，
    // 均允许走正交双板解析初始化救援（已标定且 SingleArmor 正常收录双板时仍保留名义几何快路）。
    if (evidence == "both_seen" && (!has_calibrated_geom || recovery_observations_.size() < 2)) {
      if (recovery_observations_.size() >= 2 &&
          (recovery_observations_[0].second % 2) != (recovery_observations_[1].second % 2)) {
        const auto & o0 = recovery_observations_[0];
        const auto & o1 = recovery_observations_[1];
        dual_inited = resync_vehicle_model_from_dual_obs(poses[o0.first], o0.second, poses[o1.first], o1.second);
        if (dual_inited) {
          cand_obs = recovery_observations_;
          cand_primary_slot = o0.second;
        }
      }
      if (!dual_inited && dual_pair_found) {
        dual_inited = resync_vehicle_model_from_dual_obs(
          poses[dual_idx_a], dual_slot_a, poses[dual_idx_b], dual_slot_b);
        if (dual_inited) {
          cand_obs = {{dual_idx_a, dual_slot_a}, {dual_idx_b, dual_slot_b}};
          cand_primary_slot = dual_slot_a;
        }
      }
    }
    if (!dual_inited) {
      if (recovery_observations_.empty()) return;
      resync_vehicle_model_from_armor();
      cand_obs = recovery_observations_;
      cand_primary_slot = recovery_observations_.front().second;
    }
    recovering_vehicle_ = true;
    recovery_good_frames_ = 0;
    recovery_steps_ = 0;
    recovery_good_time_ = 0.0;
    last_recovery_step_t_ = std::chrono::steady_clock::time_point{};
    recovery_reason_ = evidence;
    recovery_primary_slot_ = cand_primary_slot;
    just_started = true;
  }

  // Stop a dual-plate recovery if dual-plate evidence disappears for too long (> 0.30 s).
  // 允许高速小陀螺在双板窗口间穿插单板帧继续更新候选 EKF，避免逐帧清零死锁。
  if (recovery_reason_ == "both_seen") {
    const double dual_age = (last_recovery_dual_t_ == std::chrono::steady_clock::time_point{})
                              ? 1e9
                              : utils::delta_time(t_, last_recovery_dual_t_);
    if (!has_dual_evidence && dual_age > kDualRecoveryHoldSec) {
      if (just_started) {
        vehicle_ekf_ = before;
      }
      recovering_vehicle_ = false;
      recovery_good_frames_ = 0;
      recovery_steps_ = 0;
      recovery_good_time_ = 0.0;
      last_recovery_step_t_ = std::chrono::steady_clock::time_point{};
      return;
    }
  }
  if (
    recovery_reason_ == "high_omega" &&
    (!armor_obs_valid_ || std::abs(armor_model_.yaw_rate()) < model_switch_low_omega)) {
    if (just_started) {
      vehicle_ekf_ = before;
    }
    recovering_vehicle_ = false;
    recovery_good_frames_ = 0;
    recovery_steps_ = 0;
    recovery_good_time_ = 0.0;
    last_recovery_step_t_ = std::chrono::steady_clock::time_point{};
    return;
  }

  if (!just_started) {
    if (recovery_reason_ == "both_seen") {
      // 使用候选 vehicle_ekf_ 自身做观测关联，滞回锚点传候选 recovery_primary_slot_ 而非失真的 last_id，按每槽位最优去重
      if (use_uv_ && solver_ != nullptr) {
        int primary_slot = recovery_primary_slot_;
        const std::vector<int> slots = uv_associate(poses, primary_slot, recovery_primary_slot_);
        struct CandAssoc { int idx; int slot; double err; };
        std::vector<CandAssoc> list;
        list.reserve(poses.size());
        for (std::size_t i = 0; i < poses.size(); ++i) {
          if (slots[i] < 0 || slots[i] >= armor_num_) continue;
          const double e = uv_reproj_error(poses[i], slots[i]);
          const double safe_err = std::isfinite(e) ? e : 1e18;
          list.push_back({static_cast<int>(i), slots[i], safe_err});
        }
        std::sort(list.begin(), list.end(), [](const CandAssoc & a, const CandAssoc & b) {
          return a.err < b.err;
        });
        std::vector<int> used;
        for (const auto & item : list) {
          if (std::find(used.begin(), used.end(), item.slot) != used.end()) continue;
          used.push_back(item.slot);
          cand_obs.push_back({item.idx, item.slot});
        }
        cand_primary_slot = primary_slot;
      } else {
        struct CandAssoc { int idx; int slot; double err; };
        std::vector<CandAssoc> list;
        list.reserve(poses.size());
        const double slot_angle = 2.0 * CV_PI / std::max(1, armor_num_);
        for (std::size_t i = 0; i < poses.size(); ++i) {
          const int s = match_armor_id(poses[i]);
          if (s < 0 || s >= armor_num_) continue;
          const Eigen::Vector3d pred_xyz = h_armor_xyz(vehicle_ekf_.x, s);
          const double pred_yaw = utils::limit_rad(vehicle_ekf_.x[6] + s * slot_angle);
          const double pos_err = (poses[i].world_position - pred_xyz).norm();
          const double yaw_err = std::abs(utils::limit_rad(poses[i].world_orientation.yaw - pred_yaw));
          const double score = pos_err + 0.5 * yaw_err;
          list.push_back({static_cast<int>(i), s, std::isfinite(score) ? score : 1e18});
        }
        std::sort(list.begin(), list.end(), [](const CandAssoc & a, const CandAssoc & b) {
          return a.err < b.err;
        });
        std::vector<int> used;
        for (const auto & item : list) {
          if (std::find(used.begin(), used.end(), item.slot) != used.end()) continue;
          used.push_back(item.slot);
          cand_obs.push_back({item.idx, item.slot});
        }
        if (!cand_obs.empty()) {
          cand_primary_slot = cand_obs.front().second;
          for (const auto & item : cand_obs) {
            if (item.second == recovery_primary_slot_) {
              cand_primary_slot = recovery_primary_slot_;
              break;
            }
          }
        }
      }
    } else {
      cand_obs = recovery_observations_;
      if (!cand_obs.empty()) cand_primary_slot = cand_obs.front().second;
    }
  }

  if (cand_obs.empty()) {
    if (just_started) {
      vehicle_ekf_ = before;
    }
    recovering_vehicle_ = false;
    recovery_good_frames_ = 0;
    recovery_steps_ = 0;
    recovery_good_time_ = 0.0;
    last_recovery_step_t_ = std::chrono::steady_clock::time_point{};
    return;
  }

  bool accepted = true;
  const bool single_recovery_plate = (cand_obs.size() == 1);
  for (const auto & assoc : cand_obs) {
    const auto & pose = poses[assoc.first];
    const int total_before = vehicle_ekf_.update_count();
    const bool use_uv_step =
      use_uv_ && solver_ != nullptr && solver_->getYawOptimizer() != nullptr &&
      pose.detected_corners.size() >= 4;
    double step_nis_limit = uv_nis_reject_;
    if (use_uv_step) {
      step_nis_limit = update_uv(pose, assoc.second, single_recovery_plate, /*record_rejection=*/false);
    } else {
      (void)update_ypda(pose, assoc.second, /*record_rejection=*/false);
    }
    // Rejected UV observations must not count as a successful recovery frame.
    // 门限严格复用 update_uv 返回值（8D -> 2×，9D 单板深度差 -> 2.25×，4D YPDA -> 1×）。
    accepted = accepted && vehicle_ekf_.update_count() > total_before;
    accepted = accepted && std::isfinite(vehicle_ekf_.last_nis) &&
      vehicle_ekf_.last_nis <= step_nis_limit;
  }
  update_model_health();
  accepted = accepted && vehicle_ready() && !vehicle_geometry_near_bound();
  // both_seen 冷预热前 2 步允许角速度与中心从零收敛，仅在非 UV 模式下跳过静态 0.15 m 硬卡；
  // UV 模式下全过程改用像素重投影误差 (<=20 px) 替代易被 55° 斜角 IPPE 深度噪声误杀的 0.15 m 单帧 PnP 位置校验。
  const bool skip_warmup_pos_check = (recovery_reason_ == "both_seen") && (recovery_steps_ < 2);
  for (const auto & assoc : cand_obs) {
    const auto & pose = poses[assoc.first];
    if (
      recovery_reason_ == "both_seen" && use_uv_ && solver_ != nullptr &&
      pose.detected_corners.size() >= 4) {
      accepted = accepted && (uv_reproj_error(pose, assoc.second) <= 20.0);
    } else if (!skip_warmup_pos_check) {
      accepted = accepted && observation_matches_vehicle(pose, assoc.second);
    }
  }
  if (!accepted) {
    vehicle_ekf_ = before;
    recovering_vehicle_ = false;
    recovery_good_frames_ = 0;
    recovery_steps_ = 0;
    recovery_good_time_ = 0.0;
    last_recovery_step_t_ = std::chrono::steady_clock::time_point{};
    recovery_retry_frames_ = model_switch_cooldown_frames;
    recovery_retry_after_ = t_ + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(model_switch_cooldown_time));
    return;
  }
  // 恢复首步（last_recovery_step_t_ 为空）不累加历史 observation_dt_，防止秒级防抖被单帧击穿
  const double recovery_step_dt =
    (last_recovery_step_t_ != std::chrono::steady_clock::time_point{})
      ? std::clamp(utils::delta_time(t_, last_recovery_step_t_), 0.0, 0.10)
      : 0.0;
  last_recovery_step_t_ = t_;
  recovery_steps_++;
  recovery_primary_slot_ = cand_primary_slot;

  bool geometry_ready = vehicle_ekf_.P(8, 8) <= geom_var_threshold;
  if (armor_num_ == 4) geometry_ready = geometry_ready &&
    vehicle_ekf_.P(9, 9) <= geom_var_threshold && vehicle_ekf_.P(10, 10) <= max_var_h;
  // both_seen 场景下 SingleArmor 在高速起转时可能已被拉偏（与真实板差 >0.15m），
  // 此时以候选整车模型自身通过上述严格 NIS + 重投影/位置贴合校验为准，避免被烂掉的 SingleArmor 反过来卡死切换；
  // 其余路径仍严格要求与 SingleArmor 连续（switch_jump_ok）。
  const bool continuity_ok =
    (recovery_reason_ == "both_seen")
      ? true
      : switch_jump_ok(TrackingModelType::SingleArmor, TrackingModelType::Vehicle11D);
  if (geometry_ready && continuity_ok) {
    recovery_good_frames_++;
    recovery_good_time_ += recovery_step_dt;
  } else if (recovery_reason_ != "both_seen") {
    recovery_good_frames_ = 0;
    recovery_good_time_ = 0.0;
  }
}

void Target::evaluate_model_switch()
{
  if (forced_single_) {
    single_plate_mode = true;
    return;
  }
  if (!dual_model_enabled) {
    // 关闭双模型：整车模型始终权威，保留原 single_plate_mode 旧逻辑（单板模型仅影子运行）。
    if (active_model_ != TrackingModelType::Vehicle11D) {
      resync_vehicle_model_from_armor();
      switch_active_model(TrackingModelType::Vehicle11D, "dual_model_disabled", false);
    }
    return;
  }

  // 转速判据统一用单板模型的 yaw 角速度：不依赖可能已经发散的整车几何。
  const double omega = std::abs(model_omega(TrackingModelType::SingleArmor));
  if (!armor_obs_valid_) {
    low_omega_frames_ = high_omega_frames_ = 0;
    low_omega_time_ = high_omega_time_ = 0.0;
  } else if (omega < model_switch_low_omega) {
    low_omega_frames_++;
    low_omega_time_ += observation_dt_;
    high_omega_time_ = 0.0;
    high_omega_frames_ = 0;
  } else if (omega > model_switch_high_omega) {
    high_omega_frames_++;
    high_omega_time_ += observation_dt_;
    low_omega_time_ = 0.0;
    low_omega_frames_ = 0;
  } else {
    low_omega_frames_ = 0;
    high_omega_frames_ = 0;
    low_omega_time_ = high_omega_time_ = 0.0;
  }

  if (active_model_ == TrackingModelType::Vehicle11D) {
    std::string reason;
    bool urgent = false;
    bool no_blend = false;
    // 起跟冷启动期（前 0.5 s 且观测帧数 < 15）：r/l 初始协方差尚未收敛，平移+旋转叠加易瞬时触碰
    // radius_margin 边界；仅在真正越界发散(vehicle_diverged)或 NIS 逼近 Tracker 复位红线时急救降级，
    // 既避免小陀螺起跟即误锁单板，又防止高 NIS 绕过单板降级直接被 Tracker 杀成 lost。
    const bool vehicle_cold_start =
      update_count_ < 15 && utils::delta_time(t_, started_at_) < 0.5;
    const double nis_urgent_line = std::max(
      vehicle_nis_warn_rate, vehicle_nis_fail_rate_threshold - 0.05);
    if (vehicle_geometry_diverged()) {
      reason = "vehicle_diverged";
      urgent = true;
      no_blend = true;
    } else if (vehicle_health_.recent_nis_failure_rate >= nis_urgent_line) {
      reason = "vehicle_nis_high";
      urgent = true;
    } else if (!vehicle_cold_start && vehicle_geometry_near_bound()) {
      // 贴边：不做融合（旧输出已不可信），但仍受冷却约束——刚从单板切回时 r/l 协方差被放大，
      // 前几帧几何会大幅摆动，若立即再降级会在两模型间来回切。
      reason = "geom_near_bound";
      no_blend = true;
    } else if (!vehicle_cold_start && vehicle_health_.recent_nis_failure_rate > vehicle_nis_warn_rate) {
      reason = "vehicle_nis_high";
    } else if (
      armor_num_ == 4 && time_since_other_class() > unobs_timeout && omega < model_switch_high_omega) {
      // 高速旋转时一个四分之一圈内两类板都会出现，h 只是暂时未观测，不降级。
      reason = "h_unobservable";
    } else if (
      (single_observation_time > 0.0 ? single_obs_time_ >= single_observation_time :
        single_obs_frames_ > single_plate_threshold) &&
      debounce_ready(low_omega_frames_, low_omega_time_)) {
      reason = "low_omega";
    }

    // 紧急降级（几何已发散）不等冷却：否则 Tracker 会因 diverged() 直接 lost。
    if (!reason.empty() && armor_ready() && (urgent || cooldown_ready())) {
      switch_active_model(TrackingModelType::SingleArmor, reason, !no_blend);
    }
  } else {
    // Promotion uses a warmed, validated candidate, never a freshly reset EKF.
    const bool jump_gate_ok =
      (recovery_reason_ == "both_seen") ||
      switch_jump_ok(TrackingModelType::SingleArmor, TrackingModelType::Vehicle11D);
    if (recovering_vehicle_ && !recovery_reason_.empty() && cooldown_ready() &&
        debounce_ready(recovery_good_frames_, recovery_good_time_) && vehicle_ready() &&
        jump_gate_ok) {
      if (recovery_reason_ == "both_seen" &&
          recovery_primary_slot_ >= 0 && recovery_primary_slot_ < armor_num_) {
        last_id = recovery_primary_slot_;
      }
      // both_seen 路径因高速起转下 SingleArmor 可能已被拉偏而豁免 jump_gate_ok，
      // 切回时直接切换（不做 blend）避免失真单板输出混入已验证的整车输出。
      switch_active_model(
        TrackingModelType::Vehicle11D, recovery_reason_,
        /*blend=*/(recovery_reason_ != "both_seen"));
    }
  }

  single_plate_mode = active_model_ == TrackingModelType::SingleArmor;
}

void Target::refresh_output_cache()
{
  TargetOutput raw = raw_output_for_model(active_model_);
  if (raw.x11.size() != 11 || static_cast<int>(raw.armor_xyza.size()) != armor_num_) {
    raw = raw_output_for_model(TrackingModelType::Vehicle11D);
  }

  if (transitioning()) {
    const double alpha = switch_blend_time > 0.0 ? clamp01(blend_elapsed_ / switch_blend_time) :
      1.0 - static_cast<double>(blend_remaining_frames_) / static_cast<double>(blend_total_frames_);
    output_ = blend_outputs(raw_output_for_model(blend_from_model_), raw, alpha);
    return;
  }

  output_ = raw;
}

// 计算出装甲板中心的坐标（考虑长短轴和高度差）
Eigen::Vector3d Target::h_armor_xyz(const Eigen::VectorXd & x, int id) const
{
  auto angle = utils::limit_rad(x[6] + id * 2 * CV_PI / armor_num_);

  double r;
  double armor_z;

  if (armor_num_ == 4) {
    auto use_l_h = (id == 1 || id == 3);
    r = (use_l_h) ? x[8] + x[9] : x[8];
    armor_z = (use_l_h) ? x[4] + x[10] : x[4];
  }
  else {
    // 基地与平衡步兵
    r = x[8];
    armor_z = x[4];
  }

  auto armor_x = x[0] - r * std::cos(angle);
  auto armor_y = x[2] - r * std::sin(angle);

  return Eigen::Vector3d(armor_x, armor_y, armor_z);
}


Eigen::MatrixXd Target::h_jacobian(const Eigen::VectorXd & x, int id) const
{
  auto angle = utils::limit_rad(x[6] + id * 2 * CV_PI / armor_num_);
  auto use_l_h = (armor_num_ == 4) && (id == 1 || id == 3);

  auto r = (use_l_h) ? x[8] + x[9] : x[8];
  auto dx_da = r * std::sin(angle);
  auto dy_da = -r * std::cos(angle);

  auto dx_dr = -std::cos(angle);
  auto dy_dr = -std::sin(angle);
  auto dx_dl = (use_l_h) ? -std::cos(angle) : 0.0;
  auto dy_dl = (use_l_h) ? -std::sin(angle) : 0.0;

  // dz/dh 计算
  double dz_dh = (armor_num_ == 4 && (id == 1 || id == 3)) ? 1.0 : 0.0;

  Eigen::MatrixXd H_armor_xyza(4, 11);
  H_armor_xyza << 1, 0, 0, 0, 0, 0, dx_da, 0, dx_dr, dx_dl,     0,
                   0, 0, 1, 0, 0, 0, dy_da, 0, dy_dr, dy_dl,     0,
                   0, 0, 0, 0, 1, 0,     0, 0,     0,     0, dz_dh,
                   0, 0, 0, 0, 0, 0,     1, 0,     0,     0,     0;

  Eigen::VectorXd armor_xyz = h_armor_xyz(x, id);
  Eigen::MatrixXd H_armor_ypd = utils::xyz2ypd_jacobian(armor_xyz);
  
  Eigen::MatrixXd H_armor_ypda(4, 4);
  H_armor_ypda << H_armor_ypd(0, 0), H_armor_ypd(0, 1), H_armor_ypd(0, 2), 0,
                   H_armor_ypd(1, 0), H_armor_ypd(1, 1), H_armor_ypd(1, 2), 0,
                   H_armor_ypd(2, 0), H_armor_ypd(2, 1), H_armor_ypd(2, 2), 0,
                                   0,                 0,                 0, 1;

  return H_armor_ypda * H_armor_xyza;
}

// bool Target::checkinit() { return isinit; }

// // ID切换率: 切换次数 / 总更新次数
// double Target::id_switch_rate() const {
//   if (update_count_ == 0) return 0.0;
//   return static_cast<double>(switch_count_) / update_count_;
// }

// // 角速度绝对值
// double Target::omega() const {
//   return std::abs(vehicle_ekf_.x[7]);
// }

// // h可观测性评分 (基于角速度，转速越高可观测性越好)
// // 经验阈值: |ω| < 0.5 rad/s 时可观测性差
// double Target::h_observability() const {
//   double w = omega();
//   // 使用sigmoid函数平滑映射: 0.5 rad/s为中点
//   return 1.0 / (1.0 + std::exp(-10.0 * (w - 0.5)));
// }

}  // namespace predict
