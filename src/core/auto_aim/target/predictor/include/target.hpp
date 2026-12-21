#ifndef AUTO_AIM__TARGET_HPP
#define AUTO_AIM__TARGET_HPP

#include <Eigen/Dense>
#include <chrono>
#include <optional>
#include <queue>
#include <string>
#include <vector>

#include "module/solver.hpp"
#include "solver_node.hpp"
#include "full_model.hpp"
#include "single_armor_model.hpp"
#include "armor.hpp"
#include "logger.hpp"
namespace predict
{

// 当前权威模型：整车 11D EKF 或单装甲板模型（4 个一维 CV KF）。
enum class TrackingModelType
{
  Vehicle11D,
  SingleArmor
};

struct ModelHealth
{
  bool initialized = false;
  bool healthy = false;
  double confidence = 0.0;
  double recent_nis_failure_rate = 1.0;
  int stale_frames = 0;
};

// 对外兼容输出：ekf_x() / armor_xyza_list() 读这里，而不是直接读某个滤波器。
struct TargetOutput
{
  Eigen::VectorXd x11;
  std::vector<Eigen::Vector4d> armor_xyza;
};

// 诊断快照：供 replay 等离线工具逐帧记录（单板影子验证、切换原因、几何曲线）。
struct TargetDiag
{
  TrackingModelType active_model = TrackingModelType::Vehicle11D;
  int last_id = 0;
  int model_switch_count = 0;
  std::string last_switch_reason;
  // 单板模型
  bool armor_initialized = false;
  bool armor_healthy = false;
  double armor_confidence = 0.0;
  double armor_nis_fail_rate = 1.0;
  double armor_yaw_rate = 0.0;
  Eigen::Vector4d armor_xyza = Eigen::Vector4d::Zero();        // 更新后
  Eigen::Vector4d armor_prior_xyza = Eigen::Vector4d::Zero();  // 本帧更新前（预测）
  Eigen::Vector4d armor_obs_xyza = Eigen::Vector4d::Zero();    // 本帧喂给单板模型的观测
  Eigen::Vector4d armor_last_nis = Eigen::Vector4d::Zero();    // x/y/z/yaw 各维 NIS
  bool armor_obs_valid = false;
  // 整车模型
  double r = 0.0, l = 0.0, h = 0.0, P_h = 0.0;
  double vehicle_nis_fail_rate = 0.0;
  // 可观测性
  bool recovering_vehicle = false;
  int recovery_good_frames = 0;
  int valid_slot_count = 0;
  double P_r = 0.0, P_l = 0.0;
  double time_since_other_class = 0.0;  // 另一类槽位(0/2 vs 1/3)未被看到的时长(s)
};

class Target
{
public:
  // 使用完整的命名空间限定符
  armor_auto_aim::ArmorName name;
  armor_auto_aim::ArmorType armor_type;
  armor_auto_aim::ArmorPriority priority = armor_auto_aim::ArmorPriority::fifth;
  bool jumped = false;
  int last_id = 0;  // debug only
  bool single_plate_mode = false;   // 单板观测模式标志
  int single_plate_threshold = 50;  // 自动模型：连续单槽位帧数；legacy：主板未切换帧数
  double omega_threshold = 0.5;     // 角速度阈值(rad/s)，低于此值才允许进入单板模式

  // 双模型切换参数（由 Tracker 从 TrackerConfig 注入）
  bool dual_model_enabled = true;
  double model_switch_low_omega = 0.4;
  double model_switch_high_omega = 0.8;
  int model_switch_debounce_frames = 5;
  int model_switch_cooldown_frames = 10;
  int inactive_resync_interval_frames = 15;
  int inactive_max_stale_frames = 60;
  double vehicle_model_min_confidence = 0.4;
  double armor_model_min_confidence = 0.5;
  double vehicle_nis_fail_rate_threshold = 0.4;
  double armor_nis_fail_rate_threshold = 0.4;
  double switch_max_xy_jump = 0.15;
  double switch_max_yaw_jump = 0.20;
  int switch_blend_frames = 3;
  // Optional seconds override the corresponding legacy frame counters; 0 keeps legacy timing.
  double single_observation_time = 0.0;
  double model_switch_debounce_time = 0.0;
  double model_switch_cooldown_time = 0.0;
  double switch_blend_time = 0.0;
  double switch_max_z_jump = 0.10;    // m, observed plate height continuity
  double switch_max_aim_jump = 0.04;  // rad, line-of-sight yaw/pitch continuity

  // h 过程噪声与上限
  double q_h = 0.12;        // h 过程噪声谱密度(m²/s)，Q(10,10) = q_h·|dt|
  double max_var_h = 0.01;  // P(10,10) 上限，σ_h = 0.1m
  // 按可观测性切单板
  double unobs_timeout = 1.0;           // s，另一类槽位连续未观测超过此时间切单板
  double geom_var_threshold = 0.04;     // P(8,8)/P(9,9) 低于此值才把 r/l 记为可靠几何
  double radius_margin = 0.05;          // m，r 或 r+l 距发散边界小于此值即降级
  double vehicle_nis_warn_rate = 0.25;  // 整车 NIS 失败率预警线（低于 Tracker 复位线）
  // 单板模式关联门限
  double single_assoc_max_xy = 0.15;   // m，观测与单板预测的位置差门限
  double single_assoc_max_yaw = 0.40;  // rad，观测与单板预测的 yaw 差门限

  Target() = default;
  
  // 使用 solver 命名空间下的 Armor_pose
  Target(
    const solver::Armor_pose & armor_pose, 
    std::chrono::steady_clock::time_point t, 
    double radius, 
    int armor_num,
    Eigen::VectorXd P0_dig); 
    
  Target(double x, double vyaw, double radius, double h);

  void predict(
    std::chrono::steady_clock::time_point t,
    const Eigen::Vector3d & self_vel = Eigen::Vector3d::Zero());
  void predict(double dt, const Eigen::Vector3d & self_vel = Eigen::Vector3d::Zero());
  void update(const solver::Armor_pose & armor_pose);
  // 每帧序贯更新：一帧内把所有可见装甲板逐块喂进同一个 EKF（predict 已在外部调过一次）。
  void update(const std::vector<solver::Armor_pose> & armor_poses);

  // uv 观测上下文注入：tracker 在每次 update 前调用，交出重投影能力(solver)与开关/噪声/clamp 参数。
  // 关闭(use_uv=false)时不影响任何原 YPDA 行为。
  void set_uv_context(
    solver::Solver * solver, bool use_uv, double pixel_std, double radius_min, double radius_max,
    bool jacobian_analytic = true);

  // §9-E 初始化 π 歧义消解：用可见板数最大化在 yaw 与 yaw+π 间选朝向（仅 uv 模式，构造后调用一次）。
  void disambiguate_pi();

  // 首次建轨同帧正交双板解析初始化：刷新车心/朝向/半径初值并置 multi_plate_observed_=true（不提前置 nominal_valid_）。
  bool try_init_from_dual_obs(const solver::Armor_pose & a, const solver::Armor_pose & b);

  // 世界角点与纯解析角点状态雅可比（只读几何查询，亦供单测直接校验 ∂corner/∂θ 解析 vs 数值精度）
  Eigen::Vector3d uv_armor_corner_world(const Eigen::VectorXd & x, int id, int k) const;
  Eigen::Matrix<double, 3, 11> uv_corner_state_jacobian(int id, int k) const;

  // 兼容输出：返回当前权威模型（切换融合期间为融合结果）。单板模型激活时为合成 11D 状态。
  Eigen::VectorXd ekf_x() const;
  // 始终返回整车 EKF（诊断用；单板模型激活时它是非激活模型）。
  const motion_model::ExtendedKalmanFilter & ekf() const;
  std::vector<Eigen::Vector4d> armor_xyza_list() const;

  TrackingModelType active_model() const;
  double active_model_confidence() const;
  double active_nis_failure_rate() const;
  bool active_model_healthy() const;
  void force_single_armor_model_debug();
  TargetDiag diag() const;

  bool diverged() const;
  bool convergened();
  int update_count() const { return update_count_; }
  // 是否曾真实观测到多槽位证据（同帧 >=2 块不同槽位板，或 Vehicle11D 下发生真实换板/校验后升级）
  bool multi_plate_observed() const { return multi_plate_observed_; }
  // Stable identity and observation time survive prediction on Planner copies.
  std::chrono::steady_clock::time_point tracking_started_at() const { return started_at_; }
  bool has_track_timestamp() const { return has_track_timestamp_; }
  std::chrono::steady_clock::time_point observed_at() const { return observed_at_; }
  std::chrono::steady_clock::time_point predicted_at() const { return t_; }
  bool transitioning() const;
  bool isinit = false;
  // bool checkinit();

  // // h可观测性诊断指标
  // double id_switch_rate() const;  // ID切换率 (0~1)
  // double omega() const;           // 角速度绝对值 (rad/s)
  // double h_observability() const; // h可观测性评分 (0~1)

private:
  int armor_num_ = 0;
  int switch_count_ = 0;
  int update_count_ = 0;
  int no_switch_count_ = 0;  // 连续无板切换帧计数

  bool is_switch_ = false, is_converged_ = false;
  bool multi_plate_observed_ = false;
  // 本帧 Vehicle11D 槽位切换是否通过「观测朝向同步跳变约 ±slot_angle」物理校验（真实换板证据）。
  bool switch_verified_ = false;
  bool prev_primary_obs_valid_ = false;
  double prev_primary_obs_yaw_ = 0.0;
  std::chrono::steady_clock::time_point prev_primary_obs_t_{};

  motion_model::ExtendedKalmanFilter vehicle_ekf_;
  std::chrono::steady_clock::time_point t_;
  std::chrono::steady_clock::time_point started_at_{};
  bool has_track_timestamp_ = false;
  std::chrono::steady_clock::time_point observed_at_{};
  std::chrono::steady_clock::time_point last_switch_t_{};
  double observation_dt_ = 0.0;
  double single_obs_time_ = 0.0, both_seen_time_ = 0.0;
  double low_omega_time_ = 0.0, high_omega_time_ = 0.0;
  double blend_elapsed_ = 0.0;
  bool frame_both_classes_ = false;
  std::vector<int> frame_slots_;
  std::vector<std::pair<int, int>> recovery_observations_;  // pose index, slot
  bool forced_single_ = false;
  bool recovering_vehicle_ = false;
  int recovery_good_frames_ = 0, recovery_retry_frames_ = 0;
  int recovery_steps_ = 0;
  int recovery_primary_slot_ = 0;
  double recovery_good_time_ = 0.0;
  std::chrono::steady_clock::time_point last_recovery_dual_t_{};
  std::chrono::steady_clock::time_point last_recovery_step_t_{};
  std::chrono::steady_clock::time_point recovery_retry_after_{};
  std::string recovery_reason_;
  Eigen::Vector3d nominal_variances_ = Eigen::Vector3d::Ones();
  Eigen::Array<bool, 3, 1> nominal_valid_ = Eigen::Array<bool, 3, 1>::Constant(false);
  std::chrono::steady_clock::time_point nominal_geometry_t_{};

  // 双模型状态
  TrackingModelType active_model_ = TrackingModelType::Vehicle11D;
  motion_model::SingleArmorModel armor_model_;
  ModelHealth vehicle_health_;
  ModelHealth armor_health_;
  TargetOutput output_;
  Eigen::VectorXd p0_diag_;  // 几何没有可信缓存时使用的构造协方差
  TrackingModelType blend_from_model_ = TrackingModelType::Vehicle11D;
  int blend_remaining_frames_ = 0;
  int blend_total_frames_ = 0;
  int frames_since_last_switch_ = 0;
  int low_omega_frames_ = 0;
  int high_omega_frames_ = 0;
  int model_switch_count_ = 0;
  std::string last_switch_reason_;
  // 最后一组可靠几何（单板模式合成输出与整车重同步用）
  double nominal_r_ = 0.0;
  double nominal_l_ = 0.0;
  double nominal_h_ = 0.0;

  // 可观测性记账（每帧在 update 内刷新）
  std::chrono::steady_clock::time_point last_main_seen_t_;  // 最近看到 0/2 号槽位的时刻
  std::chrono::steady_clock::time_point last_side_seen_t_;  // 最近看到 1/3 号槽位的时刻
  int single_obs_frames_ = 0;   // 连续只看到一个槽位的帧数（低速单板判据）
  int both_seen_frames_ = 0;    // 单板模式下连续同帧看到相邻板的帧数
  bool adjacent_match_ = false;  // 单板模式本帧换到相邻板，且新板与缓存几何吻合
  int single_reject_frames_ = 0;  // 单板模式下连续没有观测落入关联门限的帧数

  // 诊断
  Eigen::Vector4d armor_prior_xyza_ = Eigen::Vector4d::Zero();
  Eigen::Vector4d armor_obs_xyza_ = Eigen::Vector4d::Zero();
  bool armor_obs_valid_ = false;

  bool update_ypda(
    const solver::Armor_pose & armor_pose, int id, bool record_rejection = true);  // yaw pitch distance angle
  // 去畸变 8D 联合 UV 像素更新；单板观测（single_plate_obs=true）时附加 1D 左右灯条深度差约束（9D），
  // 返回本次实际生效的观测级 NIS 门限供恢复验收严格对齐。
  double update_uv(
    const solver::Armor_pose & armor_pose, int id, bool single_plate_obs = false,
    bool record_rejection = true);
  void clamp_state();                                               // 状态 clamp：防 r 穿负 / 速度爆炸(§9-F)

  // uv 观测辅助
  bool uv_slot_faces_camera(int id) const;                          // §9-B 可见性：槽位是否朝相机
  // §9-D 索引递推关联：观测→槽位（锚点 + 像素横坐标排序 + ±1 mod armor_num_）。返回每个 pose 的 slot。
  // ref_slot >= 0 时用其作为滞回/优先参考槽位（候选恢复阶段传 recovery_primary_slot_），默认 -1 沿用 last_id。
  std::vector<int> uv_associate(
    const std::vector<solver::Armor_pose> & poses, int & primary_id, int ref_slot = -1) const;
  double uv_reproj_error(const solver::Armor_pose & pose, int id) const;  // 四角重投影误差(px)

  // uv 观测上下文（由 set_uv_context 注入）
  solver::Solver * solver_ = nullptr;  // 重投影 h(x) 与 world→camera 变换来源；Solver 生命周期覆盖 Target
  bool use_uv_ = false;
  bool uv_prior_capped_ = false;
  double uv_pixel_std_ = 6.0;
  double radius_min_ = 0.10;
  double radius_max_ = 0.40;
  double uv_gate_cos_ = 0.0;    // 可见性门控阈值：normal·view < 此值(默认 cos90°=0，背向)则跳过
  double uv_nis_reject_ = 50.0;  // 观测级卡方门：单灯条 NIS 超此值判 mis-association/坏帧，丢弃该 update
  bool uv_jacobian_analytic_ = true;  // true=§9-C 混合解析雅可比；false=数值中心差分

  // 纯关联：把一个观测匹配到模型的某个装甲板槽位 id（无副作用）。
  int match_armor_id(const solver::Armor_pose & armor_pose) const;
  // 每帧记账：切换/单板模式/计数等，一帧只调一次（primary_id 决定 is_switch_ 语义）。
  void update_frame_bookkeeping(int primary_id);
  // 记录本帧看到的槽位类别（0/2 主板、1/3 侧板）与是否只看到一个槽位。
  void mark_slots_seen(const std::vector<int> & slots);
  // 校验本帧 Vehicle11D 槽位切换是否为真实换板（观测板世界朝向须同步跳变约 d·slot_angle），结果写入 switch_verified_。
  void verify_vehicle_switch(
    const std::vector<solver::Armor_pose> & poses, int primary_idx, int last_id_before);

  // 整车模型激活：原关联 + 序贯 EKF；返回主观测在 poses 中的下标（无则 -1）。
  int update_vehicle(const std::vector<solver::Armor_pose> & armor_poses);
  // 单板模型激活：按单板预测关联，处理相邻板切换。
  void update_single(const std::vector<solver::Armor_pose> & armor_poses);
  // 把主观测喂给单板模型（槽位变化或陈旧时先从整车重同步，保持速度/角速度连续）。
  void feed_armor_model(const solver::Armor_pose & pose, int slot);

  void update_model_health();
  void update_nominal_geometry();
  void evaluate_model_switch();
  void update_vehicle_candidate(const std::vector<solver::Armor_pose> & poses);
  bool observation_matches_vehicle(const solver::Armor_pose & pose, int slot) const;
  bool debounce_ready(int frames, double seconds) const;
  void refresh_output_cache();
  void switch_active_model(TrackingModelType next_model, const std::string & reason, bool blend);
  void resync_armor_model_from_vehicle(int observed_id, double timestamp);
  void resync_vehicle_model_from_armor();
  // 同帧正交双板解析初始化整车 EKF：直接由两块正交板位姿反推车心 (cx,cy,cz)、朝向 θ 与 (r,l,h)，
  // 摆脱静态未标定时默认 nominal_r=0.240m 导致的 0/28 恢复死锁；若输入不满足物理几何约束返回 false。
  bool resync_vehicle_model_from_dual_obs(
    const solver::Armor_pose & pose_a, int slot_a,
    const solver::Armor_pose & pose_b, int slot_b);
  // 校验两块观测板是否构成合法的同车正交相邻板（4 板车），并输出解析半径 r_e(偶槽), r_o(奇槽)。
  bool solve_orthogonal_pair_radii(
    const solver::Armor_pose & pose_a, int slot_a,
    const solver::Armor_pose & pose_b, int slot_b,
    double & out_r_even, double & out_r_odd,
    Eigen::Vector2d & out_center_xy, double & out_base_theta, double & out_h) const;

  bool vehicle_geometry_diverged() const;
  bool vehicle_geometry_near_bound() const;
  bool vehicle_ready() const;
  bool armor_ready() const;
  double time_since_other_class() const;
  static double ekf_nis_failure_rate(const motion_model::ExtendedKalmanFilter & ekf);
  static const char * model_name(TrackingModelType model);
  double model_omega(TrackingModelType model) const;
  bool cooldown_ready() const;
  bool switch_jump_ok(TrackingModelType from_model, TrackingModelType to_model) const;
  TargetOutput raw_output_for_model(TrackingModelType model) const;
  TargetOutput blend_outputs(const TargetOutput & from, const TargetOutput & to, double alpha) const;
  std::vector<Eigen::Vector4d> vehicle_armor_xyza_list() const;

  Eigen::Vector3d h_armor_xyz(const Eigen::VectorXd & x, int id) const;
  Eigen::MatrixXd h_jacobian(const Eigen::VectorXd & x, int id) const;
};

}  // namespace predict

#endif  // AUTO_AIM__TARGET_HPP
