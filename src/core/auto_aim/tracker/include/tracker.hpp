#ifndef TRACKER_HPP
#define TRACKER_HPP

#include <Eigen/Dense>
#include <chrono>
#include <cmath>
#include <deque>
#include <list>
#include <optional>
#include <string>
#include <utility>
#include <variant>

#include "app_config/app_config.hpp"
#include "armor.hpp"
#include "module/solver.hpp"
#include "solver_node.hpp"
#include "target.hpp"
#include "outpost_target.hpp"
#include "math_tools.hpp"
#include "logger.hpp"

namespace tracker
{

using Armors = armor_auto_aim::Armor;
using TargetVariant = std::variant<predict::Target, predict::OutpostTarget>;

/// 基于 EKF 目标状态与本帧最新云台姿态（须先调用 solver.updateIMU）重投影生成 1:1 动态 ROI 中心提示：
/// 彻底免疫单帧数字误判、受击闪烁与友军/他车占窗，并消除云台急甩时的 1 帧像素滞后。
inline std::optional<cv::Point2f> predict_roi_center_hint(
  const TargetVariant & target,
  double dt_s,
  solver::Solver & solver,
  int img_cols,
  int img_rows,
  const Eigen::Vector3d & self_vel = Eigen::Vector3d::Zero())
{
  auto * yaw_opt = solver.getYawOptimizer();
  auto * cc = solver.getCoordConverter();
  if (!yaw_opt || !cc || img_cols <= 0 || img_rows <= 0 ||
      !std::isfinite(dt_s) || dt_s < -0.05 || dt_s > 0.25) {
    return std::nullopt;
  }

  TargetVariant pred = target;
  if (std::abs(dt_s) > 1e-6) {
    std::visit([dt_s, &self_vel](auto & t) { t.predict(dt_s, self_vel); }, pred);
  }

  const auto plates = std::visit([](const auto & t) { return t.armor_xyza_list(); }, pred);
  const auto armor_type = std::visit([](const auto & t) { return t.armor_type; }, pred);
  const auto target_name = std::visit([](const auto & t) { return t.name; }, pred);
  const auto * normal = std::get_if<predict::Target>(&pred);

  int best_idx = -1;
  double best_cos = -2.0;
  for (int i = 0; i < static_cast<int>(plates.size()); ++i) {
    if (normal && normal->single_plate_mode && i != normal->last_id) continue;
    if (!plates[i].allFinite()) continue;
    const double d_xy = std::hypot(plates[i][0], plates[i][1]);
    if (!std::isfinite(d_xy) || d_xy <= 1e-3) continue;
    const double cos_inc =
      (plates[i][0] * std::cos(plates[i][3]) + plates[i][1] * std::sin(plates[i][3])) / d_xy;
    if (cos_inc > best_cos) {
      best_cos = cos_inc;
      best_idx = i;
    }
  }
  if (best_idx < 0 || best_cos <= 0.0) {
    return std::nullopt;
  }

  const Eigen::Vector3d world_pt = plates[best_idx].head<3>();
  const Eigen::Vector3d cam_pt =
    cc->transform(world_pt, solver::CoordinateFrame::WORLD, solver::CoordinateFrame::CAMERA);
  if (!cam_pt.allFinite() || cam_pt.z() <= 0.2) {
    return std::nullopt;
  }
  // 无畸变针孔视场门控：杜绝强负 k3 镜头（如 6mm/8mm）对视场外 40°–50° 目标发生径向畸变翻折假投影
  const cv::Mat & K = solver.getCameraMatrix();
  if (K.rows == 3 && K.cols == 3 && K.type() == CV_64F) {
    const double u_pinhole = K.at<double>(0, 0) * (cam_pt.x() / cam_pt.z()) + K.at<double>(0, 2);
    const double v_pinhole = K.at<double>(1, 1) * (cam_pt.y() / cam_pt.z()) + K.at<double>(1, 2);
    if (!std::isfinite(u_pinhole) || !std::isfinite(v_pinhole) ||
        u_pinhole < -160.0 || u_pinhole > static_cast<double>(img_cols) + 160.0 ||
        v_pinhole < -160.0 || v_pinhole > static_cast<double>(img_rows) + 160.0) {
      return std::nullopt;
    }
  }

  const auto pts = yaw_opt->reproject_armor_out(world_pt, plates[best_idx][3], armor_type, target_name);
  if (pts.size() != 4) {
    return std::nullopt;
  }
  const cv::Point2f center = (pts[0] + pts[1] + pts[2] + pts[3]) * 0.25f;
  if (!std::isfinite(center.x) || !std::isfinite(center.y)) {
    return std::nullopt;
  }
  if (center.x < -160.0f || center.x > static_cast<float>(img_cols) + 160.0f ||
      center.y < -160.0f || center.y > static_cast<float>(img_rows) + 160.0f) {
    return std::nullopt;
  }
  return center;
}

class Tracker
{
public:
  Tracker(const app_config::TrackerConfig & config, solver::Solver & solver);

  std::string state() const;
  armor_auto_aim::Color enemy_color() const { return enemy_color_; }

  // // 获取最近1秒的识别率 (0.0 ~ 1.0)
  // double detection_rate() const;

  std::list<TargetVariant> track(
    std::list<Armors> & armors,
    std::chrono::steady_clock::time_point t,
    bool use_enemy_color = true,
    const Eigen::Vector3d & self_vel = Eigen::Vector3d::Zero());

private:
  solver::Solver & solver_;
  armor_auto_aim::Color enemy_color_;

  // 跟踪状态机参数
  int min_detect_count_;
  int max_temp_lost_count_;
  int outpost_max_temp_lost_count_;
  int normal_temp_lost_count_;
  // 前哨站特化参数
  int outpost_min_detect_count_;
  int outpost_detect_fail_tolerance_;

  // 单板观测模式参数
  int single_plate_threshold_;
  double omega_threshold_;
  bool single_plate_debug_;

  // uv 像素观测参数（注入给 Target；默认关闭）
  bool use_uv_observation_ = false;
  double uv_pixel_std_ = 6.0;
  double radius_min_ = 0.10;
  double radius_max_ = 0.40;
  bool uv_jacobian_analytic_ = true;

  // 双模型 / 单板切换参数，构造新 Target 时整体注入。
  app_config::TrackerConfig config_;
  void apply_target_config(predict::Target & target) const;

  // 双缓冲目标槽（cur_ 主槽 + standby_ 预热备槽，借鉴 awakening cur/pre 平滑换目标）
  struct TrackSlot
  {
    std::string state{"lost"};
    std::string pre_state{"lost"};
    TargetVariant target{};
    bool is_tracking_outpost{false};
    int detect_count{0};
    int temp_lost_count{0};
    int detect_fail_count{0};
    int mislabel_fallback_count{0};  // 连续单帧数字误判容错计数器（防永久跨车劫持）

    void reset_to_lost()
    {
      state = "lost";
      pre_state = "lost";
      is_tracking_outpost = false;
      detect_count = 0;
      temp_lost_count = 0;
      detect_fail_count = 0;
      mislabel_fallback_count = 0;
    }
  };

  using SolvedRecord = std::pair<solver::Armor_pose, solver::PnPResult>;

  TrackSlot cur_;
  TrackSlot standby_;
  std::chrono::steady_clock::time_point last_timestamp_;

  // // 识别率统计 (滑动窗口)
  // std::deque<bool> detection_history_;
  // static constexpr int DETECTION_WINDOW_SIZE = 120;  // 约1秒 (假设30fps)

  // 内部方法
  // 每帧把 uv 观测上下文注入指定槽位的普通 Target（重投影能力 + 开关/噪声/clamp 参数）。
  void inject_uv_context(TrackSlot & slot);
  void state_machine(TrackSlot & slot, bool found, const char * slot_tag);
  bool check_slot_health(TrackSlot & slot, const char * slot_tag) const;
  bool set_target(
    TrackSlot & slot,
    std::list<Armors> & armors,
    std::chrono::steady_clock::time_point t,
    bool read_only = false,
    const TrackSlot * exclude_slot = nullptr,
    std::optional<SolvedRecord> * out_last_solved = nullptr,
    bool disallow_outpost = false);
  bool update_target(
    TrackSlot & slot,
    std::list<Armors> & armors,
    std::chrono::steady_clock::time_point t,
    const Eigen::Vector3d & self_vel = Eigen::Vector3d::Zero(),
    bool allow_mislabel_fallback = true,
    bool read_only = false,
    std::optional<SolvedRecord> * out_last_solved = nullptr);
};

}  // namespace tracker

#endif // TRACKER_HPP
