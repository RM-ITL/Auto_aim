#ifndef TRACKER_HPP
#define TRACKER_HPP

#include <Eigen/Dense>
#include <chrono>
#include <deque>
#include <list>
#include <string>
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

class Tracker
{
public:
  Tracker(const app_config::TrackerConfig & config, solver::Solver & solver);

  std::string state() const;

  // // 获取最近1秒的识别率 (0.0 ~ 1.0)
  // double detection_rate() const;

  std::list<TargetVariant> track(
    std::list<Armors> & armors,
    std::chrono::steady_clock::time_point t,
    bool use_enemy_color = true);

private:
  solver::Solver & solver_;
  armor_auto_aim::Color enemy_color_;

  // 跟踪状态机参数
  int min_detect_count_;
  int max_temp_lost_count_;
  int detect_count_;
  int temp_lost_count_;
  int outpost_max_temp_lost_count_;
  int normal_temp_lost_count_;
  // 前哨站特化参数
  int outpost_min_detect_count_;
  int outpost_detect_fail_tolerance_;
  int detect_fail_count_;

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

  // 每帧把 uv 观测上下文注入普通 Target（重投影能力 + 开关/噪声/clamp 参数）。
  void inject_uv_context();

  // 双模型 / 单板切换参数，构造新 Target 时整体注入。
  app_config::TrackerConfig config_;
  void apply_target_config(predict::Target & target) const;

  // 状态管理
  std::string state_;
  std::string pre_state_;

  // 目标管理 - 使用 variant 支持两种目标类型
  TargetVariant target_;
  bool is_tracking_outpost_ = false;
  std::chrono::steady_clock::time_point last_timestamp_;

  // // 识别率统计 (滑动窗口)
  // std::deque<bool> detection_history_;
  // static constexpr int DETECTION_WINDOW_SIZE = 120;  // 约1秒 (假设30fps)

  // 内部方法
  void state_machine(bool found);
  bool set_target(std::list<Armors> & armors,
                  std::chrono::steady_clock::time_point t);
  bool update_target(std::list<Armors> & armors,
                     std::chrono::steady_clock::time_point t);
};

}  // namespace tracker

#endif // TRACKER_HPP
