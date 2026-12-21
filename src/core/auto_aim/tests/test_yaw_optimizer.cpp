#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Geometry>

#include "app_config/app_config.hpp"
#include "math_tools.hpp"
#include "solver_node.hpp"

namespace
{
constexpr double kDeg2Rad = M_PI / 180.0;
constexpr double kRad2Deg = 180.0 / M_PI;

void check(bool ok, const std::string & message)
{
  if (!ok) throw std::runtime_error(message);
}

void check_angle_near(double actual, double expected, double tol_deg, const std::string & label)
{
  const double err_deg = std::abs(utils::limit_rad(actual - expected)) * kRad2Deg;
  if (!std::isfinite(actual) || err_deg > tol_deg) {
    std::ostringstream oss;
    oss << label << ": expected=" << expected * kRad2Deg << " deg, actual=" << actual * kRad2Deg
        << " deg, err=" << err_deg << " deg > tol=" << tol_deg << " deg";
    throw std::runtime_error(oss.str());
  }
}

app_config::SolverConfig make_solver_config(
  const std::vector<double> & t_cam2gimbal = {0.0, 0.0, 0.0})
{
  app_config::SolverConfig cfg;
  // 广角针孔相机（便于覆盖大离轴角测试），零畸变
  cfg.camera_intri.focal_length = {900.0, 900.0};
  cfg.camera_intri.principal_point = {720.0, 540.0};
  cfg.camera_intri.disto_param = {0.0, 0.0, 0.0, 0.0, 0.0};

  // 标准外参：相机 Z 前 / X 右 / Y 下 -> 云台 X 前 / Y 左 / Z 上
  cfg.coord_converter.rotation_matrix_camera_to_gimbal = {
    0.0, 0.0, 1.0,
   -1.0, 0.0, 0.0,
    0.0, -1.0, 0.0};
  cfg.coord_converter.rotation_matrix_gimbal_to_imu = {
    1.0, 0.0, 0.0,
    0.0, 1.0, 0.0,
    0.0, 0.0, 1.0};
  cfg.coord_converter.t_camera_to_gimbal = t_cam2gimbal;
  return cfg;
}

Eigen::Quaterniond quat_from_ypr(double yaw, double pitch = 0.0, double roll = 0.0)
{
  return Eigen::Quaterniond(utils::rotation_matrix_zyx(yaw, pitch, roll));
}

void test_pnp_prior_flip_recovery()
{
  solver::Solver solver(make_solver_config());
  solver.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
  auto * yopt = solver.getYawOptimizer();
  auto * cc = solver.getCoordConverter();

  const Eigen::Vector3d world_pos(4.0, 0.0, 0.1);
  for (double true_yaw_deg : {55.3, -55.3, 68.7, -68.7}) {
    const double true_yaw = true_yaw_deg * kDeg2Rad;
    const auto corners = yopt->reproject_armor_out(
      world_pos, true_yaw, armor_auto_aim::ArmorType::small, armor_auto_aim::ArmorName::three);

    // 分别注入镜像翻转（-true_yaw，与真值相差 >110°）和背面翻转（+180°）的坏 PnP 先验
    for (double bad_prior_yaw : {-true_yaw, utils::limit_rad(true_yaw + M_PI)}) {
      const Eigen::Matrix3d bad_R = utils::rotation_matrix_zyx(bad_prior_yaw, 15.0 * kDeg2Rad, 0.0);
      const Eigen::Matrix3d opt_R = yopt->optimize_yaw(
        world_pos, bad_R, armor_auto_aim::ArmorType::small,
        armor_auto_aim::ArmorName::three, corners, *cc);
      const double opt_yaw = utils::eulers_zyx(opt_R)[0];
      check_angle_near(opt_yaw, true_yaw, 0.1, "pnp_prior_flip_recovery");
      check_angle_near(yopt->getLastOptimizedYaw(), true_yaw, 0.1, "last_optimized_yaw");
      check(yopt->getLastOptimizationError() < 0.05, "reprojection error should be near zero");
    }
  }
}

void test_off_axis_los_symmetry()
{
  // 使用真实非零相机平移外参，验证以相机光心->装甲板视线（而非云台 yaw）为中心
  solver::Solver solver(make_solver_config({0.16, 0.05, 0.02}));
  solver.updateIMU(Eigen::Quaterniond::Identity(), 0.0);  // gimbal_yaw = 0
  auto * yopt = solver.getYawOptimizer();
  auto * cc = solver.getCoordConverter();

  const Eigen::Vector3d cam_world = cc->transform(
    Eigen::Vector3d::Zero(), solver::CoordinateFrame::CAMERA, solver::CoordinateFrame::WORLD);

  // 离轴 +25° 与 -25° 处，装甲板相对视线再偏 ±60.4° -> 世界 yaw 为 ±85.4°（超出云台 ±80° 窗口）
  for (double sign : {1.0, -1.0}) {
    const double los_yaw = sign * 25.0 * kDeg2Rad;
    const double dist = 4.0;
    const Eigen::Vector3d world_pos =
      cam_world + Eigen::Vector3d(dist * std::cos(los_yaw), dist * std::sin(los_yaw), 0.0);
    const double true_yaw = utils::limit_rad(los_yaw + sign * 60.4 * kDeg2Rad);
    const auto corners = yopt->reproject_armor_out(
      world_pos, true_yaw, armor_auto_aim::ArmorType::small, armor_auto_aim::ArmorName::three);

    const Eigen::Matrix3d bad_R = utils::rotation_matrix_zyx(0.0, 15.0 * kDeg2Rad, 0.0);
    const Eigen::Matrix3d opt_R = yopt->optimize_yaw(
      world_pos, bad_R, armor_auto_aim::ArmorType::small,
      armor_auto_aim::ArmorName::three, corners, *cc);
    const double opt_yaw = utils::eulers_zyx(opt_R)[0];
    check_angle_near(opt_yaw, true_yaw, 0.1, "off_axis_los_symmetry");
  }
}

void test_pi_wrap_boundary()
{
  solver::Solver solver(make_solver_config());
  const double gimbal_yaw = 178.0 * kDeg2Rad;
  solver.updateIMU(quat_from_ypr(gimbal_yaw), 0.0);
  auto * yopt = solver.getYawOptimizer();
  auto * cc = solver.getCoordConverter();

  const Eigen::Vector3d world_pos(
    4.0 * std::cos(gimbal_yaw), 4.0 * std::sin(gimbal_yaw), 0.0);

  for (double true_yaw_deg : {179.6, -179.4, -135.7, 130.3}) {
    const double true_yaw = utils::limit_rad(true_yaw_deg * kDeg2Rad);
    const auto corners = yopt->reproject_armor_out(
      world_pos, true_yaw, armor_auto_aim::ArmorType::small, armor_auto_aim::ArmorName::three);

    const Eigen::Matrix3d opt_R = yopt->optimize_yaw(
      world_pos, Eigen::Matrix3d::Identity(), armor_auto_aim::ArmorType::small,
      armor_auto_aim::ArmorName::three, corners, *cc);
    const double opt_yaw = utils::eulers_zyx(opt_R)[0];
    check_angle_near(opt_yaw, true_yaw, 0.1, "pi_wrap_boundary");
    check(
      yopt->getLastOptimizedYaw() > -M_PI - 1e-12 && yopt->getLastOptimizedYaw() <= M_PI + 1e-12,
      "last_optimized_yaw must be wrapped to (-pi, pi]");
  }
}

void test_oblique_75_deg_and_outpost()
{
  solver::Solver solver(make_solver_config());
  solver.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
  auto * yopt = solver.getYawOptimizer();
  auto * cc = solver.getCoordConverter();

  // 4 m / 6 m、±75.3° 大斜视：80° 半宽确保 75.3° 落在网格内部并触发三点抛物线细化
  for (double dist : {4.0, 6.0}) {
    const Eigen::Vector3d world_pos(dist, 0.0, 0.0);
    for (double yaw_deg : {75.3, -75.3}) {
      const double true_yaw = yaw_deg * kDeg2Rad;
      const auto corners = yopt->reproject_armor_out(
        world_pos, true_yaw, armor_auto_aim::ArmorType::small, armor_auto_aim::ArmorName::three);
      const Eigen::Matrix3d opt_R = yopt->optimize_yaw(
        world_pos, Eigen::Matrix3d::Identity(), armor_auto_aim::ArmorType::small,
        armor_auto_aim::ArmorName::three, corners, *cc);
      check_angle_near(utils::eulers_zyx(opt_R)[0], true_yaw, 0.15, "oblique_75_deg");
    }
  }

  // 前哨站（pitch = -15°）与英雄大装甲板（pitch = +15°）
  {
    const Eigen::Vector3d world_pos(5.0, 0.5, 0.3);
    const double true_yaw = 42.6 * kDeg2Rad;
    const auto corners = yopt->reproject_armor_out(
      world_pos, true_yaw, armor_auto_aim::ArmorType::small, armor_auto_aim::ArmorName::outpost);
    const Eigen::Matrix3d opt_R = yopt->optimize_yaw(
      world_pos, Eigen::Matrix3d::Identity(), armor_auto_aim::ArmorType::small,
      armor_auto_aim::ArmorName::outpost, corners, *cc);
    const Eigen::Vector3d eulers = utils::eulers_zyx(opt_R);
    check_angle_near(eulers[0], true_yaw, 0.1, "outpost_yaw");
    check_angle_near(eulers[1], -15.0 * kDeg2Rad, 1e-6, "outpost_pitch");
  }
  {
    const Eigen::Vector3d world_pos(4.5, -0.4, 0.0);
    const double true_yaw = -58.4 * kDeg2Rad;
    const auto corners = yopt->reproject_armor_out(
      world_pos, true_yaw, armor_auto_aim::ArmorType::big, armor_auto_aim::ArmorName::one);
    const Eigen::Matrix3d opt_R = yopt->optimize_yaw(
      world_pos, Eigen::Matrix3d::Identity(), armor_auto_aim::ArmorType::big,
      armor_auto_aim::ArmorName::one, corners, *cc);
    const Eigen::Vector3d eulers = utils::eulers_zyx(opt_R);
    check_angle_near(eulers[0], true_yaw, 0.1, "hero_big_yaw");
    check_angle_near(eulers[1], 15.0 * kDeg2Rad, 1e-6, "hero_big_pitch");
  }
}

void test_overhead_degenerate_fallback()
{
  solver::Solver solver(make_solver_config());
  const double gimbal_yaw = 0.6;
  // 云台仰角 -90°（pitch 向上），装甲板正位于相机正上方，水平视线分量退化为 0
  solver.updateIMU(quat_from_ypr(gimbal_yaw, -89.0 * kDeg2Rad, 0.0), 0.0);
  auto * yopt = solver.getYawOptimizer();
  auto * cc = solver.getCoordConverter();

  const Eigen::Vector3d world_pos(0.0, 0.0, 2.5);
  const double true_yaw = gimbal_yaw + 18.4 * kDeg2Rad;
  const auto corners = yopt->reproject_armor_out(
    world_pos, true_yaw, armor_auto_aim::ArmorType::small, armor_auto_aim::ArmorName::three);

  const Eigen::Matrix3d opt_R = yopt->optimize_yaw(
    world_pos, Eigen::Matrix3d::Identity(), armor_auto_aim::ArmorType::small,
    armor_auto_aim::ArmorName::three, corners, *cc);
  check(opt_R.allFinite(), "overhead fallback must return finite rotation");
  check_angle_near(utils::eulers_zyx(opt_R)[0], true_yaw, 0.2, "overhead_degenerate_fallback");
}

void test_end_to_end_process_armor_oblique_noise(const app_config::AppConfig & config)
{
  solver::Solver solver(config.solver);
  solver.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
  auto * yopt = solver.getYawOptimizer();

  // 模拟 6 m 斜视 + 1 px 角点噪声（该工况下平面 IPPE 常发生 yaw 镜像翻转）
  const std::vector<cv::Point2f> noise_patterns[] = {
    {{0.8f, -0.7f}, {-0.9f, 0.6f}, {0.7f, 0.8f}, {-0.6f, -0.9f}},
    {{-0.9f, 0.8f}, {0.8f, -0.7f}, {-0.7f, -0.8f}, {0.9f, 0.6f}},
    {{0.5f, 0.9f}, {-0.5f, -0.9f}, {-0.8f, 0.5f}, {0.8f, -0.5f}},
  };

  for (double dist : {4.0, 6.0}) {
    const Eigen::Vector3d world_pos(dist, 0.0, 0.15);
    for (double yaw_deg : {-65.0, -50.0, 50.0, 65.0}) {
      const double true_yaw = yaw_deg * kDeg2Rad;
      const auto ideal = yopt->reproject_armor_out(
        world_pos, true_yaw, armor_auto_aim::ArmorType::small, armor_auto_aim::ArmorName::three);
      for (const auto & noise : noise_patterns) {
        armor_auto_aim::Armor armor;
        armor.name = armor_auto_aim::ArmorName::three;
        armor.type = armor_auto_aim::ArmorType::small;
        armor.points.resize(4);
        for (size_t i = 0; i < 4; ++i) armor.points[i] = ideal[i] + noise[i];

        const auto pose = solver.processArmor(armor, 0.0);
        check(solver.getLastPnPResult().success, "PnP should succeed on oblique noisy corners");
        // 即使 6 m + 1 px 噪声有一定角度抖动，也绝不能发生 ~100° 镜像翻转
        check_angle_near(
          pose.world_orientation.yaw, true_yaw, 12.0, "end_to_end_process_armor_oblique_noise");
      }
    }
  }
}

void test_distorted_fast_yaw_and_pnp_front_facing()
{
  // 覆盖 6 mm（k3=-1.52）与 8 mm（k3=-2.92 + 切向 p1/p2）两套实车级强畸变内参，含画幅边缘离轴工况
  struct LensCase {
    std::vector<double> focal;
    std::vector<double> pp;
    std::vector<double> dist;
    std::vector<Eigen::Vector3d> positions;
  };
  const LensCase cases[] = {
    {
      {1200.0, 1200.0},
      {720.0, 540.0},
      {-0.148, 0.787, 0.0012, -0.0008, -1.522},
      {Eigen::Vector3d(3.5, 1.35, 0.45), Eigen::Vector3d(5.0, -1.6, -0.3)},
    },
    {
      {1800.0, 1800.0},
      {640.0, 512.0},
      {-0.120, 0.650, -0.0015, 0.0011, -2.920},
      {Eigen::Vector3d(4.0, 1.15, 0.35), Eigen::Vector3d(5.5, -1.3, -0.2)},
    },
  };

  for (const auto & lc : cases) {
    auto cfg = make_solver_config({0.06, 0.0, 0.04});
    cfg.camera_intri.focal_length = lc.focal;
    cfg.camera_intri.principal_point = lc.pp;
    cfg.camera_intri.disto_param = lc.dist;

    solver::Solver solver(cfg);
    solver.updateIMU(quat_from_ypr(0.15, -0.05, 0.0), 0.0);
    auto * yopt = solver.getYawOptimizer();
    auto * cc = solver.getCoordConverter();

    for (const Eigen::Vector3d & world_pos : lc.positions) {
      const double los = std::atan2(world_pos.y(), world_pos.x());
      for (double rel_deg : {-48.4, 0.0, 52.7}) {
        const double true_yaw = utils::limit_rad(los + rel_deg * kDeg2Rad);
        const auto corners = yopt->reproject_armor_out(
          world_pos, true_yaw, armor_auto_aim::ArmorType::small, armor_auto_aim::ArmorName::three);

        // 1) 验证加速后的 optimize_yaw 在强畸变（含切向与负 k3）画幅边缘下仍精确恢复亚度级真值
        const Eigen::Matrix3d bad_R =
          utils::rotation_matrix_zyx(utils::limit_rad(true_yaw + M_PI), 15.0 * kDeg2Rad, 0.0);
        const Eigen::Matrix3d opt_R = yopt->optimize_yaw(
          world_pos, bad_R, armor_auto_aim::ArmorType::small, armor_auto_aim::ArmorName::three, corners, *cc);
        const double out_yaw = utils::eulers_zyx(opt_R)[0];
        check_angle_near(out_yaw, true_yaw, 0.25, "distorted_fast_optimize_yaw");

        // 2) 验证 solvePnPGeneric(IPPE) 始终选出相机前方且正面朝向相机的物理有效解
        armor_auto_aim::Armor armor;
        armor.name = armor_auto_aim::ArmorName::three;
        armor.type = armor_auto_aim::ArmorType::small;
        armor.points = corners;
        (void)solver.processArmor(armor, 0.0);
        const auto pnp = solver.getLastPnPResult();
        check(pnp.success, "PnP should succeed on distorted valid corners");
        check(pnp.camera_position.z() > 0.0, "PnP solution must be in front of camera");
        check(
          pnp.R_armor_to_camera.col(0).dot(pnp.camera_position) > 0.0,
          "PnP solution armor front normal (-R.col(0)) must face camera");
      }
    }
  }
}

void test_pnp_soft_tie_breaker_near_frontal_noise()
{
  // 4–6 m 近正面 + 噪声：构造对称上下/左右微扰诱导 IPPE 双正面解重投影误差接近，
  // 验证世界系软 tie-breaker 稳定选出 pitch ≈ +15° 真解而非 pitch ≈ -15° 镜像假解。
  auto cfg = make_solver_config();
  cfg.camera_intri.focal_length = {1200.0, 1200.0};
  cfg.camera_intri.principal_point = {720.0, 540.0};
  cfg.camera_intri.disto_param = {-0.148, 0.787, 0.0012, -0.0008, -1.522};

  solver::Solver solver(cfg);
  solver.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
  auto * yopt = solver.getYawOptimizer();
  auto * cc = solver.getCoordConverter();
  const auto rots = cc->getCameraToWorldRotation();
  const Eigen::Matrix3d R_c2w = rots.first * rots.second;

  solver::PnPSolver pnp_direct(cfg.camera_intri);

  // 垂直拉长/压缩 0.35 px 等微扰易使近正面 4–6 m 假解重投影误差与真解极接近甚至略小
  const std::vector<cv::Point2f> noise_cases[] = {
    {{0.0f, -0.35f}, {0.0f, -0.35f}, {0.0f, 0.35f}, {0.0f, 0.35f}},
    {{0.25f, 0.30f}, {-0.25f, 0.30f}, {-0.25f, -0.30f}, {0.25f, -0.30f}},
    {{-0.30f, -0.25f}, {0.30f, -0.25f}, {0.30f, 0.25f}, {-0.30f, 0.25f}},
  };

  int disambiguated_count = 0;
  for (double dist : {4.0, 5.0, 6.0}) {
    const Eigen::Vector3d world_pos(dist, 0.0, 0.0);
    const double true_yaw = 5.0 * kDeg2Rad;
    const auto ideal = yopt->reproject_armor_out(
      world_pos, true_yaw, armor_auto_aim::ArmorType::small, armor_auto_aim::ArmorName::three);

    // 验证零堆分配 project_armor_pinhole 与 vector 重载逐点一致
    std::array<cv::Point2f, 4> arr_pts{};
    check(
      yopt->project_armor_pinhole(
        world_pos, true_yaw, armor_auto_aim::ArmorType::small,
        armor_auto_aim::ArmorName::three, arr_pts),
      "array overload project_armor_pinhole should succeed");
    const auto vec_pts = yopt->project_armor_pinhole(
      world_pos, true_yaw, armor_auto_aim::ArmorType::small, armor_auto_aim::ArmorName::three);
    check(vec_pts.size() == 4, "vector overload project_armor_pinhole should return 4 pts");
    for (size_t i = 0; i < 4; ++i) {
      check(cv::norm(arr_pts[i] - vec_pts[i]) < 1e-6, "array & vector pinhole overloads must match");
    }

    for (const auto & noise : noise_cases) {
      std::vector<cv::Point2f> noisy(4);
      for (size_t i = 0; i < 4; ++i) noisy[i] = ideal[i] + noise[i];

      const auto res_prior = pnp_direct.solvePnP(
        noisy, armor_auto_aim::ArmorType::small, 0.0, &R_c2w, armor_auto_aim::ArmorName::three);
      check(res_prior.success, "PnP with world prior must succeed on 4-6m near-frontal noise");
      const Eigen::Matrix3d R_a2w = R_c2w * res_prior.R_armor_to_camera;
      const double pitch_deg = utils::eulers_zyx(R_a2w)[1] * kRad2Deg;
      // 真解 pitch 应在 +15° 附近（> 0°），绝不能翻到 -15° 镜像假解
      check(
        pitch_deg > 0.0 && pitch_deg < 35.0,
        "world soft tie-breaker should pick positive +15deg pitch branch, got " +
          std::to_string(pitch_deg) + " deg");
      ++disambiguated_count;

      // 同步验证 Solver::processArmor 缓存 undistorted_corners 与透传 corner_source
      armor_auto_aim::Armor armor;
      armor.name = armor_auto_aim::ArmorName::three;
      armor.type = armor_auto_aim::ArmorType::small;
      armor.points = noisy;
      armor.corner_source = armor_auto_aim::CornerSource::TraditionalSubpixel;
      const auto pose = solver.processArmor(armor, 0.0);
      check(pose.undistorted_corners.size() == 4, "Armor_pose must cache 4 undistorted_corners");
      check(
        pose.corner_source == armor_auto_aim::CornerSource::TraditionalSubpixel,
        "Armor_pose must forward corner_source");
      const auto expected_undist = yopt->undistort_corners(noisy);
      for (size_t i = 0; i < 4; ++i) {
        check(
          cv::norm(pose.undistorted_corners[i] - expected_undist[i]) < 1e-5,
          "cached undistorted_corners must match YawOptimizer::undistort_corners");
      }
    }
  }
  check(disambiguated_count == 9, "expected 9 near-frontal cases checked");
}

void test_pnp_soft_tie_breaker_20deg_slope_no_false_reject()
{
  // 目标位于 20° 斜坡（上坡 pitch=+35°、横坡 roll=±20°、下坡 pitch=-5°），
  // 验证软先验绝不做硬丢解（不误杀），上坡与横坡精确选中真解，下坡亦保持高位置精度与正面解。
  auto cfg = make_solver_config();
  solver::Solver solver(cfg);
  solver.updateIMU(Eigen::Quaterniond::Identity(), 0.0);
  auto * yopt = solver.getYawOptimizer();
  auto * cc = solver.getCoordConverter();
  const auto rots = cc->getCameraToWorldRotation();
  const Eigen::Matrix3d R_c2w = rots.first * rots.second;
  solver::PnPSolver pnp_direct(cfg.camera_intri);

  const Eigen::Vector3d world_pos(3.5, 0.3, 0.2);

  // 1) +20° 上坡（pitch = +35°, roll = 0°）与 ±20° 横坡（pitch = +15°, roll = ±20°）
  struct SlopeCase {
    double yaw_deg;
    double pitch_deg;
    double roll_deg;
    const char * label;
  };
  const SlopeCase slope_cases[] = {
    {18.0, 35.0, 0.0, "20deg_up_slope"},
    {18.0, 15.0, 20.0, "20deg_roll_pos_slope"},
    {-22.0, 15.0, -20.0, "20deg_roll_neg_slope"},
  };

  for (const auto & sc : slope_cases) {
    const double true_yaw = sc.yaw_deg * kDeg2Rad;
    const double true_pitch = sc.pitch_deg * kDeg2Rad;
    const double true_roll = sc.roll_deg * kDeg2Rad;
    const Eigen::Matrix3d R_true = utils::rotation_matrix_zyx(true_yaw, true_pitch, true_roll);

    for (auto type : {armor_auto_aim::ArmorType::small, armor_auto_aim::ArmorType::big}) {
      const auto corners = yopt->reproject_armor(world_pos, R_true, type);
      const auto res = pnp_direct.solvePnP(
        corners, type, 0.0, &R_c2w, armor_auto_aim::ArmorName::three);
      check(res.success, std::string(sc.label) + ": must not be falsely rejected");
      check(res.R_armor_to_camera.col(0).dot(res.camera_position) > 0.0, "must remain front-facing");
      const Eigen::Vector3d rec_pos = cc->transform(
        res.camera_position / 1000.0, solver::CoordinateFrame::CAMERA, solver::CoordinateFrame::WORLD);
      check((rec_pos - world_pos).norm() < 0.05, std::string(sc.label) + ": position error < 5 cm");
      const Eigen::Vector3d ypr = utils::eulers_zyx(R_c2w * res.R_armor_to_camera);
      check_angle_near(ypr[0], true_yaw, 3.0, std::string(sc.label) + "_yaw");
      check_angle_near(ypr[1], true_pitch, 3.0, std::string(sc.label) + "_pitch");
      check_angle_near(ypr[2], true_roll, 3.0, std::string(sc.label) + "_roll");
    }
  }

  // 2) -20° 下坡（pitch = -5°）：虽偏离常规 +15° 达 20°，软先验绝不硬丢解，3D 位置与正面性完全保持
  {
    const Eigen::Matrix3d R_down = utils::rotation_matrix_zyx(18.0 * kDeg2Rad, -5.0 * kDeg2Rad, 0.0);
    for (auto type : {armor_auto_aim::ArmorType::small, armor_auto_aim::ArmorType::big}) {
      const auto corners = yopt->reproject_armor(world_pos, R_down, type);
      const auto res = pnp_direct.solvePnP(
        corners, type, 0.0, &R_c2w, armor_auto_aim::ArmorName::three);
      check(res.success, "20deg_down_slope: must not be falsely rejected");
      check(res.R_armor_to_camera.col(0).dot(res.camera_position) > 0.0, "must remain front-facing");
      const Eigen::Vector3d rec_pos = cc->transform(
        res.camera_position / 1000.0, solver::CoordinateFrame::CAMERA, solver::CoordinateFrame::WORLD);
      check((rec_pos - world_pos).norm() < 0.05, "20deg_down_slope: position error < 5 cm");
    }
  }
}

void test_pnp_soft_tie_breaker_high_low_40deg()
{
  // ±40° 高打低 / 低打高：云台大俯仰时，装甲板在世界系下仍保持标准 +15° 倾角、roll = 0°，
  // 验证世界系软 tie-breaker 依赖 R_camera_to_world 正确还原真解而非受云台倾角干扰。
  auto cfg = make_solver_config();
  cfg.camera_intri.focal_length = {1200.0, 1200.0};
  cfg.camera_intri.principal_point = {720.0, 540.0};

  solver::PnPSolver pnp_direct(cfg.camera_intri);
  const std::vector<cv::Point2f> noise = {
    {0.25f, -0.30f}, {-0.25f, -0.30f}, {-0.25f, 0.30f}, {0.25f, 0.30f}};

  for (double gimbal_pitch_deg : {-40.0, 40.0}) {
    solver::Solver solver(cfg);
    const double gp = gimbal_pitch_deg * kDeg2Rad;
    solver.updateIMU(quat_from_ypr(0.0, gp, 0.0), 0.0);
    auto * yopt = solver.getYawOptimizer();
    auto * cc = solver.getCoordConverter();
    const auto rots = cc->getCameraToWorldRotation();
    const Eigen::Matrix3d R_c2w = rots.first * rots.second;

    // 让目标沿当前云台光轴方向位于 4.5 m 处（云台 pitch>0 向下看 -> z<0；pitch<0 向上看 -> z>0）
    const Eigen::Vector3d cam_axis_world = R_c2w * Eigen::Vector3d(0.0, 0.0, 1.0);
    const Eigen::Vector3d world_pos = 4.5 * cam_axis_world;
    const double true_yaw = 10.0 * kDeg2Rad;
    const auto ideal = yopt->reproject_armor_out(
      world_pos, true_yaw, armor_auto_aim::ArmorType::small, armor_auto_aim::ArmorName::three);
    check(ideal.size() == 4, "high/low 40 deg target must project inside front of camera");

    std::vector<cv::Point2f> noisy(4);
    for (size_t i = 0; i < 4; ++i) noisy[i] = ideal[i] + noise[i];

    const auto res = pnp_direct.solvePnP(
      noisy, armor_auto_aim::ArmorType::small, 0.0, &R_c2w, armor_auto_aim::ArmorName::three);
    check(res.success, "PnP must succeed at +/-40 deg gimbal pitch");
    const Eigen::Matrix3d R_a2w = R_c2w * res.R_armor_to_camera;
    const Eigen::Vector3d ypr = utils::eulers_zyx(R_a2w);
    check_angle_near(ypr[1], 15.0 * kDeg2Rad, 15.0, "high_low_40deg_world_pitch");
    check(std::abs(ypr[2]) * kRad2Deg < 15.0, "high_low_40deg world roll should stay near zero");
  }
}

void test_pnp_no_imu_bypass_and_coord_converter_init()
{
  auto cfg = make_solver_config();
  solver::Solver solver(cfg);
  auto * cc = solver.getCoordConverter();
  auto * yopt = solver.getYawOptimizer();

  // 1) 未调用 updateIMU 前 isInitialized() 必须为 false
  check(!cc->isInitialized(), "CoordConverter must not be initialized before updateIMU");
  check(!solver.isInitialized(), "Solver must not be initialized before updateIMU");

  // 2) 非法四元数（零范数、NaN）不得置 isInitialized_ = true
  solver.updateIMU(Eigen::Quaterniond(0.0, 0.0, 0.0, 0.0), 0.0);
  check(!cc->isInitialized(), "zero quaternion must not initialize CoordConverter");
  solver.updateIMU(
    Eigen::Quaterniond(std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0, 0.0), 0.0);
  check(!cc->isInitialized(), "NaN quaternion must not initialize CoordConverter");

  // 3) 无 IMU 旁路兼容：未初始化 IMU 时 processArmor 与旧 3 参 solvePnP 均可正常解算
  const Eigen::Vector3d world_pos(3.5, 0.0, 0.0);
  const auto corners = yopt->reproject_armor_out(
    world_pos, 20.0 * kDeg2Rad, armor_auto_aim::ArmorType::small, armor_auto_aim::ArmorName::three);
  armor_auto_aim::Armor armor;
  armor.name = armor_auto_aim::ArmorName::three;
  armor.type = armor_auto_aim::ArmorType::small;
  armor.points = corners;
  const auto pose = solver.processArmor(armor, 0.0);
  check(solver.getLastPnPResult().success, "no-IMU bypass processArmor must succeed");
  check((pose.world_position - world_pos).norm() < 0.05, "no-IMU bypass position should match");

  solver::PnPSolver pnp_legacy(cfg.camera_intri);
  const auto legacy_res = pnp_legacy.solvePnP(corners, armor_auto_aim::ArmorType::small, 0.0);
  check(legacy_res.success, "legacy 3-arg solvePnP signature must remain compatible");

  // 4) updateIMU(yaw, pitch, t) 弧度语义：更新 R_gimbal_to_world 并置 isInitialized = true
  const double yaw_rad = 0.45;
  const double pitch_rad = -0.22;
  solver.updateIMU(yaw_rad, pitch_rad, 1.0);
  check(cc->isInitialized(), "updateIMU(yaw, pitch, t) must initialize CoordConverter");
  const Eigen::Matrix3d R_from_euler = cc->getCameraToWorldRotation().first;

  solver::Solver solver_quat(cfg);
  solver_quat.updateIMU(quat_from_ypr(yaw_rad, pitch_rad, 0.0), 1.0);
  check(solver_quat.isInitialized(), "updateIMU(quat, t) must initialize Solver");
  const Eigen::Matrix3d R_from_quat =
    solver_quat.getCoordConverter()->getCameraToWorldRotation().first;
  check(
    (R_from_euler - R_from_quat).norm() < 1e-9,
    "updateIMU(yaw_rad, pitch_rad, t) must match updateIMU(quat, t) in radians");
}

}  // namespace

int main(int argc, char ** argv)
{
  try {
    utils::logger()->set_level(spdlog::level::err);
    test_pnp_prior_flip_recovery();
    test_off_axis_los_symmetry();
    test_pi_wrap_boundary();
    test_oblique_75_deg_and_outpost();
    test_overhead_degenerate_fallback();
    test_distorted_fast_yaw_and_pnp_front_facing();
    test_pnp_soft_tie_breaker_near_frontal_noise();
    test_pnp_soft_tie_breaker_20deg_slope_no_false_reject();
    test_pnp_soft_tie_breaker_high_low_40deg();
    test_pnp_no_imu_bypass_and_coord_converter_init();
    check(argc == 2, "configuration argument required");
    test_end_to_end_process_armor_oblique_noise(app_config::AppConfig::load(argv[1]));
    std::cout << "YawOptimizer regression scenarios passed" << std::endl;
    return 0;
  } catch (const std::exception & e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
