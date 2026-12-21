#include "module/optimize_yaw.hpp"
#include <opencv2/core/eigen.hpp>
#include <rclcpp/rclcpp.hpp>
#include <cmath>
#include <limits>

#include "logger.hpp"

namespace solver {

YawOptimizer::YawOptimizer(const app_config::CameraIntriConfig & config, CoordConverter* CoordConverter_)
    : CoordConverter_(CoordConverter_),
      camera_matrix_(),
      dist_coeffs_(),
      search_range_(80.0),
      search_step_(1.0),
      last_optimization_error_(0.0),
      last_optimized_yaw_(0.0) {

    // 内参从 SolverConfig.camera_intri 注入（与 PnPSolver / CoordConverter 同一份来源）。
    const auto & focal_length = config.focal_length;
    const auto & principal_point = config.principal_point;
    if (focal_length.size() < 2 || principal_point.size() < 2) {
        throw std::runtime_error("YawOptimizer: focal_length / principal_point 字段不足 2 维");
    }
    camera_matrix_ = cv::Mat::zeros(3, 3, CV_64F);
    camera_matrix_.at<double>(0, 0) = focal_length[0];
    camera_matrix_.at<double>(1, 1) = focal_length[1];
    camera_matrix_.at<double>(0, 2) = principal_point[0];
    camera_matrix_.at<double>(1, 2) = principal_point[1];
    camera_matrix_.at<double>(2, 2) = 1.0;

    if (!config.disto_param.empty()) {
        int coeff_count = std::min(5, static_cast<int>(config.disto_param.size()));
        dist_coeffs_ = cv::Mat::zeros(1, coeff_count, CV_64F);
        for (int i = 0; i < coeff_count; i++) {
            dist_coeffs_.at<double>(0, i) = config.disto_param[i];
        }
    } else {
        dist_coeffs_ = cv::Mat::zeros(1, 5, CV_64F);
    }

    utils::logger()->info(
        "[YawOptimizer] focal_length    = [{:.3f}, {:.3f}]",
        focal_length[0], focal_length[1]);
    utils::logger()->info(
        "[YawOptimizer] principal_point = [{:.3f}, {:.3f}]",
        principal_point[0], principal_point[1]);
    utils::logger()->info(
        "[YawOptimizer] dist_coeffs     = {}x{}",
        dist_coeffs_.rows, dist_coeffs_.cols);
    for (int i = 0; i < dist_coeffs_.cols; ++i) {
        utils::logger()->info(
            "[YawOptimizer] dist_coeffs[{}] = {:.8f}",
            i, dist_coeffs_.at<double>(0, i));
    }

    utils::logger()->info("[YawOptimizer] search_range = {:.3f} deg (HARDCODED)", search_range_);
    utils::logger()->info("[YawOptimizer] search_step  = {:.3f} deg (HARDCODED)", search_step_);
}

YawOptimizer::YawOptimizer(
    const cv::Mat& camera_matrix,
    const cv::Mat& dist_coeffs,
    CoordConverter* CoordConverter_)
    : CoordConverter_(CoordConverter_),
      camera_matrix_(camera_matrix.clone()),
      dist_coeffs_(dist_coeffs.clone()),
      search_range_(80.0),
      search_step_(1.0),
      last_optimization_error_(0.0),
      last_optimized_yaw_(0.0) {
    
    if (camera_matrix_.type() != CV_64F) {
        camera_matrix_.convertTo(camera_matrix_, CV_64F);
    }
    if (!dist_coeffs_.empty() && dist_coeffs_.type() != CV_64F) {
        dist_coeffs_.convertTo(dist_coeffs_, CV_64F);
    }
}

Eigen::Matrix3d YawOptimizer::optimize_yaw(
    const Eigen::Vector3d& world_position,
    [[maybe_unused]] const Eigen::Matrix3d& R_armor_to_world,
    ArmorType armor_type,
    ArmorName armor_name,
    const std::vector<cv::Point2f>& detected_corners,
    const CoordConverter& converter) {
    const double pitch_to_use =
        (armor_name == ArmorName::outpost) ? -15.0 * CV_PI / 180.0 : 15.0 * CV_PI / 180.0;
    const double roll_to_use = 0.0;

    // 以相机光心到装甲板中心的水平视线方位角作为搜索中心：
    // 装甲板外法向为 -R.col(0)，正对相机时世界 yaw == atan2(dy, dx)。
    // 相比以单帧 PnP 朝向为中心，可避免 IPPE 平面镜像翻转导致真值落出搜索窗；
    // 相比以云台 yaw 为中心，离轴目标在大 FOV 边缘仍保持正面可见域对称覆盖。
    const Eigen::Vector3d cam_world = converter.transform(
        Eigen::Vector3d::Zero(), CoordinateFrame::CAMERA, CoordinateFrame::WORLD);
    const Eigen::Vector3d cam_to_armor = world_position - cam_world;
    double search_center_yaw = 0.0;
    if (cam_to_armor.head<2>().squaredNorm() > 1e-12) {
        search_center_yaw = std::atan2(cam_to_armor.y(), cam_to_armor.x());
    } else {
        search_center_yaw = utils::limit_rad(converter.getCurrentAngles().yaw);
    }

    const double search_step_deg = (search_step_ > 1e-6) ? search_step_ : 1.0;
    const double search_range_deg = std::max(0.0, search_range_);
    const double search_step_rad = search_step_deg * M_PI / 180.0;
    const int half_steps = static_cast<int>(std::floor(search_range_deg / search_step_deg + 1e-9));
    const int total_samples = 2 * half_steps + 1;

    // 循环外预计算常量：消除 161 步循环内重复坐标变换、Rodrigues、畸变 projectPoints 与堆分配。
    // 将 4 个检测角点一次性去畸变到理想针孔像素系，循环内直接用纯 Eigen 针孔投影求平均像素 L2 误差。
    const Eigen::Vector3d t_cam_mm =
        converter.transform(world_position, CoordinateFrame::WORLD, CoordinateFrame::CAMERA) * 1000.0;
    const Eigen::Matrix3d R_w2c =
        converter.transformRotation(Eigen::Matrix3d::Identity(), CoordinateFrame::WORLD, CoordinateFrame::CAMERA);
    const double fx = camera_matrix_.at<double>(0, 0);
    const double fy = camera_matrix_.at<double>(1, 1);
    const double cx = camera_matrix_.at<double>(0, 2);
    const double cy = camera_matrix_.at<double>(1, 2);

    std::vector<cv::Point2f> undistorted_corners;
    if (detected_corners.size() == 4) {
        if (!dist_coeffs_.empty() && cv::countNonZero(dist_coeffs_) != 0) {
            cv::undistortPoints(
                detected_corners, undistorted_corners, camera_matrix_, dist_coeffs_,
                cv::Mat(), camera_matrix_);
        } else {
            undistorted_corners = detected_corners;
        }
    }

    const auto& obj_pts = (armor_type == ArmorType::big) ? PW_BIG : PW_SMALL;
    Eigen::Vector3d obj_vecs[4];
    for (int i = 0; i < 4; ++i) {
        obj_vecs[i] = Eigen::Vector3d(obj_pts[i].x, obj_pts[i].y, obj_pts[i].z);
    }

    const auto fast_reproj_error = [&](double yaw) -> double {
        if (undistorted_corners.size() != 4) {
            return std::numeric_limits<double>::infinity();
        }
        const Eigen::Matrix3d R_a2c =
            R_w2c * utils::rotation_matrix_zyx(yaw, pitch_to_use, roll_to_use);
        double total_error = 0.0;
        for (int i = 0; i < 4; ++i) {
            const Eigen::Vector3d p = R_a2c * obj_vecs[i] + t_cam_mm;
            if (p.z() <= 1e-3 || !p.allFinite()) {
                return std::numeric_limits<double>::infinity();
            }
            const double u = fx * (p.x() / p.z()) + cx;
            const double v = fy * (p.y() / p.z()) + cy;
            const double dx = u - static_cast<double>(undistorted_corners[i].x);
            const double dy = v - static_cast<double>(undistorted_corners[i].y);
            total_error += std::sqrt(dx * dx + dy * dy);
        }
        return total_error * 0.25;
    };

    double best_yaw = search_center_yaw;
    double min_error = std::numeric_limits<double>::infinity();

    // 整数索引对称网格搜索：消除浮点步长累计误差，并记录采样点误差供三点抛物线插值。
    std::vector<double> sample_errors;
    sample_errors.reserve(static_cast<size_t>(total_samples));
    int best_index = -1;

    for (int k = -half_steps; k <= half_steps; ++k) {
        const double yaw = utils::limit_rad(search_center_yaw + k * search_step_rad);
        const double error = fast_reproj_error(yaw);

        sample_errors.push_back(error);

        if (error < min_error) {
            min_error = error;
            best_yaw = yaw;
            best_index = k + half_steps;
        }
    }

    // 三点抛物线插值：把网格最优点细化到亚度级，消除 1° 步长的量化吸附抖动。
    // 重投影误差在极小值附近近似抛物线 e(k)=a·k²+b·k+c，取相邻三点拟合，顶点即亚格点最优。
    // 仅当最优点落在网格内部（左右都有邻居）时插值；边界点无从拟合，保持原值。
    if (best_index > 0 && best_index + 1 < static_cast<int>(sample_errors.size())) {
        const double e_prev = sample_errors[best_index - 1];  // 低 yaw 侧邻居
        const double e_curr = sample_errors[best_index];
        const double e_next = sample_errors[best_index + 1];  // 高 yaw 侧邻居

        const double denom = e_prev - 2.0 * e_curr + e_next;
        // denom > 0 才是开口向上的抛物线（真极小）；接近 0 说明局部平坦，跳过避免除零放大误差。
        if (std::isfinite(denom) && denom > 1e-12) {
            const double delta = 0.5 * (e_prev - e_next) / denom;  // 单位：格，理论落在 (-0.5, 0.5)
            if (delta > -0.5 && delta < 0.5) {                     // 数值兜底：不外推超过半格
                const double refined_yaw = utils::limit_rad(best_yaw + delta * search_step_rad);
                const double refined_error = fast_reproj_error(refined_yaw);
                // 只有插值点确实不劣于网格最优才采纳，保证结果不劣于原网格解。
                if (refined_error <= min_error) {
                    best_yaw = refined_yaw;
                    min_error = refined_error;
                }
            }
        }
    }

    last_optimization_error_ = min_error;
    last_optimized_yaw_ = utils::limit_rad(best_yaw);  // 最优yaw（含亚度级插值修正）

    return utils::rotation_matrix_zyx(last_optimized_yaw_, pitch_to_use, roll_to_use);
}

void YawOptimizer::extractWorldEulerAngles(const Eigen::Matrix3d& R, 
                                           double& yaw, double& pitch, double& roll) const {
    Eigen::Vector3d angles = utils::eulers_zyx(R);
    
    yaw = angles[0];       // 对应真实yaw
    pitch = angles[1];        // 对应真实pitch
    roll = angles[2];      // 对应真实roll

    // utils::logger()->debug(
    //     "提取得到的角度yaw:{:.2f}, pitch:{:.2f},  roll:{:.2f}",
    //     yaw,
    //     pitch,
    //     roll
    // );
    
}

std::vector<cv::Point2f> YawOptimizer::reproject_armor(
    const Eigen::Vector3d & xyz_in_world, const Eigen::Matrix3d& R , ArmorType type) const
{


    // clang-format off
    Eigen::Matrix3d R_armor_to_world = R;
    Eigen::Matrix3d R_armor_to_camera = CoordConverter_->transformRotation(
        R_armor_to_world,
        CoordinateFrame::WORLD,
        CoordinateFrame::CAMERA
    );

    // utils::logger()->debug("计算的装甲板到相机的旋转矩阵是");
    // for (int i = 0; i < 3; ++i) {
    //     // 使用 Eigen 的括号运算符来访问矩阵元素
    //     utils::logger()->debug("  [{:.3f}, {:.3f}, {:.3f}]", 
    //         R_armor_to_camera(i,0), R_armor_to_camera(i,1), R_armor_to_camera(i,2));
    // }

    // clang-format on
    Eigen::Vector3d t_armor_to_camera = CoordConverter_->transform(
        xyz_in_world,
        solver::CoordinateFrame::WORLD,
        solver::CoordinateFrame::CAMERA
    );
    // get R_armor2camera t_armor_to_camera

    // utils::logger()->debug(
    //     "解算得到的世界坐标系下目标的位置为x:{:.2f}, y:{:.2f}, z:{:.2f}",
    //     t_armor_to_camera[0],
    //     t_armor_to_camera[1],
    //     t_armor_to_camera[2]
    // );


    // get rvec tvec
    cv::Vec3d rvec;
    cv::Mat R_armor_to_camera_cv;
    cv::eigen2cv(R_armor_to_camera, R_armor_to_camera_cv);
    cv::Rodrigues(R_armor_to_camera_cv, rvec);
    cv::Vec3d tvec(
        t_armor_to_camera[0] * 1000.0,
        t_armor_to_camera[1] * 1000.0,
        t_armor_to_camera[2] * 1000.0
    );

    // reproject
    std::vector<cv::Point2f> image_points;
    
    // utils::logger()->debug("旋转向量 rvec: [{:.6f}, {:.6f}, {:.6f}]", 
    //                   rvec[0], rvec[1], rvec[2]);
    // utils::logger()->debug("平移向量 tvec: [{:.6f}, {:.6f}, {:.6f}]", 
    //                     tvec[0], tvec[1], tvec[2]);

    // 需要确保 PW_BIG 和 PW_SMALL 已定义
    const auto & object_points = (type == ArmorType::big) ? PW_BIG : PW_SMALL;

    
    // 修正变量名：dist_coeffs_ 而不是 distort_coeffs_
    cv::projectPoints(object_points, rvec, tvec, camera_matrix_, dist_coeffs_, image_points);
    return image_points;
}


std::vector<cv::Point2f> YawOptimizer::undistort_corners(
    const std::vector<cv::Point2f> & corners) const
{
    if (corners.empty() || camera_matrix_.empty()) {
        return corners;
    }
    if (dist_coeffs_.empty() || cv::countNonZero(dist_coeffs_) == 0) {
        return corners;
    }
    std::vector<cv::Point2f> out;
    cv::undistortPoints(corners, out, camera_matrix_, dist_coeffs_, cv::Mat(), camera_matrix_);
    return out;
}

bool YawOptimizer::project_armor_pinhole(
    const Eigen::Vector3d & xyz_in_world, double yaw, ArmorType type, ArmorName name,
    std::array<cv::Point2f, 4> & out) const
{
    if (CoordConverter_ == nullptr || camera_matrix_.empty() || !xyz_in_world.allFinite() || !std::isfinite(yaw)) {
        return false;
    }
    const double pitch_to_use =
        (name == ArmorName::outpost) ? -15.0 * CV_PI / 180.0 : 15.0 * CV_PI / 180.0;
    const Eigen::Matrix3d R_a2w = utils::rotation_matrix_zyx(yaw, pitch_to_use, 0.0);
    const Eigen::Matrix3d R_a2c = CoordConverter_->transformRotation(
        R_a2w, CoordinateFrame::WORLD, CoordinateFrame::CAMERA);
    const Eigen::Vector3d t_cam_mm = CoordConverter_->transform(
        xyz_in_world, CoordinateFrame::WORLD, CoordinateFrame::CAMERA) * 1000.0;
    if (!R_a2c.allFinite() || !t_cam_mm.allFinite()) {
        return false;
    }

    const double fx = camera_matrix_.at<double>(0, 0);
    const double fy = camera_matrix_.at<double>(1, 1);
    const double cx = camera_matrix_.at<double>(0, 2);
    const double cy = camera_matrix_.at<double>(1, 2);
    const auto & object_points = (type == ArmorType::big) ? PW_BIG : PW_SMALL;

    for (int i = 0; i < 4; ++i) {
        const Eigen::Vector3d obj(object_points[i].x, object_points[i].y, object_points[i].z);
        const Eigen::Vector3d p = R_a2c * obj + t_cam_mm;
        if (p.z() <= 1e-3 || !p.allFinite()) {
            return false;
        }
        out[static_cast<std::size_t>(i)] = cv::Point2f(
            static_cast<float>(fx * (p.x() / p.z()) + cx),
            static_cast<float>(fy * (p.y() / p.z()) + cy));
    }
    return true;
}

std::vector<cv::Point2f> YawOptimizer::project_armor_pinhole(
    const Eigen::Vector3d & xyz_in_world, double yaw, ArmorType type, ArmorName name) const
{
    std::array<cv::Point2f, 4> pts{};
    if (!project_armor_pinhole(xyz_in_world, yaw, type, name, pts)) {
        return {};
    }
    return std::vector<cv::Point2f>(pts.begin(), pts.end());
}

Eigen::Matrix<double, 2, 3> YawOptimizer::pixel_jacobian(const Eigen::Vector3d & world_point) const
{
  const double fx = camera_matrix_.at<double>(0, 0);
  const double fy = camera_matrix_.at<double>(1, 1);

  // 世界点 -> 相机系（OpenCV 轴：X 右 Y 下 Z 前，与 reproject_armor 的 projectPoints 同源）。
  const Eigen::Vector3d p_cam = CoordConverter_->transform(
    world_point, CoordinateFrame::WORLD, CoordinateFrame::CAMERA);
  const double z = p_cam.z();
  if (z < 1e-3) return Eigen::Matrix<double, 2, 3>::Zero();  // 深度过小：交由调用方跳过

  // 针孔投影雅可比 ∂像素/∂相机点 (2×3)
  Eigen::Matrix<double, 2, 3> jac_pixel_cam;
  jac_pixel_cam << fx / z, 0.0, -fx * p_cam.x() / (z * z),
                   0.0, fy / z, -fy * p_cam.y() / (z * z);

  // world→camera 旋转 (3×3)：transformRotation(I, WORLD, CAMERA) = R_world_to_camera
  const Eigen::Matrix3d R_world_to_cam = CoordConverter_->transformRotation(
    Eigen::Matrix3d::Identity(), CoordinateFrame::WORLD, CoordinateFrame::CAMERA);

  return jac_pixel_cam * R_world_to_cam;
}

double YawOptimizer::ReprojectionError(
    const Eigen::Vector3d& world_position,
    const Eigen::Matrix3d& R_armor_to_world,
    ArmorType armor_type,
    const std::vector<cv::Point2f>& detected_corners) const {

    // utils::logger()->debug("构建的装甲板到相机的旋转矩阵是");
    // for (int i = 0; i < 3; ++i) {
    //     // 使用 Eigen 的括号运算符来访问矩阵元素
    //     utils::logger()->debug("  [{:.3f}, {:.3f}, {:.3f}]", 
    //         R_armor_to_world(i,0), R_armor_to_world(i,1), R_armor_to_world(i,2));
    // }
    
    std::vector<cv::Point2f> image_points = reproject_armor(world_position, R_armor_to_world, armor_type); 

    // utils::logger()->debug(
    //     "图像点的数据是：[({:.2f}, {:.2f}), ({:.2f}, {:.2f}), ({:.2f}, {:.2f}), ({:.2f}, {:.2f})]",
    //     image_points[0].x, image_points[0].y,
    //     image_points[1].x, image_points[1].y,
    //     image_points[2].x, image_points[2].y,
    //     image_points[3].x, image_points[3].y
    // );
    
    double total_error = 0.0;
    for (size_t i = 0; i < 4; i++) {
        double dx = image_points[i].x - detected_corners[i].x;
        double dy = image_points[i].y - detected_corners[i].y;
        double error = std::sqrt(dx * dx + dy * dy);
        total_error += error;
    }
    
    return total_error / 4.0;
}

std::vector<cv::Point2f> YawOptimizer::reproject_armor_out(
    const Eigen::Vector3d & xyz_in_world, double yaw , ArmorType type, ArmorName name) const
{
    if (CoordConverter_ == nullptr || !xyz_in_world.allFinite() || !std::isfinite(yaw)) {
        return {};
    }

    auto pitch_to_use = (name == ArmorName::outpost) ? -15.0 * CV_PI / 180.0 : 15.0 * CV_PI / 180.0;
    double roll_to_use = 0.0;

    Eigen::Matrix3d R_armor_to_world = utils::rotation_matrix_zyx(yaw, pitch_to_use, roll_to_use); // 构建旋转矩阵
    // clang-format off
    Eigen::Matrix3d R_armor_to_camera = CoordConverter_->transformRotation(
        R_armor_to_world,
        CoordinateFrame::WORLD,
        CoordinateFrame::CAMERA
    );

    // utils::logger()->debug("计算的装甲板到相机的旋转矩阵是");

    // clang-format on
    Eigen::Vector3d t_armor_to_camera = CoordConverter_->transform(
        xyz_in_world,
        solver::CoordinateFrame::WORLD,
        solver::CoordinateFrame::CAMERA
    );
    if (!R_armor_to_camera.allFinite() || !t_armor_to_camera.allFinite() ||
        t_armor_to_camera.z() <= 1e-3) {
        return {};
    }
    // get R_armor2camera t_armor_to_camera

    // get rvec tvec
    cv::Vec3d rvec;
    cv::Mat R_armor_to_camera_cv;
    cv::eigen2cv(R_armor_to_camera, R_armor_to_camera_cv);
    cv::Rodrigues(R_armor_to_camera_cv, rvec);
    cv::Vec3d tvec(
        t_armor_to_camera[0] * 1000.0,
        t_armor_to_camera[1] * 1000.0,
        t_armor_to_camera[2] * 1000.0
    );

    // reproject
    std::vector<cv::Point2f> image_points;


    // 需要确保 PW_BIG 和 PW_SMALL 已定义
    const auto & object_points = (type == ArmorType::big) ? PW_BIG : PW_SMALL;

    
    cv::projectPoints(object_points, rvec, tvec, camera_matrix_, dist_coeffs_, image_points);
    return image_points;
}


} // namespace solver
