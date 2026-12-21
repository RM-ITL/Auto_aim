#include "module/pnp_solver.hpp"
#include <opencv2/core/eigen.hpp>
#include <rclcpp/rclcpp.hpp>
#include <algorithm>
#include <cmath>
#include <limits>

#include "logger.hpp"

namespace solver {

PnPSolver::PnPSolver(const app_config::CameraIntriConfig & config) {
    camera_matrix_ = cv::Mat();
    dist_coeffs_ = cv::Mat();

    // 内参来自 SolverConfig.camera_intri（已在 AppConfig::load 时处理过 ptr_wrapper.data fallback）。
    const auto & focal_length = config.focal_length;
    const auto & principal_point = config.principal_point;

    if (focal_length.size() < 2 || principal_point.size() < 2) {
        throw std::runtime_error("PnPSolver: focal_length / principal_point 字段不足 2 维");
    }

    camera_matrix_ = cv::Mat::zeros(3, 3, CV_64F);
    camera_matrix_.at<double>(0, 0) = focal_length[0];
    camera_matrix_.at<double>(1, 1) = focal_length[1];
    camera_matrix_.at<double>(0, 2) = principal_point[0];
    camera_matrix_.at<double>(1, 2) = principal_point[1];
    camera_matrix_.at<double>(2, 2) = 1.0;
    camera_matrix_.convertTo(camera_matrix_f_, CV_32F);

    // disto_param: 与原 if (camera_params["disto_param"]) 守卫等价：
    // SubConfig 字段在缺字段时是 empty vector；empty 时填 5 个 0。
    if (!config.disto_param.empty()) {
        int coeff_count = std::min(5, static_cast<int>(config.disto_param.size()));
        dist_coeffs_ = cv::Mat::zeros(1, coeff_count, CV_64F);
        for (int i = 0; i < coeff_count; i++) {
            dist_coeffs_.at<double>(0, i) = config.disto_param[i];
        }
    } else {
        dist_coeffs_ = cv::Mat::zeros(1, 5, CV_64F);
    }

    RCLCPP_INFO(rclcpp::get_logger("PnPSolver"),
               "相机参数加载成功 - 焦距:[%.1f, %.1f]",
               focal_length[0], focal_length[1]);
    utils::logger()->info(
        "[PnPSolver] focal_length    = [{:.3f}, {:.3f}]",
        focal_length[0], focal_length[1]);
    utils::logger()->info(
        "[PnPSolver] principal_point = [{:.3f}, {:.3f}]",
        principal_point[0], principal_point[1]);
    utils::logger()->info(
        "[PnPSolver] dist_coeffs     = {}x{}",
        dist_coeffs_.rows, dist_coeffs_.cols);
    for (int i = 0; i < dist_coeffs_.cols; ++i) {
        utils::logger()->info(
            "[PnPSolver] dist_coeffs[{}] = {:.8f}",
            i, dist_coeffs_.at<double>(0, i));
    }
}

PnPSolver::PnPSolver() {
    camera_matrix_ = cv::Mat();
    dist_coeffs_ = cv::Mat();
}

void PnPSolver::setCameraMatrix(const cv::Mat& camera_matrix) {
    camera_matrix_ = camera_matrix.clone();
    
    if (camera_matrix_.type() != CV_64F) {
        camera_matrix_.convertTo(camera_matrix_, CV_64F);
    }
    camera_matrix_.convertTo(camera_matrix_f_, CV_32F);
}

void PnPSolver::setDistortionCoeffs(const cv::Mat& dist_coeffs) {
    dist_coeffs_ = dist_coeffs.clone();
    
    if (dist_coeffs_.type() != CV_64F) {
        dist_coeffs_.convertTo(dist_coeffs_, CV_64F);
    }
}

solver::PnPResult PnPSolver::solvePnP(
    const std::vector<cv::Point2f>& corners,
    ArmorType armor_type,
    double timestamp,
    const Eigen::Matrix3d* R_camera_to_world,
    armor_auto_aim::ArmorName armor_name) {
    solver::PnPResult result;
    result.success = false;
    
    try {
        if (corners.size() != 4 || camera_matrix_.empty()) {
            return result;
        }
        
        // 去畸变
        std::vector<cv::Point2f> undistorted_corners = undistortPoints(corners);
        
        // 选择世界坐标点
        const auto& world_points_float = (armor_type == ArmorType::big) ? PW_BIG : PW_SMALL;

        // 使用 solvePnPGeneric(IPPE) + CV_64F 内参枚举多解，并按“相机前方 + 装甲板正面朝向相机”消歧：
        // PW_SMALL/PW_BIG 外法向为 -R.col(0)，正面朝向相机等价于 (-R.col(0))·(-t) = R.col(0)·t > 0。
        // 当存在 2 个误差接近的同侧正面解且调用方提供了有效世界系旋转 R_camera_to_world 时，
        // 引入世界系 pitch/roll 物理先验作软 tie-breaker（绝不做硬丢解，保留 best_any_idx 兜底）。
        std::vector<cv::Mat> rvecs;
        std::vector<cv::Mat> tvecs;
        const int num_solutions = cv::solvePnPGeneric(
            world_points_float,
            undistorted_corners,
            camera_matrix_,
            cv::Mat(),
            rvecs,
            tvecs,
            false,
            cv::SOLVEPNP_IPPE
        );

        const int count = std::min({
            num_solutions,
            static_cast<int>(rvecs.size()),
            static_cast<int>(tvecs.size())
        });
        if (count <= 0) {
            return result;
        }

        int best_any_idx = -1;
        double best_any_err = std::numeric_limits<double>::infinity();
        std::vector<int> front_indices;
        front_indices.reserve(static_cast<size_t>(count));
        std::vector<Eigen::Vector3d> cand_positions(static_cast<size_t>(count));
        std::vector<Eigen::Matrix3d> cand_rotations(static_cast<size_t>(count));
        std::vector<double> cand_errors(static_cast<size_t>(count), std::numeric_limits<double>::infinity());

        for (int i = 0; i < count; ++i) {
            cv::Mat rvec_d, tvec_d;
            if (rvecs[i].type() != CV_64F) rvecs[i].convertTo(rvec_d, CV_64F);
            else rvec_d = rvecs[i];
            if (tvecs[i].type() != CV_64F) tvecs[i].convertTo(tvec_d, CV_64F);
            else tvec_d = tvecs[i];

            Eigen::Vector3d t_cam;
            cv::cv2eigen(tvec_d, t_cam);
            cv::Mat rmat;
            cv::Rodrigues(rvec_d, rmat);
            Eigen::Matrix3d R_a2c;
            cv::cv2eigen(rmat, R_a2c);
            if (!t_cam.allFinite() || !R_a2c.allFinite()) {
                continue;
            }

            const double reproj_err = calculateReprojectionError(
                world_points_float, undistorted_corners, R_a2c, t_cam);
            if (!std::isfinite(reproj_err)) {
                continue;
            }

            cand_positions[i] = t_cam;
            cand_rotations[i] = R_a2c;
            cand_errors[i] = reproj_err;

            if (t_cam.z() > 0.0 && reproj_err < best_any_err) {
                best_any_err = reproj_err;
                best_any_idx = i;
            }
            if (t_cam.z() > 0.0 && R_a2c.col(0).dot(t_cam) > 0.0) {
                front_indices.push_back(i);
            }
        }

        int chosen_idx = best_any_idx;
        if (front_indices.size() == 1) {
            chosen_idx = front_indices[0];
        } else if (front_indices.size() >= 2) {
            std::sort(front_indices.begin(), front_indices.end(), [&](int a, int b) {
                return cand_errors[a] < cand_errors[b];
            });
            const int i0 = front_indices[0];
            const int i1 = front_indices[1];
            const double e0 = cand_errors[i0];
            const double e1 = cand_errors[i1];
            chosen_idx = i0;

            if (
                R_camera_to_world != nullptr && R_camera_to_world->allFinite() &&
                e1 <= 1.8 * std::max(e0, 0.25) && (e1 - e0) <= 1.5) {
                constexpr double kDeg2Rad = M_PI / 180.0;
                const double expected_pitch =
                    (armor_name == armor_auto_aim::ArmorName::outpost)
                        ? (-15.0 * kDeg2Rad)
                        : (15.0 * kDeg2Rad);
                const bool is_large_infantry =
                    (armor_type == ArmorType::big &&
                     (armor_name == armor_auto_aim::ArmorName::three ||
                      armor_name == armor_auto_aim::ArmorName::four ||
                      armor_name == armor_auto_aim::ArmorName::five));
                const double sigma_p = is_large_infantry ? (30.0 * kDeg2Rad) : (15.0 * kDeg2Rad);
                const double sigma_r = 12.0 * kDeg2Rad;

                auto eval_score = [&](int idx) -> double {
                    const double e = cand_errors[idx];
                    const Eigen::Matrix3d R_a2w = (*R_camera_to_world) * cand_rotations[idx];
                    const Eigen::Vector3d ypr = utils::eulers_zyx(R_a2w);
                    const double dp = std::abs(utils::limit_rad(ypr[1] - expected_pitch));
                    const double dr = std::abs(utils::limit_rad(ypr[2]));
                    const double prior = std::min(
                        (dp / sigma_p) * (dp / sigma_p) + (dr / sigma_r) * (dr / sigma_r),
                        9.0);
                    return (e / 1.0) * (e / 1.0) + 0.25 * prior;
                };

                const double score0 = eval_score(i0);
                const double score1 = eval_score(i1);
                if (std::isfinite(score1) && (!std::isfinite(score0) || score1 < score0)) {
                    chosen_idx = i1;
                }
            }
        }
        if (chosen_idx < 0) {
            return result;
        }

        result.camera_position = cand_positions[chosen_idx];
        result.R_armor_to_camera = cand_rotations[chosen_idx];
        const double chosen_reproj_err = cand_errors[chosen_idx];

        // 计算球坐标
        double distance = result.camera_position.norm();
        if (distance > 0) {
            Eigen::Vector3d ypd = utils::xyz2ypd(result.camera_position);
            result.camera_spherical.yaw = ypd[0];
            result.camera_spherical.pitch = ypd[1];
            result.camera_spherical.distance = ypd[2];
            result.camera_spherical.timestamp = timestamp;
        }
        
        result.reprojection_error = chosen_reproj_err;
        
        // utils::logger()->debug(
        //     "重投影误差是:{:.2f}",
        //     result.reprojection_error
        // );
        
        result.success = validatePnPResult(result);
        
    } catch (const std::exception& e) {
        RCLCPP_ERROR(rclcpp::get_logger("PnPSolver"), 
                    "PnP求解异常: %s", e.what());
    }
    
    return result;
}

std::vector<cv::Point2f> PnPSolver::undistortPoints(const std::vector<cv::Point2f>& distorted_points) {
    std::vector<cv::Point2f> undistorted_points;
    
    if (dist_coeffs_.empty() || cv::countNonZero(dist_coeffs_) == 0) {
        return distorted_points;
    }
    
    cv::undistortPoints(distorted_points, undistorted_points,
                        camera_matrix_, dist_coeffs_,
                        cv::Mat(), camera_matrix_);
    
    return undistorted_points;
}

double PnPSolver::calculateReprojectionError(
    const std::vector<cv::Point3f>& world_points,
    const std::vector<cv::Point2f>& image_points,
    const Eigen::Matrix3d& R_a2c,
    const Eigen::Vector3d& t_cam) const {
    if (world_points.size() != image_points.size() || image_points.empty() || camera_matrix_.empty()) {
        return std::numeric_limits<double>::infinity();
    }
    const double fx = camera_matrix_.at<double>(0, 0);
    const double fy = camera_matrix_.at<double>(1, 1);
    const double cx = camera_matrix_.at<double>(0, 2);
    const double cy = camera_matrix_.at<double>(1, 2);

    double total_error = 0.0;
    for (size_t i = 0; i < image_points.size(); ++i) {
        const Eigen::Vector3d obj(world_points[i].x, world_points[i].y, world_points[i].z);
        const Eigen::Vector3d p = R_a2c * obj + t_cam;
        if (!p.allFinite() || p.z() <= 1e-3) {
            return std::numeric_limits<double>::infinity();
        }
        const double u = fx * (p.x() / p.z()) + cx;
        const double v = fy * (p.y() / p.z()) + cy;
        const double dx = u - static_cast<double>(image_points[i].x);
        const double dy = v - static_cast<double>(image_points[i].y);
        total_error += std::sqrt(dx * dx + dy * dy);
    }

    return total_error / static_cast<double>(image_points.size());
}

bool PnPSolver::validatePnPResult(const solver::PnPResult& result) const {
    if (result.camera_spherical.distance < min_distance_ || 
        result.camera_spherical.distance > max_distance_) {
        return false;
    }
    
    if (result.reprojection_error > max_reprojection_error_) {
        return false;
    }
    
    if (!std::isfinite(result.camera_position.x()) || 
        !std::isfinite(result.camera_position.y()) || 
        !std::isfinite(result.camera_position.z()) ||
        result.camera_position.z() <= 0.0) {
        return false;
    }
    
    double det = result.R_armor_to_camera.determinant();
    if (std::abs(det - 1.0) > 0.01) {
        return false;
    }
    
    return true;
}


} // namespace solver
