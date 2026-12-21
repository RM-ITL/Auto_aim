#ifndef TEST_NODE__CALIBRATION_COMMON_HPP_
#define TEST_NODE__CALIBRATION_COMMON_HPP_

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <opencv2/opencv.hpp>
#include <yaml-cpp/yaml.h>

#include "logger.hpp"
#include "math_tools.hpp"

namespace calibration
{

struct PatternConfig
{
  // 棋盘格“内角点”数 (列, 行) 与单格边长(mm)。
  // 注意是内角点而非方格：9x12 个方格 → 8x11 个内角点。约定 "列 x 行" = cv::Size(width, height)。
  cv::Size pattern_size{8, 11};
  double square_size_mm{15.0};
};

struct SamplePaths
{
  int index{0};
  std::string image_path;
  std::string quaternion_path;
};

struct CalibrationSample
{
  int index{0};
  cv::Mat image;
  Eigen::Quaterniond q{Eigen::Quaterniond::Identity()};
};

inline std::vector<cv::Point3f> chessboard_corners_3d(const PatternConfig & config)
{
  std::vector<cv::Point3f> corners;
  corners.reserve(static_cast<size_t>(config.pattern_size.width * config.pattern_size.height));

  // 与 findChessboardCorners 的返回顺序一致：行优先（外层 row、内层 col）。
  for (int row = 0; row < config.pattern_size.height; ++row) {
    for (int col = 0; col < config.pattern_size.width; ++col) {
      corners.emplace_back(
        static_cast<float>(col * config.square_size_mm),
        static_cast<float>(row * config.square_size_mm),
        0.0f);
    }
  }

  return corners;
}

inline std::vector<SamplePaths> enumerate_samples(const std::string & input_folder)
{
  std::vector<SamplePaths> samples;
  for (int index = 1;; ++index) {
    SamplePaths sample;
    sample.index = index;
    sample.image_path = input_folder + "/" + std::to_string(index) + ".jpg";
    sample.quaternion_path = input_folder + "/" + std::to_string(index) + ".txt";

    cv::Mat image = cv::imread(sample.image_path);
    if (image.empty()) {
      break;
    }
    samples.push_back(sample);
  }
  return samples;
}

inline Eigen::Quaterniond read_quaternion_wxyz(const std::string & quaternion_path)
{
  std::ifstream quaternion_file(quaternion_path);
  if (!quaternion_file.is_open()) {
    throw std::runtime_error("无法打开四元数文件: " + quaternion_path);
  }

  double w = 0.0, x = 0.0, y = 0.0, z = 0.0;
  quaternion_file >> w >> x >> y >> z;
  if (quaternion_file.fail()) {
    throw std::runtime_error("四元数文件格式错误: " + quaternion_path);
  }

  Eigen::Quaterniond q(w, x, y, z);
  return q.normalized();
}

inline CalibrationSample load_sample(const SamplePaths & paths)
{
  CalibrationSample sample;
  sample.index = paths.index;
  sample.image = cv::imread(paths.image_path);
  if (sample.image.empty()) {
    throw std::runtime_error("无法读取图像: " + paths.image_path);
  }
  sample.q = read_quaternion_wxyz(paths.quaternion_path);
  return sample;
}

// 只枚举四元数（N.txt），不要求同名图像存在——用于纯姿态分析（如 gimbal/imu 外参自检与求解）。
// 从 index=1 起按序读取，遇到缺失的 N.txt 即停止。
inline std::vector<std::pair<int, Eigen::Quaterniond>> enumerate_quaternions(
  const std::string & input_folder)
{
  std::vector<std::pair<int, Eigen::Quaterniond>> samples;
  for (int index = 1;; ++index) {
    const std::string quaternion_path = input_folder + "/" + std::to_string(index) + ".txt";
    std::ifstream probe(quaternion_path);
    if (!probe.is_open()) {
      break;
    }
    probe.close();
    samples.emplace_back(index, read_quaternion_wxyz(quaternion_path));
  }
  return samples;
}

// 棋盘格内角点检测：转灰度 → findChessboardCorners 找角点 → cornerSubPix 亚像素精化。
// 角点是黑白格的鞍点，定位与透视无关，无圆点质心的透视偏差。
// refine=false 时跳过亚像素精化——仅需“检到/没检到”布尔结果的场景（采集节点的存帧闸门
// 与实时预览）用它省时；离线标定（内参/手眼）必须 refine=true 以拿到亚像素角点。
inline bool find_chessboard_corners(
  const cv::Mat & image, const PatternConfig & config, std::vector<cv::Point2f> & corners,
  bool refine = true)
{
  cv::Mat gray;
  if (image.channels() == 1) {
    gray = image;
  } else {
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
  }

  const bool found = cv::findChessboardCorners(
    gray, config.pattern_size, corners,
    cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE);
  if (!found) {
    return false;
  }

  if (refine) {
    cv::cornerSubPix(
      gray, corners, cv::Size(11, 11), cv::Size(-1, -1),
      cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 30, 1e-3));
  }
  return true;
}

inline double compute_reprojection_error(
  const std::vector<cv::Point3f> & object_points,
  const std::vector<cv::Point2f> & image_points,
  const cv::Mat & rvec,
  const cv::Mat & tvec,
  const cv::Mat & camera_matrix,
  const cv::Mat & dist_coeffs)
{
  std::vector<cv::Point2f> reprojected_points;
  cv::projectPoints(object_points, rvec, tvec, camera_matrix, dist_coeffs, reprojected_points);

  if (reprojected_points.size() != image_points.size() || image_points.empty()) {
    return std::numeric_limits<double>::infinity();
  }

  double total_error = 0.0;
  for (size_t i = 0; i < image_points.size(); ++i) {
    total_error += cv::norm(image_points[i] - reprojected_points[i]);
  }
  return total_error / static_cast<double>(image_points.size());
}

// 逐帧重投影误差（每帧角点欧氏距离均值，单位 px），复用 compute_reprojection_error。
// 用于离群帧剔除与误差分布统计。
inline std::vector<double> compute_per_view_errors(
  const std::vector<std::vector<cv::Point3f>> & object_points_list,
  const std::vector<std::vector<cv::Point2f>> & image_points_list,
  const std::vector<cv::Mat> & rvecs,
  const std::vector<cv::Mat> & tvecs,
  const cv::Mat & camera_matrix,
  const cv::Mat & dist_coeffs)
{
  std::vector<double> errors;
  errors.reserve(object_points_list.size());
  for (size_t i = 0; i < object_points_list.size(); ++i) {
    errors.push_back(
      compute_reprojection_error(
        object_points_list[i], image_points_list[i], rvecs[i], tvecs[i], camera_matrix,
        dist_coeffs));
  }
  return errors;
}

// 内参标定误差报告。rms_px 取 cv::calibrateCamera 的返回值（通用 RMS 口径）；
// 其余统计量来自逐帧均值误差。holdout_mean_px < 0 表示未启用留出验证。
struct CalibrationReport
{
  double rms_px{0.0};
  double mean_px{0.0};
  double max_view_px{0.0};
  double std_view_px{0.0};
  int used_samples{0};
  int dropped_samples{0};
  double holdout_mean_px{-1.0};
  int holdout_samples{0};
};

inline std::string format_vector(const std::vector<double> & values, int precision = 10)
{
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(precision) << "[";
  for (size_t i = 0; i < values.size(); ++i) {
    if (i != 0) {
      oss << ", ";
    }
    oss << values[i];
  }
  oss << "]";
  return oss.str();
}

inline std::vector<double> mat_to_row_major_vector(const cv::Mat & mat)
{
  cv::Mat mat64;
  mat.convertTo(mat64, CV_64F);
  std::vector<double> data;
  data.reserve(static_cast<size_t>(mat64.rows * mat64.cols));
  for (int row = 0; row < mat64.rows; ++row) {
    for (int col = 0; col < mat64.cols; ++col) {
      data.push_back(mat64.at<double>(row, col));
    }
  }
  return data;
}

inline std::vector<double> eigen_matrix_to_row_major_vector(const Eigen::Matrix3d & matrix)
{
  std::vector<double> data;
  data.reserve(9);
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      data.push_back(matrix(row, col));
    }
  }
  return data;
}

inline std::vector<double> eigen_vector_to_std(const Eigen::Vector3d & vector)
{
  return {vector(0), vector(1), vector(2)};
}

inline std::string make_camera_yaml(
  const cv::Mat & camera_matrix,
  const cv::Mat & dist_coeffs,
  const CalibrationReport & report,
  const cv::Size & image_size,
  const std::string & lens = "6mm")
{
  const auto camera_matrix_data = mat_to_row_major_vector(camera_matrix);
  const auto dist_coeffs_data = mat_to_row_major_vector(dist_coeffs.reshape(1, 1));
  const double fx = camera_matrix_data[0];
  const double fy = camera_matrix_data[4];
  const double cx = camera_matrix_data[2];
  const double cy = camera_matrix_data[5];

  std::ostringstream oss;
  oss << std::fixed << std::setprecision(10);
  oss << "# 可直接粘贴至目标 YAML 的 CalibParam.INTRI.Camera[0].value.ptr_wrapper.data.profiles 下\n";
  oss << "# rms_reprojection_error_px:  " << report.rms_px << "\n";
  oss << "# mean_reprojection_error_px: " << report.mean_px << "\n";
  oss << "# max_view_error_px:          " << report.max_view_px << "\n";
  oss << "# std_view_error_px:          " << report.std_view_px << "\n";
  oss << "# fx / fy ratio:              " << (fy > 1e-9 ? fx / fy : 0.0) << "\n";
  oss << "# samples_used: " << report.used_samples << "  (dropped " << report.dropped_samples
      << " outliers)\n";
  if (report.holdout_mean_px >= 0.0) {
    oss << "# holdout_mean_error_px: " << report.holdout_mean_px << "  (over "
        << report.holdout_samples << " held-out samples)\n";
  }
  oss << "CalibParam:\n";
  oss << "  INTRI:\n";
  oss << "    Camera:\n";
  oss << "      - key: /image_topic\n";
  oss << "        value:\n";
  oss << "          polymorphic_id: 2147483649\n";
  oss << "          polymorphic_name: pinhole_brown_t2\n";
  oss << "          ptr_wrapper:\n";
  oss << "            id: 2147483650\n";
  oss << "            data:\n";
  oss << "              img_width: " << image_size.width << "\n";
  oss << "              img_height: " << image_size.height << "\n";
  oss << "              profiles:\n";
  oss << "                " << lens << ":\n";
  oss << "                  img_width: " << image_size.width << "\n";
  oss << "                  img_height: " << image_size.height << "\n";
  oss << "                  focal_length:\n";
  oss << "                    - " << fx << "\n";
  oss << "                    - " << fy << "\n";
  oss << "                  principal_point:\n";
  oss << "                    - " << cx << "\n";
  oss << "                    - " << cy << "\n";
  oss << "                  disto_param:\n";
  for (const double d : dist_coeffs_data) {
    oss << "                    - " << d << "\n";
  }
  return oss.str();
}

inline std::string make_handeye_yaml(
  const Eigen::Matrix3d & r_camera_to_gimbal,
  const Eigen::Matrix3d & r_gimbal_to_imu,
  const Eigen::Vector3d & t_camera_to_gimbal_m,
  const std::optional<Eigen::Matrix3d> & r_board_to_world = std::nullopt,
  const std::optional<Eigen::Vector3d> & t_board_to_world_m = std::nullopt,
  const std::string & provenance = "")
{
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(10);
  oss << "Solver:\n";
  oss << "  coord_converter:\n";
  if (!provenance.empty()) {
    oss << "    # " << provenance << "\n";
  }
  oss << "    rotation_matrix_camera_to_gimbal:\n";
  oss << "      rows: 3\n";
  oss << "      cols: 3\n";
  oss << "      dt: float\n";
  oss << "      data: " << format_vector(eigen_matrix_to_row_major_vector(r_camera_to_gimbal)) << "\n";
  oss << "    rotation_matrix_gimbal_to_imu:\n";
  oss << "      rows: 3\n";
  oss << "      cols: 3\n";
  oss << "      dt: float\n";
  oss << "      data: " << format_vector(eigen_matrix_to_row_major_vector(r_gimbal_to_imu)) << "\n";
  oss << "    t_camera_to_gimbal: " << format_vector(eigen_vector_to_std(t_camera_to_gimbal_m)) << "\n";

  if (r_board_to_world.has_value() && t_board_to_world_m.has_value()) {
    oss << "# board_to_world_rotation: "
        << format_vector(eigen_matrix_to_row_major_vector(*r_board_to_world)) << "\n";
    oss << "# board_to_world_translation_m: "
        << format_vector(eigen_vector_to_std(*t_board_to_world_m)) << "\n";
  }
  return oss.str();
}

inline void log_gimbal_euler_hint(const Eigen::Matrix3d & r_gimbal_to_world)
{
  const Eigen::Vector3d ypr_deg = utils::eulers(r_gimbal_to_world, 2, 1, 0) * 57.3;
  utils::logger()->info(
    "[Calibration] gimbal yaw/pitch/roll = {:.2f} {:.2f} {:.2f} deg",
    ypr_deg[0], ypr_deg[1], ypr_deg[2]);
}

inline std::string current_utc_iso8601()
{
  const std::time_t now = std::time(nullptr);
  std::tm utc_tm{};
  gmtime_r(&now, &utc_tm);
  char buf[32]{};
  if (std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &utc_tm) == 0) {
    return "unknown";
  }
  return std::string(buf);
}

inline std::string detect_git_rev()
{
  FILE * pipe = ::popen("git rev-parse --short HEAD 2>/dev/null", "r");
  if (!pipe) {
    return "unknown";
  }
  char buf[128]{};
  std::string out;
  if (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
    out = buf;
  }
  const int rc = ::pclose(pipe);
  while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) {
    out.pop_back();
  }
  if (rc != 0 || out.empty()) {
    return "unknown";
  }
  return out;
}

inline void write_yaml_report(const std::string & report_path, const YAML::Node & report)
{
  if (report_path.empty()) {
    return;
  }
  const std::filesystem::path p(report_path);
  if (p.has_parent_path() && !p.parent_path().empty()) {
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
    if (ec) {
      throw std::runtime_error(
        "无法创建标定报告目录 '" + p.parent_path().string() + "': " + ec.message());
    }
  }
  YAML::Emitter emitter;
  emitter.SetDoublePrecision(10);
  emitter << report;
  if (!emitter.good()) {
    throw std::runtime_error("YAML 报告序列化失败: " + emitter.GetLastError());
  }
  std::ofstream ofs(p);
  if (!ofs.is_open()) {
    throw std::runtime_error("无法写入标定报告文件: " + report_path);
  }
  ofs << emitter.c_str() << "\n";
  ofs.flush();
  ofs.close();
  if (!ofs) {
    throw std::runtime_error("写入标定报告文件失败: " + report_path);
  }
  utils::logger()->info("[Calibration] 已落盘标定证据报告: {}", report_path);
}

// 兼容 --save-report <path>、-save-report <path> 与 --save-report=<path>、-save-report=<path>，
// 避免 cv::CommandLineParser 把空格分隔的 <path> 误识别为位置参数。
inline std::string extract_save_report_arg(
  int argc, char ** argv, std::vector<char *> & filtered_argv)
{
  filtered_argv.clear();
  filtered_argv.reserve(static_cast<size_t>(argc));
  if (argc > 0) {
    filtered_argv.push_back(argv[0]);
  }
  auto is_blank = [](const std::string & s) {
    return s.find_first_not_of(" \t\r\n") == std::string::npos;
  };
  std::string save_report_path;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "--save-report" || arg == "-save-report") {
      if (i + 1 >= argc) {
        throw std::invalid_argument(arg + " 缺少输出路径参数");
      }
      const std::string next(argv[++i]);
      if (is_blank(next) || next[0] == '-') {
        throw std::invalid_argument(arg + " 缺少有效输出路径参数: '" + next + "'");
      }
      save_report_path = next;
      continue;
    }
    const std::string prefix_long = "--save-report=";
    const std::string prefix_short = "-save-report=";
    if (arg.rfind(prefix_long, 0) == 0 || arg.rfind(prefix_short, 0) == 0) {
      const size_t prefix_len =
        (arg.rfind(prefix_long, 0) == 0) ? prefix_long.size() : prefix_short.size();
      save_report_path = arg.substr(prefix_len);
      if (is_blank(save_report_path)) {
        throw std::invalid_argument(arg.substr(0, prefix_len) + " 路径不能为空");
      }
      continue;
    }
    filtered_argv.push_back(argv[i]);
  }
  return save_report_path;
}

}  // namespace calibration

#endif  // TEST_NODE__CALIBRATION_COMMON_HPP_
