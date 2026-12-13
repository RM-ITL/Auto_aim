#ifndef AUTO_AIM__DETECTOR_HPP
#define AUTO_AIM__DETECTOR_HPP

#include <list>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#include "app_config/app_config.hpp"
#include "armor.hpp"
#include "classifier.hpp"

namespace armor_auto_aim
{

class Traditional_Detector
{
public:
  Traditional_Detector(
    const app_config::DetectorTraditionalConfig & config,
    const app_config::ClassifierConfig & classifier_config,
    bool debug = true);

  std::list<Armor> detect(const cv::Mat & bgr_img, int frame_count = -1);

  bool detect(Armor & armor, const cv::Mat & bgr_img);

  // 公开的可视化接口，与神经网络检测器接口兼容
  void visualize_results(
    cv::Mat & canvas,
    const std::vector<Visualization> & armors,
    const cv::Point & center_point,
    int frame_index) const;

  friend class YOLOV8;

private:
  Classifier classifier_;

  double threshold_;
  double max_angle_error_;
  double min_lightbar_ratio_, max_lightbar_ratio_;
  double min_lightbar_length_;
  double min_armor_ratio_, max_armor_ratio_;
  double max_side_ratio_;
  double min_confidence_;
  double max_rectangular_error_;
  bool enable_pca_subpixel_{false};

  bool debug_;
  std::string save_path_;

  // 利用去背景灰度加权二阶中心矩主轴与双线性插值精修灯条上下端点（返回 true 表示两端点均成功精修）
  bool lightbar_points_corrector(Lightbar & lightbar, const cv::Mat & gray_img) const;

  bool check_geometry(const Lightbar & lightbar) const;
  bool check_geometry(const Armor & armor) const;
  bool check_name(const Armor & armor) const;
  bool check_type(const Armor & armor) const;

  Color get_color(const cv::Mat & bgr_img, const std::vector<cv::Point> & contour) const;
  cv::Mat get_pattern(const cv::Mat & bgr_img, const Armor & armor) const;
  ArmorType get_type(const Armor & armor);
  cv::Point2f get_center_norm(const cv::Mat & bgr_img, const cv::Point2f & center) const;

  void save(const Armor & armor) const;
  void show_result(
    const cv::Mat & binary_img, const cv::Mat & bgr_img, const std::list<Lightbar> & lightbars,
    const std::list<Armor> & armors, int frame_count) const;
};

}  // namespace armor_auto_aim

#endif  // AUTO_AIM__DETECTOR_HPP