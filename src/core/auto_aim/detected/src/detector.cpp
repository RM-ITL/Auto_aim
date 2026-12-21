#include "detector.hpp"

#include <fmt/chrono.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <optional>

#include "draw_tools.hpp"
#include "logger.hpp"

namespace armor_auto_aim
{

namespace
{
// 双线性插值采样（要求 pt 严格落在 [0, cols-1) × [0, rows-1)）
bool sample_bilinear(const cv::Mat & gray_img, const cv::Point2f & pt, float & out_val)
{
  if (gray_img.empty() || gray_img.type() != CV_8UC1) {
    return false;
  }
  if (!std::isfinite(pt.x) || !std::isfinite(pt.y)) {
    return false;
  }
  if (pt.x < 0.0f || pt.y < 0.0f ||
      pt.x >= static_cast<float>(gray_img.cols - 1) ||
      pt.y >= static_cast<float>(gray_img.rows - 1)) {
    return false;
  }
  const int x0 = static_cast<int>(std::floor(pt.x));
  const int y0 = static_cast<int>(std::floor(pt.y));
  const float fx = pt.x - static_cast<float>(x0);
  const float fy = pt.y - static_cast<float>(y0);

  const float v00 = static_cast<float>(gray_img.at<uchar>(y0, x0));
  const float v10 = static_cast<float>(gray_img.at<uchar>(y0, x0 + 1));
  const float v01 = static_cast<float>(gray_img.at<uchar>(y0 + 1, x0));
  const float v11 = static_cast<float>(gray_img.at<uchar>(y0 + 1, x0 + 1));

  const float top = v00 * (1.0f - fx) + v10 * fx;
  const float bot = v01 * (1.0f - fx) + v11 * fx;
  out_val = top * (1.0f - fy) + bot * fy;
  return true;
}

// 校验 OpenCV 图像坐标系（x 右、y 下）下 {tl, tr, br, bl} 为正有向面积凸四边形
bool is_valid_convex_armor_quad(const std::vector<cv::Point2f> & pts, const cv::Size & img_size)
{
  if (pts.size() != 4) {
    return false;
  }
  for (const auto & p : pts) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
      return false;
    }
    if (p.x < 0.0f || p.y < 0.0f ||
        p.x > static_cast<float>(img_size.width) ||
        p.y > static_cast<float>(img_size.height)) {
      return false;
    }
  }
  for (std::size_t i = 0; i < 4; ++i) {
    const cv::Point2f e1 = pts[(i + 1) % 4] - pts[i];
    const cv::Point2f e2 = pts[(i + 2) % 4] - pts[(i + 1) % 4];
    const float cross = e1.x * e2.y - e1.y * e2.x;
    if (!(cross > 1e-3f)) {
      return false;
    }
  }
  return true;
}

// 两灯条主轴夹角差（弧度，[0, pi/2]）
float lightbar_angle_diff_rad(const Lightbar & a, const Lightbar & b)
{
  cv::Point2f va = a.bottom - a.top;
  cv::Point2f vb = b.bottom - b.top;
  const float na = static_cast<float>(cv::norm(va));
  const float nb = static_cast<float>(cv::norm(vb));
  if (na < 1e-4f || nb < 1e-4f) {
    return static_cast<float>(CV_PI / 2.0);
  }
  va /= na;
  vb /= nb;
  const float cos_val = std::clamp(std::abs(va.dot(vb)), 0.0f, 1.0f);
  return std::acos(cos_val);
}
}  // namespace

Traditional_Detector::Traditional_Detector(
  const app_config::DetectorTraditionalConfig & config,
  const app_config::ClassifierConfig & classifier_config,
  bool debug)
: classifier_(classifier_config), debug_(debug)
{
  threshold_ = config.threshold;
  max_angle_error_ = config.max_angle_error / 57.3;  // degree to rad
  min_lightbar_ratio_ = config.min_lightbar_ratio;
  max_lightbar_ratio_ = config.max_lightbar_ratio;
  min_lightbar_length_ = config.min_lightbar_length;
  min_armor_ratio_ = config.min_armor_ratio;
  max_armor_ratio_ = config.max_armor_ratio;
  max_side_ratio_ = config.max_side_ratio;
  min_confidence_ = classifier_config.min_confidence;
  max_rectangular_error_ = config.max_rectangular_error / 57.3;  // degree to rad
  enable_pca_subpixel_ = config.enable_pca_subpixel;

  utils::logger()->info("[Traditional_Detector] threshold             = {:.3f}", threshold_);
  utils::logger()->info(
    "[Traditional_Detector] max_angle_error       = {:.3f} deg ({:.6f} rad)",
    max_angle_error_ * 57.3, max_angle_error_);
  utils::logger()->info(
    "[Traditional_Detector] min_lightbar_ratio    = {:.3f}", min_lightbar_ratio_);
  utils::logger()->info(
    "[Traditional_Detector] max_lightbar_ratio    = {:.3f}", max_lightbar_ratio_);
  utils::logger()->info(
    "[Traditional_Detector] min_lightbar_length   = {:.3f}", min_lightbar_length_);
  utils::logger()->info(
    "[Traditional_Detector] min_armor_ratio       = {:.3f}", min_armor_ratio_);
  utils::logger()->info(
    "[Traditional_Detector] max_armor_ratio       = {:.3f}", max_armor_ratio_);
  utils::logger()->info(
    "[Traditional_Detector] max_side_ratio        = {:.3f}", max_side_ratio_);
  utils::logger()->info(
    "[Traditional_Detector] classifier_min_confidence = {:.3f}", min_confidence_);
  utils::logger()->info(
    "[Traditional_Detector] max_rectangular_error = {:.3f} deg ({:.6f} rad)",
    max_rectangular_error_ * 57.3, max_rectangular_error_);
  utils::logger()->info(
    "[Traditional_Detector] enable_pca_subpixel   = {}", enable_pca_subpixel_);

  save_path_ = "save/cv";
}

std::list<Armor> Traditional_Detector::detect(const cv::Mat & bgr_img, int frame_count)
{
  // 彩色图转灰度图
  cv::Mat gray_img;
  cv::cvtColor(bgr_img, gray_img, cv::COLOR_BGR2GRAY);

  // 进行二值化，采用固定阈值
  cv::Mat binary_img;
  // cv::threshold(gray_img, binary_img, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU); // 采用OTSU阈值
  cv::threshold(gray_img, binary_img, threshold_, 255, cv::THRESH_BINARY);   // 常规阈值

  // 获取轮廓点
  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(binary_img, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);

  // 获取灯条
  std::size_t lightbar_id = 0;
  std::list<Lightbar> lightbars;
  for (const auto & contour : contours) {
    auto rotated_rect = cv::minAreaRect(contour);
    auto lightbar = Lightbar(rotated_rect, lightbar_id);

    if (!check_geometry(lightbar)) continue;

    lightbar.color = get_color(bgr_img, contour);   // 这里进行判断颜色可以改进
    lightbars.emplace_back(lightbar);
    lightbar_id += 1;
  }

  // 将灯条从左到右排序
  lightbars.sort([](const Lightbar & a, const Lightbar & b) { return a.center.x < b.center.x; });

  // 获取装甲板
  std::list<Armor> armors;
  for (auto left = lightbars.begin(); left != lightbars.end(); left++) {
    for (auto right = std::next(left); right != lightbars.end(); right++) {
      if (left->color != right->color) continue;

      auto armor = Armor(*left, *right);
      if (!check_geometry(armor)) continue;

      armor.pattern = get_pattern(bgr_img, armor);
      classifier_.classify(armor);
      if (!check_name(armor)) continue;

      armor.type = get_type(armor);
      if (!check_type(armor)) continue;   // 这里可以改进，根据图案进行判断

      armor.center_norm = get_center_norm(bgr_img, armor.center);
      armors.emplace_back(armor);
    }
  }

  // 检查装甲板是否存在共用灯条的情况
  for (auto armor1 = armors.begin(); armor1 != armors.end(); armor1++) {
    for (auto armor2 = std::next(armor1); armor2 != armors.end(); armor2++) {
      if (
        armor1->left.id != armor2->left.id && armor1->left.id != armor2->right.id &&
        armor1->right.id != armor2->left.id && armor1->right.id != armor2->right.id) {
        continue;
      }

      // 装甲板重叠, 保留roi小的
      if (armor1->left.id == armor2->left.id || armor1->right.id == armor2->right.id) {
        auto area1 = armor1->pattern.cols * armor1->pattern.rows;
        auto area2 = armor2->pattern.cols * armor2->pattern.rows;
        if (area1 < area2)
          armor2->duplicated = true;
        else
          armor1->duplicated = true;
      }

      // 装甲板相连，保留置信度大的
      if (armor1->left.id == armor2->right.id || armor1->right.id == armor2->left.id) {
        if (armor1->confidence < armor2->confidence)
          armor1->duplicated = true;
        else
          armor2->duplicated = true;
      }
    }
  }

  armors.remove_if([&](const Armor & a) { return a.duplicated; });

  if (debug_) show_result(binary_img, bgr_img, lightbars, armors, frame_count);

  return armors;
}

bool Traditional_Detector::detect(Armor & armor, const cv::Mat & bgr_img)
{
  if (bgr_img.empty() || armor.points.size() != 4) {
    return false;
  }

  // 取得 YOLO 原始四个角点（tl, tr, br, bl）
  const auto tl = armor.points[0];
  const auto tr = armor.points[1];
  const auto br = armor.points[2];
  const auto bl = armor.points[3];

  // 沿左右灯条方向延展并沿横向扩窗构造 ROI（修正原代码混用未延展 tr/br 的笔误）
  const auto lt2b = bl - tl;
  const auto rt2b = br - tr;
  const auto tl1 = (tl + bl) * 0.5f - lt2b;
  const auto bl1 = (tl + bl) * 0.5f + lt2b;
  const auto br1 = (tr + br) * 0.5f + rt2b;
  const auto tr1 = (tr + br) * 0.5f - rt2b;
  const auto tl2tr = tr1 - tl1;
  const auto bl2br = br1 - bl1;
  const auto tl2 = (tl1 + tr1) * 0.5f - 0.75f * tl2tr;
  const auto tr2 = (tl1 + tr1) * 0.5f + 0.75f * tl2tr;
  const auto bl2 = (bl1 + br1) * 0.5f - 0.75f * bl2br;
  const auto br2 = (bl1 + br1) * 0.5f + 0.75f * bl2br;

  const std::vector<cv::Point2f> roi_pts = {tl2, tr2, br2, bl2};
  cv::Rect boundingBox = cv::minAreaRect(roi_pts).boundingRect();
  // 与整图求交集裁剪，不再因目标贴边直接放弃精修
  boundingBox &= cv::Rect(0, 0, bgr_img.cols, bgr_img.rows);
  if (boundingBox.width < 4 || boundingBox.height < 4) {
    return false;
  }

  cv::Mat armor_roi = bgr_img(boundingBox);
  if (armor_roi.empty()) {
    return false;
  }
  const int ch = armor_roi.channels();
  if (armor_roi.depth() != CV_8U || (ch != 1 && ch != 3 && ch != 4)) {
    return false;
  }

  // 通道序无关对称亮度（Rec.601 权重施加到 max/min(ch0, ch2)）：
  // - 中性灰 (v,v,v) 严格等于 v（与已有阈值标定完全兼容）；
  // - 纯红/纯蓝灯条在 RGB（实机/replay）与 BGR（sim_node/单测）下均获得 0.299 权重，
  //   消除 BGR2GRAY 对 RGB 红灯条的 2.6x 压暗衰减；按字节步进兼容 CV_8UC3 与 CV_8UC4。
  cv::Mat gray_img(armor_roi.rows, armor_roi.cols, CV_8UC1);
  if (ch == 1) {
    armor_roi.copyTo(gray_img);
  } else {
    for (int r = 0; r < armor_roi.rows; ++r) {
      const auto * src_row = armor_roi.ptr<unsigned char>(r);
      auto * dst_row = gray_img.ptr<unsigned char>(r);
      for (int c = 0; c < armor_roi.cols; ++c) {
        const int base = c * ch;
        const unsigned char c0 = src_row[base];
        const unsigned char c1 = src_row[base + 1];
        const unsigned char c2 = src_row[base + 2];
        const unsigned char hi = std::max(c0, c2);
        const unsigned char lo = std::min(c0, c2);
        const int val = (306 * static_cast<int>(hi) + 601 * static_cast<int>(c1) +
                         117 * static_cast<int>(lo) + 512) >> 10;
        dst_row[c] = static_cast<unsigned char>(std::min(255, val));
      }
    }
  }

  // 网络灯条线段引导局部自适应二值化阈值（借鉴 awakening cal_light_threshold）：
  // 沿 YOLO 预测左右灯条各采样 5 点亮度；画面偏暗时自动降阈挽救暗灯条，过曝时适度抬阈防膨胀粘连。
  // 若自适应阈值未能通过完整配对与几何终审，自动无缝回退固定 threshold_，保证不劣于原策略。
  const cv::Point2f roi_offset(static_cast<float>(boundingBox.x), static_cast<float>(boundingBox.y));
  const float avg_yolo_len =
    0.5f * (static_cast<float>(cv::norm(lt2b)) + static_cast<float>(cv::norm(rt2b)));
  const float max_total_dist = std::clamp(0.45f * avg_yolo_len, 12.0f, 80.0f);
  constexpr float kMaxLightbarAngleDiffRad = static_cast<float>(15.0 * CV_PI / 180.0);

  auto try_match_pair = [&](double th, Lightbar & out_left, Lightbar & out_right) -> bool {
    cv::Mat binary_img;
    cv::threshold(gray_img, binary_img, th, 255, cv::THRESH_BINARY);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(binary_img, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);

    std::size_t lightbar_id = 0;
    std::list<Lightbar> bars;
    for (const auto & contour : contours) {
      if (contour.size() < 4) continue;
      auto rotated_rect = cv::minAreaRect(contour);
      const double rect_area = static_cast<double>(rotated_rect.size.area());
      if (cv::contourArea(contour) / std::max(1.0, rect_area) < 0.45) {
        continue;
      }
      auto lightbar = Lightbar(rotated_rect, lightbar_id);

      if (!check_geometry(lightbar)) continue;

      // 修正：contour 位于 armor_roi 局部坐标系，必须索引 armor_roi 而非整图 bgr_img。
      // 注：上游实机节点传入的是 RGB 通道，此处仅保持字段合法，不以 lightbar.color 做过滤。
      lightbar.color = (ch >= 3) ? get_color(armor_roi, contour) : Color::unknown;
      bars.emplace_back(lightbar);
      lightbar_id += 1;
    }

    if (bars.size() < 2) return false;

    bars.sort([](const Lightbar & a, const Lightbar & b) { return a.center.x < b.center.x; });

    Lightbar * closest_left = nullptr;
    Lightbar * closest_right = nullptr;
    float min_distance_tl_bl = std::numeric_limits<float>::max();
    float min_distance_br_tr = std::numeric_limits<float>::max();
    for (auto & lightbar : bars) {
      const float distance_tl_bl =
        static_cast<float>(cv::norm(tl - (lightbar.top + roi_offset))) +
        static_cast<float>(cv::norm(bl - (lightbar.bottom + roi_offset)));
      if (distance_tl_bl < min_distance_tl_bl) {
        min_distance_tl_bl = distance_tl_bl;
        closest_left = &lightbar;
      }
      const float distance_br_tr =
        static_cast<float>(cv::norm(br - (lightbar.bottom + roi_offset))) +
        static_cast<float>(cv::norm(tr - (lightbar.top + roi_offset)));
      if (distance_br_tr < min_distance_br_tr) {
        min_distance_br_tr = distance_br_tr;
        closest_right = &lightbar;
      }
    }

    // 排重与左右顺序校验：禁止单灯条双配或左右反选镜像
    if (!closest_left || !closest_right || closest_left == closest_right ||
        closest_left->center.x >= closest_right->center.x) {
      return false;
    }

    // 按 YOLO 原始灯条尺度归一化容差门限，取代原硬编码 < 15 px
    if (min_distance_br_tr + min_distance_tl_bl >= max_total_dist) {
      return false;
    }

    // 几何终审回退护栏：长度比 >= 0.70 且主轴夹角差 <= 15 deg（兼顾 4mm/6mm 广角边缘透视汇聚）
    const double max_len = std::max(closest_left->length, closest_right->length);
    const double min_len = std::min(closest_left->length, closest_right->length);
    if (max_len <= 1e-4 || (min_len / max_len) < 0.70) {
      return false;
    }
    if (lightbar_angle_diff_rad(*closest_left, *closest_right) > kMaxLightbarAngleDiffRad) {
      return false;
    }

    out_left = *closest_left;
    out_right = *closest_right;
    return true;
  };

  double sample_sum = 0.0;
  int sample_cnt = 0;
  auto sample_segment = [&](const cv::Point2f & p0, const cv::Point2f & p1) {
    for (int s = 0; s < 5; ++s) {
      const float alpha = static_cast<float>(s + 1) / 6.0f;
      const cv::Point2f pt = p0 + alpha * (p1 - p0) - roi_offset;
      if (!std::isfinite(pt.x) || !std::isfinite(pt.y)) continue;
      const int ix = static_cast<int>(std::lround(pt.x));
      const int iy = static_cast<int>(std::lround(pt.y));
      if (ix >= 0 && ix < gray_img.cols && iy >= 0 && iy < gray_img.rows) {
        const unsigned char v = gray_img.at<unsigned char>(iy, ix);
        if (v > 40) {
          sample_sum += static_cast<double>(v);
          ++sample_cnt;
        }
      }
    }
  };
  sample_segment(tl, bl);
  sample_segment(tr, br);

  double chosen_threshold = threshold_;
  if (sample_cnt >= 4) {
    const double mean_light = sample_sum / static_cast<double>(sample_cnt);
    const double low_floor = std::min(threshold_, 55.0);
    const double high_ceil = std::max(threshold_, 190.0);
    if (mean_light < threshold_ + 35.0) {
      chosen_threshold = std::clamp(mean_light - 45.0, low_floor, threshold_);
    } else if (mean_light > threshold_ + 75.0) {
      chosen_threshold = std::clamp(mean_light - 65.0, threshold_, high_ceil);
    }
  }

  // 仅在几何终审通过后，对胜出的左右两根灯条按配置开关做可选亚像素端点精修
  Lightbar left_final;
  Lightbar right_final;
  bool matched = try_match_pair(chosen_threshold, left_final, right_final);
  if (!matched && std::abs(chosen_threshold - threshold_) > 1.0) {
    matched = try_match_pair(threshold_, left_final, right_final);
  }
  if (!matched) return false;
  bool subpixel_applied = false;
  if (enable_pca_subpixel_) {
    auto refine_with_guard = [&](Lightbar & lb) -> bool {
      const cv::Point2f orig_top = lb.top;
      const cv::Point2f orig_bot = lb.bottom;
      const float max_shift = std::max(4.0f, static_cast<float>(0.25 * lb.length));
      if (!lightbar_points_corrector(lb, gray_img)) {
        lb.top = orig_top;
        lb.bottom = orig_bot;
        return false;
      }
      const bool in_roi =
        lb.top.x >= 0.0f && lb.top.y >= 0.0f &&
        lb.top.x < static_cast<float>(gray_img.cols) &&
        lb.top.y < static_cast<float>(gray_img.rows) &&
        lb.bottom.x >= 0.0f && lb.bottom.y >= 0.0f &&
        lb.bottom.x < static_cast<float>(gray_img.cols) &&
        lb.bottom.y < static_cast<float>(gray_img.rows);
      const bool shift_ok =
        static_cast<float>(cv::norm(lb.top - orig_top)) <= max_shift &&
        static_cast<float>(cv::norm(lb.bottom - orig_bot)) <= max_shift;
      if (!in_roi || !shift_ok) {
        lb.top = orig_top;
        lb.bottom = orig_bot;
        return false;
      }
      return true;
    };
    // 双灯条全成原子提交（借鉴 JLU 原则）：禁止单侧亚像素+单侧 minAreaRect 混拼导致 PnP yaw 偏斜
    Lightbar left_cand = left_final;
    Lightbar right_cand = right_final;
    if (refine_with_guard(left_cand) && refine_with_guard(right_cand)) {
      left_final = left_cand;
      right_final = right_cand;
      subpixel_applied = true;
    }
  }

  const std::vector<cv::Point2f> refined_points = {
    left_final.top + roi_offset,
    right_final.top + roi_offset,
    right_final.bottom + roi_offset,
    left_final.bottom + roi_offset};

  if (!is_valid_convex_armor_quad(refined_points, bgr_img.size())) {
    return false;
  }

  armor.points = refined_points;
  // 同步重算 armor.center，保证紧随其后的 yolov5.cpp center_norm 与精修后四角点一致
  armor.center =
    (armor.points[0] + armor.points[1] + armor.points[2] + armor.points[3]) * 0.25f;
  armor.corner_refined = true;
  armor.corner_source = subpixel_applied
    ? CornerSource::TraditionalSubpixel
    : CornerSource::TraditionalRect;
  return true;
}

bool Traditional_Detector::check_geometry(const Lightbar & lightbar) const
{
  auto angle_ok = lightbar.angle_error < max_angle_error_;
  auto ratio_ok = lightbar.ratio > min_lightbar_ratio_ && lightbar.ratio < max_lightbar_ratio_;
  auto length_ok = lightbar.length > min_lightbar_length_;
  return angle_ok && ratio_ok && length_ok;
}

bool Traditional_Detector::check_geometry(const Armor & armor) const
{
  auto ratio_ok = armor.ratio > min_armor_ratio_ && armor.ratio < max_armor_ratio_;
  auto side_ratio_ok = armor.side_ratio < max_side_ratio_;
  auto rectangular_error_ok = armor.rectangular_error < max_rectangular_error_;
  return ratio_ok && side_ratio_ok && rectangular_error_ok;
}

bool Traditional_Detector::check_name(const Armor & armor) const
{
  auto name_ok = armor.name != ArmorName::not_armor;
  auto confidence_ok = armor.confidence > min_confidence_;

  // 保存不确定的图案，用于分类器的迭代
  // if (name_ok && !confidence_ok) save(armor);

  // 出现 5号 则显示 debug 信息。但不过滤。
  if (armor.name == ArmorName::five) utils::logger()->debug("See pattern 5");

  return name_ok && confidence_ok;
}

bool Traditional_Detector::check_type(const Armor & armor) const
{
  auto name_ok = armor.type == ArmorType::small
                   ? (armor.name != ArmorName::one && armor.name != ArmorName::base)
                   : (armor.name == ArmorName::one || armor.name == ArmorName::base);

  // 保存异常的图案，用于分类器的迭代
  // if (!name_ok) {
  //   utils::logger()->debug(
  //     "see strange armor: {} {}", ARMOR_TYPES[armor.type], armor_name_to_string(armor.name));
  //   save(armor);
  // }

  return name_ok;
}

Color Traditional_Detector::get_color(const cv::Mat & bgr_img, const std::vector<cv::Point> & contour) const
{
  const int ch = bgr_img.channels();
  if (bgr_img.empty() || bgr_img.depth() != CV_8U || ch < 3) {
    return Color::unknown;
  }
  int red_sum = 0, blue_sum = 0;

  for (const auto & point : contour) {
    if (point.x < 0 || point.y < 0 || point.x >= bgr_img.cols || point.y >= bgr_img.rows) {
      continue;
    }
    const auto * row = bgr_img.ptr<unsigned char>(point.y);
    const int base = point.x * ch;
    red_sum += row[base + 2];
    blue_sum += row[base];
  }

  return blue_sum > red_sum ? Color::blue : Color::red;
}

// Color Traditional_Detector::get_color(const cv::Mat & bgr_img, const std::vector<cv::Point> & contour) const
// {
//   int red_sum = 0, green_sum =0, blue_sum = 0;

//   for (const auto & point : contour) {
//     red_sum += bgr_img.at<cv::Vec3b>(point)[2];
//     green_sum += bgr_img.at<cv::Vec3b>(point)[1];
//     blue_sum += bgr_img.at<cv::Vec3b>(point)[0];
//   }

//   double total = red_sum + green_sum + blue_sum;
//   double r_ratio = red_sum / total;
//   double b_ratio = blue_sum / total;

//   double diff_threshold = 0.15;  // 可调参数

//   if (std::abs(r_ratio - b_ratio) < diff_threshold) {
//       return Color::unknown;  // 白色或无法判断
//   }

//   return b_ratio > r_ratio ? Color::blue : Color::red;
// }

cv::Mat Traditional_Detector::get_pattern(const cv::Mat & bgr_img, const Armor & armor) const
{
  // 延长灯条获得装甲板角点
  // 1.125 = 0.5 * armor_height / lightbar_length = 0.5 * 126mm / 56mm
  auto tl = armor.left.center - armor.left.top2bottom * 1.125;
  auto bl = armor.left.center + armor.left.top2bottom * 1.125;
  auto tr = armor.right.center - armor.right.top2bottom * 1.125;
  auto br = armor.right.center + armor.right.top2bottom * 1.125;

  auto roi_left = std::max<int>(std::min(tl.x, bl.x), 0);
  auto roi_top = std::max<int>(std::min(tl.y, tr.y), 0);
  auto roi_right = std::min<int>(std::max(tr.x, br.x), bgr_img.cols);
  auto roi_bottom = std::min<int>(std::max(bl.y, br.y), bgr_img.rows);
  auto roi_tl = cv::Point(roi_left, roi_top);
  auto roi_br = cv::Point(roi_right, roi_bottom);
  auto roi = cv::Rect(roi_tl, roi_br);

  return bgr_img(roi);
}

ArmorType Traditional_Detector::get_type(const Armor & armor)
{
  /// 优先根据当前armor.ratio判断
  /// TODO: 25赛季是否还需要根据比例判断大小装甲？能否根据图案直接判断？、
  /// 修改：直接根据图案直接给定armor_type

  // if (armor.ratio > 3.0) {
  //   // tools::logger()->debug(
  //   //   "[Traditional_Detector] get armor type by ratio: BIG {} {:.2f}", ARMOR_NAMES[armor.name], armor.ratio);
  //   return ArmorType::big;
  // }

  // if (armor.ratio < 2.5) {
  //   // tools::logger()->debug(
  //   //   "[Traditional_Detector] get armor type by ratio: SMALL {} {:.2f}", ARMOR_NAMES[armor.name], armor.ratio);
  //   return ArmorType::small;
  // }

  // tools::logger()->debug("[Traditional_Detector] get armor type by name: {}", ARMOR_NAMES[armor.name]);

  // 英雄、基地只能是大装甲板
  if (armor.name == ArmorName::one || armor.name == ArmorName::base) {
    return ArmorType::big;
  }

  // 其他所有（工程、哨兵、前哨站、步兵）都是小装甲板
  /// TODO: 基地顶装甲是小装甲板
  return ArmorType::small;
}

cv::Point2f Traditional_Detector::get_center_norm(const cv::Mat & bgr_img, const cv::Point2f & center) const
{
  auto h = bgr_img.rows;
  auto w = bgr_img.cols;
  return {center.x / w, center.y / h};
}

void Traditional_Detector::save(const Armor & armor) const
{
  std::error_code ec;
  std::filesystem::create_directories(save_path_, ec);
  if (ec) {
    utils::logger()->warn("[Traditional_Detector] 创建保存目录 {} 失败: {}", save_path_, ec.message());
    return;
  }
  auto file_name = fmt::format("{:%Y-%m-%d_%H-%M-%S}", std::chrono::system_clock::now());
  auto img_path = fmt::format("{}/{}_{}.jpg", save_path_, armor.name, file_name);
  cv::imwrite(img_path, armor.pattern);
}

// 公开的可视化接口，与神经网络检测器接口兼容
void Traditional_Detector::visualize_results(
  cv::Mat & canvas,
  const std::vector<Visualization> & armors,
  const cv::Point & center_point,
  int frame_index) const
{
  // 绘制帧号
  if (frame_index > 0) {
    utils::draw_text(canvas, fmt::format("[{}]", frame_index), {10, 30}, {255, 255, 255});
  }

  // 绘制装甲板
  for (const auto & armor : armors) {
    std::vector<cv::Point2f> points(armor.corners.begin(), armor.corners.end());
    const auto & color = armor.synthetic ? utils::colors::GRAY : utils::colors::GREEN;

    // 绘制四边形和角点
    utils::draw_quadrangle_with_corners(canvas, points, color, 2, 3);

    // 计算标签位置（装甲板上边中点）
    cv::Point2f label_pos;
    label_pos.x = (points[0].x + points[1].x) / 2.0f;
    label_pos.y = std::min(points[0].y, points[1].y);

    // 绘制装甲板名称和类型
    std::string label = armor_name_to_string(armor.name) + " ," +
                       ARMOR_TYPES[armor.type];
    utils::draw_detection_label(canvas, label, label_pos, color, 0.7, 2);
  }

  // 绘制十字准星
  utils::draw_crosshair(canvas, center_point, 15, utils::colors::YELLOW, 1);
}

void Traditional_Detector::show_result(
  const cv::Mat & binary_img, const cv::Mat & bgr_img, const std::list<Lightbar> & lightbars,
  const std::list<Armor> & armors, int frame_count) const
{
  if (!utils::has_usable_display()) {
    static bool warned_headless = false;
    if (!warned_headless) {
      utils::logger()->warn("[Traditional_Detector] 未检测到可用图形显示 (DISPLAY/WAYLAND_DISPLAY)，跳过调试窗口绘制");
      warned_headless = true;
    }
    return;
  }

  auto detection = bgr_img.clone();
  utils::draw_text(detection, fmt::format("[{}]", frame_count), {10, 30}, {255, 255, 255});

  for (const auto & lightbar : lightbars) {
    auto info = fmt::format(
      "{:.1f} {:.1f} {:.1f} {}", lightbar.angle_error * 57.3, lightbar.ratio, lightbar.length,
      COLORS[lightbar.color]);
    utils::draw_text(detection, info, lightbar.top, {0, 255, 255});
    utils::draw_points(detection, lightbar.points, {0, 255, 255}, 3);
  }

  for (const auto & armor : armors) {
    auto info = fmt::format(
      "{:.2f} {:.2f} {:.1f} {:.2f} {} {}", armor.ratio, armor.side_ratio,
      armor.rectangular_error * 57.3, armor.confidence, armor_name_to_string(armor.name),
      ARMOR_TYPES[armor.type]);
    utils::draw_points(detection, armor.points, {0, 255, 0});
    utils::draw_text(detection, info, armor.left.bottom, {0, 255, 0});
  }

  cv::Mat binary_img2;
  cv::resize(binary_img, binary_img2, {}, 0.5, 0.5);  // 显示时缩小图片尺寸
  cv::resize(detection, detection, {}, 0.5, 0.5);     // 显示时缩小图片尺寸

  // cv::imshow("threshold", binary_img2);
  cv::imshow("detection", detection);
}

bool Traditional_Detector::lightbar_points_corrector(
  Lightbar & lightbar, const cv::Mat & gray_img) const
{
  if (gray_img.empty() || gray_img.type() != CV_8UC1 || lightbar.length < 2.0) {
    return false;
  }

  constexpr float ROI_SCALE = 0.15f;
  constexpr float SEARCH_START = 0.35f;
  constexpr float SEARCH_END = 0.70f;
  constexpr float STEP_PX = 0.5f;

  cv::Rect roi_box = lightbar.rotated_rect.boundingRect();
  const int pad_x = std::max(2, static_cast<int>(std::ceil(roi_box.width * ROI_SCALE)));
  const int pad_y = std::max(2, static_cast<int>(std::ceil(roi_box.height * ROI_SCALE)));
  roi_box.x -= pad_x;
  roi_box.y -= pad_y;
  roi_box.width += 2 * pad_x;
  roi_box.height += 2 * pad_y;
  roi_box &= cv::Rect(0, 0, gray_img.cols, gray_img.rows);
  if (roi_box.width < 2 || roi_box.height < 2) {
    return false;
  }

  // 扣除背景均值构造前景权重图，并用二阶中心矩求灰度加权主轴（消除原无权背景点云 PCA 污染）
  cv::Mat roi_f;
  gray_img(roi_box).convertTo(roi_f, CV_32F);
  const float mean_val = static_cast<float>(cv::mean(roi_f)[0]);
  cv::Mat roi_fg;
  cv::max(roi_f - mean_val, 0.0f, roi_fg);

  const cv::Moments moments = cv::moments(roi_fg);
  if (!(moments.m00 > 1e-6)) {
    return false;
  }

  const cv::Point2f centroid(
    static_cast<float>(moments.m10 / moments.m00) + static_cast<float>(roi_box.x),
    static_cast<float>(moments.m01 / moments.m00) + static_cast<float>(roi_box.y));

  const double diff_m = moments.mu20 - moments.mu02;
  const double two_mu11 = 2.0 * moments.mu11;
  if (std::hypot(two_mu11, diff_m) <= 1e-6) {
    return false;
  }
  const double theta = 0.5 * std::atan2(two_mu11, diff_m);
  cv::Point2f axis(static_cast<float>(std::cos(theta)), static_cast<float>(std::sin(theta)));
  const float axis_norm = static_cast<float>(cv::norm(axis));
  if (!(axis_norm > 1e-6f)) {
    return false;
  }
  axis /= axis_norm;
  if (axis.y > 0.0f) {
    axis = -axis;  // 统一指向图像上方（top 方向）
  }
  const cv::Point2f normal(-axis.y, axis.x);

  const auto find_corner = [&](int direction) -> std::optional<cv::Point2f> {
    const float dx = axis.x * static_cast<float>(direction);
    const float dy = axis.y * static_cast<float>(direction);
    const cv::Point2f step_vec(dx, dy);
    const float search_length =
      static_cast<float>(lightbar.length) * (SEARCH_END - SEARCH_START);
    if (!(search_length > 0.0f)) {
      return std::nullopt;
    }

    std::vector<cv::Point2f> candidates;
    // 细灯条安全：half_width 至少为 0，且横向偏移沿法向量 normal 而非仅偏移 x
    const int half_width = std::max(0, static_cast<int>((lightbar.width - 2.0) / 2.0));
    for (int i_offset = -half_width; i_offset <= half_width; ++i_offset) {
      const cv::Point2f start_point =
        centroid +
        step_vec * (static_cast<float>(lightbar.length) * SEARCH_START) +
        normal * static_cast<float>(i_offset);

      cv::Point2f best_corner = start_point;
      float max_diff = 0.0f;
      bool found = false;

      for (float step = 0.0f; step <= search_length; step += STEP_PX) {
        const cv::Point2f cur_point = start_point + step_vec * step;
        const cv::Point2f prev_point = cur_point - step_vec;

        float prev_val = 0.0f;
        float cur_val = 0.0f;
        if (!sample_bilinear(gray_img, prev_point, prev_val) ||
            !sample_bilinear(gray_img, cur_point, cur_val)) {
          break;
        }

        const float diff = prev_val - cur_val;
        if (diff > max_diff && prev_val > mean_val) {
          max_diff = diff;
          // 差分跨度为 1 px（prev = cur - step_vec），精确跳变中点取 cur - 0.5 * step_vec
          best_corner = cur_point - 0.5f * step_vec;
          found = true;
        }
      }

      if (found) {
        candidates.push_back(best_corner);
      }
    }

    if (candidates.empty()) {
      return std::nullopt;
    }
    cv::Point2f sum(0.0f, 0.0f);
    for (const auto & c : candidates) {
      sum += c;
    }
    return sum / static_cast<float>(candidates.size());
  };

  const auto top_opt = find_corner(1);
  const auto bot_opt = find_corner(-1);
  if (!top_opt.has_value() || !bot_opt.has_value()) {
    return false;
  }

  lightbar.top = *top_opt;
  lightbar.bottom = *bot_opt;
  return true;
}

}  // namespace armor_auto_aim
