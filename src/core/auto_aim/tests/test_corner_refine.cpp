#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "app_config/app_config.hpp"
#include "armor.hpp"
#include "detector.hpp"

namespace
{

void check(bool cond, const std::string & msg)
{
  if (!cond) {
    throw std::runtime_error(msg);
  }
}

std::filesystem::path find_repo_root(const char * hint_arg)
{
  if (hint_arg != nullptr && hint_arg[0] != '\0') {
    std::filesystem::path p(hint_arg);
    if (std::filesystem::exists(p / "src/model/tiny_resnet.onnx")) {
      return p;
    }
  }
  auto dir = std::filesystem::current_path();
  while (true) {
    if (std::filesystem::exists(dir / "src/model/tiny_resnet.onnx")) {
      return dir;
    }
    if (!dir.has_parent_path() || dir.parent_path() == dir) {
      return {};
    }
    dir = dir.parent_path();
  }
}

app_config::DetectorTraditionalConfig make_trad_cfg(bool enable_subpixel)
{
  app_config::DetectorTraditionalConfig cfg;
  cfg.threshold = 150.0;
  cfg.max_angle_error = 45.0;
  cfg.min_lightbar_ratio = 1.5;
  cfg.max_lightbar_ratio = 20.0;
  cfg.min_lightbar_length = 8.0;
  cfg.min_armor_ratio = 1.0;
  cfg.max_armor_ratio = 5.0;
  cfg.max_side_ratio = 1.5;
  cfg.max_rectangular_error = 20.0;
  cfg.enable_pca_subpixel = enable_subpixel;
  return cfg;
}

// 在高分辨率画布上绘制高亮度白芯灯条（避开 BGR2GRAY 纯红灰度过低问题，贴近实机过曝 LED 灯芯）
void draw_lightbar(
  cv::Mat & img, const cv::Point2f & top, const cv::Point2f & bottom,
  float width_px, const cv::Scalar & color = cv::Scalar(225, 235, 255))
{
  cv::Point2f dir = bottom - top;
  const float len = static_cast<float>(cv::norm(dir));
  dir /= len;
  const cv::Point2f n(-dir.y, dir.x);
  const float hw = width_px * 0.5f;
  const std::vector<cv::Point> poly = {
    cv::Point(cv::Point2f(top - n * hw)),
    cv::Point(cv::Point2f(top + n * hw)),
    cv::Point(cv::Point2f(bottom + n * hw)),
    cv::Point(cv::Point2f(bottom - n * hw)),
  };
  cv::fillConvexPoly(img, poly, color, cv::LINE_AA);
}

armor_auto_aim::Armor make_yolo_armor(
  const cv::Point2f & tl, const cv::Point2f & tr,
  const cv::Point2f & br, const cv::Point2f & bl)
{
  armor_auto_aim::Armor armor(0, 0.9f, cv::Rect(0, 0, 100, 100), {tl, tr, br, bl});
  armor.center = (tl + tr + br + bl) * 0.25f;
  return armor;
}

void test_standard_tilted_armor_and_center_sync(const app_config::ClassifierConfig & cls_cfg)
{
  cv::Mat img(1080, 1440, CV_8UC3, cv::Scalar(10, 10, 10));
  // 真实左右灯条（略倾斜 8°）
  const cv::Point2f l_top(660.0f, 500.0f);
  const cv::Point2f l_bot(668.0f, 560.0f);
  const cv::Point2f r_top(780.0f, 502.0f);
  const cv::Point2f r_bot(788.0f, 562.0f);
  draw_lightbar(img, l_top, l_bot, 7.0f);
  draw_lightbar(img, r_top, r_bot, 7.0f);

  // 给 YOLO 初值加 ±2.5 px 偏移
  auto armor = make_yolo_armor(
    l_top + cv::Point2f(-2.5f, 2.0f),
    r_top + cv::Point2f(2.0f, -2.5f),
    r_bot + cv::Point2f(2.5f, 2.0f),
    l_bot + cv::Point2f(-2.0f, -2.0f));

  armor_auto_aim::Traditional_Detector det(make_trad_cfg(false), cls_cfg, false);
  check(det.detect(armor, img), "标准合成倾斜装甲板应精修成功");

  check(cv::norm(armor.points[0] - l_top) < 3.5, "左上角点应向真实灯条收敛");
  check(cv::norm(armor.points[1] - r_top) < 3.5, "右上角点应向真实灯条收敛");
  check(cv::norm(armor.points[2] - r_bot) < 3.5, "右下角点应向真实灯条收敛");
  check(cv::norm(armor.points[3] - l_bot) < 3.5, "左下角点应向真实灯条收敛");

  const cv::Point2f expected_center =
    (armor.points[0] + armor.points[1] + armor.points[2] + armor.points[3]) * 0.25f;
  check(cv::norm(armor.center - expected_center) < 1e-4, "精修后 armor.center 必须同步重算");
}

void test_border_armor_no_crash(const app_config::ClassifierConfig & cls_cfg)
{
  cv::Mat img(1080, 1440, CV_8UC3, cv::Scalar(10, 10, 10));
  const cv::Point2f l_top(15.0f, 15.0f);
  const cv::Point2f l_bot(15.0f, 65.0f);
  const cv::Point2f r_top(95.0f, 15.0f);
  const cv::Point2f r_bot(95.0f, 65.0f);
  draw_lightbar(img, l_top, l_bot, 6.0f);
  draw_lightbar(img, r_top, r_bot, 6.0f);

  auto armor = make_yolo_armor(
    l_top + cv::Point2f(1.5f, 1.0f),
    r_top + cv::Point2f(-1.5f, 1.0f),
    r_bot + cv::Point2f(-1.5f, -1.0f),
    l_bot + cv::Point2f(1.5f, -1.0f));

  armor_auto_aim::Traditional_Detector det(make_trad_cfg(false), cls_cfg, false);
  check(det.detect(armor, img), "贴边装甲板经交集裁剪后应能安全精修而非直接放弃");
}

void test_single_lightbar_fallback(const app_config::ClassifierConfig & cls_cfg)
{
  cv::Mat img(1080, 1440, CV_8UC3, cv::Scalar(10, 10, 10));
  const cv::Point2f l_top(700.0f, 500.0f);
  const cv::Point2f l_bot(700.0f, 560.0f);
  draw_lightbar(img, l_top, l_bot, 7.0f);

  const std::vector<cv::Point2f> orig_pts = {
    {700.0f, 500.0f}, {780.0f, 500.0f}, {780.0f, 560.0f}, {700.0f, 560.0f}};
  auto armor = make_yolo_armor(orig_pts[0], orig_pts[1], orig_pts[2], orig_pts[3]);

  armor_auto_aim::Traditional_Detector det(make_trad_cfg(false), cls_cfg, false);
  check(!det.detect(armor, img), "仅单灯条时必须回退返回 false");
  for (std::size_t i = 0; i < 4; ++i) {
    check(cv::norm(armor.points[i] - orig_pts[i]) < 1e-6, "回退时必须完整保留 YOLO 原始四点");
  }
}

void test_bad_geometry_fallback(const app_config::ClassifierConfig & cls_cfg)
{
  cv::Mat img(1080, 1440, CV_8UC3, cv::Scalar(10, 10, 10));
  // 左灯条长 60 px、右灯条仅长 30 px（长度比 0.5 < 0.70），必须被几何终审拦回
  draw_lightbar(img, {660.0f, 500.0f}, {660.0f, 560.0f}, 7.0f);
  draw_lightbar(img, {780.0f, 515.0f}, {780.0f, 545.0f}, 7.0f);

  const std::vector<cv::Point2f> orig_pts = {
    {660.0f, 500.0f}, {780.0f, 515.0f}, {780.0f, 545.0f}, {660.0f, 560.0f}};
  auto armor = make_yolo_armor(orig_pts[0], orig_pts[1], orig_pts[2], orig_pts[3]);

  armor_auto_aim::Traditional_Detector det(make_trad_cfg(false), cls_cfg, false);
  check(!det.detect(armor, img), "长度比异常的双灯条必须被终审护栏拦回");
  for (std::size_t i = 0; i < 4; ++i) {
    check(cv::norm(armor.points[i] - orig_pts[i]) < 1e-6, "终审拦回时不得篡改 YOLO 原始四点");
  }
}

void test_subpixel_moments_refinement_and_dark_safety(const app_config::ClassifierConfig & cls_cfg)
{
  // 1) 全黑图下开启 enable_pca_subpixel 不得崩溃
  cv::Mat dark(1080, 1440, CV_8UC3, cv::Scalar(0, 0, 0));
  auto dark_armor = make_yolo_armor({660, 500}, {780, 500}, {780, 560}, {660, 560});
  armor_auto_aim::Traditional_Detector det_sub(make_trad_cfg(true), cls_cfg, false);
  check(!det_sub.detect(dark_armor, dark), "全黑图开启亚像素精修应安全返回 false");

  // 2) 高斯模糊边缘合成倾斜灯条，验证灰度加权二阶矩 + 双线性精修收敛且不出现 (-1,-1)
  cv::Mat img(1080, 1440, CV_8UC3, cv::Scalar(10, 10, 10));
  const cv::Point2f l_top(660.0f, 490.0f);
  const cv::Point2f l_bot(670.0f, 570.0f);
  const cv::Point2f r_top(790.0f, 492.0f);
  const cv::Point2f r_bot(800.0f, 572.0f);
  draw_lightbar(img, l_top, l_bot, 8.0f);
  draw_lightbar(img, r_top, r_bot, 8.0f);
  cv::GaussianBlur(img, img, cv::Size(3, 3), 0.8);

  auto armor = make_yolo_armor(
    l_top + cv::Point2f(-3.0f, 2.5f),
    r_top + cv::Point2f(2.5f, -3.0f),
    r_bot + cv::Point2f(3.0f, 2.5f),
    l_bot + cv::Point2f(-2.5f, -2.5f));

  check(det_sub.detect(armor, img), "模糊边缘合成装甲板开启亚像素精修应成功");
  for (std::size_t i = 0; i < 4; ++i) {
    check(armor.points[i].x > 100.0f && armor.points[i].y > 100.0f, "亚像素精修绝不可写入 (-1,-1)");
  }
  check(cv::norm(armor.points[0] - l_top) < 3.0, "亚像素左上端点应精确收敛");
  check(cv::norm(armor.points[1] - r_top) < 3.0, "亚像素右上端点应精确收敛");
  check(cv::norm(armor.points[2] - r_bot) < 3.0, "亚像素右下端点应精确收敛");
  check(cv::norm(armor.points[3] - l_bot) < 3.0, "亚像素左下端点应精确收敛");
}

}  // namespace

int main(int argc, char ** argv)
{
  const auto repo_root = find_repo_root(argc >= 2 ? argv[1] : nullptr);
  if (repo_root.empty()) {
    std::cerr << "FAILED: cannot locate ITL_AutoAim repo root (src/model/tiny_resnet.onnx)\n";
    return 2;
  }

  app_config::ClassifierConfig cls_cfg;
  cls_cfg.classify_model = (repo_root / "src/model/tiny_resnet.onnx").string();
  cls_cfg.min_confidence = 0.8;

  try {
    test_standard_tilted_armor_and_center_sync(cls_cfg);
    test_border_armor_no_crash(cls_cfg);
    test_single_lightbar_fallback(cls_cfg);
    test_bad_geometry_fallback(cls_cfg);
    test_subpixel_moments_refinement_and_dark_safety(cls_cfg);
    std::cout << "test_corner_refine: ALL PASSED\n";
    return 0;
  } catch (const std::exception & e) {
    std::cerr << "FAILED: " << e.what() << "\n";
    return 1;
  }
}
