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

void test_low_light_adaptive_threshold(const app_config::ClassifierConfig & cls_cfg)
{
  // 配置固定高阈值 150，但合成暗光灯条（灰度值仅 115）：
  // 旧固定阈值 150 会完全漏检（返回 false）；新局部自适应阈值沿 YOLO 灯条采样自动降阈，应成功精修。
  auto det_cfg = make_trad_cfg(false);
  det_cfg.threshold = 150.0;
  armor_auto_aim::Traditional_Detector det(det_cfg, cls_cfg);

  cv::Mat img(480, 640, CV_8UC3, cv::Scalar(15, 15, 15));
  const cv::Point2f l_top(260.0f, 200.0f), l_bot(260.0f, 260.0f);
  const cv::Point2f r_top(380.0f, 200.0f), r_bot(380.0f, 260.0f);
  // 用精确矩形灯条（灰度 115 < 固定阈值 150），避免 cv::line 圆端帽伸长干扰端点精度测量
  cv::rectangle(img, cv::Point(257, 200), cv::Point(263, 260), cv::Scalar(115, 115, 115), cv::FILLED);
  cv::rectangle(img, cv::Point(377, 200), cv::Point(383, 260), cv::Scalar(115, 115, 115), cv::FILLED);

  auto armor = make_yolo_armor(
    l_top + cv::Point2f(-2.5f, 2.0f),
    r_top + cv::Point2f(2.0f, -2.5f),
    r_bot + cv::Point2f(2.5f, 2.0f),
    l_bot + cv::Point2f(-2.0f, -2.0f));

  check(det.detect(armor, img), "暗光灯条 (gray=115 < threshold=150) 应由局部自适应阈值挽救并精修成功");
  check(cv::norm(armor.points[0] - l_top) < 4.0, "暗光自适应精修左上角点应贴合灯条");
  check(cv::norm(armor.points[1] - r_top) < 4.0, "暗光自适应精修右上角点应贴合灯条");
}

void test_adaptive_pair_failure_fallback_to_fixed_threshold(const app_config::ClassifierConfig & cls_cfg)
{
  // 构造场景：真实灯条亮度 210（> threshold=150），周围存在灰度 105 的较宽贴纸/光晕底板，
  // 且 YOLO 预测灯条轻微横偏 3 px 落在光晕上，导致采样均亮约 105 → 自适应降阈至 ~60，
  // 在 th=60 下左右灯条与光晕连通形成宽块（长度/距离/角度终审不通过）；
  // 回退固定 threshold=150 后应准确切出干净灯条并完成精修。
  auto det_cfg = make_trad_cfg(false);
  det_cfg.threshold = 150.0;
  armor_auto_aim::Traditional_Detector det(det_cfg, cls_cfg);

  cv::Mat img(480, 640, CV_8UC3, cv::Scalar(15, 15, 15));
  const cv::Point2f l_top(260.0f, 200.0f), l_bot(260.0f, 260.0f);
  const cv::Point2f r_top(380.0f, 200.0f), r_bot(380.0f, 260.0f);
  // 灰度 105 的左右不对称光晕（低阈下左光晕长 95 px、右光晕长 58 px，两根轮廓均过 check_geometry，
  // 但长度比 58/95=0.61 < 0.70，在自适应低阈下触发几何终审失败；固定阈值 150 下两灯条均为 60 px）
  cv::rectangle(img, cv::Point(254, 180), cv::Point(266, 275), cv::Scalar(105, 105, 105), cv::FILLED);
  cv::rectangle(img, cv::Point(374, 201), cv::Point(386, 259), cv::Scalar(105, 105, 105), cv::FILLED);
  cv::rectangle(img, cv::Point(258, 200), cv::Point(262, 260), cv::Scalar(210, 210, 210), cv::FILLED);
  cv::rectangle(img, cv::Point(378, 200), cv::Point(382, 260), cv::Scalar(210, 210, 210), cv::FILLED);

  // YOLO 原始线段微偏 3 px 落在灰度 105 的光晕上
  auto armor = make_yolo_armor(
    l_top + cv::Point2f(-3.0f, 0.0f),
    r_top + cv::Point2f(3.0f, 0.0f),
    r_bot + cv::Point2f(3.0f, 0.0f),
    l_bot + cv::Point2f(-3.0f, 0.0f));

  check(
    det.detect(armor, img),
    "自适应低阈下几何终审失败时，必须回退固定 threshold_=150 并成功精修灯条");
  check(cv::norm(armor.points[0] - l_top) < 3.0, "回退固定阈值精修后左上角点应贴合真实灯条");
  check(cv::norm(armor.points[1] - r_top) < 3.0, "回退固定阈值精修后右上角点应贴合真实灯条");
}

void test_pure_red_and_blue_channel_order_invariant(const app_config::ClassifierConfig & cls_cfg)
{
  // 未饱和纯红/纯蓝灯条在 RGB(220,30,20) 与 BGR(20,30,220) 两种通道序下均应被对称亮度挽救
  // （旧 BGR2GRAY 在 RGB 纯红下亮度被压到 48 < 55 会导致自适应与固定阈值双双失效）
  auto det_cfg = make_trad_cfg(false);
  det_cfg.threshold = 150.0;
  armor_auto_aim::Traditional_Detector det(det_cfg, cls_cfg, false);

  const cv::Point2f l_top(260.0f, 200.0f), l_bot(264.0f, 260.0f);
  const cv::Point2f r_top(380.0f, 200.0f), r_bot(384.0f, 260.0f);

  for (const auto & col : {cv::Scalar(220, 30, 20), cv::Scalar(20, 30, 220)}) {
    cv::Mat img(480, 640, CV_8UC3, cv::Scalar(10, 10, 10));
    draw_lightbar(img, l_top, l_bot, 7.0f, col);
    draw_lightbar(img, r_top, r_bot, 7.0f, col);
    auto armor = make_yolo_armor(
      l_top + cv::Point2f(-2.0f, 1.5f),
      r_top + cv::Point2f(2.0f, -1.5f),
      r_bot + cv::Point2f(2.0f, 1.5f),
      l_bot + cv::Point2f(-2.0f, -1.5f));
    check(det.detect(armor, img), "纯红/纯蓝灯条在 RGB 与 BGR 通道序下均必须精修成功");
    check(cv::norm(armor.points[0] - l_top) < 3.5, "纯色灯条精修后左上角点应贴合真值");
    check(cv::norm(armor.points[1] - r_top) < 3.5, "纯色灯条精修后右上角点应贴合真值");
  }

  // 1 通道 (CV_8UC1) 与 4 通道 (CV_8UC4) 安全无越界，非 8U (CV_16UC3) 安全返回 false
  {
    cv::Mat gray(480, 640, CV_8UC1, cv::Scalar(10));
    draw_lightbar(gray, l_top, l_bot, 7.0f, cv::Scalar(220));
    draw_lightbar(gray, r_top, r_bot, 7.0f, cv::Scalar(220));
    auto a1 = make_yolo_armor(l_top, r_top, r_bot, l_bot);
    check(det.detect(a1, gray), "CV_8UC1 单通道图应安全精修不崩溃");

    cv::Mat bgra(480, 640, CV_8UC4, cv::Scalar(10, 10, 10, 255));
    draw_lightbar(bgra, l_top, l_bot, 7.0f, cv::Scalar(220, 30, 20, 255));
    draw_lightbar(bgra, r_top, r_bot, 7.0f, cv::Scalar(220, 30, 20, 255));
    auto a4 = make_yolo_armor(l_top, r_top, r_bot, l_bot);
    check(det.detect(a4, bgra), "CV_8UC4 四通道图应按 4 字节步进正确精修");

    cv::Mat u16(480, 640, CV_16UC3, cv::Scalar(1000, 1000, 1000));
    auto a16 = make_yolo_armor(l_top, r_top, r_bot, l_bot);
    check(!det.detect(a16, u16), "非 CV_8U 图像必须安全返回 false");
  }
}

void test_subpixel_atomic_rollback_on_single_side_failure(
  const app_config::ClassifierConfig & cls_cfg)
{
  // 构造左灯条远离底边、右灯条紧贴图像底边 (81 px) 的非对称场景，
  // 校验开启亚像素精修时必须双灯条全成原子提交（要么双侧更新、要么双侧均回退至 minAreaRect，零半精修）。
  cv::Mat asym(82, 320, CV_8UC3, cv::Scalar(10, 10, 10));
  draw_lightbar(asym, cv::Point2f(100.0f, 20.0f), cv::Point2f(100.0f, 68.0f), 6.0f);
  draw_lightbar(asym, cv::Point2f(200.0f, 31.0f), cv::Point2f(200.0f, 80.0f), 6.0f);
  cv::GaussianBlur(asym, asym, cv::Size(5, 5), 1.2);

  auto a_base = make_yolo_armor(
    cv::Point2f(100.0f, 20.0f), cv::Point2f(200.0f, 31.0f),
    cv::Point2f(200.0f, 80.0f), cv::Point2f(100.0f, 68.0f));
  auto a_sub = a_base;

  armor_auto_aim::Traditional_Detector det_base(make_trad_cfg(false), cls_cfg, false);
  armor_auto_aim::Traditional_Detector det_sub(make_trad_cfg(true), cls_cfg, false);
  check(det_base.detect(a_base, asym), "基线 minAreaRect 应精修成功");
  check(det_sub.detect(a_sub, asym), "开启亚像素时整体检测仍应成功");

  const bool left_changed =
    cv::norm(a_sub.points[0] - a_base.points[0]) > 1e-4 ||
    cv::norm(a_sub.points[3] - a_base.points[3]) > 1e-4;
  const bool right_changed =
    cv::norm(a_sub.points[1] - a_base.points[1]) > 1e-4 ||
    cv::norm(a_sub.points[2] - a_base.points[2]) > 1e-4;
  check(left_changed == right_changed, "亚像素精修必须双灯条全成原子提交，禁止单侧半精修");
}

void test_l_shaped_contour_rejected_by_fill_ratio(const app_config::ClassifierConfig & cls_cfg)
{
  // 构造 L 型异形反光轮廓：竖臂长 60 px 宽 6 px，底横臂长 28 px 宽 6 px。
  // 其最小外接旋转矩形面积远大于实际轮廓面积（填充率 < 0.45），必须被轮廓填充率门控拦截。
  cv::Mat img(480, 640, CV_8UC3, cv::Scalar(10, 10, 10));
  const cv::Scalar bright(235, 240, 255);
  // 左灯条：L 型异形轮廓
  cv::rectangle(img, cv::Point(257, 200), cv::Point(263, 260), bright, cv::FILLED);
  cv::rectangle(img, cv::Point(257, 254), cv::Point(285, 260), bright, cv::FILLED);
  // 右灯条：同样 L 型异形轮廓（确保即使两轮廓对称也不允许配对通过）
  cv::rectangle(img, cv::Point(377, 200), cv::Point(383, 260), bright, cv::FILLED);
  cv::rectangle(img, cv::Point(377, 254), cv::Point(405, 260), bright, cv::FILLED);

  const std::vector<cv::Point2f> orig_pts = {
    {260.0f, 200.0f}, {380.0f, 200.0f}, {380.0f, 260.0f}, {260.0f, 260.0f}};
  auto armor = make_yolo_armor(orig_pts[0], orig_pts[1], orig_pts[2], orig_pts[3]);

  armor_auto_aim::Traditional_Detector det(make_trad_cfg(false), cls_cfg, false);
  check(!det.detect(armor, img), "填充率 < 0.45 的 L 型异形轮廓必须被门控拦截");
  check(!armor.corner_refined, "L 型轮廓拦截后 corner_refined 必须保持 false");
  check(
    armor.corner_source == armor_auto_aim::CornerSource::UnknownOrIdeal,
    "未精修回退时 detector 不得篡改原 corner_source");
  for (std::size_t i = 0; i < 4; ++i) {
    check(cv::norm(armor.points[i] - orig_pts[i]) < 1e-6, "L 型轮廓拦截后不得篡改原角点");
  }
}

void test_corner_source_state_transitions(const app_config::ClassifierConfig & cls_cfg)
{
  cv::Mat img(1080, 1440, CV_8UC3, cv::Scalar(10, 10, 10));
  const cv::Point2f l_top(660.0f, 490.0f);
  const cv::Point2f l_bot(670.0f, 570.0f);
  const cv::Point2f r_top(790.0f, 492.0f);
  const cv::Point2f r_bot(800.0f, 572.0f);
  draw_lightbar(img, l_top, l_bot, 8.0f);
  draw_lightbar(img, r_top, r_bot, 8.0f);
  cv::GaussianBlur(img, img, cv::Size(3, 3), 0.8);

  // 1) 默认构造状态应为 UnknownOrIdeal
  auto a_rect = make_yolo_armor(l_top, r_top, r_bot, l_bot);
  check(
    a_rect.corner_source == armor_auto_aim::CornerSource::UnknownOrIdeal && !a_rect.corner_refined,
    "新构造 Armor 默认 corner_source 必须为 UnknownOrIdeal");

  // 2) enable_pca_subpixel=false -> TraditionalRect
  armor_auto_aim::Traditional_Detector det_rect(make_trad_cfg(false), cls_cfg, false);
  check(det_rect.detect(a_rect, img), "关闭亚像素时应精修成功");
  check(
    a_rect.corner_refined && a_rect.corner_source == armor_auto_aim::CornerSource::TraditionalRect,
    "关闭亚像素精修成功时 corner_source 必须为 TraditionalRect");

  // 3) enable_pca_subpixel=true 且双灯条原子提交成功 -> TraditionalSubpixel
  auto a_sub = make_yolo_armor(l_top, r_top, r_bot, l_bot);
  armor_auto_aim::Traditional_Detector det_sub(make_trad_cfg(true), cls_cfg, false);
  check(det_sub.detect(a_sub, img), "开启亚像素时应精修成功");
  check(
    a_sub.corner_refined && a_sub.corner_source == armor_auto_aim::CornerSource::TraditionalSubpixel,
    "双灯条亚像素原子提交成功时 corner_source 必须为 TraditionalSubpixel");

  // 4) 亚像素回退时（右侧灯条贴底边导致单侧亚像素失败）应降级标记为 TraditionalRect
  cv::Mat asym(82, 320, CV_8UC3, cv::Scalar(10, 10, 10));
  draw_lightbar(asym, cv::Point2f(100.0f, 20.0f), cv::Point2f(100.0f, 68.0f), 6.0f);
  draw_lightbar(asym, cv::Point2f(200.0f, 31.0f), cv::Point2f(200.0f, 80.0f), 6.0f);
  cv::GaussianBlur(asym, asym, cv::Size(5, 5), 1.2);
  auto a_fallback = make_yolo_armor(
    cv::Point2f(100.0f, 20.0f), cv::Point2f(200.0f, 31.0f),
    cv::Point2f(200.0f, 80.0f), cv::Point2f(100.0f, 68.0f));
  check(det_sub.detect(a_fallback, asym), "单侧贴边场景应精修成功（亚像素回退或双成）");
  check(
    a_fallback.corner_refined &&
      (a_fallback.corner_source == armor_auto_aim::CornerSource::TraditionalRect ||
       a_fallback.corner_source == armor_auto_aim::CornerSource::TraditionalSubpixel),
    "精修成功时 corner_source 必须为 TraditionalRect 或 TraditionalSubpixel");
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
    test_low_light_adaptive_threshold(cls_cfg);
    test_adaptive_pair_failure_fallback_to_fixed_threshold(cls_cfg);
    test_pure_red_and_blue_channel_order_invariant(cls_cfg);
    test_subpixel_atomic_rollback_on_single_side_failure(cls_cfg);
    test_l_shaped_contour_rejected_by_fill_ratio(cls_cfg);
    test_corner_source_state_transitions(cls_cfg);
    std::cout << "test_corner_refine: ALL PASSED\n";
    return 0;
  } catch (const std::exception & e) {
    std::cerr << "FAILED: " << e.what() << "\n";
    return 1;
  }
}
