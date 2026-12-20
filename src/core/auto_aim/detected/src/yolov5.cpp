#include "yolov5.hpp"

#include <fmt/chrono.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>

#include "draw_tools.hpp"
#include "logger.hpp"

namespace armor_auto_aim
{

YOLOV5Detector::YOLOV5Detector(const app_config::DetectorConfig & config, bool debug)
: debug_(debug), use_roi_(false), detector_(config.traditional, config.classifier, false)
{
  // YOLOV5 自身字段：来自 config.yolov5
  model_path_ = config.yolov5.yolov5_model_path;
  device_ = config.yolov5.device;
  min_confidence_ = config.yolov5.min_confidence;
  score_threshold_ = config.yolov5.score_threshold;
  nms_threshold_ = config.yolov5.nms_threshold;
  use_traditional_ = config.yolov5.use_traditional;
  const double clamped_thresh = std::clamp(static_cast<double>(score_threshold_), 1e-6, 1.0 - 1e-6);
  raw_score_threshold_ = static_cast<float>(std::log(clamped_thresh / (1.0 - clamped_thresh)));

  utils::logger()->info("[YOLOV5Detector] yolov5_model_path = {}", model_path_);
  utils::logger()->info("[YOLOV5Detector] device            = {}", device_);
  utils::logger()->info("[YOLOV5Detector] min_confidence    = {:.3f}", min_confidence_);
  utils::logger()->info("[YOLOV5Detector] score_threshold   = {:.3f}", score_threshold_);
  utils::logger()->info("[YOLOV5Detector] nms_threshold     = {:.3f}", nms_threshold_);
  utils::logger()->info("[YOLOV5Detector] use_traditional   = {}", use_traditional_);

  save_path_ = "save/deep";
  std::filesystem::create_directories(save_path_);

  // 检查模型文件是否存在
  if (!std::filesystem::exists(model_path_)) {
    throw std::runtime_error("YOLOv5模型文件不存在: " + model_path_);
  }

  auto model = core_.read_model(model_path_);
  ov::preprocess::PrePostProcessor ppp(model);
  auto & input = ppp.input();

  input.tensor()
    .set_element_type(ov::element::u8)
    .set_shape({1, 640, 640, 3})
    .set_layout("NHWC")
    .set_color_format(ov::preprocess::ColorFormat::BGR);

  input.model().set_layout("NCHW");

  input.preprocess()
    .convert_element_type(ov::element::f32)
    .convert_color(ov::preprocess::ColorFormat::RGB)
    .scale(255.0);

  model = ppp.build();
  compiled_model_ = core_.compile_model(
    model, device_, ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
  for (auto & slot : infer_slots_) {
    slot.input_buf = cv::Mat(640, 640, CV_8UC3, cv::Scalar(0, 0, 0));
    slot.infer_request = compiled_model_.create_infer_request();
    slot.infer_request.set_input_tensor(
      ov::Tensor(ov::element::u8, {1, 640, 640, 3}, slot.input_buf.data));
  }
}

std::vector<Armor> YOLOV5Detector::detect(const cv::Mat & raw_img, int frame_count)
{
  return detect_full(raw_img, frame_count);
}

std::vector<Armor> YOLOV5Detector::detect(
  const cv::Mat & raw_img, const std::optional<cv::Point2f> & roi_center_hint, int frame_count,
  std::optional<Color> target_color)
{
  if (raw_img.empty()) {
    utils::logger()->warn("Empty img!, camera drop!");
    return std::vector<Armor>();
  }
  if (
    raw_img.depth() != CV_8U ||
    (raw_img.channels() != 1 && raw_img.channels() != 3 && raw_img.channels() != 4)) {
    utils::logger()->warn(
      "[YOLOV5Detector] 不支持的输入图像格式: depth={} channels={}，已安全跳过",
      raw_img.depth(), raw_img.channels());
    return std::vector<Armor>();
  }

  // 当指定目标敌方颜色时，仅把命中目标色的检测视为有效命中，
  // 彻底杜绝友军装甲板占窗抑制整图回退、阻断 6 m 中心补扫或锁死双推理节流。
  auto has_target = [&target_color](const std::vector<Armor> & list) {
    if (!target_color.has_value()) {
      return !list.empty();
    }
    return std::any_of(list.begin(), list.end(), [&](const Armor & a) {
      return a.color == *target_color;
    });
  };

  if (
    roi_center_hint.has_value() && raw_img.cols > 640 && raw_img.rows > 640 &&
    std::isfinite(roi_center_hint->x) && std::isfinite(roi_center_hint->y)) {
    last_center_fallback_hit_ = false;
    auto armors = detect_in_roi(raw_img, *roi_center_hint, frame_count);
    if (has_target(armors)) {
      return armors;
    }
    // ROI 未检出目标色装甲时自动无缝回退整图，避免敌车切出窗或友军占窗造成漏检
    return detect_full(raw_img, frame_count);
  }

  // 搜索态（无 ROI 提示）：若画幅大于 640x640 且本帧需要中心 640x640 原分辨补扫，
  // 使用双槽 InferRequest 异步重叠执行（槽 0 整图 + 槽 1 中心窗），把中心窗预处理与整图 parse()
  // 完全隐藏在异步推理中，消除单帧双串行 infer() 延迟尖峰。
  const bool large_frame = (raw_img.cols > 640 && raw_img.rows > 640);
  if (large_frame) {
    const bool should_scan_center =
      last_center_fallback_hit_ || ((center_fallback_counter_++ & 1ULL) == 0ULL);
    if (should_scan_center) {
      cv::Mat bgr_full = raw_img;
      if (bgr_full.type() != CV_8UC3) {
        cv::cvtColor(
          raw_img, bgr_full,
          raw_img.channels() == 4 ? cv::COLOR_BGRA2BGR : cv::COLOR_GRAY2BGR);
      }

      const double full_scale = prepare_full_slot(infer_slots_[0], bgr_full);
      infer_slots_[0].infer_request.start_async();
      struct AsyncWaitGuard
      {
        ov::InferRequest * req{nullptr};
        bool waited{false};
        void wait()
        {
          if (req && !waited) {
            req->wait();
            waited = true;
          }
        }
        ~AsyncWaitGuard() { wait(); }
      };
      AsyncWaitGuard guard0{&infer_slots_[0].infer_request};

      const cv::Point2f img_center(
        static_cast<float>(bgr_full.cols) * 0.5f,
        static_cast<float>(bgr_full.rows) * 0.5f);
      const cv::Point2f center_offset = prepare_roi_slot(infer_slots_[1], bgr_full, img_center);
      infer_slots_[1].infer_request.start_async();
      AsyncWaitGuard guard1{&infer_slots_[1].infer_request};

      guard0.wait();
      use_roi_ = false;
      offset_ = cv::Point2f(0.0f, 0.0f);
      auto full_armors =
        parse_slot_output(infer_slots_[0], full_scale, offset_, bgr_full, frame_count);
      if (has_target(full_armors)) {
        guard1.wait();
        last_center_fallback_hit_ = false;
        return full_armors;
      }

      guard1.wait();
      use_roi_ = true;
      offset_ = center_offset;
      roi_ = cv::Rect(
        static_cast<int>(center_offset.x), static_cast<int>(center_offset.y), 640, 640);
      auto center_armors =
        parse_slot_output(infer_slots_[1], 1.0, center_offset, bgr_full, frame_count);
      const bool center_hit = has_target(center_armors);
      last_center_fallback_hit_ = center_hit;
      if (center_hit) {
        return center_armors;
      }
      return full_armors;
    }
  }

  auto full_armors = detect_full(raw_img, frame_count);
  last_center_fallback_hit_ = false;
  return full_armors;
}

double YOLOV5Detector::prepare_full_slot(InferSlot & slot, const cv::Mat & bgr_src)
{
  const auto x_scale = static_cast<double>(640) / bgr_src.rows;
  const auto y_scale = static_cast<double>(640) / bgr_src.cols;
  const auto scale = std::min(x_scale, y_scale);
  const auto h = std::clamp(static_cast<int>(bgr_src.rows * scale), 1, 640);
  const auto w = std::clamp(static_cast<int>(bgr_src.cols * scale), 1, 640);

  // 仅当 letterbox 有效区域缩小（如刚从 640x640 ROI 切回整图）时清零黑边区
  if (w < slot.last_letterbox_w || h < slot.last_letterbox_h) {
    if (h < 640) {
      slot.input_buf(cv::Rect(0, h, 640, 640 - h)).setTo(cv::Scalar(0, 0, 0));
    }
    if (w < 640) {
      slot.input_buf(cv::Rect(w, 0, 640 - w, h)).setTo(cv::Scalar(0, 0, 0));
    }
  }
  slot.last_letterbox_w = w;
  slot.last_letterbox_h = h;

  if (bgr_src.cols == w && bgr_src.rows == h) {
    bgr_src.copyTo(slot.input_buf(cv::Rect(0, 0, w, h)));
  } else {
    cv::resize(bgr_src, slot.input_buf(cv::Rect(0, 0, w, h)), {w, h}, 0.0, 0.0, cv::INTER_LINEAR);
  }
  return scale;
}

cv::Point2f YOLOV5Detector::prepare_roi_slot(
  InferSlot & slot, const cv::Mat & bgr_src, const cv::Point2f & center_hint)
{
  const double cx = std::clamp(static_cast<double>(center_hint.x), 0.0, static_cast<double>(bgr_src.cols));
  const double cy = std::clamp(static_cast<double>(center_hint.y), 0.0, static_cast<double>(bgr_src.rows));
  const int x0 = std::clamp(static_cast<int>(std::lround(cx)) - 320, 0, bgr_src.cols - 640);
  const int y0 = std::clamp(static_cast<int>(std::lround(cy)) - 320, 0, bgr_src.rows - 640);
  const cv::Rect crop(x0, y0, 640, 640);

  cv::Mat dst = slot.input_buf(cv::Rect(0, 0, 640, 640));
  bgr_src(crop).copyTo(dst);
  slot.last_letterbox_w = 640;
  slot.last_letterbox_h = 640;
  return cv::Point2f(static_cast<float>(x0), static_cast<float>(y0));
}

std::vector<Armor> YOLOV5Detector::parse_slot_output(
  InferSlot & slot, double scale, const cv::Point2f & offset,
  const cv::Mat & bgr_src, int frame_count)
{
  auto output_tensor = slot.infer_request.get_output_tensor();
  auto output_shape = output_tensor.get_shape();
  if (output_shape.size() != 3 || output_shape[1] == 0 || output_shape[2] < 22) {
    utils::logger()->error(
      "[YOLOV5Detector] 模型输出维度异常 (rank={}, cols={}), 拒绝解析以防越界",
      output_shape.size(), output_shape.size() >= 3 ? output_shape[2] : 0);
    return {};
  }
  cv::Mat output(
    static_cast<int>(output_shape[1]), static_cast<int>(output_shape[2]),
    CV_32F, output_tensor.data());
  return parse(scale, offset, output, bgr_src, frame_count);
}

std::vector<Armor> YOLOV5Detector::detect_in_roi(
  const cv::Mat & raw_img, const cv::Point2f & center_hint, int frame_count)
{
  // 保证传给下游 parse()/Traditional_Detector 的原图为 CV_8UC3，防止 1/4 通道图在 cvtColor(BGR2GRAY) 崩溃
  cv::Mat bgr_full = raw_img;
  if (bgr_full.type() != CV_8UC3) {
    cv::cvtColor(
      raw_img, bgr_full,
      raw_img.channels() == 4 ? cv::COLOR_BGRA2BGR : cv::COLOR_GRAY2BGR);
  }

  offset_ = prepare_roi_slot(infer_slots_[0], bgr_full, center_hint);
  roi_ = cv::Rect(static_cast<int>(offset_.x), static_cast<int>(offset_.y), 640, 640);
  use_roi_ = true;

  infer_slots_[0].infer_request.infer();
  return parse_slot_output(infer_slots_[0], 1.0, offset_, bgr_full, frame_count);
}

std::vector<Armor> YOLOV5Detector::detect_full(const cv::Mat & raw_img, int frame_count)
{
  if (raw_img.empty()) {
    utils::logger()->warn("Empty img!, camera drop!");
    return std::vector<Armor>();
  }
  if (
    raw_img.depth() != CV_8U ||
    (raw_img.channels() != 1 && raw_img.channels() != 3 && raw_img.channels() != 4)) {
    utils::logger()->warn(
      "[YOLOV5Detector] 不支持的输入图像格式: depth={} channels={}，已安全跳过",
      raw_img.depth(), raw_img.channels());
    return std::vector<Armor>();
  }

  use_roi_ = false;
  offset_ = cv::Point2f(0.0f, 0.0f);

  cv::Mat src = raw_img;
  if (src.type() != CV_8UC3) {
    cv::cvtColor(src, src, src.channels() == 4 ? cv::COLOR_BGRA2BGR : cv::COLOR_GRAY2BGR);
  }
  const double scale = prepare_full_slot(infer_slots_[0], src);

  infer_slots_[0].infer_request.infer();
  return parse_slot_output(infer_slots_[0], scale, offset_, src, frame_count);
}

std::vector<Armor> YOLOV5Detector::parse(
  double scale, const cv::Point2f & offset, cv::Mat & output,
  const cv::Mat & bgr_img, int frame_count)
{
  // for each row: xywh + classes
  std::vector<int> color_ids, num_ids;
  std::vector<float> confidences;
  std::vector<cv::Rect> boxes;
  std::vector<std::vector<cv::Point2f>> armors_key_points;

  const float inv_scale = static_cast<float>(1.0 / scale);
  for (int r = 0; r < output.rows; r++) {
    const float * row = output.ptr<float>(r);
    const float raw_score = row[8];
    // 先按逆 sigmoid 阈值过滤 99.9% 背景锚框（!(>=) 同步拦截 NaN 穿透）
    if (!(raw_score >= raw_score_threshold_)) continue;
    const double score = sigmoid(raw_score);
    if (!(score >= score_threshold_)) continue;

    int _color_id = 0;
    float best_color = row[9];
    for (int c = 1; c < 4; ++c) {
      if (row[9 + c] > best_color) {
        best_color = row[9 + c];
        _color_id = c;
      }
    }

    int _class_id = 0;
    float best_class = row[13];
    for (int c = 1; c < 9; ++c) {
      if (row[13 + c] > best_class) {
        best_class = row[13 + c];
        _class_id = c;
      }
    }

    std::vector<cv::Point2f> armor_key_points;
    armor_key_points.reserve(4);
    armor_key_points.emplace_back(row[0] * inv_scale + offset.x, row[1] * inv_scale + offset.y);
    armor_key_points.emplace_back(row[6] * inv_scale + offset.x, row[7] * inv_scale + offset.y);
    armor_key_points.emplace_back(row[4] * inv_scale + offset.x, row[5] * inv_scale + offset.y);
    armor_key_points.emplace_back(row[2] * inv_scale + offset.x, row[3] * inv_scale + offset.y);

    float min_x = armor_key_points[0].x;
    float max_x = armor_key_points[0].x;
    float min_y = armor_key_points[0].y;
    float max_y = armor_key_points[0].y;

    for (size_t i = 1; i < armor_key_points.size(); i++) {
      if (armor_key_points[i].x < min_x) min_x = armor_key_points[i].x;
      if (armor_key_points[i].x > max_x) max_x = armor_key_points[i].x;
      if (armor_key_points[i].y < min_y) min_y = armor_key_points[i].y;
      if (armor_key_points[i].y > max_y) max_y = armor_key_points[i].y;
    }

    cv::Rect rect(
      static_cast<int>(min_x), static_cast<int>(min_y),
      static_cast<int>(max_x - min_x), static_cast<int>(max_y - min_y));

    color_ids.emplace_back(_color_id);
    num_ids.emplace_back(_class_id);
    boxes.emplace_back(rect);
    confidences.emplace_back(static_cast<float>(score));
    armors_key_points.emplace_back(std::move(armor_key_points));
  }

  std::vector<int> indices;
  cv::dnn::NMSBoxes(boxes, confidences, score_threshold_, nms_threshold_, indices);

  // 高 IoU (>0.90) 同色同类框关键点置信度加权融合（借鉴 awakening）：平滑单锚框关键点量化抖动
  auto box_iou = [](const cv::Rect & a, const cv::Rect & b) -> float {
    const int inter = (a & b).area();
    if (inter <= 0) return 0.0f;
    const int uni = a.area() + b.area() - inter;
    return (uni > 0) ? (static_cast<float>(inter) / static_cast<float>(uni)) : 0.0f;
  };

  std::vector<Armor> armors;
  armors.reserve(indices.size());
  for (const auto & i : indices) {
    std::vector<cv::Point2f> fused_pts = armors_key_points[i];
    if (fused_pts.size() == 4) {
      double w_sum = confidences[i];
      std::array<double, 4> sx{}, sy{};
      for (int k = 0; k < 4; ++k) {
        sx[k] = w_sum * fused_pts[k].x;
        sy[k] = w_sum * fused_pts[k].y;
      }
      for (std::size_t j = 0; j < boxes.size(); ++j) {
        if (static_cast<int>(j) == i) continue;
        if (color_ids[j] != color_ids[i] || num_ids[j] != num_ids[i]) continue;
        if (armors_key_points[j].size() != 4) continue;
        if (box_iou(boxes[i], boxes[j]) > 0.90f) {
          const double w = confidences[j];
          w_sum += w;
          for (int k = 0; k < 4; ++k) {
            sx[k] += w * armors_key_points[j][k].x;
            sy[k] += w * armors_key_points[j][k].y;
          }
        }
      }
      if (w_sum > 0.0) {
        for (int k = 0; k < 4; ++k) {
          fused_pts[k].x = static_cast<float>(sx[k] / w_sum);
          fused_pts[k].y = static_cast<float>(sy[k] / w_sum);
        }
      }
    }
    armors.emplace_back(color_ids[i], num_ids[i], confidences[i], boxes[i], fused_pts);
  }

  tmp_img_ = bgr_img;
  auto it = armors.begin();
  while (it != armors.end()) {
    if (!check_name(*it)) {
      it = armors.erase(it);
      continue;
    }

    if (!check_type(*it)) {
      it = armors.erase(it);
      continue;
    }

    // 使用传统方法二次矫正角点并记录来源标签
    if (use_traditional_) {
      it->corner_refined = detector_.detect(*it, bgr_img);
    }

    it->center_norm = get_center_norm(bgr_img, it->center);
    ++it;
  }

  if (debug_) draw_detections(bgr_img, armors, frame_count);

  return armors;
}

bool YOLOV5Detector::check_name(const Armor & armor) const
{
  auto name_ok = armor.name != ArmorName::not_armor;
  auto confidence_ok = armor.confidence > min_confidence_;

  // 保存不确定的图案，用于神经网络的迭代
  // if (name_ok && !confidence_ok) save(armor);

  return name_ok && confidence_ok;
}

bool YOLOV5Detector::check_type(const Armor & armor) const
{
  auto name_ok = (armor.type == ArmorType::small)
                   ? (armor.name != ArmorName::one && armor.name != ArmorName::base)
                   : (armor.name != ArmorName::two && armor.name != ArmorName::sentry &&
                      armor.name != ArmorName::outpost);

  // 保存异常的图案，用于神经网络的迭代
  // if (!name_ok) save(armor);

  return name_ok;
}

cv::Point2f YOLOV5Detector::get_center_norm(const cv::Mat & bgr_img, const cv::Point2f & center) const
{
  auto h = bgr_img.rows;
  auto w = bgr_img.cols;
  return {center.x / w, center.y / h};
}

void YOLOV5Detector::draw_detections(
  const cv::Mat & img, const std::vector<Armor> & armors, int frame_count) const
{
  auto detection = img.clone();
  utils::draw_text(detection, fmt::format("[{}]", frame_count), {10, 30}, {255, 255, 255});
  for (const auto & armor : armors) {
    auto info = fmt::format(
      "{:.2f} {} {} {}", armor.confidence, COLORS[armor.color], ARMOR_NAMES[armor.name],
      ARMOR_TYPES[armor.type]);
    utils::draw_points(detection, armor.points, {0, 255, 0});
    utils::draw_text(detection, info, armor.center, {0, 255, 0});
  }

  cv::resize(detection, detection, {}, 0.5, 0.5);  // 显示时缩小图片尺寸
  cv::imshow("detection", detection);
}

void YOLOV5Detector::save(const Armor & armor) const
{
  auto file_name = fmt::format("{:%Y-%m-%d_%H-%M-%S}", std::chrono::system_clock::now());
  auto img_path = fmt::format("{}/{}_{}.jpg", save_path_, armor.name, file_name);
  cv::imwrite(img_path, tmp_img_);
}

double YOLOV5Detector::sigmoid(double x)
{
  if (x > 0)
    return 1.0 / (1.0 + exp(-x));
  else
    return exp(x) / (1.0 + exp(x));
}

}  // namespace armor_auto_aim
