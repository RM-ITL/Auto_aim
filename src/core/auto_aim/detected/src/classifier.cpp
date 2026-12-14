#include "classifier.hpp"

#include <algorithm>
#include <array>
#include <cmath>

#include "logger.hpp"

namespace armor_auto_aim
{

// 分类器输出label_id到ArmorName的映射表
// 分类器输出0-8，对应one到not_armor
const std::array<ArmorName, 9> LABEL_TO_NAME = {
    ArmorName::one,       // 0
    ArmorName::two,       // 1
    ArmorName::three,     // 2
    ArmorName::four,      // 3
    ArmorName::five,      // 4
    ArmorName::sentry,    // 5
    ArmorName::outpost,   // 6
    ArmorName::base,      // 7
    ArmorName::not_armor  // 8
};


Classifier::Classifier(const app_config::ClassifierConfig & config)
: model_path_(config.classify_model)
{
  // OpenVINO 与 cv::dnn 均改为首次调用时惰性加载，避免 YOLOv5+传统精修路径无条件编译未使用的 tiny_resnet。
  utils::logger()->info("[Classifier] classify_model = {} (lazy load)", model_path_);
}

void Classifier::classify(Armor & armor)
{
  if (
    armor.pattern.empty() || armor.pattern.depth() != CV_8U ||
    (armor.pattern.channels() != 1 && armor.pattern.channels() != 3 &&
     armor.pattern.channels() != 4)) {
    armor.name = ArmorName::not_armor;
    return;
  }
  if (!dnn_loaded_) {
    net_ = cv::dnn::readNetFromONNX(model_path_);
    dnn_loaded_ = true;
  }

  cv::Mat gray;
  if (armor.pattern.channels() == 1) {
    gray = armor.pattern;
  } else {
    cv::cvtColor(
      armor.pattern, gray,
      armor.pattern.channels() == 4 ? cv::COLOR_BGRA2GRAY : cv::COLOR_BGR2GRAY);
  }

  auto input = cv::Mat(32, 32, CV_8UC1, cv::Scalar(0));
  auto x_scale = static_cast<double>(32) / gray.cols;
  auto y_scale = static_cast<double>(32) / gray.rows;
  auto scale = std::min(x_scale, y_scale);
  auto h = static_cast<int>(gray.rows * scale);
  auto w = static_cast<int>(gray.cols * scale);

  if (h == 0 || w == 0) {
    armor.name = ArmorName::not_armor;
    return;
  }
  auto roi = cv::Rect(0, 0, w, h);
  cv::resize(gray, input(roi), {w, h});

  auto blob = cv::dnn::blobFromImage(input, 1.0 / 255.0, cv::Size(), cv::Scalar());

  net_.setInput(blob);
  cv::Mat outputs = net_.forward();

  // softmax
  float max = *std::max_element(outputs.begin<float>(), outputs.end<float>());
  cv::exp(outputs - max, outputs);
  float sum = cv::sum(outputs)[0];
  outputs /= sum;

  double confidence;
  cv::Point label_point;
  cv::minMaxLoc(outputs.reshape(1, 1), nullptr, &confidence, nullptr, &label_point);
  int label_id = label_point.x;

  armor.confidence = confidence;
  armor.name = (label_id >= 0 && label_id < 9) ? LABEL_TO_NAME[label_id] : ArmorName::not_armor;
}

void Classifier::ovclassify(Armor & armor)
{
  if (
    armor.pattern.empty() || armor.pattern.depth() != CV_8U ||
    (armor.pattern.channels() != 1 && armor.pattern.channels() != 3 &&
     armor.pattern.channels() != 4)) {
    armor.name = ArmorName::not_armor;
    return;
  }
  if (!ov_loaded_) {
    utils::logger()->info("[Classifier] lazy compiling OpenVINO model on CPU (LATENCY): {}", model_path_);
    auto ovmodel = core_.read_model(model_path_);
    compiled_model_ = core_.compile_model(
      ovmodel, "CPU", ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
    infer_request_ = compiled_model_.create_infer_request();
    ov_input_buf_ = cv::Mat(32, 32, CV_32FC1, cv::Scalar(0.0f));
    infer_request_.set_input_tensor(ov::Tensor(ov::element::f32, {1, 1, 32, 32}, ov_input_buf_.data));
    ov_loaded_ = true;
  }

  cv::Mat gray;
  if (armor.pattern.channels() == 1) {
    gray = armor.pattern;
  } else {
    cv::cvtColor(
      armor.pattern, gray,
      armor.pattern.channels() == 4 ? cv::COLOR_BGRA2GRAY : cv::COLOR_BGR2GRAY);
  }

  // Resize image to 32x32
  auto input = cv::Mat(32, 32, CV_8UC1, cv::Scalar(0));
  auto x_scale = static_cast<double>(32) / gray.cols;
  auto y_scale = static_cast<double>(32) / gray.rows;
  auto scale = std::min(x_scale, y_scale);
  auto h = static_cast<int>(gray.rows * scale);
  auto w = static_cast<int>(gray.cols * scale);

  if (h == 0 || w == 0) {
    armor.name = ArmorName::not_armor;
    return;
  }

  auto roi = cv::Rect(0, 0, w, h);
  cv::resize(gray, input(roi), {w, h});
  // 复用预分配浮点输入缓冲与 InferRequest（子视图原地写入，保证底层指针恒定）
  cv::Mat dst_f32 = ov_input_buf_(cv::Rect(0, 0, 32, 32));
  input.convertTo(dst_f32, CV_32F, 1.0 / 255.0);

  infer_request_.infer();

  auto output_tensor = infer_request_.get_output_tensor();
  if (output_tensor.get_size() < 9 || output_tensor.get_element_type() != ov::element::f32) {
    armor.name = ArmorName::not_armor;
    armor.confidence = 0.0;
    return;
  }
  // 拷贝至局部缓冲后再做 Softmax，避免原地改写 OpenVINO 内部输出张量内存
  const float * raw_out = output_tensor.data<const float>();
  std::array<float, 9> logits{};
  std::copy(raw_out, raw_out + 9, logits.begin());

  float max_val = *std::max_element(logits.begin(), logits.end());
  float sum = 0.0f;
  int label_id = 0;
  float best_prob = -1.0f;
  for (int i = 0; i < 9; ++i) {
    logits[i] = std::exp(logits[i] - max_val);
    sum += logits[i];
  }
  if (!std::isfinite(sum) || sum <= 0.0f) {
    armor.name = ArmorName::not_armor;
    armor.confidence = 0.0;
    return;
  }
  for (int i = 0; i < 9; ++i) {
    logits[i] /= sum;
    if (logits[i] > best_prob) {
      best_prob = logits[i];
      label_id = i;
    }
  }

  armor.confidence = static_cast<double>(best_prob);
  armor.name = (label_id >= 0 && label_id < 9) ? LABEL_TO_NAME[label_id] : ArmorName::not_armor;
}

}  // namespace armor_auto_aim
