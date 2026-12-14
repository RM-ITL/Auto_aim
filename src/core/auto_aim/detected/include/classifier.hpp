#ifndef AUTO_AIM__CLASSIFIER_HPP
#define AUTO_AIM__CLASSIFIER_HPP

#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include <string>

#include "app_config/app_config.hpp"
#include "armor.hpp"

namespace armor_auto_aim
{
class Classifier
{
public:
  explicit Classifier(const app_config::ClassifierConfig & config);
  Classifier(const Classifier &) = delete;
  Classifier & operator=(const Classifier &) = delete;

  void classify(Armor & armor);

  void ovclassify(Armor & armor);

private:
  std::string model_path_;
  cv::dnn::Net net_;
  bool dnn_loaded_ = false;
  bool ov_loaded_ = false;
  ov::Core core_;
  ov::CompiledModel compiled_model_;
  // ov_input_buf_ 声明于 infer_request_ 之前，保证逆序析构安全
  cv::Mat ov_input_buf_;
  ov::InferRequest infer_request_;
};

}  // namespace armor_auto_aim

#endif  // AUTO_AIM__CLASSIFIER_HPP