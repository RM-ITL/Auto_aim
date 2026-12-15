#ifndef AUTO_AIM__YOLOV5_HPP
#define AUTO_AIM__YOLOV5_HPP

#include <array>
#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include <optional>
#include <string>
#include <vector>

#include "app_config/app_config.hpp"
#include "armor.hpp"
#include "detector.hpp"

namespace armor_auto_aim
{

class YOLOV5Detector
{
public:
  YOLOV5Detector(const app_config::DetectorConfig & config, bool debug = false);
  YOLOV5Detector(const YOLOV5Detector &) = delete;
  YOLOV5Detector & operator=(const YOLOV5Detector &) = delete;

  std::vector<Armor> detect(const cv::Mat & bgr_img, int frame_count = -1);
  // 跟踪引导动态 640x640 原分辨率 ROI 检测：若图像大于 640x640 且提供有效中心提示，
  // 先以 1:1 比例裁剪 640x640 推理（免整图 resize 且放大远距小目标 2.25x），
  // 若 ROI 未检出则自动无缝回退至整图推理，确保零漏检风险。
  std::vector<Armor> detect(
    const cv::Mat & bgr_img, const std::optional<cv::Point2f> & roi_center_hint,
    int frame_count = -1, std::optional<Color> target_color = std::nullopt);
  void setDebug(bool debug) { debug_ = debug; }

private:
  std::string device_, model_path_;
  std::string save_path_;
  bool debug_, use_roi_, use_traditional_;

  const int class_num_ = 13;
  float nms_threshold_ = 0.3f;
  float score_threshold_ = 0.7f;
  float raw_score_threshold_ = 0.0f;
  double min_confidence_;

  ov::Core core_;
  ov::CompiledModel compiled_model_;
  // 双槽推理池（槽 0 主路 + 槽 1 异步中心补扫路）：
  // 每槽内 input_buf 必须声明在 infer_request 之前，确保逆序析构时先销毁绑定裸指针的
  // infer_request，再释放 input_buf 像素内存，彻底杜绝析构期悬空指针。
  struct InferSlot
  {
    cv::Mat input_buf;
    ov::InferRequest infer_request;
    int last_letterbox_w = 0;
    int last_letterbox_h = 0;
  };
  std::array<InferSlot, 2> infer_slots_;
  uint64_t center_fallback_counter_ = 0;
  bool last_center_fallback_hit_ = false;

  cv::Rect roi_;
  cv::Point2f offset_;
  cv::Mat tmp_img_;

  Traditional_Detector detector_;

  double prepare_full_slot(InferSlot & slot, const cv::Mat & bgr_src);
  cv::Point2f prepare_roi_slot(
    InferSlot & slot, const cv::Mat & bgr_src, const cv::Point2f & center_hint);
  std::vector<Armor> parse_slot_output(
    InferSlot & slot, double scale, const cv::Point2f & offset,
    const cv::Mat & bgr_src, int frame_count);

  std::vector<Armor> detect_full(const cv::Mat & bgr_img, int frame_count);
  std::vector<Armor> detect_in_roi(
    const cv::Mat & bgr_img, const cv::Point2f & center_hint, int frame_count);

  bool check_name(const Armor & armor) const;
  bool check_type(const Armor & armor) const;

  cv::Point2f get_center_norm(const cv::Mat & bgr_img, const cv::Point2f & center) const;

  std::vector<Armor> parse(
    double scale, const cv::Point2f & offset, cv::Mat & output,
    const cv::Mat & bgr_img, int frame_count);

  void save(const Armor & armor) const;
  void draw_detections(const cv::Mat & img, const std::vector<Armor> & armors, int frame_count) const;
  double sigmoid(double x);
};

}  // namespace armor_auto_aim

#endif  //AUTO_AIM__YOLOV5_HPP