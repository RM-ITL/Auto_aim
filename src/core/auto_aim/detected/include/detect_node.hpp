#ifndef ARMOR_AUTO_AIM_ARMOR_DETECTOR_NODE_HPP_
#define ARMOR_AUTO_AIM_ARMOR_DETECTOR_NODE_HPP_

#include <opencv2/opencv.hpp>

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "app_config/app_config.hpp"
#include "armor.hpp"
#include "yolov5.hpp"
#include "draw_tools.hpp"

namespace armor_auto_aim {

class Detector {
public:
    explicit Detector(const app_config::DetectorConfig & config);
    ~Detector();

    Detector(const Detector&) = delete;
    Detector& operator=(const Detector&) = delete;

    bool is_initialized() const { return initialized_; }
    void set_debug(bool debug);

    std::vector<Armor> detect(const cv::Mat& image, cv::Mat* annotated_image = nullptr);
    std::vector<Armor> detect(
        const cv::Mat& image, const std::optional<cv::Point2f>& roi_center_hint,
        cv::Mat* annotated_image = nullptr,
        std::optional<Color> target_color = std::nullopt);

    void visualize_results(cv::Mat & canvas, const std::vector<Visualization> & armors,
    const cv::Point & center_point, int frame_index);

private:
    std::unique_ptr<YOLOV5Detector> detector_;
    std::string detector_type_;  // 仅支持 "yolov5"

    bool initialized_{false};
    bool debug_{false};
    int frame_count_{0};
};

}  // namespace armor_auto_aim

#endif  // ARMOR_AUTO_AIM_ARMOR_DETECTOR_NODE_HPP_
