#ifndef HIK_FRAME_AUDIT_HPP
#define HIK_FRAME_AUDIT_HPP

#include <chrono>
#include <cstdint>

namespace camera
{

class HikFrameAudit
{
public:
  struct FrameSample
  {
    uint32_t frame_num = 0;
    uint64_t dev_timestamp = 0;
    int64_t host_timestamp = 0;
    float exposure_us = 0.0F;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t pixel_type = 0;
    std::chrono::steady_clock::time_point get_begin;
    std::chrono::steady_clock::time_point get_end;
    std::chrono::steady_clock::time_point host_recv;
    std::chrono::steady_clock::time_point t0;
    std::chrono::steady_clock::time_point processing_done;
  };

  struct FrameDelta
  {
    bool has_previous = false;
    int64_t frame_gap = 0;
    bool frame_counter_reset = false;
    int64_t dev_timestamp_delta = 0;
    int64_t host_timestamp_delta = 0;
    int64_t get_interval_us = 0;
    int64_t get_duration_us = 0;
    int64_t host_recv_after_get_us = 0;
    int64_t host_minus_t0_us = 0;
    int64_t post_get_processing_us = 0;
  };

  FrameDelta record_frame(const FrameSample & sample)
  {
    FrameDelta delta;
    delta.has_previous = has_previous_;
    delta.get_duration_us = elapsed_us(sample.get_begin, sample.get_end);
    delta.host_recv_after_get_us = elapsed_us(sample.get_end, sample.host_recv);
    delta.host_minus_t0_us = elapsed_us(sample.t0, sample.host_recv);
    delta.post_get_processing_us = elapsed_us(sample.host_recv, sample.processing_done);

    if (has_previous_) {
      delta.frame_gap =
        static_cast<int64_t>(sample.frame_num) - static_cast<int64_t>(previous_.frame_num);
      delta.frame_counter_reset = delta.frame_gap <= 0;
      delta.dev_timestamp_delta =
        static_cast<int64_t>(sample.dev_timestamp) -
        static_cast<int64_t>(previous_.dev_timestamp);
      delta.host_timestamp_delta = sample.host_timestamp - previous_.host_timestamp;
      delta.get_interval_us = elapsed_us(previous_.get_begin, sample.get_begin);
    }

    previous_ = sample;
    has_previous_ = true;
    ++frame_count_;
    latest_delta_ = delta;
    latest_sample_ = sample;
    return delta;
  }

  void record_queue_full()
  {
    ++queue_full_count_;
  }

  uint64_t frame_count() const { return frame_count_; }
  uint64_t queue_full_count() const { return queue_full_count_; }
  const FrameSample & latest_sample() const { return latest_sample_; }
  const FrameDelta & latest_delta() const { return latest_delta_; }

private:
  static int64_t elapsed_us(
    std::chrono::steady_clock::time_point begin,
    std::chrono::steady_clock::time_point end)
  {
    return std::chrono::duration_cast<std::chrono::microseconds>(end - begin).count();
  }

  bool has_previous_ = false;
  uint64_t frame_count_ = 0;
  uint64_t queue_full_count_ = 0;
  FrameSample previous_;
  FrameSample latest_sample_;
  FrameDelta latest_delta_;
};

}  // namespace camera

#endif  // HIK_FRAME_AUDIT_HPP
