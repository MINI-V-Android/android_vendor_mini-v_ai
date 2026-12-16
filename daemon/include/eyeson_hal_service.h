#pragma once

#include <aidl/vendor/miniv/ai/eyeson/BnEyesOnHal.h>

#include <atomic>
#include <chrono>
#include <mutex>

#include "eyeson_detector.h"
#include "inference_manager.h"

namespace miniv::ai {

class EyesOnHalService final : public aidl::vendor::miniv::ai::eyeson::BnEyesOnHal {
 public:
  explicit EyesOnHalService(InferenceManager* manager) : manager_(manager) {}

  ndk::ScopedAStatus detectFrame(const std::string& stream_id, int64_t frame_id,
      int64_t source_ready_us, int64_t received_ns, const ndk::ScopedFileDescriptor& rgba,
      aidl::vendor::miniv::ai::eyeson::EyesOnFrameResult* result) override;

 private:
  InferenceManager* manager_;
  std::atomic<uint64_t> request_count_{0};
  std::atomic<uint64_t> busy_count_{0};
  std::mutex detector_mutex_;
  std::string last_stream_;
  int64_t last_frame_ = 0;
  int64_t last_received_ = 0;
  std::unique_ptr<EyesOnDetector> detector_;
  std::chrono::steady_clock::time_point retry_after_{};
};

}  // namespace miniv::ai
