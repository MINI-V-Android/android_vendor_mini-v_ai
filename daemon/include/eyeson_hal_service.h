#pragma once

#include <aidl/vendor/miniv/ai/eyeson/BnEyesOnHal.h>

#include <chrono>
#include <mutex>

#include "eyeson_detector.h"

namespace miniv::ai {

class EyesOnHalService final : public aidl::vendor::miniv::ai::eyeson::BnEyesOnHal {
 public:
  ndk::ScopedAStatus detectFrame(const std::string& stream_id, int64_t frame_id,
      int64_t source_ready_us, int64_t received_ns, const ndk::ScopedFileDescriptor& rgba,
      aidl::vendor::miniv::ai::eyeson::EyesOnFrameResult* result) override;

 private:
  std::mutex detector_mutex_;
  std::unique_ptr<EyesOnDetector> detector_;
  std::chrono::steady_clock::time_point retry_after_{};
};

}  // namespace miniv::ai
