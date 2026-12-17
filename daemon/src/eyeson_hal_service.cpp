#include "eyeson_hal_service.h"
#include "miniv_log.h"
#include "cnn_htp_activity.h"

#include <android-base/logging.h>
#include <android/binder_ibinder.h>
#include <android/log.h>
#include <time.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>

namespace miniv::ai {
namespace {

constexpr char kTag[] = "EyesOnCNN";
constexpr char kModelPath[] = "/data/vendor/miniv_ai/models/eyeson-yolov6n.onnx";
constexpr char kOrtPath[] = "/vendor/lib64/eyeson/libonnxruntime.so";
constexpr char kQnnPath[] = "/vendor/lib64/eyeson/libQnnHtp.so";

bool validStreamId(const std::string& value) {
  return value.size() == 32 && std::all_of(value.begin(), value.end(), [](char digit) {
    return (digit >= '0' && digit <= '9') || (digit >= 'a' && digit <= 'f');
  });
}

}  // namespace

ndk::ScopedAStatus EyesOnHalService::detectFrame(const std::string& stream_id,
    int64_t frame_id, int64_t source_ready_us, int64_t received_ns,
    const ndk::ScopedFileDescriptor& rgba, aidl::vendor::miniv::ai::eyeson::EyesOnFrameResult* result) {
  if (AIBinder_getCallingUid() != 1000) {
    return ndk::ScopedAStatus::fromExceptionCode(EX_SECURITY);
  }
  const auto start = std::chrono::steady_clock::now();
  const uint64_t ordinal = ++request_count_;
  const bool trace = CnnTraceEnabled();
  const bool sample = ordinal == 1 || ordinal % 30 == 0;
  struct stat file {};
  const int flags = fcntl(rgba.get(), F_GETFL);
  if (!validStreamId(stream_id) || frame_id <= 0 || source_ready_us <= 0 || received_ns <= 0 ||
      flags < 0 || (flags & O_ACCMODE) != O_RDONLY || fstat(rgba.get(), &file) != 0 || !S_ISREG(file.st_mode) ||
      file.st_size != static_cast<off_t>(kEyesOnRgbaBytes)) {
    return ndk::ScopedAStatus::fromExceptionCode(EX_ILLEGAL_ARGUMENT);
  }
  result->streamId = stream_id;
  result->frameId = frame_id;
  std::unique_lock lock(detector_mutex_, std::try_to_lock);
  if (!lock.owns_lock()) {
    result->status = BUSY;
    const uint64_t busy = ++busy_count_;
    if (sample || busy == 1 || trace) {
      MinivWorkloadLog(ANDROID_LOG_WARN, kTag, !sample && busy != 1,
          "status=busy stream=%s frame=%lld busy_total=%llu", stream_id.c_str(),
          static_cast<long long>(frame_id), static_cast<unsigned long long>(busy));
    }
    return ndk::ScopedAStatus::ok();
  }
  if (std::chrono::steady_clock::now() < retry_after_) {
    result->status = UNAVAILABLE;
    if (sample || trace) {
      MinivWorkloadLog(ANDROID_LOG_WARN, kTag, !sample, "status=cooldown stream=%s frame=%lld",
                       stream_id.c_str(), static_cast<long long>(frame_id));
    }
    return ndk::ScopedAStatus::ok();
  }
  CnnHtpActivity activity;
  if (!activity.lockForDetection()) {
    result->status = UNAVAILABLE;
    MinivWorkloadLog(ANDROID_LOG_ERROR, kTag, false,
                     "status=htp_gate_unavailable stream=%s frame=%lld", stream_id.c_str(),
                     static_cast<long long>(frame_id));
    return ndk::ScopedAStatus::ok();
  }

  void* mapped = mmap(nullptr, kEyesOnRgbaBytes, PROT_READ, MAP_SHARED, rgba.get(), 0);
  if (mapped == MAP_FAILED) return ndk::ScopedAStatus::fromExceptionCode(EX_ILLEGAL_ARGUMENT);
  long long setupUs = 0;
  unsigned long long missing = 0;
  long long receiveGapUs = 0;
  try {
    if (!detector_) {
      const auto setup = std::chrono::steady_clock::now();
      detector_ = std::make_unique<EyesOnDetector>(kModelPath, kOrtPath, kQnnPath);
      setupUs = std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now() - setup).count();
      MinivWorkloadLog(ANDROID_LOG_INFO, kTag, false,
                      "event=model_ready backend=qnn_htp_v73 setup_us=%lld", setupUs);
    }
    const auto boxes = detector_->detect(static_cast<const uint8_t*>(mapped), result->inferenceNs);
    result->boxes.reserve(boxes.size() * 6);
    for (const auto& box : boxes) {
      result->boxes.insert(result->boxes.end(), {static_cast<float>(box.class_id), box.confidence,
          box.left, box.top, box.right, box.bottom});
    }
    if (last_stream_ == stream_id && frame_id > last_frame_) {
      missing = frame_id - last_frame_ - 1;
      receiveGapUs = (received_ns - last_received_) / 1000;
    }
    if (last_stream_ != stream_id) {
      MinivWorkloadLog(ANDROID_LOG_INFO, kTag, false,
          "event=stream_started stream=%s frame=%lld received_ns=%lld", stream_id.c_str(),
          static_cast<long long>(frame_id), static_cast<long long>(received_ns));
    }
    last_stream_ = stream_id;
    last_frame_ = frame_id;
    last_received_ = received_ns;
  } catch (const std::exception& error) {
    LOG(ERROR) << "EyesOn HTP detect failed: " << error.what();
    retry_after_ = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    result->status = UNAVAILABLE;
    MinivWorkloadLog(ANDROID_LOG_ERROR, kTag, false,
        "status=inference_failed stream=%s frame=%lld stage=%s", stream_id.c_str(),
        static_cast<long long>(frame_id), detector_ ? "run" : "model_load");
  }
  if (result->status == 0 && (sample || trace)) {
    timespec now{};
    long long receivedToEndUs = -1;
    if (clock_gettime(CLOCK_BOOTTIME, &now) == 0) {
      const auto elapsed = static_cast<long long>(now.tv_sec) * 1000000000LL + now.tv_nsec - received_ns;
      if (elapsed >= 0) receivedToEndUs = elapsed / 1000;
    }
    const auto vendorUs = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - start).count();
    MinivWorkloadLog(ANDROID_LOG_INFO, kTag, !sample,
        "status=ok backend=qnn_htp_v73 stream=%s frame=%lld source_ready_us=%lld missing=%llu "
        "receive_gap_us=%lld inference_us=%lld vendor_us=%lld received_to_end_us=%lld boxes=%zu "
        "busy_total=%llu",
        stream_id.c_str(), static_cast<long long>(frame_id), static_cast<long long>(source_ready_us),
        missing, receiveGapUs, static_cast<long long>(result->inferenceNs / 1000),
        static_cast<long long>(vendorUs), receivedToEndUs, result->boxes.size() / 6,
        static_cast<unsigned long long>(busy_count_.load()));
  }
  munmap(mapped, kEyesOnRgbaBytes);
  return ndk::ScopedAStatus::ok();
}

}  // namespace miniv::ai
