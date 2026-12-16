#include "eyeson_hal_service.h"

#include <android-base/logging.h>
#include <android/binder_ibinder.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>

namespace miniv::ai {
namespace {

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
    return ndk::ScopedAStatus::ok();
  }
  if (std::chrono::steady_clock::now() < retry_after_) {
    result->status = UNAVAILABLE;
    return ndk::ScopedAStatus::ok();
  }
  void* mapped = mmap(nullptr, kEyesOnRgbaBytes, PROT_READ, MAP_SHARED, rgba.get(), 0);
  if (mapped == MAP_FAILED) return ndk::ScopedAStatus::fromExceptionCode(EX_ILLEGAL_ARGUMENT);
  try {
    if (!detector_) {
      detector_ = std::make_unique<EyesOnDetector>(kModelPath, kOrtPath, kQnnPath);
      LOG(INFO) << "EyesOn YOLOv6n HTP session ready";
    }
    const auto boxes = detector_->detect(static_cast<const uint8_t*>(mapped), result->inferenceNs);
    result->boxes.reserve(boxes.size() * 6);
    for (const auto& box : boxes) {
      result->boxes.insert(result->boxes.end(), {static_cast<float>(box.class_id), box.confidence,
          box.left, box.top, box.right, box.bottom});
    }
  } catch (const std::exception& error) {
    LOG(ERROR) << "EyesOn HTP detect failed: " << error.what();
    retry_after_ = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    result->status = UNAVAILABLE;
  }
  munmap(mapped, kEyesOnRgbaBytes);
  return ndk::ScopedAStatus::ok();
}

}  // namespace miniv::ai
