#include "hal_service.h"

#include <android/binder_ibinder.h>
#include <android/log.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>

#include "miniv_log.h"

namespace miniv::ai {
namespace {

using aidl::vendor::miniv::ai::IMiniVVlmCallback;
using aidl::vendor::miniv::ai::MiniVImage;

bool validId(const std::string& id) {
  return id.size() == 32 && std::all_of(id.begin(), id.end(), [](char ch) {
    return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f');
  });
}

bool readJpeg(const MiniVImage& input, VisionImage& image) {
  constexpr off_t kMaxJpeg = 1024 * 1024;
  struct stat info {};
  const int fd = input.jpeg.get();
  const int flags = fcntl(fd, F_GETFL);
  if (!validId(input.streamId) || input.frameId <= 0 || flags < 0 ||
      (flags & O_ACCMODE) != O_RDONLY || fstat(fd, &info) != 0 ||
      !S_ISREG(info.st_mode) || info.st_size < 4 || info.st_size > kMaxJpeg) return false;

  image.streamId = input.streamId;
  image.frameId = input.frameId;
  image.jpeg.resize(info.st_size);
  size_t offset = 0;
  while (offset < image.jpeg.size()) {
    const auto count = pread(fd, image.jpeg.data() + offset, image.jpeg.size() - offset, offset);
    if (count < 0 && errno == EINTR) continue;
    if (count <= 0) return false;
    offset += count;
  }
  return image.jpeg[0] == 0xff && image.jpeg[1] == 0xd8 &&
      image.jpeg[image.jpeg.size() - 2] == 0xff && image.jpeg.back() == 0xd9;
}

}  // namespace

ndk::ScopedAStatus MiniVAiHalService::inferMultimodalStream(
    const std::string& requestId, const std::string& prompt, int32_t maxTokens,
    const std::vector<MiniVImage>& evidence, const std::shared_ptr<IMiniVVlmCallback>& callback,
    int32_t* result) {
  if (AIBinder_getCallingUid() != 1000) {
    return ndk::ScopedAStatus::fromExceptionCode(EX_SECURITY);
  }
  *result = VLM_INVALID;
  if (!validId(requestId) || prompt.empty() || prompt.size() > 8192 ||
      maxTokens <= 0 || maxTokens > 192 || evidence.empty() || evidence.size() > 2 || !callback) {
    return ndk::ScopedAStatus::ok();
  }

  std::vector<VisionImage> input(evidence.size());
  for (size_t index = 0; index < evidence.size(); ++index) {
    if (!readJpeg(evidence[index], input[index])) {
      MinivWorkloadLog(ANDROID_LOG_WARN, "EyesOnVLM", false, "query=%s status=invalid_evidence index=%zu",
                       requestId.c_str(), index);
      return ndk::ScopedAStatus::ok();
    }
  }
  const bool accepted = mInferenceManager->submitVision(requestId, prompt, maxTokens, std::move(input),
      [requestId, callback](const std::string& token) { return callback->onToken(requestId, token).isOk(); },
      [requestId, callback](const std::string& error) {
        if (error.empty()) callback->onComplete(requestId);
        else callback->onError(requestId, error);
      });
  *result = accepted ? 0 : VLM_BUSY;
  MinivWorkloadLog(ANDROID_LOG_INFO, "EyesOnVLM", false, "query=%s event=%s images=%zu",
                   requestId.c_str(), accepted ? "accepted" : "busy", evidence.size());
  return ndk::ScopedAStatus::ok();
}

ndk::ScopedAStatus MiniVAiHalService::cancelMultimodal(const std::string& requestId) {
  if (AIBinder_getCallingUid() != 1000) {
    return ndk::ScopedAStatus::fromExceptionCode(EX_SECURITY);
  }
  if (validId(requestId)) mInferenceManager->cancelVision(requestId);
  return ndk::ScopedAStatus::ok();
}

}  // namespace miniv::ai
