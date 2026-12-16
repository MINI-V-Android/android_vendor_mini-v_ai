#pragma once
#include <aidl/vendor/miniv/ai/BnMiniVAiHal.h>
#include "inference_manager.h"

namespace miniv::ai {

class MiniVAiHalService : public aidl::vendor::miniv::ai::BnMiniVAiHal {
public:
  explicit MiniVAiHalService(InferenceManager* manager)
      : mEngine(&manager->text()), mInferenceManager(manager) {}

  ndk::ScopedAStatus isReady(bool* _aidl_return) override;
  ndk::ScopedAStatus createSession(int32_t sessionId, int32_t* _aidl_return) override;
  ndk::ScopedAStatus destroySession(int32_t sessionId, int32_t* _aidl_return) override;
  ndk::ScopedAStatus inferStream(
      int32_t sessionId, const std::string& prompt, int32_t maxTokens,
      const std::shared_ptr<aidl::vendor::miniv::ai::IMiniVAiStreamCallback>& callback,
      int32_t* _aidl_return) override;
  ndk::ScopedAStatus cancel(int32_t sessionId) override;
  ndk::ScopedAStatus getModelInfo(std::string* _aidl_return) override;

  ndk::ScopedAStatus inferMultimodalStream(
      const std::string& requestId, const std::string& prompt, int32_t maxTokens,
      const std::vector<aidl::vendor::miniv::ai::MiniVImage>& evidence,
      const std::shared_ptr<aidl::vendor::miniv::ai::IMiniVVlmCallback>& callback,
      int32_t* result) override;
  ndk::ScopedAStatus cancelMultimodal(const std::string& requestId) override;

private:
  NpuLLMEngine* mEngine;
  InferenceManager* mInferenceManager;
};

}  // namespace miniv::ai