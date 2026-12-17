#pragma once

#include "npu_llm_engine.h"
#include "vlm_engine.h"

#include <condition_variable>
#include <mutex>
#include <thread>

namespace miniv::ai {

class InferenceManager {
public:
  InferenceManager();
  ~InferenceManager();

  bool loadDefaultLanguageModel(const std::string& dspLibDir);
  NpuLLMEngine& text() { return mText; }
  bool submitVision(std::string requestId, std::string question, int maxTokens,
                    std::vector<VisionImage> evidence,
                    std::function<bool(const std::string&)> onToken,
                    std::function<void(const std::string&)> onDone);
  void cancelVision(const std::string& requestId);
  void setCnnActive(bool active);

private:
  struct Request;
  void runVision();

  NpuLLMEngine mText;
  VlmEngine mVision;
  std::mutex mMutex;
  std::condition_variable mWake;
  std::shared_ptr<Request> mRequest;
  bool mStopping = false;
  bool mCnnActive = false;
  std::thread mWorker;
};

}  // namespace miniv::ai
