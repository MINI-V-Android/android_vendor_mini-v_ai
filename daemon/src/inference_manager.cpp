#include "inference_manager.h"

#include "miniv_log.h"
#include "cnn_htp_activity.h"

#include <android/log.h>

namespace miniv::ai {
namespace {
constexpr auto kVisionIdle = std::chrono::seconds(120);
}

struct InferenceManager::Request {
  std::string id;
  std::string question;
  int maxTokens;
  std::vector<VisionImage> evidence;
  std::function<bool(const std::string&)> onToken;
  std::function<void(const std::string&)> onDone;
  std::chrono::steady_clock::time_point submitted;
  std::atomic<bool> cancelled{false};
};

InferenceManager::InferenceManager() : mWorker(&InferenceManager::runVision, this) {}

bool InferenceManager::loadDefaultLanguageModel(const std::string& dspLibDir) {
  // QNN graph compilation peaks in memory. Do it before the shared 3B model.
  mVision.prepareQnn("startup");
  return mText.load(kEyesOnLanguageModel, dspLibDir, /*nCtx=*/2048, /*nThreads=*/4);
}

InferenceManager::~InferenceManager() {
  {
    std::lock_guard lock(mMutex);
    mStopping = true;
    if (mRequest) mRequest->cancelled.store(true);
  }
  mWake.notify_one();
  if (mWorker.joinable()) mWorker.join();
}

bool InferenceManager::submitVision(std::string requestId, std::string question, int maxTokens,
                                   std::vector<VisionImage> evidence,
                                   std::function<bool(const std::string&)> onToken,
                                   std::function<void(const std::string&)> onDone) {
  auto request = std::make_shared<Request>();
  request->id = std::move(requestId);
  request->question = std::move(question);
  request->maxTokens = maxTokens;
  request->evidence = std::move(evidence);
  request->onToken = std::move(onToken);
  request->onDone = std::move(onDone);
  request->submitted = std::chrono::steady_clock::now();
  {
    std::lock_guard lock(mMutex);
    if (mRequest || mStopping) return false;
    mRequest = std::move(request);
  }
  mWake.notify_one();
  return true;
}

void InferenceManager::cancelVision(const std::string& requestId) {
  std::lock_guard lock(mMutex);
  if (mRequest && mRequest->id == requestId) {
    mRequest->cancelled.store(true);
    mWake.notify_all();
  }
}

void InferenceManager::runVision() {
  std::unique_lock lock(mMutex);
  bool used = false;
  while (!mStopping) {
    const auto hasWork = [this] { return mRequest || mStopping; };
    if (used && !mWake.wait_for(lock, kVisionIdle, hasWork)) {
      lock.unlock();
      {
        auto language = mText.acquireModel();
        mVision.unload();
      }
      MinivWorkloadLog(ANDROID_LOG_INFO, "EyesOnVLM", false, "event=idle_unload");
      lock.lock();
      used = false;
    }
    mWake.wait(lock, hasWork);
    if (mStopping) break;

    auto request = mRequest;
    lock.unlock();
    auto run = [&]() -> std::string {
      auto language = mText.acquireModel();
      if (!language.model) {
        MinivWorkloadLog(ANDROID_LOG_WARN, "EyesOnVLM", false,
                         "query=%s status=shared_model_not_ready", request->id.c_str());
        return "shared_model_not_ready";
      }
      try {
        CnnHtpActivity activity;
        bool gateError = false;
        auto status = mVision.infer(language.model, language.beginVision(), request->id,
                                    request->question, request->maxTokens, request->evidence,
                                    request->cancelled, request->submitted, request->onToken, [&] {
          std::unique_lock admission(mMutex);
          const auto cancelled = [&] { return mStopping || request->cancelled.load(); };
          while (!cancelled()) {
            const auto state = activity.probe();
            if (state == CnnHtpActivity::State::Idle) return true;
            if (state == CnnHtpActivity::State::Error) {
              gateError = true;
              MinivWorkloadLog(ANDROID_LOG_ERROR, "EyesOnVLM", false,
                               "query=%s status=htp_gate_unavailable", request->id.c_str());
              return false;
            }
            mWake.wait_for(admission, std::chrono::milliseconds(2), cancelled);
          }
          return false;
        });
        return gateError ? "htp_gate_unavailable" : status;
      } catch (const std::exception&) {
        mVision.unload();
        MinivWorkloadLog(ANDROID_LOG_ERROR, "EyesOnVLM", false,
                         "query=%s status=worker_exception", request->id.c_str());
        return "worker_exception";
      }
    };
    const std::string result = run();
    lock.lock();
    mRequest.reset();
    lock.unlock();
    request->onDone(result);
    lock.lock();
    used = true;
  }
}

}  // namespace miniv::ai
