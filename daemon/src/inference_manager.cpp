#include "inference_manager.h"

#include "miniv_log.h"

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

void InferenceManager::setCnnActive(bool active) {
  std::lock_guard lock(mMutex);
  mCnnActive = active;
  if (!active) mWake.notify_all();
}

void InferenceManager::runVision() {
  std::unique_lock lock(mMutex);
  bool used = false;
  while (!mStopping) {
    const auto hasWork = [this] { return mRequest || mStopping; };
    if (used && !mWake.wait_for(lock, kVisionIdle, hasWork)) {
      lock.unlock();
      mVision.unload();
      MinivWorkloadLog(ANDROID_LOG_INFO, "EyesOnVLM", false, "event=idle_unload");
      lock.lock();
      used = false;
    }
    mWake.wait(lock, hasWork);
    if (mStopping) break;

    auto request = mRequest;
    lock.unlock();
    std::string result;
    try {
      result = mVision.infer(request->id, request->question, request->maxTokens, request->evidence,
                             request->cancelled, request->submitted, request->onToken, [this, &request] {
        std::unique_lock admission(mMutex);
        mWake.wait(admission, [this, &request] {
          return !mCnnActive || request->cancelled.load() || mStopping;
        });
        return !mStopping && !request->cancelled.load();
      });
    } catch (const std::exception&) {
      mVision.unload();
      MinivWorkloadLog(ANDROID_LOG_ERROR, "EyesOnVLM", false,
                       "query=%s status=worker_exception", request->id.c_str());
      result = "worker_exception";
    }
    lock.lock();
    mRequest.reset();
    lock.unlock();
    request->onDone(result);
    lock.lock();
    used = true;
  }
}

}  // namespace miniv::ai
