#pragma once
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_model;
struct llama_context;

namespace miniv::ai {

inline constexpr char kEyesOnLanguageModel[] =
    "/data/vendor/miniv_ai/models/eyeson-qwen2.5-vl-3b.gguf";
inline constexpr uint32_t kHtpLanguageBatchSize = 128;

enum class DecodeMode {
  AUTO = 0,
  MULTI = 1,
  SINGLE = 2,
};

class NpuLLMEngine {
public:
  using TokenCallback = std::function<void(const std::string &tokenText)>;

  struct ModelLease {
    std::unique_lock<std::mutex> lock;
    std::shared_ptr<llama_model> model;
    NpuLLMEngine& engine;

    llama_context* beginVision();
  };

  ~NpuLLMEngine();
  // Share the model with image-conditioned inference under the same HTP lock.
  ModelLease acquireModel();

  bool load(const std::string &modelPath, const std::string &dspLibDir,
            int nCtx, int nThreads);

  bool isReady() const { return mReady.load(); }
  
  bool infer(int sessionId, const std::string &prompt, int maxTokens,
             TokenCallback onToken, DecodeMode mode = DecodeMode::AUTO);

  void destroySession(int sessionId);

  std::string getModelInfo() const;

private:
  struct SwapSlot {
    int sessionId = -1;
    size_t bytes = 0;
  };

  void saveActiveCache(int incomingSessionId);
  bool restoreCache(int sessionId, const std::vector<int32_t> &history);
  bool clearSwapSlot(size_t slot);
  void clearSwapSlots();
  void resetCache();

  mutable std::mutex mMutex;
  std::atomic<bool> mReady{false};
  std::shared_ptr<llama_model> mModel;
  llama_context *mCtx = nullptr;
  std::string mModelPath;
  std::string mDspLibDir;

  std::unordered_map<int, std::vector<int32_t>> mSessions;
  std::array<SwapSlot, 2> mSwapSlots{};
  size_t mNextSwapSlot = 0;
  int mActiveSessionId = -1;
};

}  // namespace miniv::ai
