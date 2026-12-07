#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_model;
struct llama_context;

namespace miniv::ai {

enum class DecodeMode {
  AUTO = 0,
  MULTI = 1,
  SINGLE = 2,
};

class NpuLLMEngine {
public:
  using TokenCallback = std::function<void(const std::string &tokenText)>;

  ~NpuLLMEngine();

  bool load(const std::string &modelPath, const std::string &dspLibDir,
            int nCtx, int nThreads);

  bool isReady() const { return mReady.load(); }
  
  bool infer(int sessionId, const std::string &prompt, int maxTokens,
             TokenCallback onToken, DecodeMode mode = DecodeMode::AUTO);

  void destroySession(int sessionId);

  std::string getModelInfo() const;

private:
  void resetCache();

  mutable std::mutex mMutex;
  std::atomic<bool> mReady{false};
  llama_model *mModel = nullptr;
  llama_context *mCtx = nullptr;
  std::string mModelPath;
  std::string mDspLibDir;

  std::unordered_map<int, std::vector<int32_t>> mSessions;
  int mActiveSessionId = -1;
};

}  // namespace miniv::ai
