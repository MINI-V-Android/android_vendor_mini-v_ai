#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace miniv::ai {

struct VisionImage {
  std::string streamId;
  int64_t frameId;
  std::vector<uint8_t> jpeg;
};

class VlmEngine {
public:
  VlmEngine();
  ~VlmEngine();
  void unload();

  // Called by a single worker. An empty result indicates successful completion.
  std::string infer(const std::string& requestId, const std::string& question,
                    int maxTokens, const std::vector<VisionImage>& evidence,
                    const std::atomic<bool>& cancelled,
                    std::chrono::steady_clock::time_point submitted,
                    const std::function<bool(const std::string&)>& onToken,
                    const std::function<bool()>& awaitHtp = {});

private:
  struct Models;
  std::unique_ptr<Models> mModels;
};

}  // namespace miniv::ai
