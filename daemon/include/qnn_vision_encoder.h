#pragma once

#include <memory>
#include <vector>

struct mtmd_input_chunk;

namespace miniv::ai {

class QnnVisionEncoder {
public:
  QnnVisionEncoder();
  ~QnnVisionEncoder();

  static bool filesAvailable();
  static bool supports(const mtmd_input_chunk* chunk);
  std::vector<float> encode(const mtmd_input_chunk* chunk);

private:
  struct Runtime;
  std::unique_ptr<Runtime> mRuntime;
};

}  // namespace miniv::ai
