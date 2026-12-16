#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace miniv::ai {

inline constexpr int kEyesOnImageSize = 640;
inline constexpr std::size_t kEyesOnRgbaBytes = kEyesOnImageSize * kEyesOnImageSize * 4;

struct EyesOnBox {
  int class_id;
  float confidence;
  float left;
  float top;
  float right;
  float bottom;
};

class EyesOnDetector {
 public:
  EyesOnDetector(const char* model_path, const char* ort_path, const char* qnn_path);
  ~EyesOnDetector();
  std::vector<EyesOnBox> detect(const std::uint8_t* rgba, std::int64_t& inference_ns);

 private:
  struct Runtime;
  std::unique_ptr<Runtime> runtime_;
};

}  // namespace miniv::ai
