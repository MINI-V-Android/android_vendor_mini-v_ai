#include "qnn_vision_encoder.h"

#include "eyeson_ort.h"
#include <miniv-mtmd/mtmd.h>

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace miniv::ai {
namespace {

constexpr char kOrt[] = "/vendor/lib64/eyeson/libonnxruntime.so";
constexpr char kQnnGpu[] = "/vendor/lib64/eyeson/libQnnGpu.so";
constexpr char kModel[] = "/data/vendor/miniv_ai/models/vision-616x448-adreno.onnx";
constexpr char kWeights[] = "/data/vendor/miniv_ai/models/vision-616x448-fp16.weights";
constexpr char kInput[] = "pixels_in_window_order";
constexpr int kWidth = 616;
constexpr int kHeight = 448;
constexpr int kPatch = 14;
constexpr int kMerge = 2;
constexpr int kWindow = 4;
constexpr int kChannels = 3;
constexpr int kVisionWidth = 2048;
constexpr int kPositions = (kWidth / kPatch) * (kHeight / kPatch);
constexpr int kImageTokens = kPositions / (kMerge * kMerge);
constexpr int kPatchValues = kChannels * kPatch * kPatch;
constexpr std::array<int64_t, 2> kInputShape{kPositions, kPatchValues};

std::vector<Ort::Float16_t> packPatches(const float* rgb) {
  std::vector<Ort::Float16_t> patches;
  patches.reserve(kPositions * kPatchValues);
  constexpr int mergedWidth = kWidth / (kPatch * kMerge);
  constexpr int mergedHeight = kHeight / (kPatch * kMerge);

  // The exported model groups equal-sized windows. Pack full windows first,
  // then the 2-column edge windows, and use channel-first pixels within each patch.
  for (const int windowWidth : {kWindow, mergedWidth % kWindow}) {
    for (int by = 0; by < mergedHeight; by += kWindow) {
      for (int bx = 0; bx < mergedWidth; bx += kWindow) {
        if (std::min(kWindow, mergedWidth - bx) != windowWidth) continue;
        for (int y = by; y < by + kWindow; ++y) {
          for (int x = bx; x < bx + windowWidth; ++x) {
            for (int dy = 0; dy < kMerge; ++dy) {
              for (int dx = 0; dx < kMerge; ++dx) {
                const int top = (y * kMerge + dy) * kPatch;
                const int left = (x * kMerge + dx) * kPatch;
                for (int c = 0; c < kChannels; ++c) {
                  for (int py = top; py < top + kPatch; ++py) {
                    for (int px = left; px < left + kPatch; ++px) {
                      patches.push_back(Ort::Float16_t(rgb[(py * kWidth + px) * kChannels + c]));
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  return patches;
}

}  // namespace

struct QnnVisionEncoder::Runtime {
  Runtime() {
    initializeEyesOnOrt(kOrt);
    environment = Ort::Env(ORT_LOGGING_LEVEL_WARNING, "EyesOnVision");
    Ort::SessionOptions options;
    options.SetGraphOptimizationLevel(ORT_ENABLE_EXTENDED);
    options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
    options.AppendExecutionProvider("QNN", {
        {"backend_path", kQnnGpu}, {"offload_graph_io_quantization", "0"},
    });
    session = Ort::Session(environment, kModel, options);
    const auto inputs = session.GetInputNames();
    const auto outputs = session.GetOutputNames();
    if (inputs != std::vector<std::string>{kInput} || outputs.size() != 1) {
      throw std::runtime_error("unexpected QNN vision tensor names");
    }
    const auto type = session.GetInputTypeInfo(0);
    const auto input = type.GetTensorTypeAndShapeInfo();
    if (input.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ||
        input.GetShape() != std::vector<int64_t>(kInputShape.begin(), kInputShape.end())) {
      throw std::runtime_error("unexpected QNN vision input shape");
    }
    outputName = outputs.front();
  }

  Ort::Env environment{nullptr};
  Ort::Session session{nullptr};
  std::string outputName;
};

QnnVisionEncoder::QnnVisionEncoder() : mRuntime(std::make_unique<Runtime>()) {}
QnnVisionEncoder::~QnnVisionEncoder() = default;

bool QnnVisionEncoder::filesAvailable() {
  return access(kModel, R_OK) == 0 && access(kWeights, R_OK) == 0 &&
         access(kOrt, R_OK) == 0 && access(kQnnGpu, R_OK) == 0;
}

bool QnnVisionEncoder::supports(const mtmd_input_chunk* chunk) {
  int width = 0, height = 0;
  return mtmd_input_chunk_get_n_tokens(chunk) == kImageTokens &&
         miniv_mtmd_get_rgb(chunk, &width, &height) && width == kWidth && height == kHeight;
}

std::vector<float> QnnVisionEncoder::encode(const mtmd_input_chunk* chunk) {
  int width = 0, height = 0;
  const auto* rgb = miniv_mtmd_get_rgb(chunk, &width, &height);
  if (!rgb || width != kWidth || height != kHeight) {
    throw std::runtime_error("unsupported QNN vision shape");
  }
  auto patches = packPatches(rgb);
  const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  auto input = Ort::Value::CreateTensor<Ort::Float16_t>(
      memory, patches.data(), patches.size(), kInputShape.data(), kInputShape.size());
  const char* inputName = kInput;
  const char* outputName = mRuntime->outputName.c_str();
  const auto outputs = mRuntime->session.Run(Ort::RunOptions{nullptr}, &inputName, &input, 1,
                                              &outputName, 1);
  const auto info = outputs.front().GetTensorTypeAndShapeInfo();
  if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ||
      info.GetShape() != std::vector<int64_t>{kImageTokens, kVisionWidth}) {
    throw std::runtime_error("unexpected QNN vision embedding shape");
  }
  const auto* encoded = outputs.front().GetTensorData<Ort::Float16_t>();
  std::vector<float> result(kImageTokens * kVisionWidth);
  for (size_t i = 0; i < result.size(); ++i) {
    const float value = encoded[i].ToFloat();
    if (!std::isfinite(value)) throw std::runtime_error("non-finite QNN vision embedding");
    result[i] = value;
  }
  return result;
}

}  // namespace miniv::ai
