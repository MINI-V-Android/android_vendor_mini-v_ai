#include "eyeson_detector.h"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <tuple>

#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"

namespace miniv::ai {
namespace {

constexpr int kSize = kEyesOnImageSize;
constexpr int kClasses = 80;
constexpr int kPixels = kSize * kSize;
constexpr int kOutputCount = 9;
constexpr int kMaxBoxes = 100;
constexpr float kConfidence = 0.25f;
constexpr float kIou = 0.45f;

const float* tensor(const Ort::Value& value, int channels, int grid) {
  const auto info = value.GetTensorTypeAndShapeInfo();
  if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      info.GetShape() != std::vector<int64_t>{1, channels, grid, grid}) {
    throw std::runtime_error("Unexpected YOLOv6n output shape or type");
  }
  return value.GetTensorData<float>();
}

float area(const EyesOnBox& box) {
  return std::max(0.0f, box.right - box.left) * std::max(0.0f, box.bottom - box.top);
}

float iou(const EyesOnBox& a, const EyesOnBox& b) {
  const float overlap = std::max(0.0f, std::min(a.right, b.right) - std::max(a.left, b.left)) *
                        std::max(0.0f, std::min(a.bottom, b.bottom) - std::max(a.top, b.top));
  const float total = area(a) + area(b) - overlap;
  return total > 0 ? overlap / total : 0;
}

float clip(float coordinate) {
  return std::clamp(coordinate, 0.0f, static_cast<float>(kSize));
}

std::vector<EyesOnBox> decode(const std::vector<Ort::Value>& outputs) {
  std::vector<EyesOnBox> candidates;
  for (int branch = 0; branch < 3; ++branch) {
    const int stride = 8 << branch;
    const int grid = kSize / stride;
    const int cells = grid * grid;
    const float* boxes = tensor(outputs[branch * 3], 4, grid);
    const float* scores = tensor(outputs[branch * 3 + 1], kClasses, grid);
    const float* score_sum = tensor(outputs[branch * 3 + 2], 1, grid);
    for (int offset = 0; offset < cells; ++offset) {
      if (score_sum[offset] < kConfidence) continue;
      int best_class = -1;
      float confidence = kConfidence;
      for (int class_id = 0; class_id < kClasses; ++class_id) {
        const float score = scores[class_id * cells + offset];
        if (std::isfinite(score) && score > confidence) {
          confidence = score;
          best_class = class_id;
        }
      }
      if (best_class < 0) continue;
      const float x = (offset % grid + 0.5f) * stride;
      const float y = (offset / grid + 0.5f) * stride;
      const EyesOnBox box{best_class, confidence,
          clip(x - boxes[offset] * stride), clip(y - boxes[cells + offset] * stride),
          clip(x + boxes[2 * cells + offset] * stride),
          clip(y + boxes[3 * cells + offset] * stride)};
      if (area(box) > 0) candidates.push_back(box);
    }
  }
  std::sort(candidates.begin(), candidates.end(), [](const EyesOnBox& a, const EyesOnBox& b) {
    if (a.confidence != b.confidence) return a.confidence > b.confidence;
    return std::tie(a.class_id, a.left, a.top, a.right, a.bottom) <
           std::tie(b.class_id, b.left, b.top, b.right, b.bottom);
  });
  std::vector<EyesOnBox> selected;
  for (const auto& box : candidates) {
    if (std::none_of(selected.begin(), selected.end(), [&box](const EyesOnBox& previous) {
          return previous.class_id == box.class_id && iou(previous, box) > kIou;
        })) {
      selected.push_back(box);
      if (selected.size() == kMaxBoxes) break;
    }
  }
  return selected;
}

}  // namespace

struct EyesOnDetector::Runtime {
  // libonnxruntime is opened once and kept resident for the process lifetime.
  static void initializeOrt(const char* path) {
    static const bool loaded = [path] {
      void* library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
      if (!library) throw std::runtime_error(dlerror());
      auto get_api = reinterpret_cast<decltype(&OrtGetApiBase)>(dlsym(library, "OrtGetApiBase"));
      const OrtApi* api = get_api ? get_api()->GetApi(ORT_API_VERSION) : nullptr;
      if (!api) {
        dlclose(library);
        throw std::runtime_error("ONNX Runtime C API version mismatch");
      }
      Ort::InitApi(api);
      return true;
    }();
    (void)loaded;
  }

  Runtime(const char* model_path, const char* ort_path, const char* qnn_path) {
    initializeOrt(ort_path);
    environment = Ort::Env(ORT_LOGGING_LEVEL_WARNING, "EyesOn");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(2);
    options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
    options.AppendExecutionProvider("QNN", {
        {"backend_path", qnn_path}, {"htp_arch", "73"}, {"enable_htp_fp16_precision", "1"},
    });
    session = Ort::Session(environment, model_path, options);
    const auto input_names = session.GetInputNames();
    const auto output_names = session.GetOutputNames();
    if (input_names != std::vector<std::string>{"image_arrays"} ||
        output_names.size() != kOutputCount) {
      throw std::runtime_error("Unexpected EyesOn YOLOv6n graph");
    }
    for (std::size_t index = 0; index < output_names.size(); ++index) {
      names[index] = output_names[index];
      output_names_raw[index] = names[index].c_str();
    }
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    constexpr std::array<int64_t, 4> shape{1, 3, kSize, kSize};
    input = Ort::Value::CreateTensor<float>(memory, rgb.data(), rgb.size(), shape.data(), shape.size());
  }

  Ort::Env environment{nullptr};
  Ort::Session session{nullptr};
  std::vector<float> rgb = std::vector<float>(3 * kPixels);
  Ort::Value input{nullptr};
  std::array<std::string, kOutputCount> names;
  std::array<const char*, kOutputCount> output_names_raw{};
};

EyesOnDetector::EyesOnDetector(const char* model_path, const char* ort_path, const char* qnn_path)
    : runtime_(std::make_unique<Runtime>(model_path, ort_path, qnn_path)) {}

EyesOnDetector::~EyesOnDetector() = default;

std::vector<EyesOnBox> EyesOnDetector::detect(const std::uint8_t* rgba, std::int64_t& inference_ns) {
  auto& state = *runtime_;
  for (int channel = 0; channel < 3; ++channel) {
    for (int index = 0; index < kPixels; ++index) {
      state.rgb[channel * kPixels + index] = rgba[4 * index + channel] / 255.0f;
    }
  }
  constexpr const char* input_name = "image_arrays";
  const auto started = std::chrono::steady_clock::now();
  auto outputs = state.session.Run(Ort::RunOptions{nullptr}, &input_name, &state.input, 1,
                                   state.output_names_raw.data(), state.output_names_raw.size());
  inference_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                     std::chrono::steady_clock::now() - started).count();
  return decode(outputs);
}

}  // namespace miniv::ai
