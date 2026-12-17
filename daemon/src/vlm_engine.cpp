#include "vlm_engine.h"

#include "ggml-backend.h"
#include "llama.h"
#include "miniv_log.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "qnn_vision_encoder.h"

#include <android/log.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace miniv::ai {
namespace {

using Clock = std::chrono::steady_clock;
constexpr char kModel[] = "/data/vendor/miniv_ai/models/eyeson-qwen2.5-vl-3b.gguf";
constexpr char kProjector[] = "/data/vendor/miniv_ai/models/eyeson-qwen2.5-vl-3b-mmproj.gguf";
constexpr char kBackendFile[] = "/data/vendor/miniv_ai/vlm-backend";
constexpr char kTag[] = "EyesOnVLM";
constexpr int kContext = 2048;
constexpr int kBatch = 512;
constexpr int kImageTokens = 384;
// The fuxi GPU compiler goes through a several-GiB temporary allocation.
// Reserve room for the 3B decoder and its prefill graph after finalization.
constexpr long long kQnnCompileMemoryKb = 6500000;
constexpr long long kQnnDecoderLoadMemoryKb = 3500000;
constexpr long long kQnnPrefillMemoryKb = 650000;

long long availableMemoryKb() {
  std::ifstream stats("/proc/meminfo");
  std::string key;
  while (stats >> key) {
    if (key == "MemAvailable:") {
      long long value = 0;
      return (stats >> value) ? value : 0;
    }
    std::string rest;
    std::getline(stats, rest);
  }
  return 0;
}

long long usSince(Clock::time_point start) {
  return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
}

std::string backendProfile() {
  const char* forTest = std::getenv("MINIV_EYESON_VLM_BACKEND");
  if (forTest) return forTest;
  std::ifstream config(kBackendFile);
  std::string profile;
  if (config >> profile && profile.size() <= 8) return profile;
  return "gpu";
}

std::string tokenPiece(const llama_vocab* vocab, llama_token token) {
  std::string text(256, '\0');
  int size = llama_token_to_piece(vocab, token, text.data(), text.size(), 0, false);
  if (size < 0) {
    text.resize(-size);
    size = llama_token_to_piece(vocab, token, text.data(), text.size(), 0, false);
  }
  if (size <= 0) return {};
  text.resize(size);
  return text;
}

// Binder strings require well-formed Unicode. A token can end mid-UTF-8 character.
size_t completeUtf8(const std::string& text) {
  size_t offset = 0;
  while (offset < text.size()) {
    const auto first = static_cast<uint8_t>(text[offset]);
    const size_t length = first < 0x80 ? 1 : first >= 0xf0 ? 4 : first >= 0xe0 ? 3 : 2;
    if (length > text.size() - offset) break;
    offset += length;
  }
  return offset;
}

}  // namespace

struct VlmEngine::Models {
  struct CachedImage {
    std::vector<uint8_t> jpeg;
    std::vector<float> embedding;
  };

  Models(std::string profile, bool requestQnn)
      : profile(std::move(profile)), requestQnn(requestQnn) {}

  std::string load(long long& qnnLoadUs, const std::string& requestId) {
    const bool gpu = profile == "gpu";
    const bool split = profile == "split";
    if (!gpu && !split && profile != "cpu") return "invalid_backend";
    // Finalization temporarily needs more memory than a running QNN session.
    // Finish it before loading the language model or allocating its KV cache.
    if (requestQnn) {
      const auto start = Clock::now();
      try {
        if (availableMemoryKb() < kQnnCompileMemoryKb) {
          throw std::runtime_error("low_memory_before_qnn_compile");
        }
        qnnVision = std::make_unique<QnnVisionEncoder>();
        if (availableMemoryKb() < kQnnDecoderLoadMemoryKb) {
          throw std::runtime_error("low_memory_after_qnn_compile");
        }
      } catch (const std::exception& error) {
        qnnVision.reset();
        MinivWorkloadLog(ANDROID_LOG_WARN, kTag, false,
                         "query=%s event=qnn_load_fallback reason=%s", requestId.c_str(), error.what());
      }
      qnnLoadUs = usSince(start);
    }

    auto textDevice = (gpu || split)
        ? ggml_backend_dev_by_name(split ? "HTP0:0" : "GPUOpenCL") : nullptr;
    auto visionDevice = (gpu || split) && !qnnVision
        ? ggml_backend_dev_by_name("GPUOpenCL") : nullptr;
    if ((gpu || split) && (!textDevice || (!qnnVision && !visionDevice))) return "backend_unavailable";

    ggml_backend_dev_t devices[] = {textDevice, nullptr};
    auto params = llama_model_default_params();
    params.devices = devices;
    params.n_gpu_layers = textDevice ? -1 : 0;
    params.split_mode = LLAMA_SPLIT_MODE_NONE;
    model.reset(llama_model_load_from_file(kModel, params));
    if (!model) return "model_load_failed";

    if (split && visionDevice) {
      visionBackend.reset(ggml_backend_dev_init(visionDevice, nullptr));
      if (!visionBackend) return "backend_unavailable";
    }
    auto visionParams = mtmd_context_params_default();
    visionParams.device = visionDevice;
    visionParams.use_gpu = visionDevice != nullptr;
    visionParams.warmup = false;
    visionParams.n_threads = 4;
    visionParams.image_min_tokens = 32;
    visionParams.image_max_tokens = kImageTokens;
    // The library's debug output can contain prompt text. Report our own stage
    // failures and device selections instead.
    mtmd_log_set([](ggml_log_level, const char*, void*) {}, nullptr);
    projector.reset(qnnVision ? miniv_mtmd_init_external(kProjector, model.get(), visionParams)
                              : mtmd_init_from_file(kProjector, model.get(), visionParams));
    if (!projector || !mtmd_support_vision(projector.get())) return "projector_load_failed";

    MinivWorkloadLog(ANDROID_LOG_INFO, kTag, false, "backend_profile=%s requested_decoder=%s requested_projector=%s",
                     profile.c_str(), textDevice ? ggml_backend_dev_name(textDevice) : "CPU",
                     qnnVision ? "QNN_GPU" : visionDevice ? ggml_backend_dev_name(visionDevice) : "CPU");
    return {};
  }

  std::string profile;
  std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
  std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> visionBackend{nullptr, ggml_backend_free};
  mtmd::context_ptr projector;
  bool requestQnn;
  std::unique_ptr<QnnVisionEncoder> qnnVision;
  std::array<CachedImage, 2> images;
  size_t nextImage = 0;
};

VlmEngine::VlmEngine() = default;
VlmEngine::~VlmEngine() = default;
void VlmEngine::unload() { mModels.reset(); }

std::string VlmEngine::infer(const std::string& requestId, const std::string& question,
                            int maxTokens, const std::vector<VisionImage>& evidence,
                            const std::atomic<bool>& cancelled, Clock::time_point submitted,
                            const std::function<bool(const std::string&)>& onToken,
                            const std::function<bool()>& awaitHtp) {
  VlmBackendLogScope backendLog(requestId.c_str());
  const auto started = Clock::now();
  const auto queueUs = std::chrono::duration_cast<std::chrono::microseconds>(started - submitted).count();
  const auto profile = backendProfile();
  long long htpWaitUs = 0;
  long long modelUs = 0, jpegUs = 0, qnnLoadUs = 0, encodeUs = 0;
  long long imagePrefillUs = 0, textPrefillUs = 0, firstUs = -1, decodeUs = 0;
  size_t imageTokens = 0, qnnImages = 0;
  const char* encoder = "unloaded";
  int outputTokens = 0, cacheHits = 0;
  auto finish = [&](std::string status) {
    MinivWorkloadLog(status.empty() ? ANDROID_LOG_INFO : ANDROID_LOG_WARN, kTag, false,
        "query=%s status=%s backend=%s queue_us=%lld model_us=%lld jpeg_us=%lld image_encode_us=%lld "
        "prefill_us=%lld first_token_us=%lld decode_us=%lld htp_wait_us=%lld total_us=%lld images=%zu "
        "image_tokens=%zu embedding_hits=%d output_tokens=%d image_encoder=%s qnn_load_us=%lld qnn_images=%zu "
        "image_prefill_us=%lld text_prefill_us=%lld",
        requestId.c_str(), status.empty() ? "ok" : status.c_str(),
        mModels ? mModels->profile.c_str() : "unloaded", static_cast<long long>(queueUs),
        modelUs, jpegUs, encodeUs, imagePrefillUs + textPrefillUs, firstUs, decodeUs, htpWaitUs, usSince(submitted),
        evidence.size(), imageTokens, cacheHits, outputTokens, encoder, qnnLoadUs, qnnImages,
        imagePrefillUs, textPrefillUs);
    return status;
  };

  auto admitDecode = [&] {
    if (cancelled.load()) return false;
    if (profile != "split" || !awaitHtp) return true;
    const auto waiting = Clock::now();
    const bool admitted = awaitHtp();
    htpWaitUs += usSince(waiting);
    return admitted;
  };

  if (evidence.empty() || evidence.size() > 2 || maxTokens <= 0) return finish("invalid_request");
  if (cancelled.load()) return finish("cancelled");
  const auto init = mtmd_helper_init_opt_default();
  const auto validationStarted = Clock::now();
  bool requestQnn = (profile == "gpu" || profile == "split") && QnnVisionEncoder::filesAvailable();
  for (const auto& image : evidence) {
    mtmd_helper_media_meta meta{};
    if (image.jpeg.size() < 4 || image.jpeg[0] != 0xff || image.jpeg[1] != 0xd8 ||
        mtmd_helper_get_media_meta(image.jpeg.data(), image.jpeg.size(), init, &meta) != 0 ||
        meta.type != MTMD_HELPER_MEDIA_TYPE_IMAGE || meta.width == 0 || meta.height == 0 ||
        static_cast<uint64_t>(meta.width) * meta.height > 2100000) {
      return finish("invalid_jpeg");
    }
    requestQnn = requestQnn && meta.width == 640 && meta.height == 480;
  }
  jpegUs = usSince(validationStarted);
  if (!mModels || mModels->profile != profile || mModels->requestQnn != requestQnn) {
    unload();
    auto models = std::make_unique<Models>(profile, requestQnn);
    if (!admitDecode()) return finish("cancelled");
    const auto start = Clock::now();
    auto error = models->load(qnnLoadUs, requestId);
    modelUs = usSince(start) - qnnLoadUs;
    if (!error.empty()) return finish(error);
    mModels = std::move(models);
  }

  if (!admitDecode()) return finish("cancelled");
  encoder = mModels->qnnVision ? "qnn_gpu" : "mtmd";
  if (mModels->qnnVision && availableMemoryKb() < kQnnPrefillMemoryKb) {
    auto status = finish("qnn_vision_low_memory");
    unload();
    return status;
  }
  auto params = llama_context_default_params();
  params.n_ctx = kContext;
  params.n_batch = kBatch;
  params.n_ubatch = kBatch;
  params.n_seq_max = 1;
  params.n_threads = 4;
  params.n_threads_batch = 4;
  std::unique_ptr<llama_context, decltype(&llama_free)> context(
      llama_init_from_model(mModels->model.get(), params), llama_free);
  if (!context) return finish("context_create_failed");

  auto* projector = mModels->projector.get();
  std::vector<mtmd::bitmap_ptr> bitmaps;
  std::vector<const mtmd_bitmap*> images;
  const auto jpegStarted = Clock::now();
  for (const auto& image : evidence) {
    MinivWorkloadLog(ANDROID_LOG_INFO, kTag, false, "query=%s evidence=%zu stream=%s frame=%lld bytes=%zu",
        requestId.c_str(), images.size(), image.streamId.c_str(),
        static_cast<long long>(image.frameId), image.jpeg.size());
    auto loaded = mtmd_helper_bitmap_init_from_buf(projector, image.jpeg.data(), image.jpeg.size(), false, init);
    if (!loaded.bitmap) return finish("jpeg_decode_failed");
    bitmaps.emplace_back(loaded.bitmap);
    images.push_back(bitmaps.back().get());
  }
  jpegUs += usSince(jpegStarted);

  const std::string marker = mtmd_get_marker(projector);
  if (question.find(marker) != std::string::npos || question.find("<|") != std::string::npos) {
    return finish("reserved_prompt_marker");
  }
  std::string prompt = "<|im_start|>system\nAnswer in the question's language using the selected images. "
      "If the images do not answer the question, say what evidence is missing. "
      "Answer briefly.<|im_end|>\n<|im_start|>user\n";
  for (size_t index = 0; index < images.size(); ++index) {
    prompt += "Image " + std::to_string(index + 1) + ": " + marker + "\n";
  }
  prompt += question + "<|im_end|>\n<|im_start|>assistant\n";
  const mtmd_input_text input{prompt.data(), prompt.size(), true, true};
  mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
  if (mtmd_tokenize(projector, chunks.get(), &input, images.data(), images.size()) != 0) {
    return finish("tokenize_failed");
  }
  if (mtmd_helper_get_n_tokens(chunks.get()) + maxTokens > llama_n_ctx(context.get())) {
    return finish("context_budget_exceeded");
  }

  llama_pos pos = 0;
  size_t imageIndex = 0;
  const auto count = mtmd_input_chunks_size(chunks.get());
  for (size_t index = 0; index < count; ++index) {
    if (cancelled.load()) return finish("cancelled");
    const auto* chunk = mtmd_input_chunks_get(chunks.get(), index);
    if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
      const auto& jpeg = evidence.at(imageIndex++).jpeg;
      const size_t tokens = mtmd_input_chunk_get_n_tokens(chunk);
      imageTokens += tokens;
      const size_t samples = tokens * llama_model_n_embd_inp(mModels->model.get());
      if (samples == 0 || tokens > kBatch) return finish("image_budget_exceeded");
      auto hit = std::find_if(mModels->images.begin(), mModels->images.end(),
          [&](const Models::CachedImage& cached) {
            return cached.embedding.size() == samples && cached.jpeg == jpeg;
          });
      float* embedding = nullptr;
      if (hit != mModels->images.end()) {
        embedding = hit->embedding.data();
        ++cacheHits;
      } else {
        const auto start = Clock::now();
        std::vector<float> encoded;
        if (mModels->qnnVision) {
          try {
            encoded = mModels->qnnVision->encode(chunk);
            if (encoded.size() != samples) throw std::runtime_error("QNN embedding size mismatch");
            ++qnnImages;
          } catch (const std::exception& error) {
            MinivWorkloadLog(ANDROID_LOG_WARN, kTag, false,
                             "query=%s event=qnn_encode_error reason=%s", requestId.c_str(), error.what());
            return finish("qnn_image_encode_failed");
          }
        } else {
          if (mtmd_encode_chunk(projector, chunk) != 0) return finish("image_encode_failed");
          const auto* result = mtmd_get_output_embd(projector);
          if (!result) return finish("image_encode_failed");
          encoded.assign(result, result + samples);
        }
        auto& slot = mModels->images[mModels->nextImage++ % mModels->images.size()];
        slot.jpeg = jpeg;
        slot.embedding = std::move(encoded);
        embedding = slot.embedding.data();
        encodeUs += usSince(start);
      }
      if (!admitDecode()) return finish("cancelled");
      const auto start = Clock::now();
      if (mtmd_helper_decode_image_chunk(projector, context.get(), chunk, embedding, pos, 0,
                                        kBatch, &pos, nullptr, nullptr) != 0) {
        return finish("image_prefill_failed");
      }
      llama_synchronize(context.get());
      imagePrefillUs += usSince(start);
    } else {
      if (!admitDecode()) return finish("cancelled");
      const auto start = Clock::now();
      if (mtmd_helper_eval_chunk_single(projector, context.get(), chunk, pos, 0, kBatch,
                                        index + 1 == count, &pos) != 0) {
        return finish("text_prefill_failed");
      }
      llama_synchronize(context.get());
      textPrefillUs += usSince(start);
    }
  }

  const auto* vocab = llama_model_get_vocab(mModels->model.get());
  std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(llama_sampler_init_greedy(), llama_sampler_free);
  std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
      llama_batch_ext_init(context.get()), llama_batch_ext_free);
  if (!sampler || !batch) return finish("decode_setup_failed");

  const auto decodeStarted = Clock::now();
  std::string pending;
  for (; outputTokens < maxTokens; ++outputTokens) {
    if (cancelled.load()) return finish("cancelled");
    const auto token = llama_sampler_sample(sampler.get(), context.get(), -1);
    if (llama_vocab_is_eog(vocab, token)) break;
    pending += tokenPiece(vocab, token);
    const size_t ready = completeUtf8(pending);
    if (ready != 0) {
      if (firstUs < 0) firstUs = usSince(submitted);
      if (!onToken(pending.substr(0, ready))) return finish("client_disconnected");
      pending.erase(0, ready);
    }
    if (outputTokens + 1 == maxTokens) {
      ++outputTokens;
      break;
    }
    if (!admitDecode()) return finish("cancelled");
    llama_batch_ext_clear(batch.get());
    const int index = llama_batch_ext_add_token(batch.get(), 0, token);
    if (index < 0 || !llama_batch_ext_set_pos(batch.get(), index, &pos) ||
        !llama_batch_ext_set_output_logits(batch.get(), index, true) ||
        llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
      return finish("decode_failed");
    }
    llama_synchronize(context.get());
    ++pos;
  }
  decodeUs = usSince(decodeStarted);
  return finish(outputTokens > 0 ? "" : "empty_response");
}

}  // namespace miniv::ai
