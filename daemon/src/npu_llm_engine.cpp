#include "npu_llm_engine.h"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <memory>
#include <span>

#include <android/log.h>
#include <unistd.h>

#include "ggml-backend.h"
#include "llama.h"

#define LOG_TAG "NpuLLMEngine"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace miniv::ai {
namespace {

constexpr char kHexagonDevice[] = "HTP0:0";
constexpr uint32_t kBatchSize = 128;
constexpr llama_seq_id kSequence = 0;

using Batch = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>;

std::vector<llama_token> tokenize(const llama_vocab *vocab, const std::string &text,
                                  bool addSpecial) {
  if (text.size() > INT32_MAX) return {};
  const auto size = static_cast<int32_t>(text.size());
  const int32_t required = llama_tokenize(vocab, text.data(), size, nullptr, 0,
                                          addSpecial, true);
  if (required >= 0 || required == INT32_MIN) return {};

  std::vector<llama_token> tokens(-required);
  const int32_t count = llama_tokenize(vocab, text.data(), size, tokens.data(),
                                       -required, addSpecial, true);
  if (count <= 0) return {};
  tokens.resize(count);
  return tokens;
}

std::string tokenToPiece(const llama_vocab *vocab, llama_token token) {
  char buffer[256];
  const int32_t size = llama_token_to_piece(vocab, token, buffer, sizeof(buffer), 0, true);
  if (size >= 0) return std::string(buffer, size);
  if (size == INT32_MIN) return {};

  std::string piece(-size, '\0');
  const int32_t count = llama_token_to_piece(vocab, token, piece.data(), -size, 0, true);
  if (count <= 0) return {};
  piece.resize(count);
  return piece;
}

bool decode(llama_context *ctx, llama_batch_ext *batch, std::span<const llama_token> tokens,
            llama_pos firstPosition, bool lastLogits) {
  const size_t batchSize = llama_n_batch(ctx);
  for (size_t offset = 0; offset < tokens.size(); offset += batchSize) {
    llama_batch_ext_clear(batch);
    for (size_t i = offset; i < std::min(offset + batchSize, tokens.size()); ++i) {
      const int32_t index = llama_batch_ext_add_token(batch, kSequence, tokens[i]);
      const llama_pos position = firstPosition + static_cast<llama_pos>(i);
      if (index < 0 || !llama_batch_ext_set_pos(batch, index, &position) ||
          !llama_batch_ext_set_output_logits(batch, index,
                                            lastLogits && i + 1 == tokens.size())) {
        return false;
      }
    }

    const int status = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_synchronize(ctx);
    if (status != 0) {
      LOGE("llama_process failed at position %d: %d", firstPosition, status);
      return false;
    }
  }
  return true;
}

}  // namespace

NpuLLMEngine::~NpuLLMEngine() {
  if (mCtx) llama_free(mCtx);
  if (mModel) llama_model_free(mModel);
  if (!mDspLibDir.empty()) llama_backend_free();
}

bool NpuLLMEngine::load(const std::string &modelPath, const std::string &dspLibDir,
                        int nCtx, int nThreads) {
  std::lock_guard lock(mMutex);
  if (nCtx <= 0 || nThreads <= 0 || dspLibDir.empty() ||
      access(modelPath.c_str(), R_OK) != 0) {
    LOGE("Invalid model configuration or unreadable GGUF: %s", modelPath.c_str());
    return false;
  }

  if (mDspLibDir.empty()) {
    // The linked registry reads the device selection and precision on first use.
    if (setenv("GGML_HEXAGON_DEVICES", kHexagonDevice, 1) != 0 ||
        setenv("GGML_HEXAGON_LIBHTP_DIR", dspLibDir.c_str(), 1) != 0 ||
        setenv("ADSP_LIBRARY_PATH", dspLibDir.c_str(), 1) != 0 ||
        setenv("CDSP_LIBRARY_PATH", dspLibDir.c_str(), 1) != 0 ||
        setenv("GGML_HEXAGON_MM_SELECT", "2", 1) != 0 ||
        setenv("GGML_HEXAGON_OPLOWER", "0", 1) != 0) {
      LOGE("Could not configure the Hexagon backend");
      return false;
    }
    llama_backend_init();
    mDspLibDir = dspLibDir;
  } else if (mDspLibDir != dspLibDir) {
    LOGE("Changing the DSP library directory requires a daemon restart");
    return false;
  }

  ggml_backend_dev_t htp = ggml_backend_dev_by_name(kHexagonDevice);
  if (!htp) {
    LOGE("Required Hexagon device %s is unavailable", kHexagonDevice);
    return false;
  }

  ggml_backend_dev_t devices[] = {htp, nullptr};
  auto modelParams = llama_model_default_params();
  modelParams.devices = devices;
  modelParams.n_gpu_layers = -1;
  modelParams.split_mode = LLAMA_SPLIT_MODE_NONE;
  modelParams.load_mode = LLAMA_LOAD_MODE_NONE;
  std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
      llama_model_load_from_file(modelPath.c_str(), modelParams), llama_model_free);
  if (!model) return false;

  auto ctxParams = llama_context_default_params();
  ctxParams.n_ctx = nCtx;
  ctxParams.n_seq_max = 1;
  ctxParams.n_batch = std::min(static_cast<uint32_t>(nCtx), kBatchSize);
  ctxParams.n_ubatch = ctxParams.n_batch;
  ctxParams.n_threads = nThreads;
  ctxParams.n_threads_batch = nThreads;
  std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
      llama_init_from_model(model.get(), ctxParams), llama_free);
  if (!ctx || !llama_get_memory(ctx.get())) {
    LOGE("Could not initialize the N=1 model context");
    return false;
  }

  const llama_vocab *vocab = llama_model_get_vocab(model.get());
  llama_token warmup = llama_vocab_bos(vocab);
  if (warmup == LLAMA_TOKEN_NULL) warmup = 0;
  Batch batch(llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
  if (!batch || !decode(ctx.get(), batch.get(), {&warmup, 1}, 0, true)) {
    LOGE("Hexagon warm-up failed");
    return false;
  }
  batch.reset();

  if (mCtx) llama_free(mCtx);
  if (mModel) llama_model_free(mModel);
  mCtx = ctx.release();
  mModel = model.release();
  mModelPath = modelPath;
  mSessions.clear();
  resetCache();
  mReady.store(true);
  LOGI("Ready: model=%s device=%s seq=1 mm_select=2 oplower=0", modelPath.c_str(),
       kHexagonDevice);
  return true;
}

bool NpuLLMEngine::infer(int sessionId, const std::string &prompt, int maxTokens,
                         TokenCallback onToken, DecodeMode mode) {
  std::lock_guard lock(mMutex);
  if (!mCtx || prompt.empty() || maxTokens <= 0) return false;
  if (mode == DecodeMode::MULTI) {
    LOGE("Multi-sequence requests are unavailable in the N=1 build");
    return false;
  }

  const bool sessionless = sessionId < 0;
  const auto previous = mSessions.find(sessionId);
  const size_t historySize = previous == mSessions.end() ? 0 : previous->second.size();
  const llama_vocab *vocab = llama_model_get_vocab(mModel);
  const auto promptTokens = tokenize(vocab, prompt, historySize == 0);
  const size_t capacity = llama_n_ctx_seq(mCtx);
  if (promptTokens.empty() || historySize + promptTokens.size() >= capacity) {
    LOGE("Prompt cannot fit in the remaining context for session %d", sessionId);
    return false;
  }

  Batch batch(llama_batch_ext_init(mCtx), llama_batch_ext_free);
  std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
      llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free);
  if (!batch || !sampler) return false;
  llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_k(40));
  llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_p(0.9f, 1));
  llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(0.7f));
  llama_sampler_chain_add(sampler.get(), llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

  if (sessionless || sessionId != mActiveSessionId) {
    resetCache();
    // Store token IDs so cold replay preserves the original token boundaries.
    if (historySize > 0 && !decode(mCtx, batch.get(), previous->second, 0, false)) {
      resetCache();
      return false;
    }
  }

  if (!decode(mCtx, batch.get(), promptTokens, static_cast<llama_pos>(historySize), true)) {
    resetCache();
    return false;
  }

  const size_t promptEnd = historySize + promptTokens.size();
  const size_t limit = std::min(static_cast<size_t>(maxTokens), capacity - promptEnd);
  std::vector<llama_token> generated;
  generated.reserve(limit);
  for (size_t step = 0; step < limit; ++step) {
    const llama_token id = llama_sampler_sample(sampler.get(), mCtx, -1);
    if (llama_vocab_is_eog(vocab, id)) break;

    const auto piece = tokenToPiece(vocab, id);
    if (onToken && !piece.empty()) onToken(piece);
    if (!decode(mCtx, batch.get(), {&id, 1}, static_cast<llama_pos>(promptEnd + step),
                step + 1 < limit)) {
      resetCache();
      return false;
    }
    generated.push_back(id);
  }

  if (sessionless) {
    resetCache();
  } else {
    auto &history = mSessions[sessionId];
    history.insert(history.end(), promptTokens.begin(), promptTokens.end());
    history.insert(history.end(), generated.begin(), generated.end());
    mActiveSessionId = sessionId;
  }
  return true;
}

void NpuLLMEngine::resetCache() {
  llama_memory_clear(llama_get_memory(mCtx), true);
  mActiveSessionId = -1;
}

void NpuLLMEngine::destroySession(int sessionId) {
  if (sessionId < 0) return;
  std::lock_guard lock(mMutex);
  if (sessionId == mActiveSessionId) resetCache();
  mSessions.erase(sessionId);
}

std::string NpuLLMEngine::getModelInfo() const {
  std::lock_guard lock(mMutex);
  return mModel ? mModelPath : "not loaded";
}

}  // namespace miniv::ai
