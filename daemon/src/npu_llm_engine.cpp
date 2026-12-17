#include "npu_llm_engine.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <memory>
#include <span>

#include <android/log.h>
#include <sys/stat.h>
#include <unistd.h>

#include "ggml-backend.h"
#include "llama.h"
#include "miniv_log.h"

#define LOG_TAG "NpuLLMEngine"
#define LOGI(...) miniv::ai::MinivLog(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGW(...) miniv::ai::MinivLog(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#define LOGE(...) miniv::ai::MinivLog(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace miniv::ai {
namespace {

constexpr char kHexagonDevice[] = "HTP0:0";
constexpr llama_seq_id kSequence = 0;
constexpr size_t kMaxSwapFileBytes = 64 * 1024 * 1024;
constexpr size_t kSwapFileHeaderBytes = 3 * sizeof(uint32_t);

using Batch = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>;
using Clock = std::chrono::steady_clock;

std::string swapPath(size_t slot) {
  return "/data/vendor/miniv_ai/sessions/npu-kv-" + std::to_string(slot) + ".bin";
}

bool swapFileHasSize(const std::string &path, size_t bytes) {
  struct stat file;
  return lstat(path.c_str(), &file) == 0 && S_ISREG(file.st_mode) &&
         file.st_size == static_cast<off_t>(bytes);
}

long long elapsedUs(Clock::time_point start) {
  return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
}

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
  if (mCtx) {
    clearSwapSlots();
    llama_free(mCtx);
  }
  mModel.reset();
  if (!mDspLibDir.empty()) llama_backend_free();
}

NpuLLMEngine::ModelLease NpuLLMEngine::acquireModel() {
  std::unique_lock lock(mMutex);
  return {std::move(lock), mModelPath == kEyesOnLanguageModel ? mModel : nullptr, *this};
}

llama_context* NpuLLMEngine::ModelLease::beginVision() {
  // Chat can restore this sequence from its existing swap slot on the next turn.
  engine.saveActiveCache(-1);
  engine.resetCache();
  return engine.mCtx;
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
        setenv("GGML_HEXAGON_OPLOWER", "0", 1) != 0 ||
        setenv("GGML_HEXAGON_HOSTBUF", "0", 1) != 0) {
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
  modelParams.no_host = true;
  std::shared_ptr<llama_model> model(
      llama_model_load_from_file(modelPath.c_str(), modelParams), llama_model_free);
  if (!model) return false;

  auto ctxParams = llama_context_default_params();
  ctxParams.n_ctx = nCtx;
  ctxParams.n_seq_max = 1;
  ctxParams.n_batch = std::min(static_cast<uint32_t>(nCtx), kHtpLanguageBatchSize);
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
  mCtx = ctx.release();
  mModel = std::move(model);
  mModelPath = modelPath;
  mSessions.clear();
  clearSwapSlots();
  resetCache();
  mReady.store(true);
  LOGI("Ready: model=%s device=%s seq=1 mm_select=2 oplower=0", modelPath.c_str(),
       kHexagonDevice);
  return true;
}

bool NpuLLMEngine::infer(int sessionId, const std::string &prompt, int maxTokens,
                         TokenCallback onToken, DecodeMode mode) {
  const auto requestStart = Clock::now();
  std::lock_guard lock(mMutex);
  InferenceLogScope requestLog;
  if (!mCtx || prompt.empty() || maxTokens <= 0) return false;
  if (mode == DecodeMode::MULTI) {
    LOGE("Multi-sequence requests are unavailable in the N=1 build");
    return false;
  }

  const bool sessionless = sessionId < 0;
  const auto previous = mSessions.find(sessionId);
  const size_t historySize = previous == mSessions.end() ? 0 : previous->second.size();
  const llama_vocab *vocab = llama_model_get_vocab(mModel.get());
  const auto promptTokens = tokenize(vocab, prompt, historySize == 0);
  const size_t capacity = llama_n_ctx_seq(mCtx);
  if (promptTokens.empty() || historySize + promptTokens.size() >= capacity) {
    LOGE("Prompt cannot fit in the remaining context for session %d", sessionId);
    return false;
  }
  LOGI("Inference started: session=%d prompt_tokens=%zu history_tokens=%zu", sessionId,
       promptTokens.size(), historySize);

  Batch batch(llama_batch_ext_init(mCtx), llama_batch_ext_free);
  std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
      llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free);
  if (!batch || !sampler) return false;
  llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_k(40));
  llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_p(0.9f, 1));
  llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(0.7f));
  llama_sampler_chain_add(sampler.get(), llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

  if (sessionless || sessionId != mActiveSessionId) {
    saveActiveCache(sessionId);
    resetCache();
    if (historySize > 0 && !restoreCache(sessionId, previous->second)) {
      const auto start = Clock::now();
      if (!decode(mCtx, batch.get(), previous->second, 0, false)) {
        resetCache();
        return false;
      }
      LOGI("KV replay: session=%d tokens=%zu elapsed_us=%lld", sessionId, historySize,
           elapsedUs(start));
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
  long long firstTokenUs = -1;
  for (size_t step = 0; step < limit; ++step) {
    const llama_token id = llama_sampler_sample(sampler.get(), mCtx, -1);
    if (llama_vocab_is_eog(vocab, id)) break;

    const auto piece = tokenToPiece(vocab, id);
    if (!piece.empty()) {
      if (firstTokenUs < 0) firstTokenUs = elapsedUs(requestStart);
      if (onToken) onToken(piece);
    }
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
  LOGI("Inference completed: session=%d output_tokens=%zu first_token_us=%lld elapsed_us=%lld",
       sessionId, generated.size(), firstTokenUs, elapsedUs(requestStart));
  return true;
}

void NpuLLMEngine::saveActiveCache(int incomingSessionId) {
  const auto active = mSessions.find(mActiveSessionId);
  if (active == mSessions.end() || active->second.empty()) return;

  const auto start = Clock::now();
  const auto &history = active->second;
  const size_t stateBytes = llama_state_seq_get_size(mCtx, kSequence);
  // The file API also writes its magic, version, token count, and token IDs.
  const size_t fileOverhead = kSwapFileHeaderBytes + history.size() * sizeof(llama_token);
  if (stateBytes == 0 || fileOverhead > kMaxSwapFileBytes ||
      stateBytes > kMaxSwapFileBytes - fileOverhead) {
    LOGW("KV save skipped: session=%d state_bytes=%zu", mActiveSessionId, stateBytes);
    return;
  }

  size_t slot = mNextSwapSlot;
  for (size_t i = 0; i < mSwapSlots.size(); ++i) {
    if (mSwapSlots[i].sessionId < 0) {
      slot = i;
      break;
    }
  }
  // Keep the requested snapshot available while making room for the outgoing one.
  if (incomingSessionId >= 0 && mSwapSlots[slot].sessionId == incomingSessionId) {
    slot = (slot + 1) % mSwapSlots.size();
  }
  if (!clearSwapSlot(slot)) return;

  const auto path = swapPath(slot);
  const size_t savedBytes = llama_state_seq_save_file(
      mCtx, path.c_str(), kSequence, history.data(), history.size());
  if (savedBytes == 0 || savedBytes > kMaxSwapFileBytes || !swapFileHasSize(path, savedBytes)) {
    LOGW("KV save failed: session=%d", mActiveSessionId);
    clearSwapSlot(slot);
    return;
  }

  mSwapSlots[slot] = {mActiveSessionId, savedBytes};
  mNextSwapSlot = (slot + 1) % mSwapSlots.size();
  LOGI("KV saved: session=%d tokens=%zu bytes=%zu elapsed_us=%lld", mActiveSessionId,
       history.size(), savedBytes, elapsedUs(start));
}

bool NpuLLMEngine::restoreCache(int sessionId, const std::vector<int32_t> &history) {
  const auto slot = std::ranges::find(mSwapSlots, sessionId, &SwapSlot::sessionId);
  if (slot == mSwapSlots.end()) return false;

  const auto start = Clock::now();
  const auto index = static_cast<size_t>(slot - mSwapSlots.begin());
  const auto path = swapPath(index);
  const size_t expectedBytes = slot->bytes;
  size_t restoredBytes = 0;
  size_t restoredCount = 0;
  std::vector<llama_token> restoredTokens(history.size());
  if (swapFileHasSize(path, expectedBytes)) {
    restoredBytes = llama_state_seq_load_file(mCtx, path.c_str(), kSequence,
                                              restoredTokens.data(), restoredTokens.size(),
                                              &restoredCount);
  }
  clearSwapSlot(index);

  const auto memory = llama_get_memory(mCtx);
  if (restoredBytes != expectedBytes || restoredCount != history.size() ||
      restoredTokens != history || llama_memory_seq_pos_min(memory, kSequence) != 0 ||
      llama_memory_seq_pos_max(memory, kSequence) != static_cast<llama_pos>(history.size() - 1)) {
    LOGW("KV restore failed: session=%d; replaying token history", sessionId);
    resetCache();
    return false;
  }

  LOGI("KV restored: session=%d tokens=%zu bytes=%zu elapsed_us=%lld", sessionId,
       restoredCount, restoredBytes, elapsedUs(start));
  return true;
}

bool NpuLLMEngine::clearSwapSlot(size_t slot) {
  mSwapSlots[slot] = {};
  const auto path = swapPath(slot);
  if (unlink(path.c_str()) == 0 || errno == ENOENT) return true;
  LOGW("KV swap cleanup failed: slot=%zu errno=%d", slot, errno);
  return false;
}

void NpuLLMEngine::clearSwapSlots() {
  for (size_t slot = 0; slot < mSwapSlots.size(); ++slot) clearSwapSlot(slot);
  mNextSwapSlot = 0;
}

void NpuLLMEngine::resetCache() {
  llama_memory_clear(llama_get_memory(mCtx), true);
  mActiveSessionId = -1;
}

void NpuLLMEngine::destroySession(int sessionId) {
  if (sessionId < 0) return;
  std::lock_guard lock(mMutex);
  if (sessionId == mActiveSessionId) resetCache();
  const auto slot = std::ranges::find(mSwapSlots, sessionId, &SwapSlot::sessionId);
  if (slot != mSwapSlots.end()) clearSwapSlot(static_cast<size_t>(slot - mSwapSlots.begin()));
  mSessions.erase(sessionId);
}

std::string NpuLLMEngine::getModelInfo() const {
  std::lock_guard lock(mMutex);
  return mModel ? mModelPath : "not loaded";
}

}  // namespace miniv::ai
