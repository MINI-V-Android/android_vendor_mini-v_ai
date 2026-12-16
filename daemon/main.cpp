#define LOG_TAG "miniv_ai"

#include <errno.h>
#include <signal.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <string>

#include <android-base/logging.h>
#include <cutils/sockets.h>

#include "base64_util.h"
// #include "llm_engine.h"
#include "miniv_log.h"
#include "npu_llm_engine.h"
#include "hal_service.h"
#include "eyeson_hal_service.h"

#include <android/binder_ibinder.h>
#include <android/binder_manager.h>
#include <android/binder_process.h>
#include <memory>

namespace {

constexpr const char *kSocketName = "miniv_ai";
constexpr int kBacklog = 4;
constexpr const char *kDspLibDir = "/vendor/lib64/rfsa/adsp";
constexpr const char *kModelDir = "/data/vendor/miniv_ai/models";
constexpr const char *kModelPath =
    "/data/vendor/miniv_ai/models/qwen2.5-1.5b-instruct-iq4nl-q8.gguf";

std::atomic<bool> g_running{true};
// miniv::ai::LLMEngine gEngine;
miniv::ai::InferenceManager gInferenceManager;

void SignalHandler(int signum) {
  LOG(INFO) << "received signal " << signum << ", shutting down";
  g_running.store(false);
}

void HandleClient(int clientFd) {
  FILE *rf = fdopen(clientFd, "r");
  if (!rf) {
    close(clientFd);
    return;
  }
  int dupFd = dup(clientFd);
  FILE *wf = nullptr;
  if (dupFd >= 0) {
    wf = fdopen(dupFd, "w");
  }
  if (!wf) {
    if (dupFd >= 0)
      close(dupFd);
    fclose(rf);
    return;
  }

  char line[4096];
  while (fgets(line, sizeof(line), rf)) {
    std::string cmd(line);

    // if (cmd.rfind("CREATE_SESSION ", 0) == 0) {
    //   int id = atoi(cmd.c_str() + 15);
    //   bool ok = gEngine.sessionManager()->createSession(id);
    //   fprintf(wf, ok ? "OK\n" : "ERROR ALREADY_EXISTS\n");
    //   fflush(wf);

    // } else if (cmd.rfind("KILL_SESSION ", 0) == 0) {
    //   int id = atoi(cmd.c_str() + 13);
    //   bool ok = gEngine.sessionManager()->killSession(id);
    //   fprintf(wf, ok ? "OK\n" : "ERROR NOT_FOUND\n");
    //   fflush(wf);

    // } else if (cmd.rfind("SET_HOT_LIMIT ", 0) == 0) {
    //   size_t count =
    //       static_cast<size_t>(strtoul(cmd.c_str() + 14, nullptr, 10));
    //   gEngine.sessionManager()->setHotLimit(count);
    //   fprintf(wf, "OK\n");
    //   fflush(wf);

    // } else if (cmd.rfind("SET_COLD_LIMIT ", 0) == 0) {
    //   size_t bytes =
    //       static_cast<size_t>(strtoull(cmd.c_str() + 15, nullptr, 10));
    //   gEngine.sessionManager()->setColdLimit(bytes);
    //   fprintf(wf, "OK\n");
    //   fflush(wf);

    // } else if (cmd.rfind("INFER ", 0) == 0) {
    //   int sessionId = 0, maxTokens = 0;
    //   sscanf(cmd.c_str() + 6, "%d %d", &sessionId, &maxTokens);

    //   std::string prompt;
    //   char promptLine[4096];
    //   while (fgets(promptLine, sizeof(promptLine), rf)) {
    //     if (strncmp(promptLine, "END", 3) == 0)
    //       break;
    //     prompt += promptLine;
    //   }
    //   if (!prompt.empty() && prompt.back() == '\n')
    //     prompt.pop_back();

    //   if (!gEngine.isReady()) {
    //     fprintf(wf, "ERROR engine not ready\n");
    //     fflush(wf);
    //     continue;
    //   }
    //   bool ok = gEngine.infer(
    //       sessionId, prompt, maxTokens, [wf](const std::string &tok) {
    //         fprintf(wf, "TOKEN %s\n", base64Encode(tok).c_str());
    //         fflush(wf);
    //       });

    //   fprintf(wf, ok ? "DONE\n" : "ERROR SESSION_NOT_FOUND\n");
    //   fflush(wf);
    // } 
      if (cmd.rfind("NPU_LOAD ", 0) == 0) {
      // NPU_LOAD <modelPath> <backendDir> <nCtx> <nThreads>
      char modelPath[512] = {0};
      char backendDir[512] = {0};
      int nCtx = 0, nThreads = 0;
      const int parsed = sscanf(cmd.c_str() + 9, "%511s %511s %d %d",
                                modelPath, backendDir, &nCtx, &nThreads);
      // Keep accepting the old host-library directory in the debug CLI.
      const bool knownDir = strcmp(backendDir, kDspLibDir) == 0 ||
                            strcmp(backendDir, "/vendor/lib64/miniv-npu") == 0;
      const bool ok = parsed == 4 && knownDir &&
                      gInferenceManager.text().load(modelPath, kDspLibDir, nCtx, nThreads);
      fprintf(wf, ok ? "OK\n" : "ERROR NPU_LOAD_FAILED\n");
      fflush(wf);

    } else if (cmd.rfind("SET_DECODE_MODE ", 0) == 0) {
      char modeStr[32] = {0};
      sscanf(cmd.c_str() + 16, "%31s", modeStr);
      if (strcasecmp(modeStr, "single") == 0) {
        fprintf(wf, "OK (mode set to SINGLE)\n");
      } else if (strcasecmp(modeStr, "multi") == 0) {
        fprintf(wf, "ERROR MULTI_UNAVAILABLE (official Hexagon N=1 build)\n");
      } else if (strcasecmp(modeStr, "auto") == 0) {
        fprintf(wf, "OK (AUTO uses SINGLE)\n");
      } else {
        fprintf(wf, "ERROR INVALID_MODE (use single|auto)\n");
      }
      fflush(wf);

    } else if (cmd.rfind("NPU_INFER ", 0) == 0) {
      // NPU_INFER <maxTokens> [mode]\n<prompt>\nEND\n  (세션 없음, 단발 질문)
      int maxTokens = 0;
      char modeStr[32] = {0};
      int parsed = sscanf(cmd.c_str() + 10, "%d %31s", &maxTokens, modeStr);

      miniv::ai::DecodeMode inferMode = miniv::ai::DecodeMode::AUTO;
      if (parsed >= 2) {
        if (strcasecmp(modeStr, "single") == 0) {
          inferMode = miniv::ai::DecodeMode::SINGLE;
        } else if (strcasecmp(modeStr, "multi") == 0) {
          inferMode = miniv::ai::DecodeMode::MULTI;
        }
      }

      std::string prompt;
      char promptLine[4096];
      while (fgets(promptLine, sizeof(promptLine), rf)) {
        if (strncmp(promptLine, "END", 3) == 0)
          break;
        prompt += promptLine;
      }
      if (!prompt.empty() && prompt.back() == '\n')
        prompt.pop_back();

      if (!gInferenceManager.text().isReady()) {
        fprintf(wf, "ERROR NPU_NOT_READY\n");
        fflush(wf);
        continue;
      }

      bool ok = gInferenceManager.text().infer(
          /*sessionId=*/-1, prompt, maxTokens, [wf](const std::string &tok) {
            fprintf(wf, "TOKEN %s\n", base64Encode(tok).c_str());
            fflush(wf);
          }, inferMode);

      fprintf(wf, ok ? "DONE\n" : "ERROR NPU_INFER_FAILED\n");
      fflush(wf);

    } else if (cmd.rfind("HELLO", 0) == 0) {
      fprintf(wf, "HELLO from miniv_ai\n");
      fflush(wf);
    }
  }
  fclose(wf);
  fclose(rf);
}

} // namespace

int main(int argc, char **argv) {
  android::base::InitLogging(argv, &android::base::KernelLogger);
  LOG(INFO) << "ai_daemon starting";

  mkdir("/data/vendor/miniv_ai", 0700);
  mkdir("/data/vendor/miniv_ai/sessions", 0700);
  mkdir(kModelDir, 0700);
  miniv::ai::InitMinivLog();

  if (!gInferenceManager.text().load(kModelPath, kDspLibDir, /*nCtx=*/2048, /*nThreads=*/4)) {
    LOG(ERROR) << "NPU model load failed — HAL will report isReady()=false";
  }
  // LOG(INFO) << "NPU auto-load disabled for diagnosis — use UDS npu_load manually";

  // bool skipCpuEngineForTest = true;
  // if (!skipCpuEngineForTest && !gEngine.load("/data/local/tmp/model.gguf", /*nCtx=*/2048, /*nThreads=*/4)) {
  //   LOG(ERROR) << "CPU model load failed";
  //   return 1;
  // }

  LOG(INFO) << "CPU engine intentionally not loaded (NPU-only branch)";

  ABinderProcess_setThreadPoolMaxThreadCount(4);

  auto halService =
      ndk::SharedRefBase::make<miniv::ai::MiniVAiHalService>(&gInferenceManager);
  const std::string halInstance =
      std::string(miniv::ai::MiniVAiHalService::descriptor) + "/default";

  binder_status_t halStatus = AServiceManager_addService(
      halService->asBinder().get(), halInstance.c_str());
  if (halStatus != STATUS_OK) {
    LOG(ERROR) << "AServiceManager_addService failed for " << halInstance
               << ": " << halStatus;
  } else {
    LOG(INFO) << "HAL registered: " << halInstance;
  }

  auto eyesOnHal = ndk::SharedRefBase::make<miniv::ai::EyesOnHalService>(&gInferenceManager);
  const std::string eyesOnInstance =
      std::string(miniv::ai::EyesOnHalService::descriptor) + "/default";
  const binder_status_t eyesOnStatus =
      AServiceManager_addService(eyesOnHal->asBinder().get(), eyesOnInstance.c_str());
  if (eyesOnStatus != STATUS_OK) {
    LOG(ERROR) << "EyesOn HAL registration failed: " << eyesOnStatus;
  }

  ABinderProcess_startThreadPool();
  // ─────────────────────────────────────────────────────────────

  signal(SIGTERM, SignalHandler);
  signal(SIGINT, SignalHandler);

  int listen_fd = android_get_control_socket(kSocketName);
  if (listen_fd < 0) {
    LOG(ERROR) << "android_get_control_socket(" << kSocketName << ") failed";
    return 1;
  }
  LOG(INFO) << "got control socket fd=" << listen_fd;

  if (listen(listen_fd, kBacklog) < 0) {
    PLOG(ERROR) << "listen failed";
    return 1;
  }
  LOG(INFO) << "listening on /dev/socket/" << kSocketName;

  while (g_running.load()) {
    int client_fd = accept(listen_fd, nullptr, nullptr);
    if (client_fd < 0) {
      if (errno == EINTR)
        continue;
      PLOG(WARNING) << "accept failed";
      continue;
    }
    LOG(INFO) << "client connected fd=" << client_fd;
    HandleClient(client_fd);
  }

  close(listen_fd);
  LOG(INFO) << "ai_daemon stopped";
  return 0;
}
