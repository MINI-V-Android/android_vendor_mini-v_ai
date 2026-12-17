#include "miniv_log.h"

#include <android/log.h>
#include <sys/stat.h>

#include <cstdlib>
#include <string>

#include "llama.h"

namespace miniv::ai {
namespace {

constexpr char kProfileFlag[] = "/data/vendor/miniv_ai/hexagon-profile";
constexpr char kLogTag[] = "MiniVLog";
ggml_log_callback gPreviousLogger = nullptr;
void* gPreviousLogData = nullptr;
bool gProfileEnabled = false;
thread_local const char* gVlmRequest = nullptr;

void llamaLog(ggml_log_level level, const char* text, void*) {
  const std::string_view message(text);
  if (message.starts_with("ggml-hex: ") && message.find(" profile-op ") != message.npos) {
    if (gProfileEnabled && gVlmRequest) {
      const std::string line = std::string("query=") + gVlmRequest + " " + std::string(message);
      MinivBackendFileLog("HexagonProfile", line, true, true);
    } else if (gProfileEnabled) {
      MinivBackendFileLog("HexagonProfile", message, true);
    }
    return;
  }
  if (gVlmRequest) return;
  if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
    MinivBackendFileLog(level == GGML_LOG_LEVEL_ERROR ? "llama.cpp E" : "llama.cpp W", message);
  }
  if (gPreviousLogger) gPreviousLogger(level, text, gPreviousLogData);
}

}  // namespace

void InitMinivBackendLog() {
  struct stat flag;
  gProfileEnabled = lstat(kProfileFlag, &flag) == 0 && S_ISREG(flag.st_mode);
  if (setenv("GGML_HEXAGON_PROFILE", gProfileEnabled ? "1" : "0", 1) != 0) {
    gProfileEnabled = false;
    MinivLog(ANDROID_LOG_WARN, kLogTag, "Could not configure Hexagon profiling");
  }
  llama_log_get(&gPreviousLogger, &gPreviousLogData);
  llama_log_set(llamaLog, nullptr);
  std::atexit([] { llama_log_set(gPreviousLogger, gPreviousLogData); });
  MinivLog(ANDROID_LOG_INFO, kLogTag, "Hexagon profiling=%s", gProfileEnabled ? "on" : "off");
}

VlmBackendLogScope::VlmBackendLogScope(const char* requestId) { gVlmRequest = requestId; }
VlmBackendLogScope::~VlmBackendLogScope() { gVlmRequest = nullptr; }

}  // namespace miniv::ai
