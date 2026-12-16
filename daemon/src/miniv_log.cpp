#include "miniv_log.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <mutex>
#include <string>
#include <string_view>

#include <android/log.h>
#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>

#include "llama.h"

namespace miniv::ai {
namespace {

constexpr char kLogDir[] = "/data/vendor/miniv_ai/logs";
constexpr char kCnnTraceFlag[] = "/data/vendor/miniv_ai/cnn-trace";
constexpr char kProfileFlag[] = "/data/vendor/miniv_ai/hexagon-profile";
constexpr char kLogTag[] = "MiniVLog";
constexpr size_t kMaxDailyBytes = 16 * 1024 * 1024;
constexpr size_t kMaxProfileBytes = 15 * 1024 * 1024;
constexpr size_t kDateLength = 10;

std::atomic<uint64_t> gNextRequest{0};
std::atomic<uint64_t> gActiveRequest{0};
ggml_log_callback gPreviousLogger = nullptr;
void *gPreviousLogData = nullptr;
bool gProfileEnabled = false;
bool gCnnTraceEnabled = false;
thread_local const char* gVlmRequest = nullptr;

bool isDailyLog(std::string_view name) {
  if (name.size() != kDateLength + 4 || !name.ends_with(".log")) return false;
  for (size_t i = 0; i < kDateLength; ++i) {
    if (i == 4 || i == 7) {
      if (name[i] != '-') return false;
    } else if (name[i] < '0' || name[i] > '9') {
      return false;
    }
  }
  return true;
}

class DailyLog {
public:
  bool start() {
    mkdir(kLogDir, 0700);
    std::lock_guard lock(mMutex);
    mStarted = true;
    const auto now = std::time(nullptr);
    updateDay(now);
    openFile(now);
    mWorkerStarted = pthread_create(&mWorker, nullptr, &DailyLog::maintain, this) == 0;
    return mFile && mWorkerStarted;
  }

  ~DailyLog() {
    {
      std::lock_guard lock(mMutex);
      mStopping = true;
    }
    mWake.notify_one();
    if (mWorkerStarted) pthread_join(mWorker, nullptr);
    if (mStarted) llama_log_set(gPreviousLogger, gPreviousLogData);
    closeFile();
  }

  void write(const char *tag, std::string_view message, bool profile = false, bool independent = false) {
    std::lock_guard lock(mMutex);
    if (!mStarted || mStopping) return;
    const auto now = std::time(nullptr);
    updateDay(now);
    openFile(now);
    const size_t limit = profile ? kMaxProfileBytes : kMaxDailyBytes;
    if (!mFile || mBytes >= limit) return;

    while (!message.empty() && (message.back() == '\n' || message.back() == '\r')) {
      message.remove_suffix(1);
    }
    char line[2304];
    const int length = std::snprintf(
        line, sizeof(line), "%s [req=%llu] %s: %.*s\n", mTimestamp.data(),
        static_cast<unsigned long long>(independent ? 0 : gActiveRequest.load(std::memory_order_relaxed)),
        tag, static_cast<int>(std::min(message.size(), size_t{2048})), message.data());
    if (length <= 0 || static_cast<size_t>(length) >= sizeof(line) ||
        static_cast<size_t>(length) > limit - mBytes) return;
    const size_t written = std::fwrite(line, 1, static_cast<size_t>(length), mFile);
    mBytes += written;
    if (written != static_cast<size_t>(length)) closeFile();
  }

private:
  static void *maintain(void *data) {
    auto &log = *static_cast<DailyLog *>(data);
    std::unique_lock lock(log.mMutex);
    while (!log.mWake.wait_for(lock, std::chrono::seconds(1), [&] { return log.mStopping; })) {
      log.updateDay(std::time(nullptr));
      if (log.mFile && std::fflush(log.mFile) != 0) log.closeFile();
    }
    return nullptr;
  }

  void updateDay(std::time_t now) {
    if (now == mLastTimestamp) return;
    std::tm date{};
    if (!localtime_r(&now, &date) ||
        !std::strftime(mTimestamp.data(), mTimestamp.size(), "%Y-%m-%d %H:%M:%S", &date)) return;
    mLastTimestamp = now;
    const std::string_view today(mTimestamp.data(), kDateLength);
    if (mDay == today) return;
    closeFile();
    mDay = today;

    // Keep today and the two preceding calendar dates, including across DST changes.
    date.tm_mday -= 2;
    date.tm_hour = 12;
    date.tm_isdst = -1;
    char oldest[kDateLength + 1];
    if (std::mktime(&date) == -1 ||
        !std::strftime(oldest, sizeof(oldest), "%Y-%m-%d", &date)) return;
    DIR *dir = opendir(kLogDir);
    if (!dir) return;
    while (const dirent *entry = readdir(dir)) {
      const std::string_view name(entry->d_name);
      if (!isDailyLog(name)) continue;
      const auto fileDate = name.substr(0, kDateLength);
      if (fileDate < oldest || fileDate > today) unlinkat(dirfd(dir), entry->d_name, 0);
    }
    closedir(dir);
  }

  void openFile(std::time_t now) {
    if (mFile || mDay.empty() || mLastOpenAttempt == now) return;
    mLastOpenAttempt = now;
    const auto path = std::string(kLogDir) + "/" + mDay + ".log";
    const int fd = open(path.c_str(), O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return;
    struct stat file;
    if (fstat(fd, &file) == 0 && S_ISREG(file.st_mode)) {
      mBytes = std::min(static_cast<size_t>(file.st_size), kMaxDailyBytes);
      mFile = fdopen(fd, "a");
      if (mFile) return;
    }
    close(fd);
  }

  void closeFile() {
    if (mFile) std::fclose(mFile);
    mFile = nullptr;
  }

  std::mutex mMutex;
  std::condition_variable mWake;
  pthread_t mWorker{};
  bool mStarted = false;
  bool mWorkerStarted = false;
  bool mStopping = false;
  FILE *mFile = nullptr;
  size_t mBytes = 0;
  std::time_t mLastTimestamp = -1;
  std::time_t mLastOpenAttempt = -1;
  std::array<char, 20> mTimestamp{};
  std::string mDay;
};

DailyLog gDailyLog;

void llamaLog(ggml_log_level level, const char *text, void *) {
  const std::string_view message(text);
  if (message.starts_with("ggml-hex: ") && message.find(" profile-op ") != message.npos) {
    if (gProfileEnabled && gVlmRequest) {
      const std::string line = std::string("query=") + gVlmRequest + " " + std::string(message);
      gDailyLog.write("HexagonProfile", line, true, true);
    } else if (gProfileEnabled) {
      gDailyLog.write("HexagonProfile", message, true);
    }
    return;
  }
  if (gVlmRequest) return;
  if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
    gDailyLog.write(level == GGML_LOG_LEVEL_ERROR ? "llama.cpp E" : "llama.cpp W", message);
  }
  if (gPreviousLogger) gPreviousLogger(level, text, gPreviousLogData);
}

}  // namespace

void InitMinivLog() {
  struct stat flag;
  gProfileEnabled = lstat(kProfileFlag, &flag) == 0 && S_ISREG(flag.st_mode);
  gCnnTraceEnabled = lstat(kCnnTraceFlag, &flag) == 0 && S_ISREG(flag.st_mode);
  const bool configured = setenv("GGML_HEXAGON_PROFILE", gProfileEnabled ? "1" : "0", 1) == 0;
  if (!configured) gProfileEnabled = false;
  if (!gDailyLog.start()) {
    __android_log_print(ANDROID_LOG_WARN, kLogTag, "Could not start full daily file logging");
  }
  if (!configured) {
    MinivLog(ANDROID_LOG_WARN, kLogTag, "Could not configure Hexagon profiling");
  }
  llama_log_get(&gPreviousLogger, &gPreviousLogData);
  llama_log_set(llamaLog, nullptr);
  MinivLog(ANDROID_LOG_INFO, kLogTag, "Daemon logging started; Hexagon profiling=%s CNN trace=%s",
           gProfileEnabled ? "on" : "off", gCnnTraceEnabled ? "on" : "sampled");
}

void MinivLog(int priority, const char *tag, const char *format, ...) {
  char message[2049];
  std::va_list args;
  va_start(args, format);
  const int length = std::vsnprintf(message, sizeof(message), format, args);
  va_end(args);
  if (length < 0) return;
  __android_log_print(priority, tag, "%s", message);
  gDailyLog.write(tag, message);
}

void MinivWorkloadLog(int priority, const char* tag, bool detail, const char* format, ...) {
  char message[2049];
  std::va_list args;
  va_start(args, format);
  const int length = std::vsnprintf(message, sizeof(message), format, args);
  va_end(args);
  if (length < 0) return;
  if (!detail) __android_log_print(priority, tag, "%s", message);
  gDailyLog.write(tag, message, detail, true);
}

bool CnnTraceEnabled() { return gCnnTraceEnabled; }

VlmBackendLogScope::VlmBackendLogScope(const char* requestId) { gVlmRequest = requestId; }
VlmBackendLogScope::~VlmBackendLogScope() { gVlmRequest = nullptr; }

InferenceLogScope::InferenceLogScope() {
  gActiveRequest.store(gNextRequest.fetch_add(1, std::memory_order_relaxed) + 1,
                       std::memory_order_relaxed);
}

InferenceLogScope::~InferenceLogScope() {
  gActiveRequest.store(0, std::memory_order_relaxed);
}

}  // namespace miniv::ai
