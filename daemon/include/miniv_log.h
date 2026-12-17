#pragma once

#include <string_view>

namespace miniv::ai {

void InitMinivLog(const char* directory = "/data/vendor/miniv_ai/logs");
void InitMinivBackendLog();
void MinivBackendFileLog(const char* tag, std::string_view message,
                         bool profile = false, bool independent = false);
void MinivLog(int priority, const char *tag, const char *format, ...)
    __attribute__((format(printf, 3, 4)));

// Workload tags carry their own frame/query correlation rather than the active text request.
void MinivWorkloadLog(int priority, const char* tag, bool detail, const char* format, ...)
    __attribute__((format(printf, 4, 5)));
bool CnnTraceEnabled();

class VlmBackendLogScope {
public:
  explicit VlmBackendLogScope(const char* requestId);
  ~VlmBackendLogScope();
  VlmBackendLogScope(const VlmBackendLogScope&) = delete;
  VlmBackendLogScope& operator=(const VlmBackendLogScope&) = delete;
};

// The N=1 engine holds its inference mutex for the lifetime of this scope.
class InferenceLogScope {
public:
  InferenceLogScope();
  ~InferenceLogScope();
  InferenceLogScope(const InferenceLogScope &) = delete;
  InferenceLogScope &operator=(const InferenceLogScope &) = delete;
};

}  // namespace miniv::ai
