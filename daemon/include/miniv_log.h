#pragma once

namespace miniv::ai {

void InitMinivLog();
void MinivLog(int priority, const char *tag, const char *format, ...)
    __attribute__((format(printf, 3, 4)));

// The N=1 engine holds its inference mutex for the lifetime of this scope.
class InferenceLogScope {
public:
  InferenceLogScope();
  ~InferenceLogScope();
  InferenceLogScope(const InferenceLogScope &) = delete;
  InferenceLogScope &operator=(const InferenceLogScope &) = delete;
};

}  // namespace miniv::ai
