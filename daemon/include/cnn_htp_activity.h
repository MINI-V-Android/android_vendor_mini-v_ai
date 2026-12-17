#pragma once

#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

namespace miniv::ai {

// A detector holds this lock while it uses the HTP. Vision checks the lock
// before submitting its next language batch, as it did with the in-process flag.
class CnnHtpActivity {
 public:
  enum class State { Idle, Busy, Error };

  explicit CnnHtpActivity(const char* path = "/data/vendor/miniv_ai/cnn-htp.lock")
      : fd_(open(path, O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600)) {}

  ~CnnHtpActivity() {
    if (fd_ >= 0) close(fd_);
  }

  CnnHtpActivity(const CnnHtpActivity&) = delete;
  CnnHtpActivity& operator=(const CnnHtpActivity&) = delete;

  bool lockForDetection() const { return fd_ >= 0 && changeLock(LOCK_EX) == 0; }

  State probe() const {
    if (fd_ < 0) return State::Error;
    if (changeLock(LOCK_SH | LOCK_NB) != 0) {
      return errno == EWOULDBLOCK ? State::Busy : State::Error;
    }
    return changeLock(LOCK_UN) == 0 ? State::Idle : State::Error;
  }

 private:
  int changeLock(int operation) const {
    int result;
    do {
      result = flock(fd_, operation);
    } while (result == -1 && errno == EINTR);
    return result;
  }

  const int fd_;
};

}  // namespace miniv::ai
