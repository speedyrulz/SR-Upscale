// A lock between processes: a file beside what it guards. The file itself stays; the lock ends with the last process
// that has this descriptor open, however that process ends.
#pragma once

#include <cerrno>
#include <string>

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

namespace srup {

class LockFile {
public:
    explicit LockFile(const std::string& path)
        : fd_(::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600)),
          open_error_(fd_ < 0 ? errno : 0) {}
    ~LockFile() {
        if (fd_ >= 0) ::close(fd_);
    }
    LockFile(const LockFile&) = delete;
    LockFile& operator=(const LockFile&) = delete;

    // 0: it is ours. EWOULDBLOCK: another has it. Else the error.
    int try_lock() {
        if (fd_ < 0) return open_error_;
        return ::flock(fd_, LOCK_EX | LOCK_NB) == 0 ? 0 : errno;
    }
    int fd() const { return fd_; }

private:
    const int fd_, open_error_;
};

}  // namespace srup
