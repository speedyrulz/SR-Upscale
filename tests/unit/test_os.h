// What the engine's tests need from the operating system, on Windows and on Linux.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winioctl.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace srup_test {

inline long process_id() {
#ifdef _WIN32
    return static_cast<long>(GetCurrentProcessId());
#else
    return static_cast<long>(getpid());
#endif
}

inline bool delete_file(const std::filesystem::path& p) {
    std::error_code ec;
    return std::filesystem::remove(p, ec);
}

// What the system says when a disk is full.
#ifdef _WIN32
constexpr unsigned long kDiskFull = ERROR_DISK_FULL;
#else
constexpr unsigned long kDiskFull = ENOSPC;
#endif

// While it lives, the file can be neither read nor replaced. On Windows as when another program has it open; Linux knows no
// such thing, so a folder takes the file's place there.
class HeldFile {
public:
    explicit HeldFile(const std::filesystem::path& p) : path_(p) {
#ifdef _WIN32
        handle_ = CreateFileW(p.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, 0, nullptr);
        if (handle_ == INVALID_HANDLE_VALUE) throw std::runtime_error("the file cannot be held");
#else
        std::filesystem::rename(p, aside());
        std::filesystem::create_directory(p);
#endif
    }
    ~HeldFile() {
#ifdef _WIN32
        CloseHandle(handle_);
#else
        std::error_code ec;
        std::filesystem::remove(path_, ec);
        std::filesystem::rename(aside(), path_, ec);
#endif
    }
    HeldFile(const HeldFile&) = delete;
    HeldFile& operator=(const HeldFile&) = delete;

private:
    std::filesystem::path path_;
#ifdef _WIN32
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    std::filesystem::path aside() const { return path_.string() + ".aside"; }
#endif
};

// A file of `size` zeros that takes no room on the disk. False where that cannot be made.
inline bool make_sparse_file(const std::filesystem::path& p, uint64_t size) {
#ifdef _WIN32
    HANDLE h = CreateFileW(p.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    DWORD ret = 0;
    LARGE_INTEGER to;
    to.QuadPart = static_cast<LONGLONG>(size);
    const bool ok = DeviceIoControl(h, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &ret, nullptr) != 0 &&
                    SetFilePointerEx(h, to, nullptr, FILE_BEGIN) && SetEndOfFile(h);
    CloseHandle(h);
    return ok;
#else
    const int fd = ::open(p.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return false;
    const bool ok = ftruncate(fd, static_cast<off_t>(size)) == 0;
    ::close(fd);
    return ok;
#endif
}

// Memory whose end borders on a page that may not be read.
class GuardedMemory {
public:
    GuardedMemory() {
#ifdef _WIN32
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        page_ = si.dwPageSize;
        base_ = static_cast<uint8_t*>(VirtualAlloc(nullptr, 2 * page_, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        DWORD old = 0;
        if (!base_ || !VirtualProtect(base_ + page_, page_, PAGE_NOACCESS, &old)) throw std::runtime_error("no guarded memory");
#else
        page_ = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        void* const p = mmap(nullptr, 2 * page_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) throw std::runtime_error("no guarded memory");
        base_ = static_cast<uint8_t*>(p);
        if (mprotect(base_ + page_, page_, PROT_NONE) != 0) throw std::runtime_error("no guarded memory");
#endif
    }
    ~GuardedMemory() {
#ifdef _WIN32
        VirtualFree(base_, 0, MEM_RELEASE);
#else
        munmap(base_, 2 * page_);
#endif
    }
    GuardedMemory(const GuardedMemory&) = delete;
    GuardedMemory& operator=(const GuardedMemory&) = delete;
    uint8_t* end() const { return base_ + page_; }

private:
    uint8_t* base_ = nullptr;
    size_t page_ = 0;
};

}  // namespace srup_test
