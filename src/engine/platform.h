// What the engine asks of the operating system: platform_win.cpp and platform_linux.cpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>

namespace srup {

// The value of an environment variable, empty when it is not set.
std::string env_value(const char* name);
// True when the variable is set to something (test switches).
bool env_present(const wchar_t* name);
void sleep_ms(unsigned ms);
uint64_t tick_ms();                 // milliseconds since some moment before the process (the system's start)
unsigned long current_thread_id();  // never 0
// Committable memory left and in all. False where the system has no commit limit to run into.
bool commit_memory(uint64_t* available, uint64_t* total);
// The current CUDA device's memory budget minus this process's usage, signed. False where the system cannot say.
bool memory_budget_slack(long long* slack);

// The driver's NVML library, open until the process ends; null where there is none. And a function of it by its name, null
// when it has no such one.
void* open_nvml();
using LibraryFunction = void (*)();
LibraryFunction library_function(void* library, const char* name);

// A thread for background releases; on Windows it keeps this module loaded while it runs.
// Null if it could not be started (the caller then does the work itself).
void* start_module_thread(void (*fn)(void*), void* arg, size_t stack_bytes);
bool wait_thread(void* thread, uint32_t ms);  // false: still running after ms
constexpr uint32_t kWaitForever = 0xffffffffu;
void close_thread(void* thread);  // lets go of the handle; the thread goes on

// Maps a whole file (at least 16 bytes) for reading. Throws, leaving nothing open.
struct FileMapping {
    void* file = nullptr;
    void* mapping = nullptr;
    const uint8_t* base = nullptr;
    uint64_t size = 0;
};
FileMapping map_file(const std::filesystem::path& path);
void unmap_file(const FileMapping& m);

// A file read from its start on. Other programs may write, rename or delete it meanwhile.
class InputFile {
public:
    explicit InputFile(const std::filesystem::path& path);
    InputFile(InputFile&& o) noexcept : file_(std::exchange(o.file_, nullptr)), missing_(o.missing_) {}
    InputFile(const InputFile&) = delete;
    InputFile& operator=(const InputFile&) = delete;
    ~InputFile();
    explicit operator bool() const { return file_ != nullptr; }
    bool missing() const { return missing_; }  // it was not opened because there is none
    size_t read_some(void* p, size_t n);       // how much of it was there
    bool read(void* p, size_t n) { return read_some(p, n) == n; }
    bool skip(int64_t n);  // also back, with a negative one
    bool seek(int64_t at);
    uint64_t size() const;
    uint64_t left() const;  // before anything is allocated for what a file says of itself

private:
    void* file_ = nullptr;
    bool missing_ = false;
};

}  // namespace srup
