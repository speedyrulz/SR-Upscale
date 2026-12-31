// Linux: see platform.h; also the UTF conversions of common.h (wchar_t is UTF-32 here).
#include "platform.h"

#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "common.h"

static_assert(sizeof(wchar_t) == 4);

namespace srup {

// Anything that is not a Unicode scalar value, or not well-formed UTF-8, becomes U+FFFD.
std::string utf8_from_wide(const std::wstring& w) {
    std::string s;
    s.reserve(w.size());
    for (wchar_t wc : w) {
        uint32_t c = static_cast<uint32_t>(wc);
        if (c > 0x10ffff || (c >= 0xd800 && c <= 0xdfff)) c = 0xfffd;
        if (c < 0x80) {
            s += static_cast<char>(c);
        } else if (c < 0x800) {
            s += static_cast<char>(0xc0 | (c >> 6));
            s += static_cast<char>(0x80 | (c & 0x3f));
        } else if (c < 0x10000) {
            s += static_cast<char>(0xe0 | (c >> 12));
            s += static_cast<char>(0x80 | ((c >> 6) & 0x3f));
            s += static_cast<char>(0x80 | (c & 0x3f));
        } else {
            s += static_cast<char>(0xf0 | (c >> 18));
            s += static_cast<char>(0x80 | ((c >> 12) & 0x3f));
            s += static_cast<char>(0x80 | ((c >> 6) & 0x3f));
            s += static_cast<char>(0x80 | (c & 0x3f));
        }
    }
    return s;
}

std::wstring wide_from_utf8(const std::string& s) {
    std::wstring w;
    w.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        const auto b = static_cast<unsigned char>(s[i++]);
        int more = 0;
        uint32_t c = b, low = 0;
        if (b >= 0xf0 && b <= 0xf4) more = 3, c = b & 0x07, low = 0x10000;
        else if (b >= 0xe0 && b <= 0xef) more = 2, c = b & 0x0f, low = 0x800;
        else if (b >= 0xc2 && b <= 0xdf) more = 1, c = b & 0x1f, low = 0x80;
        else if (b >= 0x80) c = 0xfffd;
        for (; more > 0; --more) {
            if (i >= s.size() || (static_cast<unsigned char>(s[i]) & 0xc0) != 0x80) break;
            c = (c << 6) | (static_cast<unsigned char>(s[i++]) & 0x3f);
        }
        if (more > 0 || c < low || c > 0x10ffff || (c >= 0xd800 && c <= 0xdfff)) c = 0xfffd;
        w += static_cast<wchar_t>(c);
    }
    return w;
}

std::string env_value(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
}

bool env_present(const wchar_t* name) { return !env_value(utf8_from_wide(name).c_str()).empty(); }

void sleep_ms(unsigned ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

uint64_t tick_ms() {
    const auto t = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(t).count());
}

unsigned long current_thread_id() { return static_cast<unsigned long>(syscall(SYS_gettid)); }

// Linux has no commit limit that the CUDA driver is known to run into.
bool commit_memory(uint64_t*, uint64_t*) { return false; }

// There is no budget below the free memory: the driver does not move device memory to system memory.
bool memory_budget_slack(long long*) { return false; }

// The name with the version is the driver's own; without it, only a development package has it. In a container it is there
// when the runtime puts it in (the capability "utility").
void* open_nvml() { return dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL); }

LibraryFunction library_function(void* library, const char* name) { return reinterpret_cast<LibraryFunction>(dlsym(library, name)); }

namespace {

struct Done {
    std::mutex m;
    std::condition_variable cv;
    bool done = false;
};
struct Thread {
    std::shared_ptr<Done> done = std::make_shared<Done>();
    std::thread t;
};

}  // namespace

// The stack size is left at the system's default.
void* start_module_thread(void (*fn)(void*), void* arg, size_t) {
    try {
        auto h = std::make_unique<Thread>();
        h->t = std::thread([fn, arg, done = h->done] {
            fn(arg);
            std::lock_guard<std::mutex> lk(done->m);
            done->done = true;
            done->cv.notify_all();
        });
        return h.release();
    } catch (const std::exception&) {
        return nullptr;
    }
}

bool wait_thread(void* thread, uint32_t ms) {
    Thread& h = *static_cast<Thread*>(thread);
    if (ms != kWaitForever) {
        std::unique_lock<std::mutex> lk(h.done->m);
        if (!h.done->cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return h.done->done; })) return false;
    }
    if (h.t.joinable()) h.t.join();  // until the thread has ended, its thread-local cleanup (CUDA's too) included
    return true;
}

void close_thread(void* thread) {
    std::unique_ptr<Thread> h(static_cast<Thread*>(thread));
    if (!h->t.joinable()) return;  // waited for already
    bool finished;
    {
        std::lock_guard<std::mutex> lk(h->done->m);
        finished = h->done->done;
    }
    if (finished) h->t.join();
    else h->t.detach();
}

// Unlike on Windows, another process can still shorten the file while it is mapped (reading it then raises SIGBUS).
FileMapping map_file(const std::filesystem::path& path) {
    const std::string name = path.string();
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("cannot open " + name);
    struct stat st {};
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        throw std::runtime_error("cannot get the size of " + name);
    }
    FileMapping r;
    r.size = static_cast<uint64_t>(st.st_size);
    if (r.size < 16) {
        ::close(fd);
        throw std::runtime_error(name + " is too small to be a safetensors file");
    }
    void* p = mmap(nullptr, r.size, PROT_READ, MAP_PRIVATE, fd, 0);
    const int err = errno;
    ::close(fd);  // the mapping keeps the file
    if (p == MAP_FAILED) {
        const std::string msg = "cannot map " + name;
        if (err == ENOMEM) throw HostOutOfMemory(msg + ": out of memory");
        throw std::runtime_error(msg + " (" + std::strerror(err) + ")");
    }
    madvise(p, r.size, MADV_SEQUENTIAL);
    r.base = static_cast<const uint8_t*>(p);
    return r;
}

void unmap_file(const FileMapping& m) {
    if (m.base) munmap(const_cast<uint8_t*>(m.base), m.size);
}

// Through stdio, whose buffer serves the readers' single bytes.
InputFile::InputFile(const std::filesystem::path& path) {
    std::FILE* f = std::fopen(path.c_str(), "rbe");
    const int e = errno;
    struct stat st {};
    if (f && (fstat(fileno(f), &st) != 0 || !S_ISREG(st.st_mode))) {  // a folder can be opened, too
        std::fclose(f);
        f = nullptr;
    }
    file_ = f;
    missing_ = !f && (e == ENOENT || e == ENOTDIR);
}

InputFile::~InputFile() {
    if (file_) std::fclose(static_cast<std::FILE*>(file_));
}

size_t InputFile::read_some(void* p, size_t n) { return std::fread(p, 1, n, static_cast<std::FILE*>(file_)); }

bool InputFile::skip(int64_t n) { return fseeko(static_cast<std::FILE*>(file_), static_cast<off_t>(n), SEEK_CUR) == 0; }

bool InputFile::seek(int64_t at) { return fseeko(static_cast<std::FILE*>(file_), static_cast<off_t>(at), SEEK_SET) == 0; }

uint64_t InputFile::size() const {
    struct stat st {};
    return fstat(fileno(static_cast<std::FILE*>(file_)), &st) == 0 ? static_cast<uint64_t>(st.st_size) : 0;
}

uint64_t InputFile::left() const {
    const off_t at = ftello(static_cast<std::FILE*>(file_));
    const uint64_t all = size();
    return at >= 0 && static_cast<uint64_t>(at) < all ? all - static_cast<uint64_t>(at) : 0;
}

}  // namespace srup
