// Windows: see platform.h; also the UTF conversions of common.h.
#include "platform.h"

#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>

#include <windows.h>
#include <dxgi1_4.h>
#pragma comment(lib, "dxgi.lib")

#include <cuda_runtime.h>

#include "common.h"

namespace srup {

std::string utf8_from_wide(const std::wstring& w) {
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}

std::wstring wide_from_utf8(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

std::string env_value(const char* name) {
    char* v = nullptr;
    size_t n = 0;
    if (_dupenv_s(&v, &n, name) != 0 || !v) return {};
    std::string r(v);
    std::free(v);
    return r;
}

bool env_present(const wchar_t* name) {
    wchar_t v[8];
    return GetEnvironmentVariableW(name, v, 8) != 0;
}

void sleep_ms(unsigned ms) { Sleep(ms); }

uint64_t tick_ms() { return GetTickCount64(); }

unsigned long current_thread_id() { return GetCurrentThreadId(); }

bool commit_memory(uint64_t* available, uint64_t* total) {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return false;
    *available = ms.ullAvailPageFile;
    *total = ms.ullTotalPageFile;
    return true;
}

// DXGI local-segment budget minus usage (cudaMemGetInfo stops at 0).
bool memory_budget_slack(long long* slack) {
    int dev = 0;
    cudaDeviceProp p{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    IDXGIFactory1* f = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&f)))) return false;
    bool ok = false;
    IDXGIAdapter1* a = nullptr;
    for (UINT i = 0; !ok && f->EnumAdapters1(i, &a) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 d{};
        a->GetDesc1(&d);
        if (std::memcmp(&d.AdapterLuid, p.luid, sizeof d.AdapterLuid) == 0) {
            IDXGIAdapter3* a3 = nullptr;
            if (SUCCEEDED(a->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&a3)))) {
                DXGI_QUERY_VIDEO_MEMORY_INFO m{};
                if (SUCCEEDED(a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &m))) {
                    *slack = static_cast<long long>(m.Budget) - static_cast<long long>(m.CurrentUsage);
                    ok = true;
                }
                a3->Release();
            }
        }
        a->Release();
    }
    f->Release();
    return ok;
}

void* open_nvml() { return LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32); }

LibraryFunction library_function(void* library, const char* name) {
    return reinterpret_cast<LibraryFunction>(GetProcAddress(static_cast<HMODULE>(library), name));
}

namespace {

struct ThreadStart {
    void (*fn)(void*);
    void* arg;
    HMODULE module;  // keeps this module loaded while the thread runs
};

DWORD WINAPI module_thread(void* p) {
    ThreadStart* s = static_cast<ThreadStart*>(p);
    s->fn(s->arg);
    HMODULE m = s->module;
    delete s;
    if (m) FreeLibraryAndExitThread(m, 0);
    return 0;
}

}  // namespace

void* start_module_thread(void (*fn)(void*), void* arg, size_t stack_bytes) {
    HMODULE self = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, reinterpret_cast<LPCWSTR>(&module_thread), &self))
        return nullptr;
    auto* s = new (std::nothrow) ThreadStart{fn, arg, self};
    HANDLE t = s ? CreateThread(nullptr, stack_bytes, module_thread, s, 0, nullptr) : nullptr;
    if (!t) {
        delete s;
        FreeLibrary(self);
    }
    return t;
}

bool wait_thread(void* thread, uint32_t ms) {
    return WaitForSingleObject(static_cast<HANDLE>(thread), ms == kWaitForever ? INFINITE : ms) != WAIT_TIMEOUT;
}

void close_thread(void* thread) { CloseHandle(static_cast<HANDLE>(thread)); }

namespace {

void unmap_now(const FileMapping& m) {
    if (m.base) UnmapViewOfFile(m.base);
    if (m.mapping) CloseHandle(static_cast<HANDLE>(m.mapping));
    if (m.file) CloseHandle(static_cast<HANDLE>(m.file));
}

void unmap_job(void* p) {
    FileMapping* m = static_cast<FileMapping*>(p);
    unmap_now(*m);
    delete m;
}

// Unmapping a view of which gigabytes were read takes a few hundred milliseconds (the 4 GiB INT8 transformer: about
// 390 ms), in one call that cannot be interrupted; it would hold up the return of a load and of a cancelled load.
// Large views are therefore released on a short-lived thread of their own. The file stays open until then.
bool unmap_in_background(const FileMapping& m) {
    auto* copy = new FileMapping(m);
    void* t = start_module_thread(unmap_job, copy, 64 * 1024);
    if (!t) {
        delete copy;
        return false;
    }
    close_thread(t);
    return true;
}

}  // namespace

FileMapping map_file(const std::filesystem::path& path) {
    FileMapping r;
    HANDLE f = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (f == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + utf8_from_wide(path.wstring()));
    r.file = f;
    LARGE_INTEGER size;
    if (!GetFileSizeEx(f, &size)) {
        unmap_now(r);
        throw std::runtime_error("cannot get the size of " + utf8_from_wide(path.wstring()));
    }
    r.size = static_cast<uint64_t>(size.QuadPart);
    if (r.size < 16) {
        unmap_now(r);
        throw std::runtime_error(utf8_from_wide(path.wstring()) + " is too small to be a safetensors file");
    }
    // Mapping fails for memory when the system's commit limit is reached: say so, not that the file is bad.
    auto map_failed = [&](const char* what) {
        const DWORD code = GetLastError();
        unmap_now(r);
        const std::string msg = std::string(what) + utf8_from_wide(path.wstring());
        if (code == ERROR_NOT_ENOUGH_MEMORY || code == ERROR_OUTOFMEMORY || code == ERROR_COMMITMENT_LIMIT || code == ERROR_NO_SYSTEM_RESOURCES)
            throw HostOutOfMemory(msg + ": out of memory (the system's memory commit limit is probably reached)");
        throw std::runtime_error(msg + " (Windows error " + std::to_string(code) + ")");
    };
    HANDLE m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) map_failed("cannot map ");
    r.mapping = m;
    r.base = static_cast<const uint8_t*>(MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0));
    if (!r.base) map_failed("cannot map a view of ");
    return r;
}

void unmap_file(const FileMapping& m) {
    if (!(m.base && m.size >= (256ull << 20) && unmap_in_background(m))) unmap_now(m);
}

InputFile::InputFile(const std::filesystem::path& path) {
    const HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                 OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        file_ = h;
        return;
    }
    const DWORD e = GetLastError();
    missing_ = e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND;
}

InputFile::~InputFile() {
    if (file_) CloseHandle(file_);
}

size_t InputFile::read_some(void* p, size_t n) {
    size_t done = 0;
    while (done < n) {
        DWORD got = 0;
        const DWORD want = static_cast<DWORD>(n - done < (1u << 30) ? n - done : 1u << 30);
        if (!ReadFile(file_, static_cast<char*>(p) + done, want, &got, nullptr) || got == 0) break;
        done += got;
    }
    return done;
}

bool InputFile::skip(int64_t n) {
    LARGE_INTEGER d;
    d.QuadPart = n;
    return SetFilePointerEx(file_, d, nullptr, FILE_CURRENT) != 0;
}

bool InputFile::seek(int64_t at) {
    LARGE_INTEGER d;
    d.QuadPart = at;
    return SetFilePointerEx(file_, d, nullptr, FILE_BEGIN) != 0;
}

uint64_t InputFile::size() const {
    LARGE_INTEGER n;
    return GetFileSizeEx(file_, &n) ? static_cast<uint64_t>(n.QuadPart) : 0;
}

uint64_t InputFile::left() const {
    LARGE_INTEGER none{}, at;
    const uint64_t all = size();
    return SetFilePointerEx(file_, none, &at, FILE_CURRENT) && static_cast<uint64_t>(at.QuadPart) < all ? all - static_cast<uint64_t>(at.QuadPart) : 0;
}

}  // namespace srup
