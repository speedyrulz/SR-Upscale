#include "device.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <condition_variable>
#include <mutex>
#include <vector>
#include <cstring>
#include <string>

#include "cuda_text.h"
#include "platform.h"

namespace srup {

namespace {
// Per device ordinal; several devices allocate at the same time from threads of their own. Ordinals from 64 up
// (none in practice) share the last entry.
constexpr int kStatDevices = 64;
struct DeviceStats {
    std::atomic<size_t> current{0}, peak{0};
};
DeviceStats& stats_of(int device) {
    static DeviceStats s[kStatDevices];
    return s[device >= 0 && device < kStatDevices ? device : kStatDevices - 1];
}
int current_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess) {
        cudaGetLastError();
        d = 0;
    }
    return d;
}
void add_bytes(int device, size_t bytes) {
    DeviceStats& s = stats_of(device);
    const size_t now = s.current.fetch_add(bytes) + bytes;
    size_t p = s.peak.load();
    while (now > p && !s.peak.compare_exchange_weak(p, now)) {
    }
}
}  // namespace

namespace {
struct Gate {
    std::mutex m;
    std::condition_variable cv;
    bool held = false;
};
Gate& gate_of(int device) {
    static Gate g[kStatDevices];
    return g[device >= 0 && device < kStatDevices ? device : kStatDevices - 1];
}
std::atomic<long long>& other_of(int device) {
    static std::atomic<long long> o[kStatDevices];
    return o[device >= 0 && device < kStatDevices ? device : kStatDevices - 1];
}
}  // namespace

GrowthGate::GrowthGate(int device) : device_(device) {
    Gate& g = gate_of(device);
    std::unique_lock<std::mutex> lk(g.m);
    g.cv.wait(lk, [&] { return !g.held; });
    g.held = true;
}

void GrowthGate::release() {
    if (!held_) return;
    held_ = false;
    Gate& g = gate_of(device_);
    {
        std::lock_guard<std::mutex> lk(g.m);
        g.held = false;
    }
    g.cv.notify_one();
}

void add_other_bytes(int device, long long delta) { other_of(device).fetch_add(delta); }

namespace {
struct Trims {
    std::mutex m;
    int next = 1;
    std::vector<std::pair<int, std::function<void()>>> fns;
};
Trims& trims_of(int device) {
    static Trims t[kStatDevices];
    return t[device >= 0 && device < kStatDevices ? device : kStatDevices - 1];
}
}  // namespace

int register_trim(int device, std::function<void()> trim) {
    Trims& t = trims_of(device);
    std::lock_guard<std::mutex> lk(t.m);
    t.fns.emplace_back(t.next, std::move(trim));
    return t.next++;
}

void unregister_trim(int device, int id) {
    Trims& t = trims_of(device);
    std::lock_guard<std::mutex> lk(t.m);
    t.fns.erase(std::remove_if(t.fns.begin(), t.fns.end(), [&](const auto& f) { return f.first == id; }), t.fns.end());
}

void trim_others(int device) {
    Trims& t = trims_of(device);
    std::lock_guard<std::mutex> lk(t.m);
    for (auto& f : t.fns) f.second();
}
uint64_t other_bytes(int device) {
    const long long v = other_of(device).load();
    return v > 0 ? static_cast<uint64_t>(v) : 0;
}

MemStats mem_stats(int device) {
    const DeviceStats& s = stats_of(device);
    MemStats r;
    r.current = s.current.load();
    r.peak = std::max(s.peak.load(), r.current);
    return r;
}

void reset_peak(int device) {
    DeviceStats& s = stats_of(device);
    s.peak.store(s.current.load());
}

MemStats mem_stats() { return mem_stats(current_device()); }
void reset_peak() { reset_peak(current_device()); }

void cancel_now() {
    cudaDeviceSynchronize();
    cudaGetLastError();
    throw Cancelled();
}

CancelPoints::~CancelPoints() {
    for (cudaEvent_t e : ev_) cudaEventDestroy(e);
}

void CancelPoints::point(cudaStream_t stream) {
    CancelFlag f = current_cancel();
    if (!f) return;
    if (cancel_requested(f)) cancel_now();
    const size_t ring = static_cast<size_t>(depth_) + 1;
    if (ev_.empty()) {
        ev_.resize(ring, nullptr);
        for (auto& e : ev_) SRUP_CUDA(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    if (n_ >= static_cast<size_t>(depth_)) SRUP_CUDA(cudaEventSynchronize(ev_[(n_ - depth_) % ring]));
    SRUP_CUDA(cudaEventRecord(ev_[n_ % ring], stream));
    ++n_;
    if (cancel_requested(f)) cancel_now();
}

size_t device_used_bytes() {
    size_t free_b = 0, total = 0;
    SRUP_CUDA(cudaMemGetInfo(&free_b, &total));
    return total - free_b;
}

namespace {
thread_local bool t_spill_guard = false;
std::string mib_text(uint64_t b) { return std::to_string((b + (1 << 19)) >> 20) + " MiB"; }
}  // namespace

size_t dedicated_free_bytes() {
    size_t free_b = 0, total = 0;
    SRUP_CUDA(cudaMemGetInfo(&free_b, &total));
    return free_b;
}

namespace {
// The three functions of NVML this needs. The library comes with the driver.
struct Nvml {
    struct Memory {
        unsigned long long total, free, used;
    };
    int (*by_pci)(const char*, void**) = nullptr;
    int (*memory)(void*, Memory*) = nullptr;
    bool ok = false;
    Nvml() {
        void* const m = open_nvml();
        if (!m) return;
        const auto init = reinterpret_cast<int (*)()>(library_function(m, "nvmlInit_v2"));
        by_pci = reinterpret_cast<int (*)(const char*, void**)>(library_function(m, "nvmlDeviceGetHandleByPciBusId_v2"));
        memory = reinterpret_cast<int (*)(void*, Memory*)>(library_function(m, "nvmlDeviceGetMemoryInfo"));
        ok = init && by_pci && memory && init() == 0;
    }
};
}  // namespace

bool card_free_bytes(int device, uint64_t* bytes) {
    struct Reading {
        void* handle = nullptr;
        uint64_t at = 0;
        uint64_t free = 0;
    };
    static std::mutex mutex;
    static Nvml nvml;
    static Reading readings[kStatDevices];
    std::lock_guard lock(mutex);
    if (!nvml.ok || device < 0 || device >= kStatDevices) return false;
    Reading& r = readings[device];
    if (!r.handle) {
        char id[32]{};
        if (cudaDeviceGetPCIBusId(id, sizeof id, device) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (nvml.by_pci(id, &r.handle) != 0) {
            r.handle = nullptr;
            return false;
        }
    }
    if (const uint64_t now = tick_ms(); !r.at || now - r.at > 500) {
        Nvml::Memory m{};
        if (nvml.memory(r.handle, &m) != 0) return false;
        r.at = now, r.free = m.free;
    }
    *bytes = r.free;
    return true;
}

namespace {
// Windows recomputes the budget continually; one reading can be up to about 150 MiB low or high. Five readings
// 10 ms apart: the highest, and whether any of them shows the process within its budget.
struct FreeReadings {
    size_t highest = 0;
    bool any_within = false;
};
FreeReadings read_free_settled() {
    FreeReadings r;
    for (int k = 0; k < 5; ++k) {
        if (k) {
            check_cancel(current_cancel());  // inside a call with a token: a cancel ends the readings
            sleep_ms(10);
        }
        const size_t f = dedicated_free_bytes();
        r.highest = std::max(r.highest, f);
        r.any_within = r.any_within || f > 0;
    }
    return r;
}
}  // namespace

// Test aid, not part of the interface: with SRUP_TEST_NO_MEMORY_CHECK set in the process environment the
// dedicated-memory checks are off, so that a test can see what the same load or run does without them (whether it
// would spill). Read from the process environment block at every check, so a test can switch it between calls.
bool memory_checks_enabled() {
#ifdef SRUP_TEST_SWITCHES  // dev builds only: tests measure ground truth with the checks off
    return !env_present(L"SRUP_TEST_NO_MEMORY_CHECK");
#else
    return true;
#endif
}

namespace {
// Over-budget test while the probe is held: DXGI's signed budget minus usage (cudaMemGetInfo's free figure is the
// same quantity stopped at 0), five readings 10 ms apart. `within` if any reading is above 0; `best` is the highest.
struct SlackReadings {
    bool within = false;
    bool known = false;
    long long best = LLONG_MIN;
};
SlackReadings read_slack_settled() {
    SlackReadings r;
    for (int k = 0; k < 5; ++k) {
        if (k) {
            check_cancel(current_cancel());  // inside a call with a token: a cancel ends the readings
            sleep_ms(10);
        }
        long long v = 0;
        if (memory_budget_slack(&v)) {
            r.known = true;
        } else {
            v = static_cast<long long>(dedicated_free_bytes());  // 0 when over the budget
        }
        r.best = std::max(r.best, v);
        r.within = r.within || v > 0;
    }
    return r;
}
}  // namespace

void require_dedicated(size_t bytes, size_t margin) {
    if (!memory_checks_enabled()) return;
    // `need` is what the engine requires free: the allocation plus the reserve. Both figures a refusal reports are
    // this need and a measured free figure, which is below it by construction (no adjustment).
    const size_t need = bytes + margin;
    auto refuse = [&](size_t free_now) {
        throw DeviceOutOfMemory("not enough free GPU memory: needs " + mib_text(need) + " (including a " +
                                    mib_text(margin) + " reserve), " + mib_text(free_now) +
                                    " free; the driver would move the excess to system memory, many times slower",
                                need, free_now);
    };
    // Cancellable throughout (the probe takes about 0.25 s for 8 GiB): the readings check between themselves, the
    // probe at every piece; a cancel frees what the probe holds and returns SRUP_CANCELLED, never a refusal.
    const CancelFlag cancel = current_cancel();
    const size_t free0 = read_free_settled().highest;
    if (free0 < need) refuse(free0);
    // The free figure counts only resident memory: memory another holder has allocated but not yet used is not in
    // it, and Windows lowers the budget once memory near it is written. So hold and write the need and stop at the
    // first piece that takes the process over its budget (the rest would go to system memory, slowly). In pieces of
    // 256 MiB, each allocated and written in turn: one block would be made resident at once by its first write
    // (about 75 ms for 8 GiB, without a chance to cancel).
    struct Probe {
        std::vector<void*> parts;
        void release() {
            for (void* q : parts) cudaFree(q);
            parts.clear();
            cudaGetLastError();
        }
        ~Probe() { release(); }
    } probe;
    constexpr size_t kStep = size_t{256} << 20;
    size_t held = 0;
    bool over = false;
    long long slack = 0;
    while (held < need && !over) {
        check_cancel(cancel);
        const size_t n = std::min(kStep, need - held);
        void* q = nullptr;
        if (cudaMalloc(&q, n) != cudaSuccess) {
            // The allocation failed although the free figure is high enough: memory committed elsewhere but not
            // resident (the free figure does not show it) has used up what the driver can hand out. Free, measured:
            // what could be allocated, in pieces of 256 MiB.
            cudaGetLastError();
            probe.release();
            check_cancel(cancel);
            refuse(held);
        }
        probe.parts.push_back(q);
        cudaError_t s = cudaMemset(q, 0, n);
        if (s == cudaSuccess) s = cudaDeviceSynchronize();
        if (s != cudaSuccess) throw_cuda_error(s, "require_dedicated", __FILE__, __LINE__);
        held += n;
        if (dedicated_free_bytes() == 0) {  // over the budget now; make sure (jitter)
            const SlackReadings r = read_slack_settled();
            over = !r.within;
            slack = r.best;
        }
    }
    if (!over) {  // written in full: the budget may still drop a moment later
        check_cancel(cancel);
        const SlackReadings r = read_slack_settled();
        over = !r.within;
        slack = r.best;
    }
    probe.release();
    check_cancel(cancel);
    // Free, measured with the probe held: what it held plus the (negative) budget slack, or 0 when DXGI cannot say.
    if (over) refuse(slack == LLONG_MIN || slack >= 0 ? 0 : static_cast<size_t>(std::max(0ll, static_cast<long long>(held) + slack)));
}

bool dedicated_slack(long long* slack) { return memory_budget_slack(slack); }

SpillGuard::SpillGuard() : prev_(t_spill_guard) { t_spill_guard = memory_checks_enabled(); }
SpillGuard::~SpillGuard() { t_spill_guard = prev_; }

void DeviceBuffer::alloc(size_t bytes) {
    free();
    if (bytes == 0) return;
    device_ = current_device();
    cudaError_t e = cudaMalloc(&ptr_, bytes);
    if (e != cudaSuccess) {
        ptr_ = nullptr;
        cudaGetLastError();  // an allocation failure is not sticky; clear it
        size_t free_b = 0, total = 0;
        cudaMemGetInfo(&free_b, &total);
        cudaGetLastError();
        const std::string msg = "out of GPU memory allocating " + mib_text(bytes) + " (engine holds " +
                                mib_text(mem_stats(device_).current) + ", " + mib_text(free_b) + " free): " +
                                cuda_error_text(e);
        if (e == cudaErrorMemoryAllocation)
            throw DeviceOutOfMemory(msg, bytes, free_b);
        throw CudaError(e, msg);
    }
    if (t_spill_guard) {
        size_t free_b = 1, total = 0;
        if (cudaMemGetInfo(&free_b, &total) == cudaSuccess && free_b == 0) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            throw DeviceOutOfMemory("not enough free GPU memory allocating " + mib_text(bytes) +
                                        ": the allocation took the process over its dedicated-memory budget; the "
                                        "driver would move the excess to system memory, many times slower",
                                    bytes, 0);
        }
    }
    bytes_ = bytes;
    add_bytes(device_, bytes);
}

namespace {
bool capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    SRUP_CUDA(cudaStreamIsCapturing(stream, &st));
    return st != cudaStreamCaptureStatusNone;
}
}  // namespace

SharedArena::~SharedArena() {
    if (done_) cudaEventDestroy(done_);
}

void SharedArena::free() {
    SRUP_REQUIRE(!held_, "shared arena: freed while leased");
    buf_.free();
}

char* SharedArena::acquire(size_t bytes, cudaStream_t stream) {
    SRUP_REQUIRE(!held_, "shared arena: leased twice (two components would run at the same time)");
    if (pending_ && !capturing(stream)) SRUP_CUDA(cudaStreamWaitEvent(stream, done_, 0));
    buf_.ensure(bytes);  // a reallocation frees the old memory only after the device is idle (cudaFree synchronizes)
    held_ = true;
    return buf_.as<char>();
}

void SharedArena::release(cudaStream_t stream) noexcept {
    held_ = false;
    // not capturing(), which throws: an error may be unwinding, and on a lost device this call fails too
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) return;
    if (!done_ && cudaEventCreateWithFlags(&done_, cudaEventDisableTiming) != cudaSuccess) {
        done_ = nullptr;
        pending_ = false;
        cudaStreamSynchronize(stream);  // no event: order by waiting
        return;
    }
    pending_ = cudaEventRecord(done_, stream) == cudaSuccess;
    if (!pending_) cudaStreamSynchronize(stream);
}

void DeviceBuffer::free() {
    if (ptr_) {
        cudaFree(ptr_);
        stats_of(device_).current.fetch_sub(bytes_);
    }
    ptr_ = nullptr;
    bytes_ = 0;
}

DeviceBuffer upload(const void* host, size_t bytes) {
    DeviceBuffer b(bytes);
    SRUP_CUDA(cudaMemcpy(b.get(), host, bytes, cudaMemcpyHostToDevice));
    return b;
}

void to_bf16_host(const float* v, size_t n, uint16_t* o) {
    for (size_t i = 0; i < n; ++i) o[i] = f32_to_bf16(v[i]);
}

std::vector<uint16_t> to_bf16_host(const std::vector<float>& v) {
    std::vector<uint16_t> o(v.size());
    to_bf16_host(v.data(), v.size(), o.data());
    return o;
}

namespace {
// f64_to_f16 of a float, without its library calls: the VAE has 84 million values.
uint16_t f32_to_f16_host(float f) {
    uint32_t u, small;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return 0x7e00;  // NaN
    if (a >= 0x477ff000u) return static_cast<uint16_t>(sign | 0x7c00u);  // from 65520 up
    if (a >= 0x38800000u)  // from 2^-14 up: the exponent rebased, 13 bits rounded off to nearest even
        return static_cast<uint16_t>(sign | ((a - 0x38000000u + 0xfffu + ((a >> 13) & 1u)) >> 13));
    const float m = std::fabs(f) + 0.5f;  // rounds to 2^-24 units
    std::memcpy(&small, &m, 4);
    return static_cast<uint16_t>(sign | (small - 0x3f000000u));
}
}  // namespace

void to_f16_host(const float* v, size_t n, uint16_t* o) {
    for (size_t i = 0; i < n; ++i) o[i] = f32_to_f16_host(v[i]);
}

std::vector<uint16_t> to_f16_host(const std::vector<float>& v) {
    std::vector<uint16_t> o(v.size());
    to_f16_host(v.data(), v.size(), o.data());
    return o;
}

std::vector<float> download_f32(const float* d, size_t n) {
    std::vector<float> h(n);
    SRUP_CUDA(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost));
    return h;
}

std::vector<uint16_t> download_bf16(const bf16* d, size_t n) {
    std::vector<uint16_t> h(n);
    SRUP_CUDA(cudaMemcpy(h.data(), d, n * 2, cudaMemcpyDeviceToHost));
    return h;
}

std::vector<float> download_bf16_as_f32(const bf16* d, size_t n) {
    auto h = download_bf16(d, n);
    std::vector<float> f(n);
    for (size_t i = 0; i < n; ++i) f[i] = bf16_to_f32(h[i]);
    return f;
}

}  // namespace srup
