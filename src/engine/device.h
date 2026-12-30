// Device memory: RAII buffers with allocation tracking, and small host <-> device helpers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "common.h"

namespace srup {

using bf16 = __nv_bfloat16;
using f16 = __half;

// Bytes held by DeviceBuffer objects, per device (CUDA ordinal; each buffer counts on the device it was allocated on).
struct MemStats {
    size_t current = 0;  // bytes held by DeviceBuffer objects
    size_t peak = 0;
};
MemStats mem_stats(int device);
void reset_peak(int device);
// The same for this thread's current device.
MemStats mem_stats();
void reset_peak();
size_t device_used_bytes();  // total device memory in use (cudaMemGetInfo), all processes

// Dedicated VRAM this process may still use (cudaMemGetInfo's free figure: on Windows (WDDM) it is exactly the
// process's DXGI local-segment budget minus its usage, 0 once the usage is over the budget).
size_t dedicated_free_bytes();
// The memory of the card (CUDA ordinal) that no program holds, from the driver's own library (NVML), at most half a second
// old; the figure above counts what other programs hold as free, since Windows would move it out. False when unknown.
bool card_free_bytes(int device, uint64_t* bytes);
// False in a dev build run with SRUP_TEST_NO_MEMORY_CHECK set: the dedicated-memory checks are off (tests).
bool memory_checks_enabled();
// The device's DXGI budget minus usage for this process, signed; works before a CUDA context exists. False if
// DXGI cannot say.
bool dedicated_slack(long long* slack);
// Refuses, with DeviceOutOfMemory(bytes + margin, free), unless `bytes` more fit in dedicated VRAM with `margin` to
// spare. Windows lowers a process's budget (by about 1 GiB on the RTX 5090) only when memory near it is written, so
// the free figure alone can promise memory the driver would then place in system RAM. The check therefore also
// allocates bytes + margin, writes it, and reads the figure again: over the budget means it would spill. The block
// is freed before returning; a few milliseconds.
void require_dedicated(size_t bytes, size_t margin);
// While a SpillGuard is active on this thread, every DeviceBuffer allocation is followed by a check of the free
// figure: 0 means the allocation went over the budget (another program took memory since require_dedicated), and it
// is undone with DeviceOutOfMemory instead of being left to the driver's system-memory fallback.
class SpillGuard {
public:
    SpillGuard();
    ~SpillGuard();
    SpillGuard(const SpillGuard&) = delete;
    SpillGuard& operator=(const SpillGuard&) = delete;

private:
    bool prev_;
};

// Memory growth on a device, one component at a time. A component holds the gate from its free-memory check until
// its memory has grown to what the check was for: the upscaler's load (check to weights loaded) and run (check to
// the first tile computed: its working memory is allocated by then and stays), the colouriser's prediction (its
// working memory is freed again before it returns). So another component's reading of the free figure is never
// overtaken by this one's allocations. Not owned by a thread: one thread may acquire, another release.
class GrowthGate {
public:
    explicit GrowthGate(int device);  // waits for the device's gate
    ~GrowthGate() { release(); }
    GrowthGate(const GrowthGate&) = delete;
    GrowthGate& operator=(const GrowthGate&) = delete;
    void release();  // early (idempotent)

private:
    int device_;
    bool held_ = true;
};

// Device bytes held by components other than the upscaler (the colourisers: weights and the scratch they keep
// between predictions), per device: the upscaler's own working memory is the engine's total less its weights and
// these.
void add_other_bytes(int device, long long delta);
uint64_t other_bytes(int device);
// Memory such a component keeps between calls only to be faster (the colouriser's working memory): `trim` frees it.
// The upscaler calls trim_others() with the device's growth gate held, before its memory grows (a load, or a run
// whose working memory is not allocated yet), so the component is not inside a call then.
int register_trim(int device, std::function<void()> trim);
void unregister_trim(int device, int id);
void trim_others(int device);

class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t bytes) { alloc(bytes); }
    ~DeviceBuffer() { free(); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept : ptr_(o.ptr_), bytes_(o.bytes_), device_(o.device_) {
        o.ptr_ = nullptr;
        o.bytes_ = 0;
    }
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        if (this != &o) {
            free();
            ptr_ = o.ptr_;
            bytes_ = o.bytes_;
            device_ = o.device_;
            o.ptr_ = nullptr;
            o.bytes_ = 0;
        }
        return *this;
    }

    void alloc(size_t bytes);
    void free();
    // Grows (never shrinks) the buffer; contents are not preserved.
    void ensure(size_t bytes) {
        if (bytes > bytes_) alloc(bytes);
    }

    void* get() const { return ptr_; }
    template <typename T>
    T* as() const {
        return static_cast<T*>(ptr_);
    }
    size_t bytes() const { return bytes_; }
    explicit operator bool() const { return ptr_ != nullptr; }

private:
    void* ptr_ = nullptr;
    size_t bytes_ = 0;
    int device_ = 0;  // the device it was allocated on (its memory figures)
};

// Device memory that several components use in turn for their scratch (the VAE's activations, the transformer's
// scratch), never at the same time. A component leases it for one call (ArenaLease) and gives it back at the end
// of the call. Exclusivity holds by construction: leasing an arena that is leased throws, and a new lease makes the
// caller's stream wait for an event recorded on the previous lease's stream when that lease ended, so the GPU
// finishes the previous call's work before the next call's first kernel touches the memory, whichever streams the
// callers use. (While a stream is being captured into a CUDA graph no events are recorded or waited for.)
class SharedArena {
public:
    SharedArena() = default;
    ~SharedArena();
    SharedArena(const SharedArena&) = delete;
    SharedArena& operator=(const SharedArena&) = delete;

    size_t bytes() const { return buf_.bytes(); }
    // Frees the memory; the next lease allocates it again. Not while leased.
    void free();

private:
    friend class ArenaLease;
    char* acquire(size_t bytes, cudaStream_t stream);
    void release(cudaStream_t stream) noexcept;
    DeviceBuffer buf_;
    cudaEvent_t done_ = nullptr;
    bool held_ = false, pending_ = false;
};

// Cancellation points in a stream of GPU work, active only inside a call with a cancel flag (current_cancel()).
// Each point records an event and waits for the event recorded `depth` points earlier, so at most about `depth`
// steps of work are queued ahead of the host; then it checks the flag. On cancel it waits until the device is idle
// (no queued work can touch a buffer after the call returns) and throws Cancelled.
class CancelPoints {
public:
    explicit CancelPoints(int depth) : depth_(depth) {}
    ~CancelPoints();
    CancelPoints(const CancelPoints&) = delete;
    CancelPoints& operator=(const CancelPoints&) = delete;
    void point(cudaStream_t stream);
    void reset() { n_ = 0; }  // at the start of a call

private:
    int depth_;
    std::vector<cudaEvent_t> ev_;
    size_t n_ = 0;
};
// Stops the call: waits for the device, then throws Cancelled.
[[noreturn]] void cancel_now();

// The arena for one call: grows it to at least `bytes` (contents are not kept) and returns its base.
class ArenaLease {
public:
    ArenaLease(SharedArena& a, size_t bytes, cudaStream_t stream) : a_(a), stream_(stream) {
        base_ = a.acquire(bytes, stream);
    }
    ~ArenaLease() { a_.release(stream_); }
    ArenaLease(const ArenaLease&) = delete;
    ArenaLease& operator=(const ArenaLease&) = delete;
    char* base() const { return base_; }

private:
    SharedArena& a_;
    cudaStream_t stream_;
    char* base_ = nullptr;
};

// Uploads host data into a new buffer.
DeviceBuffer upload(const void* host, size_t bytes);
template <typename T>
DeviceBuffer upload_vec(const std::vector<T>& v) {
    return upload(v.data(), v.size() * sizeof(T));
}
std::vector<uint16_t> to_bf16_host(const std::vector<float>& v);
// One rounding of each value to FP16 (from double: weights summed exactly, then rounded once).
std::vector<uint16_t> to_f16_host(const std::vector<float>& v);
void to_bf16_host(const float* v, size_t n, uint16_t* o);
void to_f16_host(const float* v, size_t n, uint16_t* o);
std::vector<float> download_f32(const float* d, size_t n);
std::vector<uint16_t> download_bf16(const bf16* d, size_t n);
std::vector<float> download_bf16_as_f32(const bf16* d, size_t n);

}  // namespace srup
