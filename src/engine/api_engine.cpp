// C interface: images, jobs, the engine (load, run, unload) and its memory figures.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <thread>
#include <type_traits>

#include <cuda_runtime.h>

#include "adapter.h"
#include "adapter_pass.h"
#include "adapter_step.h"
#include "adapter_strokes.h"
#include "api_card.h"
#include "api_internal.h"
#include "api_memory.h"
#include "api_objects.h"
#include "area_plan.h"
#include "cuda_text.h"
#include "device.h"
#include "dit.h"
#include "dit_kernels.h"
#include "flash_pipeline.h"
#include "hash.h"
#include "int8_attention.h"
#include "area_parts.h"
#include "job.h"
#include "model_info.h"
#include "old_color.h"
#include "platform.h"
#include "upscaler.h"
#include "vae.h"
#include "tile_dispatch.h"
#include "w8a8.h"
#if SRUP_OLD_COLOR
#include "adapter_colorize.h"
#endif
#include "finish_tile.h"

namespace srup {

// One tile's device buffers (allocated for the largest tile, whatever the plan) and its bicubic input on the host.
struct TileBuffers {
    DeviceBuffer d_tile, d_mode, d_lq, d_pred, d_corr, d_out;
    DeviceBuffer d_mix;  // the tile before a change, and the mask after it (Job::keep_outside); only where there are such
    std::vector<float> h_tile;
    void free() {
        d_tile.free(), d_mode.free(), d_lq.free(), d_pred.free(), d_corr.free(), d_out.free(), d_mix.free();
        std::vector<float>().swap(h_tile);
    }
};

// One device of an engine: its copy of both models and its per-tile buffers. Used by one thread at a time (the
// running call's worker for this device).
struct EngineSlot {
    int device = 0;
    std::string name;  // the device's name, for messages
    std::unique_ptr<Upscaler> up;
    std::atomic<bool> lost{false};
    bool ran = false;  // a run has computed a tile (the first run loads further kernels)
    size_t weights = 0;
    TileBuffers buf;  // the tile in progress; allocated by the first run
    // The tile pipeline (srup_run_options.tile_pipeline): a second tile's buffers, pinned host memory for both
    // decoded tiles, a stream for the transformer and one for the VAE, and each stage's events for three tiles in
    // turn (a tile's are read once it is decoded, while the next two tiles use the other sets). With the VAE in an
    // arena of its own (Upscaler::set_separate_vae_arena). Allocated by the first pipelined run; the buffers are freed
    // by srup_engine_trim and by a run without the pipeline.
    TileBuffers buf2;
    uint16_t* h_out[2] = {nullptr, nullptr};
    // On its way to d_mix of both, also pinned: a copy from other memory waits for all that its stream has to do.
    void* h_mix[2] = {nullptr, nullptr};
    size_t h_mix_bytes[2] = {0, 0};
    FinisherOnCard finisher;  // for the tiles of a picture drawn once more
    void free_mix() {
        for (int k = 0; k < 2; ++k) {
            if (h_mix[k]) cudaFreeHost(h_mix[k]);
            h_mix[k] = nullptr, h_mix_bytes[k] = 0;
        }
    }
    cudaStream_t s_dit = nullptr, s_vae = nullptr;
    cudaEvent_t ev[3][6] = {};  // per set: encode begins, ends; predict begins, ends; decode begins, ends
    uint64_t no_pipe_until = 0;  // tick_ms: its memory was not free; not asked for again before this
    // For the adapters' runs (srup_engine_set_adapter) when the engine's own VAE is TAEF1: the official one, and its
    // bytes, which `weights` counts too.
    std::unique_ptr<Vae> color_vae;
    size_t color_vae_bytes = 0;
    // Destroyed with the slot's device current (srup_engine_destroy).
    ~EngineSlot() {
        for (uint16_t* h : h_out)
            if (h) cudaFreeHost(h);
        free_mix();
        for (auto& set : ev)
            for (cudaEvent_t e : set)
                if (e) cudaEventDestroy(e);
        if (s_dit) cudaStreamDestroy(s_dit);
        if (s_vae) cudaStreamDestroy(s_vae);
        cudaGetLastError();
    }
};

// An adapter on the device: its weights are the transformer's, `weights` counts them too.
struct HeldAdapter {
    AdapterInfo info;
    std::filesystem::path path;
    uintmax_t file_size = 0;                      // with the time: the same file still, or one written over it
    std::filesystem::file_time_type file_time{};
    size_t bytes = 0;
    std::string sha256;  // of the file; the upscale's only, for the jobs' records
    bool is(const HeldAdapter& o) const { return path == o.path && file_size == o.file_size && file_time == o.file_time; }
};

}  // namespace srup

struct srup_engine {
    std::vector<std::unique_ptr<srup::EngineSlot>> slots;  // one per device, in the order of the options
    srup_file_info tinfo{}, vinfo{};
    std::string tname, vname;
    int int8 = 0;  // resolved: 0 BF16 file, 1 fused, 2 dequant
    srup_vae_precision vae_precision = SRUP_VAE_FP16;
    std::atomic<bool> busy{false};
    std::atomic<unsigned long> busy_thread{0};  // the thread of the running call (for destroy from a callback)
    std::atomic<int> abort{0};                  // set by srup_engine_destroy: stops the running call (Eject)
    std::atomic<bool> lost{false};              // a device was lost
    // On slots[0]: the adapter that runs, and one of another kind that ran before it, which waits there to run again (a
    // batch may use two for every picture). The transformer has the same two (Transformer::swap_adapters).
    std::optional<srup::HeldAdapter> adapter, spare;
    // On every slot: the one of the upscale's tiles (Transformer::set_tile_adapter).
    std::optional<srup::HeldAdapter> upscale;
};

namespace srup {

namespace {

std::mutex g_engine_mutex;
srup_engine* g_engine = nullptr;  // at most one engine per process

// Releasing a partly loaded model frees hundreds of device buffers (up to about 55 ms for the INT8 transformer),
// which would hold up the return of a cancelled or failed load. It is done on a thread of its own instead; the next
// srup_engine_load and srup_device_release wait for that thread first (guarded by g_engine_mutex).
void* g_release_thread = nullptr;

// Models to release, each with its device.
using Releases = std::vector<std::pair<std::unique_ptr<Upscaler>, int>>;

void release_now(Releases& ups) {
    for (auto& [up, device] : ups) {
        cudaSetDevice(device);  // a failure is ignored and cleared before the frees
        cudaGetLastError();
        up.reset();
        cudaGetLastError();
    }
}

struct ReleaseJob {
    Releases ups;
};

void release_thread(void* p) {
    ReleaseJob* r = static_cast<ReleaseJob*>(p);
    release_now(r->ups);
    delete r;
}

// With a cancel flag the wait is in 10 ms slices and a cancel returns at once (SRUP_CANCELLED); the release thread
// keeps running and the next wait picks it up.
void wait_for_release(CancelFlag cancel = nullptr) {
    if (!g_release_thread) return;
    while (!wait_thread(g_release_thread, cancel ? 10 : kWaitForever)) check_cancel(cancel);
    close_thread(g_release_thread);
    g_release_thread = nullptr;
}

// A program that ends right after a failed load (srupscale-cli) must not tear the CUDA runtime down while the release
// thread still frees device memory: that crashed at exit. Exit handlers run in the reverse order of registration, and
// this one is registered after the runtime has started (a load has used it), so it runs before the runtime's own.
// In the DLL it runs at its unload, which cannot come while the thread runs (the thread holds a reference to the
// module), and at process exit the thread has already been stopped.
void wait_for_release_at_exit() {
    if (g_release_thread) wait_thread(g_release_thread, kWaitForever);
}

void release_in_background(Releases ups) {
    ups.erase(std::remove_if(ups.begin(), ups.end(), [](const auto& u) { return !u.first; }), ups.end());
    if (ups.empty()) return;
    wait_for_release();
    static std::once_flag at_exit;
    std::call_once(at_exit, [] { std::atexit(wait_for_release_at_exit); });
    auto* r = new ReleaseJob{std::move(ups)};
    g_release_thread = start_module_thread(release_thread, r, 256 * 1024);
    if (g_release_thread) return;
    ups = std::move(r->ups);
    delete r;
    release_now(ups);  // no thread: release here
}

// The models of the given slots (what each loaded so far), released in the background.
void release_slots(std::vector<std::unique_ptr<EngineSlot>>& slots) {
    Releases r;
    for (auto& s : slots)
        if (s && s->up) r.emplace_back(std::move(s->up), s->device);
    release_in_background(std::move(r));
}

// One device's figures: its engine allocations (per device) and its free and total memory.
srup_engine_memory slot_memory(const EngineSlot& s) {
    srup_engine_memory r{};
    r.size = sizeof r;
    const MemStats m = mem_stats(s.device);
    r.held = m.current;
    r.weights = s.weights;
    r.scratch = r.held > r.weights ? r.held - r.weights : 0;
    r.peak = m.peak;
    if (!s.lost) {
        cudaSetDevice(s.device);
        size_t f = 0, t = 0;
        if (cudaMemGetInfo(&f, &t) == cudaSuccess) r.device_free = f, r.device_total = t;
        cudaGetLastError();
    }
    return r;
}

std::string device_label(const EngineSlot& s) {
    return "GPU " + std::to_string(s.device) + " (" + s.name + "): ";
}

// Rethrows the exception with `prefix` before its message, as the same type with the same figures (status, CUDA
// error, the memory figures of DeviceOutOfMemory); a cancel as it is.
[[noreturn]] void rethrow_with_prefix(std::exception_ptr ep, const std::string& prefix) {
    try {
        std::rethrow_exception(ep);
    } catch (const Cancelled&) {
        throw;
    } catch (const ApiError& e) {
        throw ApiError(e.status(), prefix + e.what());
    } catch (const DeviceOutOfMemory& e) {
        throw DeviceOutOfMemory(prefix + e.what(), e.needed(), e.free_bytes());
    } catch (const CudaError& e) {
        throw CudaError(e.code(), prefix + e.what());
    } catch (const HostOutOfMemory& e) {
        throw HostOutOfMemory(prefix + e.what());
    } catch (const std::bad_alloc&) {
        throw;
    } catch (const std::invalid_argument& e) {
        throw std::invalid_argument(prefix + e.what());
    } catch (const std::exception& e) {
        throw std::runtime_error(prefix + e.what());
    }
}

// per-tile buffers, sized for the largest tile of any plan (its pixels, whatever its shape)
constexpr size_t kTileElems = static_cast<size_t>(3) * kMaxTileOut * kMaxTileOut;
constexpr size_t kLatElems = static_cast<size_t>(16) * (kMaxTileOut / 8) * (kMaxTileOut / 8);

void ensure_tile_buffers(TileBuffers& b) {
    b.d_tile.ensure(kTileElems * 4);
    b.d_mode.ensure(kLatElems * 2);
    b.d_lq.ensure(kLatElems * 4);
    b.d_pred.ensure(kLatElems * 4);
    b.d_corr.ensure(kLatElems * 4);
    b.d_out.ensure(kTileElems * 2);
    b.h_tile.resize(kTileElems);
}

std::string file_name_utf8(const wchar_t* path) {
    return utf8_from_wide(std::filesystem::path(path).filename().wstring());
}

srup_job_settings default_settings() {
    srup_job_settings s{};
    s.size = sizeof s;
    s.scale = 2;
    s.creativity = 4;
    s.timestep = 0.0f;
    s.overlap = 0.10;
    s.attention = SRUP_ATTENTION_DEFAULT;
    s.exact_input = 0;
    s.seed = 0;
    s.tiling = SRUP_TILING_AREA;
    return s;  // (and no upscale adapter)
}

}  // namespace

// With the system's commit nearly used up (memory committed but not used, by this or other programs, counts
// against it), the NVIDIA driver's CUDA library can crash instead of returning an error (seen at about 200-300 MiB
// of commit left); the engine refuses before calling CUDA.
void require_system_commit() {
    constexpr uint64_t kMinCommit = uint64_t{1} << 30;
    uint64_t available = 0, total = 0;
    if (commit_memory(&available, &total) && available < kMinCommit)
        throw ApiError(SRUP_E_HOST_OUT_OF_MEMORY,
                       "the system's memory commit limit is nearly reached: " +
                           std::to_string(available >> 20) + " MiB of commit left of " +
                           std::to_string(total >> 20) + " MiB (at least 1024 MiB are needed)");
}

void select_device(int dev) {
    const cudaError_t e = cudaSetDevice(dev);
    if (e == cudaErrorMemoryAllocation) {
        // Creating the CUDA context failed for memory. With the GPU's memory free, what ran out is the system's commit
        // limit (memory committed but not used, by this or other programs, counts against it).
        cudaGetLastError();
        const uint64_t need = runtime_device_bytes(false) + device_margin_bytes();
        long long slack = 0;
        const bool known = dedicated_slack(&slack);
        if (known && slack > static_cast<long long>(need))
            throw ApiError(SRUP_E_HOST_OUT_OF_MEMORY,
                           "cannot create the CUDA context: out of memory while " + std::to_string(slack >> 20) +
                               " MiB of GPU memory are free; the system's memory commit limit is probably reached");
        const uint64_t free_b = known && slack > 0 ? static_cast<uint64_t>(slack) : 0;
        throw DeviceOutOfMemory("cannot create the CUDA context: not enough free GPU memory: needs " +
                                    std::to_string(need >> 20) + " MiB, " + std::to_string(free_b >> 20) + " MiB free",
                                need, free_b);
    }
    if (e != cudaSuccess) {
        cudaGetLastError();
        const std::string text = std::string("cannot use CUDA device ") + std::to_string(dev) + ": " + cuda_error_text(e);
        if (is_sticky_cuda_error(e) && e != cudaErrorDevicesUnavailable) throw CudaError(e, text);  // lost; one in use elsewhere is not
        throw ApiError(SRUP_E_NO_DEVICE, text);
    }
}

namespace {

// Of the upscaler alone: the networks beside it (add_other_bytes) come and go while it loads.
size_t own_bytes(int device) { return mem_stats(device).current - other_bytes(device); }

AttentionKind resolve_attention(srup_attention a, std::string* name) {
    switch (a) {
        case SRUP_ATTENTION_DEFAULT:
#ifdef SRUP_HAVE_FLASH2
            *name = "flash2";
            return AttentionKind::Flash2;
#else
            *name = "mea";
            return AttentionKind::Mea;
#endif
        case SRUP_ATTENTION_FLASH2:
#ifdef SRUP_HAVE_FLASH2
            *name = "flash2";
            return AttentionKind::Flash2;
#else
            throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "this build has no FlashAttention-2");
#endif
        case SRUP_ATTENTION_MEA: *name = "mea"; return AttentionKind::Mea;
        case SRUP_ATTENTION_INT8:
            if (!have_int8_attention()) throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "this build has no INT8 attention");
            *name = "int8";
            return AttentionKind::Int8;
        case SRUP_ATTENTION_NAIVE: *name = "naive"; return AttentionKind::Naive;
    }
    throw ApiError(SRUP_E_INVALID_ARGUMENT, "unknown attention kernel");
}

}  // namespace

void validate_settings(const srup_job_settings& s) {
    if (s.scale != 1 && s.scale != 2 && s.scale != 4) throw ApiError(SRUP_E_INVALID_ARGUMENT, "scale must be 1, 2 or 4");
    if (s.timestep <= 0.0f && (s.creativity < 0 || s.creativity > 8))
        throw ApiError(SRUP_E_INVALID_ARGUMENT, "creativity must be 0..8");
    if (!(s.overlap > 0.0 && s.overlap < 1.0)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "overlap must lie in (0, 1)");
    if (s.attention < SRUP_ATTENTION_DEFAULT || s.attention > SRUP_ATTENTION_NAIVE)
        throw ApiError(SRUP_E_INVALID_ARGUMENT, "unknown attention kernel");
    if (!(s.timestep >= 0.0f)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "timestep must be 0 or positive");
    if (s.tiling != SRUP_TILING_FITTED && s.tiling != SRUP_TILING_GRID1024 && s.tiling != SRUP_TILING_WHOLE && s.tiling != SRUP_TILING_AREA)
        throw ApiError(SRUP_E_INVALID_ARGUMENT, "unknown tiling");
    if (!std::memchr(s.upscale_adapter, 0, sizeof s.upscale_adapter))
        throw ApiError(SRUP_E_INVALID_ARGUMENT, "upscale_adapter is not a text");
}

namespace {

// Whether the tiles of the job run with the engine's upscale adapter.
AdapterUse tile_use(const Job& job) { return job.settings().upscale_adapter[0] ? AdapterUse::Tiles : AdapterUse::None; }

// The device memory a run of this job's plan works in beyond the weights (see srup_engine_run's checks); pipeline:
// with the tile pipeline (tiled plans only); lora: with a LoRA in the tiles.
uint64_t plan_device_bytes(const srup_engine& e, const Grid& g, bool fused, srup_attention attention, bool pipeline, bool lora) {
    const bool tiny = e.vinfo.vae_layout == SRUP_VAE_TAEF1;
    if (g.tiling == Tiling::Whole)
        return whole_device_bytes(e.slots[0]->up->transformer()->info(), g.W, g.H, g.scale, fused, tiny);
    return scratch_device_bytes(fused, attention, tiny, g.tile_w, g.tile_h, pipeline, lora) + shape_device_bytes(g);
}

// The tile pipeline's memory: the second tile's buffers, the pinned host memory and the VAE's own arena. Streams and
// events stay (they hold no device memory to speak of).
void release_pipeline(EngineSlot& sl) {
    sl.up->set_separate_vae_arena(false);
    sl.buf2.free();
    for (uint16_t*& h : sl.h_out)
        if (h) {
            cudaFreeHost(h);
            h = nullptr;
        }
    sl.free_mix();
}

// The adapter that runs, off the device.
void drop_adapter(srup_engine& e, EngineSlot& sl) {
    if (!e.adapter) return;
    sl.weights -= e.adapter->bytes;
    e.adapter.reset();
    sl.up->transformer()->clear_adapter();
}

// The one that waits. false: there is none on this device.
bool drop_spare(srup_engine& e, EngineSlot& sl) {
    if (!e.spare || &sl != e.slots[0].get()) return false;
    sl.weights -= e.spare->bytes;
    e.spare.reset();
    sl.up->transformer()->clear_spare_adapter();
    return true;
}

// Both, and the VAE that came with them.
void drop_adapters(srup_engine& e, EngineSlot& sl) {
    drop_adapter(e, sl);
    drop_spare(e, sl);
    sl.up->transformer()->clear_adapter();  // one that failed half way
    sl.color_vae.reset();
    sl.weights -= sl.color_vae_bytes;
    sl.color_vae_bytes = 0;
}

// require_dedicated for a run or an adapter; an adapter that only waits gives way first.
void require_or_drop_spare(srup_engine& e, EngineSlot& sl, uint64_t bytes) {
    try {
        return require_dedicated(bytes, device_margin_bytes());
    } catch (const DeviceOutOfMemory&) {
        if (!drop_spare(e, sl)) throw;
    }
    require_dedicated(bytes, device_margin_bytes());
}

// The memory check of one device before a run's first tile: the scratch arenas and tile buffers, unless already held,
// must fit in dedicated memory (refuse at once instead of spilling). Returns whether the run uses the tile pipeline:
// asked for, a tiled plan, and its extra memory free; otherwise the stages run one at a time, with the pipeline's
// memory freed. Then allocates the first tile's buffers.
bool prepare_memory(srup_engine& e, EngineSlot& sl, const Job& job, srup_attention attention, bool pipeline) {
    const Grid& g = job.work();
    const bool fused = e.int8 == 1;
    const bool lora = tile_use(job) == AdapterUse::Tiles && e.upscale && e.upscale->info.form == AdapterForm::Lora;
    const uint64_t extra = (sl.ran ? 0 : run_extra_bytes(fused)) + (job.finer() ? FinisherOnCard::table_bytes() : 0);
    constexpr uint64_t kGrowth = 64 * (1ull << 20);  // below this, an allocation is not a growth worth checking
    auto held = [&] { return mem_stats(sl.device).current - sl.weights - other_bytes(sl.device); };
    bool pipe = pipeline && g.tiling != Tiling::Whole && tick_ms() >= sl.no_pipe_until;
    if (pipe) {
        const uint64_t want = plan_device_bytes(e, g, fused, attention, true, lora) + extra, have = held();
        if (want > have + kGrowth) {  // it will grow: a colouriser's cached working memory goes first
            trim_others(sl.device);
            try {
                require_or_drop_spare(e, sl, want - have);
            } catch (const DeviceOutOfMemory&) {
                pipe = false;  // one stage at a time needs less
                sl.no_pipe_until = tick_ms() + 5000;  // the check takes 40 ms: not for every picture or video frame
            }
        }
    }
    if (!pipe) {
        release_pipeline(sl);
        const uint64_t want = plan_device_bytes(e, g, fused, attention, false, lora) + extra, have = held();
        if (want > have + kGrowth) {
            trim_others(sl.device);
            require_or_drop_spare(e, sl, want - have);
        }
    }
    ensure_tile_buffers(sl.buf);
    if (g.tiling != Tiling::Whole) {  // the position tables of every tile shape now, not while tiles are in progress
        std::vector<std::pair<int, int>> latents;
        for (const auto& [w, h] : g.shapes()) latents.emplace_back(h / 8, w / 8);
        sl.up->transformer()->prepare_shapes(latents);
    }
    return pipe;
}

// Everything a run works in and can allocate again.
void free_scratch(EngineSlot& sl) {
    release_pipeline(sl);
    sl.up->transformer()->release_scratch();
    sl.up->vae()->release_scratch();
    sl.finisher.free();
    if (sl.color_vae) sl.color_vae->release_scratch();
    sl.buf.free();
}

// The memory check of a colour run, as prepare_memory's. Memory a pipelined upscale left stays as it is when the run
// fits beside it, so that a batch does not allocate it anew for every picture; otherwise it goes.
void prepare_adapter_memory(srup_engine& e, EngineSlot& sl, int w, int h) {
    const bool fused = e.int8 == 1;
    constexpr uint64_t kGrowth = 64 * (1ull << 20);
    auto fits = [&](bool pipeline) {
        const uint64_t want = adapter_scratch_bytes(fused, w, h, pipeline) + (sl.ran ? 0 : run_extra_bytes(fused));
        const uint64_t have = mem_stats(sl.device).current - sl.weights - other_bytes(sl.device);
        if (want <= have + kGrowth) return;
        trim_others(sl.device);
        require_or_drop_spare(e, sl, want - have);
    };
    if (sl.buf2.d_tile) {
        try {
            return fits(true);
        } catch (const DeviceOutOfMemory&) {
        }
    }
    release_pipeline(sl);
    fits(false);
}

// The file's place in the engine: with its size and time, the same file still or not.
HeldAdapter adapter_file(const std::filesystem::path& path) {
    HeldAdapter h;
    h.path = path;
    std::error_code no_size, no_time;  // of a file that is not there: open_adapter tells
    h.file_size = std::filesystem::file_size(path, no_size);
    h.file_time = std::filesystem::last_write_time(path, no_time);
    if (no_size || no_time) h.file_size = 0;
    return h;
}

void require_its_model(const srup_engine& e, const AdapterInfo& a) {
    if (e.tinfo.variant == (a.flash ? SRUP_VARIANT_FLASH : SRUP_VARIANT_4B)) return;
    throw ApiError(SRUP_E_MISMATCH, "the adapter \"" + a.id + "\" is made for the " + (a.flash ? "2B" : "4B") + " model, not for " + e.tname +
                                        (e.tinfo.variant == SRUP_VARIANT_FLASH ? " (2B)" : e.tinfo.variant == SRUP_VARIANT_4B ? " (4B)" : ""));
}

// Makes the adapter at `path` the one that runs: the one that waits, without moving anything, or a new one from the
// file. The one before it waits then if it is of another kind. On any error the caller takes both away.
void put_adapter(srup_engine& e, EngineSlot& sl, const std::filesystem::path& path, const wchar_t* vae_path, srup_cancel* cancel) {
    const bool tiny = e.vinfo.vae_layout == SRUP_VAE_TAEF1;
    if (tiny && !vae_path)
        throw ApiError(SRUP_E_INVALID_ARGUMENT, "the engine runs TAEF1: the adapter needs the path of the official VAE");
    const CancelFlag cf(cancel ? &cancel->flag : nullptr, &e.abort);
    CancelScope cancel_scope(cf);
    check_cancel(cf);
    Transformer& tr = *sl.up->transformer();
    HeldAdapter next = adapter_file(path);
    auto same = [&](const std::optional<HeldAdapter>& h) { return h && next.file_size && h->is(next); };
    if (same(e.adapter)) return;
    if (same(e.spare)) {
        std::swap(e.adapter, e.spare);
        tr.swap_adapters();
        return;
    }

    SafeTensors st;
    next.info = open_adapter(path.wstring().c_str(), st);
    require_its_model(e, next.info);
    if (!next.info.recipe.whole_photo())
        throw ApiError(SRUP_E_MISMATCH, "the adapter \"" + next.info.id + "\" is for the tiles of an upscale (srup_engine_set_upscale_adapter)");
    try {
        tr.timestep_index(next.info.recipe.first_t);
        if (next.info.recipe.two_passes()) tr.timestep_index(next.info.recipe.tile_t);
    } catch (const std::exception& ex) {
        throw ApiError(SRUP_E_MISMATCH, std::string("the adapter does not go with this model file: ") + ex.what());
    }
    if (e.adapter && e.adapter->info.recipe.kind != next.info.recipe.kind) {
        std::swap(e.adapter, e.spare);
        tr.swap_adapters();
    }
    drop_adapter(e, sl);  // one of the same kind, or the one that waited until now

    const bool with_vae = tiny && !sl.color_vae;
    require_system_commit();
    GrowthGate gate(sl.device);
    const uint64_t need = adapter_weight_bytes(st) + (with_vae ? vae_device_bytes(false) : 0);
    trim_others(sl.device);
    try {
        require_or_drop_spare(e, sl, need);
    } catch (const DeviceOutOfMemory&) {
        free_scratch(sl);  // an upscale's working memory: the next run asks for what it needs
        require_dedicated(need, device_margin_bytes());
    }
    SpillGuard spill_guard;
    const size_t before = own_bytes(sl.device);
    try {
        tr.set_adapter(st, next.info);
        next.bytes = own_bytes(sl.device) - before;
        sl.weights += next.bytes;
        e.adapter = std::move(next);
        if (with_vae) {
            const size_t held = own_bytes(sl.device);
            sl.color_vae = std::make_unique<Vae>();
            sl.color_vae->open(std::filesystem::path(vae_path), VaePrecision::Fp16);
            if (sl.color_vae->tiny()) throw std::runtime_error("the VAE given for the adapter is TAEF1, not the official one");
            sl.up->share_arena(*sl.color_vae);
            sl.color_vae_bytes = own_bytes(sl.device) - held;
            sl.weights += sl.color_vae_bytes;
        }
    } catch (const std::exception& ex) {
        if (dynamic_cast<const CudaError*>(&ex) || dynamic_cast<const Cancelled*>(&ex) || dynamic_cast<const DeviceOutOfMemory*>(&ex) ||
            dynamic_cast<const HostOutOfMemory*>(&ex) || dynamic_cast<const std::bad_alloc*>(&ex))
            throw;
        throw ApiError(SRUP_E_UNSUPPORTED_FILE, std::string("cannot use the adapter: ") + ex.what());
    }
}

void drop_upscale_adapter(srup_engine& e) {
    for (auto& sp : e.slots) {
        select_device(sp->device);
        if (e.upscale) sp->weights -= e.upscale->bytes;
        sp->up->transformer()->clear_tile_adapter();  // also one that failed half way
    }
    e.upscale.reset();
}

// Puts the adapter at `path` beside every device's model, for the tiles of the jobs that name it. On any error the caller
// takes it away again.
void put_upscale_adapter(srup_engine& e, const std::filesystem::path& path, srup_cancel* cancel) {
    HeldAdapter next = adapter_file(path);
    if (e.upscale && next.file_size && e.upscale->is(next)) return;
    SafeTensors st;
    next.info = open_adapter(path.wstring().c_str(), st);
    require_its_model(e, next.info);
    if (!next.info.recipe.in_tiles())
        throw ApiError(SRUP_E_MISMATCH, "the adapter \"" + next.info.id + "\" is for whole photos, not for the tiles of an upscale");
    {
        Sha256 h;
        h.update(st.raw(), st.file_size());
        next.sha256 = h.hex();
    }
    drop_upscale_adapter(e);
    const CancelFlag cf(cancel ? &cancel->flag : nullptr, &e.abort);
    CancelScope cancel_scope(cf);
    require_system_commit();
    const uint64_t need = adapter_weight_bytes(st);
    for (size_t k = 0; k < e.slots.size(); ++k) {
        EngineSlot& sl = *e.slots[k];
        check_cancel(cf);
        select_device(sl.device);
        GrowthGate gate(sl.device);
        try {
            require_or_drop_spare(e, sl, need);
        } catch (const DeviceOutOfMemory&) {
            trim_others(sl.device);
            free_scratch(sl);  // an upscale's working memory: the next run asks for what it needs
            require_dedicated(need, device_margin_bytes());
        }
        SpillGuard spill_guard;
        const size_t before = own_bytes(sl.device);
        try {
            sl.up->transformer()->set_tile_adapter(st, next.info);
        } catch (const std::exception& ex) {
            if (dynamic_cast<const CudaError*>(&ex) || dynamic_cast<const DeviceOutOfMemory*>(&ex) || dynamic_cast<const HostOutOfMemory*>(&ex) ||
                dynamic_cast<const std::bad_alloc*>(&ex))
                throw;
            throw ApiError(SRUP_E_UNSUPPORTED_FILE, std::string("cannot use the adapter: ") + ex.what());
        }
        next.bytes = own_bytes(sl.device) - before;
    }
    for (auto& sp : e.slots) sp->weights += next.bytes;
    e.upscale = std::move(next);
}

// A tile's result before its timings.
srup_tile_result tile_result(const Grid& g, int idx, int device) {
    srup_tile_result res{};
    res.size = sizeof res;
    res.index = idx, res.row = g.tiles[idx].strip, res.col = g.tiles[idx].place;
    const Rect v = g.visible_rect(idx);
    res.visible = srup_rect{v.x, v.y, v.w, v.h};
    res.device = device;
    return res;
}

// The tile just decoded into buffers `k` of the slot: outside the mask it is the one of the job before (Job::keep_outside), which has it by now.
void mix_outside(EngineSlot& sl, int k, const Job& job, int idx, cudaStream_t s) {
    if (!job.before() || job.finer()) return;  // (that one's tiles are smaller by now: Job::finished)
    TileBuffers& b = k == 0 ? sl.buf : sl.buf2;
    const MaskPart p = mask_part(job.grid(), job.grid().output_rect(idx), job.outside()->w, job.outside()->h);
    const std::vector<float> mask = cut_mask(job.outside()->mask, p);
    const TilePixels was = job.before()->pixels(idx);
    if (!was) throw std::logic_error("the tile before the change is not there");
    const size_t tile = 3 * job.grid().pixels(idx) * 2, all = tile + mask.size() * sizeof(float);
    if (sl.h_mix_bytes[k] < all) {
        if (sl.h_mix[k]) SRUP_CUDA(cudaFreeHost(sl.h_mix[k]));
        sl.h_mix[k] = nullptr, sl.h_mix_bytes[k] = 0;
        SRUP_CUDA(cudaMallocHost(&sl.h_mix[k], all));
        sl.h_mix_bytes[k] = all;
    }
    std::memcpy(sl.h_mix[k], was.get(), tile);
    std::memcpy(static_cast<char*>(sl.h_mix[k]) + tile, mask.data(), all - tile);
    b.d_mix.ensure(all);
    SRUP_CUDA(cudaMemcpyAsync(b.d_mix.get(), sl.h_mix[k], all, cudaMemcpyHostToDevice, s));
    const uint16_t* d = b.d_mix.as<uint16_t>();
    mix_tile(d, reinterpret_cast<const float*>(d + tile / 2), p, b.d_out.as<uint16_t>(), sl.up->vae()->precision() == VaePrecision::Fp16, s);
}

// The tile just decoded into buffers `k`, of a job that draws a picture once more: finished in place, on the card. False: there is no room, a processor is to do it.
bool finish_on_card(EngineSlot& sl, int k, const Job& job, int idx, cudaStream_t s) {
    if (!job.finer()) return false;
    uint16_t* const px = (k == 0 ? sl.buf : sl.buf2).d_out.as<uint16_t>();
    try {
        sl.finisher.finish(job.finer()->to_finish(idx), px, sl.up->vae()->precision() == VaePrecision::Fp16, px, k, sl.up->vae()->arena(), s);
        return true;
    } catch (const DeviceOutOfMemory&) {
        (void)cudaGetLastError();
        return false;
    }
}

// A whole picture through Flash: the one tile, through flash_upscale (after speedyrulz's fork, v0.2.5).
std::unique_ptr<uint16_t[]> compute_whole(EngineSlot& e, const Job& job, float t, srup_tile_result& res) {
    const Grid& g = job.grid();
    const size_t n = g.pixels(0);
    std::unique_ptr<uint16_t[]> out;
    const FlashWith with{tile_use(job), job.signal_share, job.signal_light, !job.holds_colors()};
    if (job.in_parts()) {  // only what changes, and the rest as it was
        const bool f16 = e.up->vae()->precision() == VaePrecision::Fp16;
        out = job.as_before_parts();
        std::vector<float> in;
        std::vector<uint16_t> made;
        for (const WholePart& p : job.outside()->parts) {
            const Rect& r = p.region;
            const int x = r.x / g.scale, y = r.y / g.scale, w = r.w / g.scale, h = r.h / g.scale;
            const size_t from = static_cast<size_t>(w) * h;
            in.resize(3 * from), made.resize(3 * static_cast<size_t>(r.w) * r.h);
            for (size_t k = 0; k < 3; ++k)
                for (int i = 0; i < h; ++i)
                    std::copy_n(job.padded().data() + (k * g.H + y + i) * g.W + x, w, in.data() + k * from + static_cast<size_t>(i) * w);
            FlashTimes ft;
            flash_upscale(*e.up->transformer(), *e.up->vae(), in.data(), h, w, g.scale, t, made.data(), &ft, nullptr, with);
            res.bicubic_ms += 1e3 * ft.bicubic, res.encode_ms += 1e3 * ft.encode;
            res.predict_ms += 1e3 * ft.predict, res.decode_ms += 1e3 * ft.decode;
            job.lay_part(p, made.data(), f16, out.get());
        }
        return out;
    }
    out = std::make_unique<uint16_t[]>(3 * n);
    FlashTimes ft;
    flash_upscale(*e.up->transformer(), *e.up->vae(), job.padded().data(), g.H, g.W, g.scale, t, out.get(), &ft, nullptr, with);
    res.bicubic_ms = 1e3 * ft.bicubic, res.encode_ms = 1e3 * ft.encode;
    res.predict_ms = 1e3 * ft.predict, res.decode_ms = 1e3 * ft.decode;
    if (job.before()) job.mix(0, out.get(), e.up->vae()->precision() == VaePrecision::Fp16);
    return out;
}

// Runs one tile through bicubic, encode, predict and decode; returns its BF16 pixels.
std::unique_ptr<uint16_t[]> compute_tile(EngineSlot& e, const Job& job, int idx, float t, srup_tile_result& res,
                                         CancelFlag cancel) {
    const Grid& g = job.work();
    if (g.tiling == Tiling::Whole) return compute_whole(e, job, t, res);
    cudaStream_t s = nullptr;
    const int TW = g.output_rect(idx).w, TH = g.output_rect(idx).h;
    const size_t tile_elems = 3 * g.pixels(idx), lat_elems = static_cast<size_t>(16) * (TW / 8) * (TH / 8);
    Stopwatch sw;
    job.input_tile(idx, e.buf.h_tile.data());
    SRUP_CUDA(cudaMemcpyAsync(e.buf.d_tile.get(), e.buf.h_tile.data(), tile_elems * 4, cudaMemcpyHostToDevice, s));
    SRUP_CUDA(cudaStreamSynchronize(s));
    res.bicubic_ms = 1e3 * sw.seconds();
    check_cancel(cancel);
    sw.reset();
    e.up->vae()->encode(e.buf.d_tile.as<float>(), TH, TW, e.buf.d_mode.as<bf16>(), e.buf.d_lq.as<float>(), s);
    SRUP_CUDA(cudaStreamSynchronize(s));
    res.encode_ms = 1e3 * sw.seconds();
    check_cancel(cancel);
    sw.reset();
    e.up->transformer()->predict(e.buf.d_lq.as<float>(), TH / 8, TW / 8, t, e.buf.d_pred.as<float>(), s, tile_use(job), job.signal_share,
                                 job.signal_light);
    dit_correct(e.buf.d_lq.as<float>(), e.buf.d_pred.as<float>(), t, e.buf.d_corr.as<float>(), lat_elems, s);
    SRUP_CUDA(cudaStreamSynchronize(s));
    res.predict_ms = 1e3 * sw.seconds();
    check_cancel(cancel);
    sw.reset();
    e.up->vae()->decode(e.buf.d_corr.as<float>(), TH / 8, TW / 8, nullptr, s, e.buf.d_out.as<bf16>());
    mix_outside(e, 0, job, idx, s);
    const bool finished = finish_on_card(e, 0, job, idx, s);
    const size_t out_elems = finished ? FinerPicture::stored(job.grid().pixels(idx)) : tile_elems;
    auto out = std::make_unique<uint16_t[]>(out_elems);
    SRUP_CUDA(cudaMemcpyAsync(out.get(), e.buf.d_out.get(), out_elems * 2, cudaMemcpyDeviceToHost, s));
    SRUP_CUDA(cudaStreamSynchronize(s));
    res.decode_ms = 1e3 * sw.seconds();
    return job.finished(idx, std::move(out), e.up->vae()->precision() == VaePrecision::Fp16, finished);
}

// The tile pipeline on one device: the transformer predicts a tile on one stream while the VAE, on another, decodes
// the tile before it and encodes the tile after it; two sets of tile buffers alternate. The VAE has an arena of its
// own (the two run at the same time), and the result is the same, byte for byte, as one stage at a time. Starts with
// tile `first`; next() gives the following tiles (-1: no more); done() stores a computed tile, in the order computed,
// while the device works on the next one. A tile still in progress here that next() gives again is skipped; when next()
// gives nothing else for a while, the pipeline ends after the tiles in progress (the caller may start it again). Stage
// times are each stage's GPU time (the stages overlap).
// Of a job with a job before (Job::keep_outside), index + grid.count() is the same tile of that one; done() gets it as that too.
// The same over several jobs: which(index) is the job of an index and the tile in it. They have the same settings.
using PipelineTile = std::pair<const Job*, int>;
void run_pipeline(EngineSlot& sl, const std::function<PipelineTile(int)>& which, float t, int first, const std::function<int()>& next,
                  const std::function<void(srup_tile_result&, std::unique_ptr<uint16_t[]>)>& done) {
    if (!sl.s_dit) SRUP_CUDA(cudaStreamCreateWithFlags(&sl.s_dit, cudaStreamNonBlocking));
    if (!sl.s_vae) SRUP_CUDA(cudaStreamCreateWithFlags(&sl.s_vae, cudaStreamNonBlocking));
    for (auto& set : sl.ev)
        for (cudaEvent_t& ev : set)
            if (!ev) SRUP_CUDA(cudaEventCreate(&ev));
    ensure_tile_buffers(sl.buf2);
    for (uint16_t*& h : sl.h_out)
        if (!h) SRUP_CUDA(cudaMallocHost(reinterpret_cast<void**>(&h), kTileElems * 2));
    sl.up->set_separate_vae_arena(true);
    Vae& vae = *sl.up->vae();
    Transformer& tr = *sl.up->transformer();
    const cudaStream_t A = sl.s_dit, B = sl.s_vae;
    TileBuffers* const bufs[2] = {&sl.buf, &sl.buf2};
    // per tile in flight, by its sequence number n: buffers n % 2, events n % 3
    int index[3] = {-1, -1, -1};
    double bicubic_ms[3] = {};
    bool finished[3] = {};  // on the card
    // the size of the tile n
    struct Size {
        int w, h;
        size_t elems, lat_elems;
    };
    PipelineTile tile[3] = {};
    auto of = [&](long long n) -> const Job& { return *tile[n % 3].first; };
    auto in = [&](long long n) { return tile[n % 3].second; };
    auto size = [&](long long n) {
        const Rect& o = of(n).work().output_rect(in(n));
        const size_t px = static_cast<size_t>(o.w) * o.h;
        return Size{o.w, o.h, 3 * px, 16 * (px / 64)};
    };
    // the values that come from the card
    auto kept = [&](long long n) { return finished[n % 3] ? FinerPicture::stored(of(n).grid().pixels(in(n))) : size(n).elems; };
    auto encode = [&](long long n, int idx) {
        TileBuffers& b = *bufs[n % 2];
        cudaEvent_t* ev = sl.ev[n % 3];
        index[n % 3] = idx, tile[n % 3] = which(idx);
        const Size z = size(n);
        Stopwatch sw;
        of(n).input_tile(in(n), b.h_tile.data());
        bicubic_ms[n % 3] = 1e3 * sw.seconds();
        SRUP_CUDA(cudaEventRecord(ev[0], B));
        SRUP_CUDA(cudaMemcpyAsync(b.d_tile.get(), b.h_tile.data(), z.elems * 4, cudaMemcpyHostToDevice, B));
        vae.encode(b.d_tile.as<float>(), z.h, z.w, b.d_mode.as<bf16>(), b.d_lq.as<float>(), B);
        SRUP_CUDA(cudaEventRecord(ev[1], B));
    };
    auto predict = [&](long long n) {
        TileBuffers& b = *bufs[n % 2];
        cudaEvent_t* ev = sl.ev[n % 3];
        const Size z = size(n);
        SRUP_CUDA(cudaStreamWaitEvent(A, ev[1], 0));
        SRUP_CUDA(cudaEventRecord(ev[2], A));
        tr.predict(b.d_lq.as<float>(), z.h / 8, z.w / 8, t, b.d_pred.as<float>(), A, tile_use(of(n)), of(n).signal_share, of(n).signal_light);
        dit_correct(b.d_lq.as<float>(), b.d_pred.as<float>(), t, b.d_corr.as<float>(), z.lat_elems, A);
        SRUP_CUDA(cudaEventRecord(ev[3], A));
    };
    auto decode = [&](long long n) {
        TileBuffers& b = *bufs[n % 2];
        cudaEvent_t* ev = sl.ev[n % 3];
        const Size z = size(n);
        SRUP_CUDA(cudaStreamWaitEvent(B, ev[3], 0));
        SRUP_CUDA(cudaEventRecord(ev[4], B));
        vae.decode(b.d_corr.as<float>(), z.h / 8, z.w / 8, nullptr, B, b.d_out.as<bf16>());
        mix_outside(sl, static_cast<int>(n % 2), of(n), in(n), B);  // (the job before's own tile has been collected)
        finished[n % 3] = finish_on_card(sl, static_cast<int>(n % 2), of(n), in(n), B);
        SRUP_CUDA(cudaMemcpyAsync(sl.h_out[n % 2], b.d_out.get(), kept(n) * 2, cudaMemcpyDeviceToHost, B));
        SRUP_CUDA(cudaEventRecord(ev[5], B));
    };
    auto collect = [&](long long n) {
        cudaEvent_t* ev = sl.ev[n % 3];
        SRUP_CUDA(cudaEventSynchronize(ev[5]));
        auto ms = [](cudaEvent_t a, cudaEvent_t b) {
            float v = 0.0f;
            SRUP_CUDA(cudaEventElapsedTime(&v, a, b));
            return static_cast<double>(v);
        };
        srup_tile_result res = tile_result(of(n).grid(), in(n), sl.device);
        res.index = index[n % 3];
        res.bicubic_ms = bicubic_ms[n % 3];
        res.encode_ms = ms(ev[0], ev[1]), res.predict_ms = ms(ev[2], ev[3]), res.decode_ms = ms(ev[4], ev[5]);
        const size_t elems = kept(n);
        auto out = std::make_unique<uint16_t[]>(elems);
        std::memcpy(out.get(), sl.h_out[n % 2], elems * 2);
        done(res, of(n).finished(in(n), std::move(out), vae.precision() == VaePrecision::Fp16, finished[n % 3]));
    };
    // next() without the tiles in progress (n - 1 and n while tile n is predicted)
    auto take = [&](long long n) -> int {
        for (int skips = 0; skips < 64; ++skips) {
            const int idx = next();
            if (idx < 0) return -1;
            if (idx != index[n % 3] && !(n > 0 && idx == index[(n - 1) % 3])) return idx;
        }
        return -1;
    };
    try {
        encode(0, first);
        for (long long n = 0;; ++n) {
            // the device: predict n (A) beside decode n - 1 and encode n + 1 (B); the host meanwhile gets tile
            // n + 1 and its bicubic input ready, then hands over tile n - 1
            predict(n);
            if (n > 0) decode(n - 1);
            check_cancel(current_cancel());
            const int nxt = take(n);
            if (nxt >= 0) encode(n + 1, nxt);
            if (n > 0) collect(n - 1);
            if (nxt < 0) {
                decode(n);
                collect(n);
                break;
            }
        }
    } catch (...) {
        cudaStreamSynchronize(A);  // no queued work may touch the buffers after the call
        cudaStreamSynchronize(B);
        throw;
    }
}

void run_pipeline(EngineSlot& sl, const Job& job, float t, int first, const std::function<int()>& next,
                  const std::function<void(srup_tile_result&, std::unique_ptr<uint16_t[]>)>& done) {
    const int count = job.grid().count();
    run_pipeline(sl, [&](int i) { return i < count ? PipelineTile{&job, i} : PipelineTile{job.before(), i - count}; }, t, first, next, done);
}

// Binds the job to the engine's model at its first stored tile.
void bind_job(Job& J, const srup_engine& e, float t, const std::string& att_name) {
    std::lock_guard lk(J.binding_mutex);
    if (!J.binding.bound) {
        ModelBinding& b = J.binding;
        b.bound = true;
        b.transformer_fp = e.tinfo.fingerprint, b.vae_fp = e.vinfo.fingerprint;
        b.int8_path = e.int8;
        b.transformer = e.tinfo, b.vae = e.vinfo;
        b.transformer_name = e.tname, b.vae_name = e.vname;
        b.timestep = t;
        b.attention = att_name;
        b.vae_precision = e.vae_precision;
        if (tile_use(J) == AdapterUse::Tiles) {
            const AdapterInfo& a = e.upscale->info;
            b.upscale_adapter = a.id, b.upscale_adapter_name = a.name, b.upscale_adapter_sha256 = e.upscale->sha256;
            b.upscale_recipe = a.recipe.name, b.upscale_recipe_version = a.recipe.version;
        }
    }
}

// The model of an imported layer, checked: only what an engine could have computed this job with.
ModelBinding read_layer_source(const srup_layer_source* in, const Job& J) {
    srup_layer_source d;
    srup_layer_source_init(&d);
    const srup_layer_source s = read_struct(in, d);
    auto require = [](bool ok, const char* what) {
        if (!ok) throw ApiError(SRUP_E_INVALID_ARGUMENT, std::string("the layer's source: ") + what);
    };
    auto text = [&](const char* p, const char* what) {
        const std::string t = p ? p : "";
        require(utf8_from_wide(wide_from_utf8(t)) == t, what);  // anything malformed comes back as U+FFFD
        return t;
    };
    auto fingerprint = [](const srup_file_info& f) {
        const std::string p(f.fingerprint, strnlen(f.fingerprint, sizeof f.fingerprint));
        return p.size() == 71 && p.compare(0, 7, "sha256:") == 0 &&
               p.find_first_not_of("0123456789abcdef", 7) == std::string::npos;
    };
    require(size_ok(s.transformer) && size_ok(s.vae), "a file info is null or without its size");
    srup_file_info info;
    srup_file_info_init(&info);
    ModelBinding b;
    b.transformer = read_struct(s.transformer, info), b.vae = read_struct(s.vae, info);
    const srup_file_info &t = b.transformer, &v = b.vae;
    require(t.kind == SRUP_FILE_TRANSFORMER, "the transformer is not one");
    require(t.generation == SRUP_GEN_A || t.generation == SRUP_GEN_B, "unknown generation");
    require(t.variant == SRUP_VARIANT_4B || t.variant == SRUP_VARIANT_FLASH || t.variant == SRUP_VARIANT_OTHER,
            "unknown variant");
    require(t.precision == SRUP_PRECISION_BF16 || t.precision == SRUP_PRECISION_INT8_CONVROT, "unknown precision");
    require(t.precision == SRUP_PRECISION_BF16 ? s.int8_path == 0 : s.int8_path == 1 || s.int8_path == 2,
            "the INT8 path does not go with the transformer's precision");
    require(v.kind == SRUP_FILE_VAE, "the VAE is not one");
    require(v.vae_layout == SRUP_VAE_BFL || v.vae_layout == SRUP_VAE_DIFFUSERS || v.vae_layout == SRUP_VAE_TAEF1,
            "unknown VAE layout");
    require(s.vae_precision == SRUP_VAE_BF16 || (s.vae_precision == SRUP_VAE_FP16 && v.vae_layout != SRUP_VAE_TAEF1),
            "a VAE precision this VAE does not run in");
    require(t.file_bytes > 0 && v.file_bytes > 0, "a file without a size");
    require(fingerprint(t) && fingerprint(v), "a fingerprint is not \"sha256:\" and 64 hex digits");
    b.transformer_fp = t.fingerprint, b.vae_fp = v.fingerprint;
    b.transformer_name = file_name_only(text(s.transformer_name, "the transformer's name is not UTF-8"));
    b.vae_name = file_name_only(text(s.vae_name, "the VAE's name is not UTF-8"));
    require(!b.transformer_name.empty() && !b.vae_name.empty(), "a file without a name");
    b.attention = text(s.attention, "the attention kernel's name is not UTF-8");
    require(b.attention == "flash2" || b.attention == "mea" || b.attention == "int8" || b.attention == "naive",
            "unknown attention kernel");
    b.engine_version = text(s.engine_version, "the engine version is not UTF-8");
    b.int8_path = s.int8_path;
    b.vae_precision = s.vae_precision;
    b.timestep = s.timestep;
    require(std::isfinite(s.timestep) && s.timestep > 0.0f, "the timestep must be positive");
    if (s.timestep != J.timestep())
        throw ApiError(SRUP_E_MISMATCH, "the layer was computed with timestep " + std::to_string(s.timestep) +
                                            ", not the job's " + std::to_string(J.timestep()));
    const Grid& g = J.grid();
    if (g.tiling == Tiling::Whole && (t.variant != SRUP_VARIANT_FLASH || !whole_within_limits(g.W, g.H, g.scale)))
        throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "whole-picture tiling is for the Flash model within its limits only");
    return b;
}

// The job's upscale adapter must be the engine's, and made for the job's scale; and tiles there are already must be made
// with the same file.
void check_upscale_adapter(const Job& J, const srup_engine& e) {
    const std::string want = J.settings().upscale_adapter;
    if (!want.empty()) {
        if (!e.upscale)
            throw ApiError(SRUP_E_NOT_FOUND, "the job runs with the adapter \"" + want + "\", and the engine has none (srup_engine_set_upscale_adapter)");
        const AdapterInfo& a = e.upscale->info;
        if (a.id != want) throw ApiError(SRUP_E_MISMATCH, "the job runs with the adapter \"" + want + "\", and the engine has \"" + a.id + "\"");
        const std::vector<int>& scales = a.recipe.scales;
        if (a.recipe.draws ? J.grid().scale != 1 : std::find(scales.begin(), scales.end(), J.grid().scale) == scales.end())
            throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "the adapter \"" + want + "\" is not made for x" + std::to_string(J.grid().scale));
    }
    std::lock_guard lk(J.binding_mutex);
    if (J.binding.bound && J.binding.upscale_adapter_sha256 != (want.empty() ? std::string() : e.upscale->sha256))
        throw ApiError(SRUP_E_MISMATCH, "the job's tiles were computed with another upscale adapter");
}

struct MonitorScope {
    LoadMonitor* prev;
    explicit MonitorScope(LoadMonitor* m) : prev(current_load_monitor()) { current_load_monitor() = m; }
    ~MonitorScope() { current_load_monitor() = prev; }
    MonitorScope(const MonitorScope&) = delete;
    MonitorScope& operator=(const MonitorScope&) = delete;
};

// What every device of a load needs.
struct LoadPlan {
    const wchar_t* transformer_path = nullptr;
    const wchar_t* vae_path = nullptr;
    Int8Path path = Int8Path::Fused;
    VaePrecision vae_precision = VaePrecision::Fp16;
    uint64_t weights = 0;  // device bytes of both models
    bool fused = false;
};

// Loads both models onto the slot's device, on this thread (its cancel scope and load monitor). If it throws, the
// slot keeps what was loaded so far (s.up), for the caller to release.
void load_slot(EngineSlot& s, const LoadPlan& p, LoadMonitor* monitor) {
    select_device(s.device);
    // Dedicated memory first: refuse at once instead of loading weights the driver would put in system RAM.
    SRUP_CUDA(cudaFree(nullptr));  // the CUDA context, so that the free figure is the process's own
    GrowthGate gate(s.device);  // no colouriser allocates meanwhile (and s.weights counts only these models)
    trim_others(s.device);      // a colouriser's cached working memory goes first
    require_dedicated(p.weights + load_extra_bytes(p.fused), device_margin_bytes());
    SpillGuard spill_guard;
    const size_t before = own_bytes(s.device);
    MonitorScope monitor_scope(monitor);
    try {
        s.up = std::make_unique<Upscaler>();
        s.up->open(std::filesystem::path(p.transformer_path), std::filesystem::path(p.vae_path), p.path,
                   p.vae_precision);
    } catch (const ApiError&) {
        throw;
    } catch (const Cancelled&) {
        throw;
    } catch (const DeviceOutOfMemory&) {
        throw;
    } catch (const CudaError&) {
        throw;
    } catch (const HostOutOfMemory&) {
        throw;
    } catch (const std::bad_alloc&) {
        throw;
    } catch (const std::exception& ex) {
        throw ApiError(SRUP_E_UNSUPPORTED_FILE, std::string("cannot load the model: ") + ex.what());
    }
    s.weights = own_bytes(s.device) - before;
    reset_peak(s.device);
}

// Load progress over several devices: the mean of their fractions, reported on the calling thread only.
struct LoadProgressAll {
    explicit LoadProgressAll(size_t n) : parts(n) {}
    std::vector<std::atomic<int>> parts;  // per slot, in 1/10000
    srup_progress_fn fn = nullptr;
    void* user = nullptr;
    double reported = 0.0;
    void report() {
        if (!fn) return;
        double sum = 0;
        for (const auto& q : parts) sum += q.load() / 10000.0;
        const double f = std::min(1.0, sum / static_cast<double>(parts.size()));
        if (f >= reported + 0.01) {
            reported = f;
            fn(user, f);
        }
    }
};
struct SlotProgress {
    LoadProgressAll* all = nullptr;
    size_t slot = 0;
    bool caller = false;  // the calling thread's slot: reports the aggregate
};
void slot_progress(void* user, double f) {
    auto* s = static_cast<SlotProgress*>(user);
    s->all->parts[s->slot].store(static_cast<int>(f * 10000.0));
    if (s->caller) s->all->report();
}

// Several devices: slot 0 loads on the calling thread, the others at the same time on threads of their own, each
// with its own cancel scope (the caller's token and a stop flag that the first failure sets) and load monitor. Any
// failure releases every slot and is rethrown with the device named.
void load_slots_parallel(std::vector<std::unique_ptr<EngineSlot>>& slots, const LoadPlan& p, CancelFlag cf,
                         uint64_t file_bytes, srup_progress_fn progress_fn, void* progress_user) {
    const size_t n = slots.size();
    std::atomic<int> stop{0};
    const CancelFlag lf(cf.a, cf.b, &stop);
    LoadProgressAll progress(n);
    progress.fn = progress_fn;
    progress.user = progress_user;
    std::vector<SlotProgress> sp(n);
    std::vector<LoadMonitor> monitors(n);
    for (size_t i = 0; i < n; ++i) {
        sp[i].all = &progress, sp[i].slot = i, sp[i].caller = i == 0;
        monitors[i].total = file_bytes;
        monitors[i].progress = &slot_progress;
        monitors[i].user = &sp[i];
    }
    std::mutex em;
    std::exception_ptr first;
    size_t first_slot = 0;
    auto record = [&](size_t i, std::exception_ptr ep) {
        std::lock_guard lk(em);
        if (!first) first = ep, first_slot = i;  // before the stop flag: the cancels it causes never come first
        stop.store(1);
    };
    auto body = [&](size_t i) {
        try {
            CancelScope scope(lf);
            load_slot(*slots[i], p, &monitors[i]);
        } catch (...) {
            record(i, std::current_exception());
        }
    };
    std::atomic<size_t> finished{0};
    std::vector<std::thread> threads;
    threads.reserve(n - 1);
    for (size_t i = 1; i < n; ++i) {
        try {
            threads.emplace_back([&body, &finished, i] {
                body(i);
                finished.fetch_add(1);
            });
        } catch (...) {
            record(i, std::current_exception());
            break;
        }
    }
    body(0);
    while (finished.load() < threads.size()) {  // the progress callback stays on this thread
        sleep_ms(10);
        progress.report();
    }
    for (auto& t : threads) t.join();
    if (first) {
        release_slots(slots);
        rethrow_with_prefix(first, device_label(*slots[first_slot]));
    }
}

// Several devices: the calling thread hands out the tiles (next_tile and on_tile run only here), each device computes
// one tile at a time on a worker thread of its own (tile_dispatch.h).
void run_on_devices(srup_engine& e, srup_job* job, const srup_run_options& o, float t, AttentionKind att,
                    const std::string& att_name, CancelFlag cf) {
    Job& J = *job->job;
    const Grid& g = J.grid();
    const srup_job_settings& s = J.settings();
    // Per device, on this thread before any tile: the memory check (the scratch arena and tile buffers, unless already
    // held: refuse at once instead of spilling), the settings and the tile buffers.
    // Each device's growth gate is held from its check until its first tile is computed (its working memory is
    // allocated by then), so that a colouriser on the same card does not take the memory meanwhile.
    // With the tile pipeline (where its memory is free) a device works on two tiles at a time and asks for the next.
    // A device beyond the number of tiles left gets none: it is not checked, and may be full.
    const size_t devices = std::min<size_t>(e.slots.size(), std::max(1, g.count() - J.done()));
    std::vector<std::unique_ptr<GrowthGate>> gates(devices);
    std::vector<char> pipelined(devices, 0);
    for (size_t k = 0; k < devices; ++k) {
        EngineSlot& sl = *e.slots[k];
        try {
            select_device(sl.device);
            gates[k] = std::make_unique<GrowthGate>(sl.device);
            SpillGuard spill_guard;
            pipelined[k] = prepare_memory(e, sl, J, s.attention, o.tile_pipeline != 0 && !J.before());
            sl.up->transformer()->set_attention(att);
            sl.up->vae()->set_exact_input(s.exact_input != 0);
        } catch (const CudaError& ce) {
            if (is_sticky_cuda_error(ce.code())) sl.lost = true, e.lost = true;
            rethrow_with_prefix(std::current_exception(), device_label(sl));
        } catch (...) {
            rethrow_with_prefix(std::current_exception(), device_label(sl));
        }
    }

    const int total = g.count();
    size_t li = 0;
    TileDispatchHooks<srup_tile_result> h;
    h.next = [&]() -> int {
        if (o.next_tile) {
            const int idx = o.next_tile(o.user, job);
            if (idx >= total) throw ApiError(SRUP_E_INVALID_ARGUMENT, "next_tile returned " + std::to_string(idx));
            return idx < 0 ? -1 : idx;
        }
        if (o.tiles) return li < static_cast<size_t>(std::max(o.tile_count, 0)) ? o.tiles[li++] : -1;
        return li < static_cast<size_t>(total) ? static_cast<int>(li++) : -1;
    };
    h.has = [&](int i) { return J.has(i); };
    h.done_count = [&] { return J.done(); };
    h.poll = [&] { check_cancel(cf); };
    h.finished = [&](int, int, srup_tile_result& res) {
        if (o.on_tile) o.on_tile(o.user, job, &res);
    };
    h.worker_scope = [&](int w, const std::atomic<int>& stop, const std::function<void()>& body) {
        EngineSlot& sl = *e.slots[w];
        try {
            select_device(sl.device);
        } catch (...) {
            rethrow_with_prefix(std::current_exception(), device_label(sl));
        }
        CancelScope cancel_scope(CancelFlag{cf.a, cf.b, &stop});  // the caller's token, Eject, and the other devices
        SpillGuard spill_guard;
        body();
    };
    h.compute = [&](int w, int idx) -> srup_tile_result {
        EngineSlot& sl = *e.slots[w];
        srup_tile_result res = tile_result(g, idx, sl.device);
        try {
            if (Job* const B = J.before()) {  // first that one's
                if (!B->has(idx)) {
                    std::unique_ptr<uint16_t[]> was = compute_tile(sl, *B, idx, t, res, current_cancel());
                    bind_job(*B, e, t, att_name);
                    B->store(idx, std::move(was));
                }
                if (!J.touched(idx)) {
                    gates[static_cast<size_t>(w)]->release();
                    bind_job(J, e, t, att_name);
                    J.store(idx, B->pixels(idx));
                    return res;
                }
            }
            std::unique_ptr<uint16_t[]> px = compute_tile(sl, J, idx, t, res, current_cancel());
            gates[static_cast<size_t>(w)]->release();
            bind_job(J, e, t, att_name);
            J.store(idx, std::move(px));
            sl.ran = true;
        } catch (const CudaError& ce) {
            if (is_sticky_cuda_error(ce.code())) sl.lost = true, e.lost = true;
            rethrow_with_prefix(std::current_exception(), device_label(sl));
        } catch (...) {
            rethrow_with_prefix(std::current_exception(), device_label(sl));
        }
        return res;
    };
    // every device pipelines, or none does (a device short of memory makes the whole run one stage at a time)
    bool all_pipelined = true;
    for (const char p : pipelined) all_pipelined = all_pipelined && p;
    if (!all_pipelined)
        for (auto& sp : e.slots) {
            select_device(sp->device);
            release_pipeline(*sp);
        }
    if (all_pipelined)
        h.pipeline = [&](int w, int first, const std::function<int()>& take,
                         const std::function<void(int, srup_tile_result)>& report) {
            EngineSlot& sl = *e.slots[w];
            try {
                run_pipeline(sl, J, t, first, take, [&](srup_tile_result& res, std::unique_ptr<uint16_t[]> px) {
                    gates[static_cast<size_t>(w)]->release();
                    bind_job(J, e, t, att_name);
                    const int idx = res.index;
                    J.store(idx, std::move(px));
                    sl.ran = true;
                    report(idx, res);
                });
            } catch (const CudaError& ce) {
                if (is_sticky_cuda_error(ce.code())) sl.lost = true, e.lost = true;
                rethrow_with_prefix(std::current_exception(), device_label(sl));
            } catch (...) {
                rethrow_with_prefix(std::current_exception(), device_label(sl));
            }
        };
    run_tile_dispatch(static_cast<int>(devices), total, h);
}

}  // namespace

}  // namespace srup

using namespace srup;

extern "C" {

/* ---- images ---- */

srup_status srup_image_from_pixels(int32_t width, int32_t height, srup_pixel_format format, const void* pixels,
                                   size_t stride, srup_image** out) {
    return api_guard([&] {
        if (!pixels || !out || width < 1 || height < 1) throw ApiError(SRUP_E_INVALID_ARGUMENT, "bad image arguments");
        const int bpp = format == SRUP_FORMAT_RGB8 ? 3 : format == SRUP_FORMAT_BGRA8 ? 4 : 0;
        if (!bpp) throw ApiError(SRUP_E_INVALID_ARGUMENT, "format must be RGB8 or BGRA8");
        if (stride < static_cast<size_t>(width) * bpp) throw ApiError(SRUP_E_INVALID_ARGUMENT, "stride too small");
        auto img = std::make_unique<srup_image>();
        img->img.width = width, img->img.height = height;
        img->img.rgb.resize(static_cast<size_t>(3) * width * height);
        for (int y = 0; y < height; ++y) {
            const uint8_t* src = static_cast<const uint8_t*>(pixels) + static_cast<size_t>(y) * stride;
            uint8_t* dst = img->img.rgb.data() + static_cast<size_t>(y) * width * 3;
            for (int x = 0; x < width; ++x) {
                if (bpp == 3) {
                    dst[3 * x] = src[3 * x], dst[3 * x + 1] = src[3 * x + 1], dst[3 * x + 2] = src[3 * x + 2];
                } else {
                    dst[3 * x] = src[4 * x + 2], dst[3 * x + 1] = src[4 * x + 1], dst[3 * x + 2] = src[4 * x];
                }
            }
        }
        *out = img.release();
        return SRUP_OK;
    });
}

int32_t srup_image_width(const srup_image* img) { return img ? img->img.width : 0; }
int32_t srup_image_height(const srup_image* img) { return img ? img->img.height : 0; }
const uint8_t* srup_image_rgb8(const srup_image* img) { return img ? img->img.rgb.data() : nullptr; }
int32_t srup_image_deep(const srup_image* img) { return img && img->img.deep ? 1 : 0; }

const char* srup_image_sha256(const srup_image* img) { return img ? img->sha256.c_str() : ""; }
int32_t srup_image_note_count(const srup_image* img) { return img ? static_cast<int32_t>(img->img.notes.size()) : 0; }
const char* srup_image_note(const srup_image* img, int32_t i) {
    if (!img || i < 0 || i >= static_cast<int32_t>(img->img.notes.size())) return "";
    return img->img.notes[i].c_str();
}
void srup_image_destroy(srup_image* img) { delete img; }

/* ---- jobs ---- */

void srup_job_settings_init(srup_job_settings* s) {
    if (s) *s = default_settings();
}

srup_status srup_job_create(const srup_image* image, const srup_job_settings* settings, srup_job** out) {
    return api_guard([&] {
        if (!image || !size_ok(settings) || !out) throw ApiError(SRUP_E_INVALID_ARGUMENT, "image, settings or out is null");
        *out = nullptr;
        srup_job_settings d = default_settings();
        if (settings->size <= offsetof(srup_job_settings, tiling)) d.tiling = SRUP_TILING_FITTED;  // a caller from before the choice
        if (settings->size <= offsetof(srup_job_settings, own_tones)) d.own_tones = 1;
        const srup_job_settings s = read_struct(settings, d);
        validate_settings(s);
        auto j = std::make_unique<srup_job>();
        j->job = std::make_unique<Job>(image->img.rgb.data(), image->img.width, image->img.height, s);
        *out = j.release();
        return SRUP_OK;
    });
}

srup_status srup_job_destroy(srup_job* job) {
    return api_guard([&] {
        if (!job) return SRUP_OK;
        if (job->job->running.load() || job->job->users.load() > 0)
            throw ApiError(SRUP_E_BUSY, "the job is in use by another call");
        delete job;
        return SRUP_OK;
    });
}

srup_status srup_job_get_grid(const srup_job* job, srup_grid* out) {
    return api_guard([&] {
        if (!job || !size_ok(out)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "job or out is null");
        write_struct(out, grid_struct(job->job->grid()));
        return SRUP_OK;
    });
}

srup_status srup_job_get_settings(const srup_job* job, srup_job_settings* out) {
    return api_guard([&] {
        if (!job || !size_ok(out)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "job or out is null");
        write_struct(out, job->job->settings());
        return SRUP_OK;
    });
}

int32_t srup_job_tile_done(const srup_job* job, int32_t index) { return job && job->job->has(index) ? 1 : 0; }
int32_t srup_job_tiles_done(const srup_job* job) { return job ? job->job->done() : 0; }

srup_status srup_job_tile_pixels(const srup_job* job, int32_t index, srup_pixel_format format, void* pixels,
                                 size_t stride) {
    return api_guard([&] {
        if (!job) throw ApiError(SRUP_E_INVALID_ARGUMENT, "job is null");
        UserCount u(job->job->users);
        job->job->tile_pixels(index, format, pixels, stride);
        return SRUP_OK;
    });
}

void srup_blend_options_init(srup_blend_options* o) {
    if (!o) return;
    std::memset(o, 0, sizeof *o);
    o->size = sizeof *o;
    o->mode = SRUP_BLEND_FINAL;
    o->layer = SRUP_LAYER_MODEL;
    o->format = SRUP_FORMAT_RGB8;
}

srup_status srup_job_blend(const srup_job* job, const srup_blend_options* o, srup_cancel* cancel) {
    return api_guard([&] {
        if (!job || !size_ok(o)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "job or options is null");
        srup_blend_options d;
        srup_blend_options_init(&d);
        const srup_blend_options opt = read_struct(o, d);
        UserCount u(job->job->users);
        if (!opt.card) {
            job->job->blend(opt, cancel ? &cancel->flag : nullptr);
            return SRUP_OK;
        }
        srup_card& c = *opt.card;
        const Inside inside(c);
        if (c.card && !c.join) throw ApiError(SRUP_E_DEVICE_OUT_OF_MEMORY, "the card had no room for the blend when its handle was made");
        std::unique_ptr<JoinProcessor> plain;
        if (!c.card) plain = std::make_unique<JoinProcessor>();
        job->job->blend(opt, cancel ? &cancel->flag : nullptr, [&](const auto& on_card, const auto& on_processor) {
            if (plain) on_processor(*plain);
            else on_device(c, c.joining, [&](SoftCard&) { on_card(*c.join); });
        });
        return SRUP_OK;
    });
}

void srup_layer_source_init(srup_layer_source* s) {
    if (!s) return;
    std::memset(s, 0, sizeof *s);
    s->size = sizeof *s;
}

srup_status srup_job_import_layer(srup_job* job, const srup_layer_source* source, const uint16_t* pixels,
                                  size_t stride_bytes, int32_t low_bits, srup_cancel* cancel) {
    return api_guard([&] {
        if (!job || !size_ok(source) || !pixels)
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "job, source or pixels is null");
        if (low_bits != 0 && low_bits != 4 && low_bits != 8)
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "low_bits must be 0, 4 or 8");
        Job& J = *job->job;
        if (stride_bytes < static_cast<size_t>(6) * J.grid().outW)
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "stride too small");
        BusyFlag jb(J.running, "the job");
        if (J.done() > 0) throw ApiError(SRUP_E_EXISTS, "the job has computed tiles or an imported layer already");
        // a painted photo's tiles run with an adapter here, and the hold works on tiles, not on a finished layer
        if (J.settings().upscale_adapter[0] || J.holds_colors())
            throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "a layer cannot be imported into the job of a painted photo");
        // each tile of it is matched to the picture, and has its grain beside it
        if (J.finer()) throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "a layer cannot be imported into a job of srup_job_create_finer");
        // these work on tiles too
        if (J.holds_hints() || J.outside())
            throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "a layer cannot be imported into a job that holds hints or keeps the tiles of another job");
        J.import_layer(read_layer_source(source, J), pixels, stride_bytes, low_bits, cancel ? &cancel->flag : nullptr);
        return SRUP_OK;
    });
}

void srup_color_hold_init(srup_color_hold* h) {
    if (!h) return;
    std::memset(h, 0, sizeof *h);
    h->size = sizeof *h;
    h->sigma = 128.0f, h->gain = 1.1f;
}

srup_status srup_job_hold_colors(srup_job* job, const srup_color_hold* hold) {
    return api_guard([&] {
        if (!job) throw ApiError(SRUP_E_INVALID_ARGUMENT, "job is null");
        Job& J = *job->job;
        BusyFlag jb(J.running, "the job");
        if (J.users.load() > 0) throw ApiError(SRUP_E_BUSY, "the job is in use by another call");
        if (!hold) {
            J.hold_colors(nullptr);
            return SRUP_OK;
        }
        if (J.imported()) throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "the colours of an imported layer cannot be held");
        srup_color_hold d;
        srup_color_hold_init(&d);
        const srup_color_hold h = read_struct(hold, d);
        if (!h.ab || h.width < 1 || h.height < 1 || !(h.sigma >= 8.0f && h.sigma <= 1024.0f) || !(h.gain >= 0.1f && h.gain <= 10.0f))
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "the colours are missing, or sigma or gain is out of range");
        const Grid& g = J.grid();
        J.hold_colors(std::make_unique<ColorHold>(h.ab, h.width, h.height, g.outW, g.outH, h.sigma, h.gain));
        return SRUP_OK;
    });
}

void srup_hint_hold_init(srup_hint_hold* h) {
    if (!h) return;
    std::memset(h, 0, sizeof *h);
    h->size = sizeof *h;
}

srup_status srup_job_hold_hints(srup_job* job, const srup_hint_hold* hold) {
    return api_guard([&] {
        if (!job) throw ApiError(SRUP_E_INVALID_ARGUMENT, "job is null");
        Job& J = *job->job;
        BusyFlag jb(J.running, "the job");
        if (J.users.load() > 0) throw ApiError(SRUP_E_BUSY, "the job is in use by another call");
        if (!hold) {
            J.hold_hints(nullptr);
            return SRUP_OK;
        }
        if (J.imported()) throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "the hints of an imported layer cannot be held");
        srup_hint_hold d;
        srup_hint_hold_init(&d);
        const srup_hint_hold h = read_struct(hold, d);
        const Grid& g = J.grid();
        if (h.width < 1 || h.height < 1 || h.width > g.outW || h.height > g.outH || h.count < 0 || (h.count && !h.parts))
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "the hints' picture is empty or larger than the result");
        std::vector<HintHold::Part> parts;
        for (int32_t i = 0; i < h.count; ++i) {
            const srup_rect& r = h.parts[i].at;
            if (r.x < 0 || r.y < 0 || r.width < 1 || r.height < 1 || static_cast<int64_t>(r.x) + r.width > h.width ||
                static_cast<int64_t>(r.y) + r.height > h.height || !h.parts[i].weight)
                throw ApiError(SRUP_E_INVALID_ARGUMENT, "a part of the hints is outside their picture, or has no weights");
            parts.push_back({{r.x, r.y, r.width, r.height}, h.parts[i].weight});
        }
        // (seconds for hints all over a large picture: a blend may have begun by then)
        auto made = J.finer() ? std::make_unique<HintHold>(h.width, h.height, parts, g, HintHold::Picture{J.finer()->from().rgb.data(), J.finer()->from().width, J.finer()->from().height})
                              : std::make_unique<HintHold>(h.width, h.height, parts, g, J.padded().data() + static_cast<size_t>(g.padY) * g.Wp + g.padX,
                                               static_cast<size_t>(g.Wp), static_cast<size_t>(g.Hp) * g.Wp);
        if (J.users.load() > 0) throw ApiError(SRUP_E_BUSY, "the job is in use by another call");
        J.hold_hints(std::move(made));
        return SRUP_OK;
    });
}

/* ---- engine ---- */

void srup_engine_options_init(srup_engine_options* o) {
    if (!o) return;
    std::memset(o, 0, sizeof *o);
    o->size = sizeof *o;
    o->int8 = SRUP_INT8_DEFAULT;
}

srup_status srup_engine_load(const srup_engine_options* opt, srup_cancel* cancel, srup_engine** out) {
    return api_guard([&] {
        if (!size_ok(opt) || !out) throw ApiError(SRUP_E_INVALID_ARGUMENT, "options or out is null");
        *out = nullptr;
        srup_engine_options d;
        srup_engine_options_init(&d);
        const srup_engine_options o = read_struct(opt, d);
        if (!o.transformer_path || !o.vae_path) throw ApiError(SRUP_E_INVALID_ARGUMENT, "transformer or VAE path is null");
        if (o.vae_precision == SRUP_VAE_INT8)
            throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "an INT8 VAE is not available in this engine");
        if (o.vae_precision != SRUP_VAE_FP16 && o.vae_precision != SRUP_VAE_BF16)
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "unknown VAE precision");
        // The devices: the list (distinct indices, at most SRUP_MAX_DEVICES), or the single `device`.
        std::vector<int> devs;
        if (o.device_count < 0) throw ApiError(SRUP_E_INVALID_ARGUMENT, "device_count must not be negative");
        if (o.devices && o.device_count > 0) {
            if (o.device_count > SRUP_MAX_DEVICES)
                throw ApiError(SRUP_E_INVALID_ARGUMENT, "at most " + std::to_string(SRUP_MAX_DEVICES) +
                                                            " devices, not " + std::to_string(o.device_count));
            for (int32_t i = 0; i < o.device_count; ++i) {
                const int dev = o.devices[i];
                if (dev < 0)
                    throw ApiError(SRUP_E_INVALID_ARGUMENT, "device index " + std::to_string(dev) + " is negative");
                if (std::find(devs.begin(), devs.end(), dev) != devs.end())
                    throw ApiError(SRUP_E_INVALID_ARGUMENT, "device " + std::to_string(dev) + " is listed twice");
                devs.push_back(dev);
            }
        } else {
            devs.push_back(o.device);
        }
        std::unique_lock lk(g_engine_mutex);
        if (g_engine) throw ApiError(SRUP_E_BUSY, "an engine is already loaded in this process; destroy it first");
        CancelFlag cf = cancel ? &cancel->flag : nullptr;
        wait_for_release(cf);
        CancelScope cancel_scope(cf);
        if (o.progress) o.progress(o.progress_user, 0.0);

        auto e = std::make_unique<srup_engine>();
        for (int dev : devs) {
            e->slots.push_back(std::make_unique<EngineSlot>());
            e->slots.back()->device = dev;
        }
        srup_file_info_init(&e->tinfo);
        srup_file_info_init(&e->vinfo);
        for (auto [path, info, kind, what] :
             {std::tuple{o.transformer_path, &e->tinfo, SRUP_FILE_TRANSFORMER, "transformer"},
              std::tuple{o.vae_path, &e->vinfo, SRUP_FILE_VAE, "VAE"}}) {
            const srup_status st = srup_identify_file(path, info);
            if (st != SRUP_OK) throw ApiError(st, srup_last_error_message());
            if (info->kind != kind)
                throw ApiError(SRUP_E_UNSUPPORTED_FILE, file_name_utf8(path) + " is not a usable " + what +
                                                            (info->reason[0] ? std::string(": ") + info->reason : ""));
        }
        e->tname = file_name_utf8(o.transformer_path);
        e->vname = file_name_utf8(o.vae_path);
        check_cancel(cf);

        require_system_commit();
        int32_t n = 0;
        const srup_status dc = srup_device_count(&n);
        if (dc != SRUP_OK) throw ApiError(dc, srup_last_error_message());
        const bool several = e->slots.size() > 1;
        if (several && n == 0) throw ApiError(SRUP_E_NO_DEVICE, "no CUDA device");
        for (auto& s : e->slots) {
            // one device: as in API version 1; a list of several: every entry must be a supported device
            if (s->device < 0 || s->device >= n)
                throw ApiError(several ? SRUP_E_INVALID_ARGUMENT : SRUP_E_NO_DEVICE,
                               "no CUDA device " + std::to_string(s->device));
            srup_device_info di{};
            di.size = sizeof di;
            const srup_status ds = srup_device_get_info(s->device, &di);
            if (ds != SRUP_OK) throw ApiError(ds, srup_last_error_message());
            s->name = di.name;
            if (!di.supported)
                throw ApiError(several ? SRUP_E_INVALID_ARGUMENT : SRUP_E_DEVICE_UNSUPPORTED,
                               (several ? "GPU " + std::to_string(s->device) + ": " : std::string()) +
                                   std::string(di.name) + " (compute capability " + std::to_string(di.cc_major) +
                                   "." + std::to_string(di.cc_minor) +
                                   ") is older than the minimum, 8.6 (RTX 30 series)");
        }

        const bool int8_file = e->tinfo.precision == SRUP_PRECISION_INT8_CONVROT;
        LoadPlan plan;
        plan.transformer_path = o.transformer_path;
        plan.vae_path = o.vae_path;
        plan.path = o.int8 == SRUP_INT8_DEQUANT ? Int8Path::Dequant : Int8Path::Fused;
        plan.vae_precision = o.vae_precision == SRUP_VAE_BF16 ? VaePrecision::Bf16 : VaePrecision::Fp16;
        if (e->vinfo.vae_layout == SRUP_VAE_TAEF1) plan.vae_precision = VaePrecision::Bf16;  // TAEF1 runs in BF16
        e->vae_precision = plan.vae_precision == VaePrecision::Bf16 ? SRUP_VAE_BF16 : SRUP_VAE_FP16;
        if (plan.path == Int8Path::Fused && int8_file && !have_w8a8())
            throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "this build has no fused INT8 kernels; use SRUP_INT8_DEQUANT");
        plan.fused = int8_file && plan.path == Int8Path::Fused;
        plan.weights =
            (plan.fused || !int8_file ? e->tinfo.device_bytes : e->tinfo.device_bytes_dequant) + e->vinfo.device_bytes;
        const uint64_t file_bytes = e->tinfo.file_bytes + e->vinfo.file_bytes;
        if (!several) {
            LoadMonitor monitor;
            monitor.total = file_bytes;
            monitor.progress = o.progress;
            monitor.user = o.progress_user;
            try {
                load_slot(*e->slots[0], plan, &monitor);
            } catch (...) {
                release_slots(e->slots);
                throw;
            }
        } else {
            load_slots_parallel(e->slots, plan, cf, file_bytes, o.progress, o.progress_user);
        }
        e->int8 = int8_file ? (e->slots[0]->up->transformer()->w8a8() ? 1 : 2) : 0;
        if (o.progress) o.progress(o.progress_user, 1.0);
        g_engine = e.get();
        *out = e.release();
        return SRUP_OK;
    });
}

srup_status srup_engine_destroy(srup_engine* e) {
    return api_guard([&] {
        if (!e) return SRUP_OK;
        // Eject: a call running on the engine on another thread is cancelled first, and destroy waits until it
        // has returned (SRUP_CANCELLED to its caller, finished tiles kept in the job); then everything is freed.
        if (e->busy.load() && e->busy_thread.load() == current_thread_id())
            throw ApiError(SRUP_E_BUSY, "the engine cannot be destroyed from inside its own call (a callback)");
        e->abort.store(1);
        while (e->busy.load()) sleep_ms(1);
        std::unique_lock lk(g_engine_mutex);
        // Each device's memory under that device, a lost one included (its frees then fail harmlessly): a failed
        // cudaSetDevice is ignored and its error cleared, so it neither frees on another device nor is left behind.
        for (auto& s : e->slots) {
            if (!s) continue;
            cudaSetDevice(s->device);
            cudaGetLastError();
            s.reset();
            cudaGetLastError();
        }
        delete e;
        cudaGetLastError();
        if (g_engine == e) g_engine = nullptr;
        return SRUP_OK;
    });
}

srup_status srup_device_release(int32_t device) {
    return api_guard([&] {
        std::unique_lock lk(g_engine_mutex);
        if (g_engine)
            for (const auto& s : g_engine->slots)
                if (s->device == device)
                    throw ApiError(SRUP_E_BUSY, "an engine still uses CUDA device " + std::to_string(device) +
                                                    "; destroy it first");
        wait_for_release();
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || device < 0 || device >= n) {
            cudaGetLastError();
            throw ApiError(SRUP_E_NO_DEVICE, "no CUDA device " + std::to_string(device));
        }
        select_device(device);
        const cudaError_t r = cudaDeviceReset();
        cudaGetLastError();
        if (r != cudaSuccess) throw ApiError(SRUP_E_INTERNAL, "cudaDeviceReset: " + cuda_error_text(r));
        return SRUP_OK;
    });
}

srup_status srup_engine_trim(srup_engine* e) {
    return api_guard([&] {
        if (!e) throw ApiError(SRUP_E_INVALID_ARGUMENT, "engine is null");
        BusyFlag b(e->busy, "the engine");
        e->busy_thread.store(current_thread_id());
        if (e->lost) throw ApiError(SRUP_E_DEVICE_LOST, "the device was lost; destroy the engine and release the device");
        for (auto& sp : e->slots) {
            select_device(sp->device);
            free_scratch(*sp);
        }
        return SRUP_OK;
    });
}

srup_status srup_engine_get_file_info(const srup_engine* e, srup_file_info* transformer, srup_file_info* vae) {
    return api_guard([&] {
        if (!e) throw ApiError(SRUP_E_INVALID_ARGUMENT, "engine is null");
        if (size_ok(transformer)) write_struct(transformer, e->tinfo);
        if (size_ok(vae)) write_struct(vae, e->vinfo);
        return SRUP_OK;
    });
}

srup_status srup_engine_get_vae_precision(const srup_engine* e, srup_vae_precision* out) {
    return api_guard([&] {
        if (!e || !out) throw ApiError(SRUP_E_INVALID_ARGUMENT, "engine or out is null");
        *out = e->vae_precision;
        return SRUP_OK;
    });
}

const char* srup_vae_precision_name(srup_vae_precision p) {
    switch (p) {
        case SRUP_VAE_FP16: return "fp16";
        case SRUP_VAE_BF16: return "bf16";
        case SRUP_VAE_INT8: return "int8";
    }
    return "";
}

srup_status srup_engine_get_memory(const srup_engine* e, srup_engine_memory* out) {
    return api_guard([&] {
        if (!e || !size_ok(out)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "engine or out is null");
        srup_engine_memory r{};
        r.size = sizeof r;
        for (const auto& s : e->slots) {  // the sum over the devices
            const srup_engine_memory m = slot_memory(*s);
            r.held += m.held, r.weights += m.weights, r.scratch += m.scratch, r.peak += m.peak;
            r.device_free += m.device_free, r.device_total += m.device_total;
        }
        write_struct(out, r);
        return SRUP_OK;
    });
}

srup_status srup_engine_get_device_count(const srup_engine* e, int32_t* count) {
    return api_guard([&] {
        if (!e || !count) throw ApiError(SRUP_E_INVALID_ARGUMENT, "engine or count is null");
        *count = static_cast<int32_t>(e->slots.size());
        return SRUP_OK;
    });
}

srup_status srup_engine_get_device_memory(const srup_engine* e, int32_t slot, int32_t* device,
                                          srup_engine_memory* out) {
    return api_guard([&] {
        if (!e || !size_ok(out)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "engine or out is null");
        if (slot < 0 || slot >= static_cast<int32_t>(e->slots.size()))
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "slot " + std::to_string(slot) + " out of range");
        const EngineSlot& s = *e->slots[slot];
        if (device) *device = s.device;
        write_struct(out, slot_memory(s));
        return SRUP_OK;
    });
}

srup_status srup_engine_reset_peak(srup_engine* e) {
    return api_guard([&] {
        if (!e) throw ApiError(SRUP_E_INVALID_ARGUMENT, "engine is null");
        for (const auto& s : e->slots) reset_peak(s->device);
        return SRUP_OK;
    });
}

srup_status srup_engine_choose_tiling(const srup_engine* e, int32_t width, int32_t height, int32_t scale,
                                      srup_tiling requested, srup_tiling* out) {
    return api_guard([&] {
        if (!e || !out) throw ApiError(SRUP_E_INVALID_ARGUMENT, "engine or out is null");
        if (requested != SRUP_TILING_FITTED && requested != SRUP_TILING_GRID1024 && requested != SRUP_TILING_WHOLE && requested != SRUP_TILING_AREA)
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "unknown tiling");
        if (scale != 1 && scale != 2 && scale != 4) throw ApiError(SRUP_E_INVALID_ARGUMENT, "scale must be 1, 2 or 4");
        *out = requested;
        if ((requested != SRUP_TILING_FITTED && requested != SRUP_TILING_AREA) || e->tinfo.variant != SRUP_VARIANT_FLASH ||
            !whole_within_limits(width, height, scale))
            return SRUP_OK;
        // a picture that is one tile has no seams either way, and the tile is up to twice as fast (whatever the overlap)
        if (requested == SRUP_TILING_AREA && shared_grid(width, height, scale, kAreaMinOverlap, Tiling::Area)->count() < 2) return SRUP_OK;
        const bool fused = e->int8 == 1;
        const uint64_t work = whole_device_bytes(e->slots[0]->up->transformer()->info(), width, height, scale, fused,
                                                 e->vinfo.vae_layout == SRUP_VAE_TAEF1);
        for (const auto& sl : e->slots) {
            cudaDeviceProp p{};
            SRUP_CUDA(cudaGetDeviceProperties(&p, sl->device));
            const uint64_t total = p.totalGlobalMem;
            const uint64_t need = sl->weights + runtime_device_bytes(fused) + run_extra_bytes(fused) + work +
                                  whole_headroom_bytes(total);
            if (need > total) return SRUP_OK;
        }
        *out = SRUP_TILING_WHOLE;
        return SRUP_OK;
    });
}

srup_status srup_engine_whole_fits_now(const srup_engine* e, int32_t width, int32_t height, int32_t scale, int32_t* fits) {
    return api_guard([&] {
        if (!e || !fits) throw ApiError(SRUP_E_INVALID_ARGUMENT, "engine or fits is null");
        if (scale != 1 && scale != 2 && scale != 4) throw ApiError(SRUP_E_INVALID_ARGUMENT, "scale must be 1, 2 or 4");
        *fits = 0;
        if (e->tinfo.variant != SRUP_VARIANT_FLASH || !whole_within_limits(width, height, scale)) return SRUP_OK;
        const bool fused = e->int8 == 1;
        const uint64_t work = whole_device_bytes(e->slots[0]->up->transformer()->info(), width, height, scale, fused,
                                                 e->vinfo.vae_layout == SRUP_VAE_TAEF1);
        for (const auto& sl : e->slots) {
            uint64_t free = 0;
            if (!card_free_bytes(sl->device, &free)) continue;
            // what the engine holds besides the models gives way to the run, or is used by it
            const uint64_t current = mem_stats(sl->device).current, models = sl->weights + other_bytes(sl->device);
            const uint64_t held = current > models ? current - models : 0;
            if (work + (sl->ran ? 0 : run_extra_bytes(fused)) + device_margin_bytes() > free + held) return SRUP_OK;
        }
        *fits = 1;
        return SRUP_OK;
    });
}

void srup_run_options_init(srup_run_options* o) {
    if (!o) return;
    std::memset(o, 0, sizeof *o);
    o->size = sizeof *o;
    o->tile_pipeline = 1;
}

srup_status srup_engine_run(srup_engine* e, srup_job* job, const srup_run_options* opt, srup_cancel* cancel) {
    return api_guard([&] {
        if (!e || !job) throw ApiError(SRUP_E_INVALID_ARGUMENT, "engine or job is null");
        srup_run_options d;
        srup_run_options_init(&d);
        const srup_run_options o = read_struct(opt, d);
        BusyFlag eb(e->busy, "the engine");
        e->busy_thread.store(current_thread_id());
        if (e->abort.load()) throw Cancelled();  // the engine is being destroyed
        Job& J = *job->job;
        BusyFlag jb(J.running, "the job");
        std::optional<BusyFlag> before_busy;
        if (J.before()) before_busy.emplace(J.before()->running, "the job before");
        J.check_before();
        if (e->lost) throw ApiError(SRUP_E_DEVICE_LOST, "the device was lost; destroy the engine and release the device");
        const CancelFlag cf(cancel ? &cancel->flag : nullptr, &e->abort);
        CancelScope cancel_scope(cf);
        const Grid& g = J.grid();
        const srup_job_settings& s = J.settings();
        if (o.tiles)
            for (int i = 0; i < o.tile_count; ++i)
                if (o.tiles[i] < 0 || o.tiles[i] >= g.count())
                    throw ApiError(SRUP_E_INVALID_ARGUMENT, "tile index " + std::to_string(o.tiles[i]) + " out of range");

        // settings against this model
        if (!(e->tinfo.scales & scale_bit(s.scale)))
            throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "this transformer file does not support x" + std::to_string(s.scale));
        if (g.tiling == Tiling::Whole) {
            if (e->tinfo.variant != SRUP_VARIANT_FLASH)
                throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "whole-picture tiling is for the Flash model only");
            if (!whole_within_limits(g.W, g.H, g.scale))
                throw ApiError(SRUP_E_UNSUPPORTED_SETTING,
                               "whole-picture tiling: the picture is beyond Flash's published limits (input sides up "
                               "to 2048, result sides up to 8192)");
        }
        const float t = J.timestep();
        try {
            e->slots[0]->up->transformer()->timestep_index(t);
        } catch (const std::exception& ex) {
            throw ApiError(SRUP_E_UNSUPPORTED_SETTING, ex.what());
        }
        std::string att_name;
        const AttentionKind att = resolve_attention(s.attention, &att_name);
        check_upscale_adapter(J, *e);
        for (Job* const job_of : {&J, J.before()}) {
            if (!job_of) continue;
            if (job_of != &J) check_upscale_adapter(*job_of, *e);
            std::lock_guard lk(job_of->binding_mutex);
            if (job_of->binding.bound && (job_of->binding.transformer_fp != e->tinfo.fingerprint ||
                                    job_of->binding.vae_fp != e->vinfo.fingerprint || job_of->binding.int8_path != e->int8))
                throw ApiError(SRUP_E_MISMATCH, "the job's tiles were computed with another model or INT8 path");
            if (job_of->binding.bound && job_of->binding.vae_precision != e->vae_precision)
                throw ApiError(SRUP_E_MISMATCH, std::string("the job's tiles were computed with the VAE in ") +
                                                    srup_vae_precision_name(job_of->binding.vae_precision) + ", not " +
                                                    srup_vae_precision_name(e->vae_precision));
        }

        require_system_commit();
        if (e->slots.size() > 1) {
            run_on_devices(*e, job, o, t, att, att_name, cf);
            return SRUP_OK;
        }
        EngineSlot& sl = *e->slots[0];
        select_device(sl.device);
        // held from the check until the first tile is computed (the working memory is allocated by then), so that a
        // colouriser on the same card does not take the memory meanwhile
        GrowthGate gate(sl.device);
        SpillGuard spill_guard;
        try {
            bool pipelined = prepare_memory(*e, sl, J, s.attention, o.tile_pipeline != 0), others = false;  // others: the card is ready for tiles of an area
            sl.up->transformer()->set_attention(att);
            sl.up->vae()->set_exact_input(s.exact_input != 0);
            size_t li = 0;
            bool stopped = false;  // next_tile returned -1: not asked again after the pipeline ends
            // the next tile to compute, or -1 (a tile the job has is skipped)
            auto next = [&]() -> int {
                for (;;) {
                    int idx;
                    if (o.next_tile) {
                        if (stopped || J.done() == g.count()) return -1;
                        idx = o.next_tile(o.user, job);
                        stopped = idx < 0;
                        if (stopped) return -1;
                        if (idx >= g.count())
                            throw ApiError(SRUP_E_INVALID_ARGUMENT, "next_tile returned " + std::to_string(idx));
                    } else if (o.tiles) {
                        if (li >= static_cast<size_t>(std::max(o.tile_count, 0))) return -1;
                        idx = o.tiles[li++];
                    } else {
                        if (li >= static_cast<size_t>(g.count())) return -1;
                        idx = static_cast<int>(li++);
                    }
                    if (!J.has(idx)) return idx;
                }
            };
            // The same with a job before (Job::keep_outside): of a tile that it does not have yet, first that one's (its index + the count of tiles).
            Job* const B = J.before();
            const int count = g.count();
            auto take_before = [&](int idx) {
                bind_job(J, *e, t, att_name);
                J.store(idx, B->pixels(idx));
            };
            int own = -1, laid = -1;  // laid: a tile made of areas comes next (area_parts.h), when the pipeline has ended
            AreaParts areas;
            if (B) areas = J.area_parts(e->tinfo.variant, true);
            auto step = [&]() -> int {
                if (!B) return next();
                for (;;) {
                    if (laid >= 0) return -1;
                    if (own >= 0) return std::exchange(own, -1);
                    const int idx = next();
                    if (idx < 0) return -1;
                    if (!B->has(idx)) {
                        if (J.touched(idx)) own = idx;
                        return count + idx;
                    }
                    if (areas.any() && areas.tiles[idx]) {
                        laid = idx;
                        return -1;
                    }
                    if (J.touched(idx)) return idx;
                    take_before(idx);
                    srup_tile_result res = tile_result(g, idx, sl.device);
                    if (o.on_tile) o.on_tile(o.user, job, &res);
                }
            };
            auto store = [&](srup_tile_result& res, std::unique_ptr<uint16_t[]> px) {
                gate.release();
                sl.ran = true;
                const int idx = res.index % count;
                if (res.index >= count) {
                    bind_job(*B, *e, t, att_name);
                    B->store(idx, std::move(px));
                    if (J.touched(idx)) return;  // its own comes next
                    take_before(idx);
                    res.index = idx;
                } else {
                    bind_job(J, *e, t, att_name);
                    J.store(idx, std::move(px));
                }
                if (o.on_tile) o.on_tile(o.user, job, &res);
            };
            // Tile idx, whose turn it is, of its areas; and in one go all the other tiles that are made of areas, each as soon as its last one is there.
            // (Of a list only the tiles in it.)
            auto lay = [&](int idx) {
                std::vector<char> wanted(areas.tiles);
                if (o.tiles) {
                    wanted.assign(wanted.size(), 0);
                    for (int i = 0; i < o.tile_count; ++i) wanted[o.tiles[i]] = areas.tiles[o.tiles[i]];
                }
                std::vector<int> order{idx};
                for (int i = 0; i < count; ++i)
                    if (wanted[i] && i != idx && !J.has(i)) order.push_back(i);
                std::vector<std::pair<int, int>> todo;  // an area, and the tile in it
                std::vector<char> in_line(areas.parts.size(), 0);
                bool pipe = o.tile_pipeline != 0;
                for (const int i : order)
                    for (const int k : J.area_needs(areas, i))
                        if (!std::exchange(in_line[k], 1)) {
                            others = true;
                            pipe = prepare_memory(*e, sl, *areas.jobs[k], s.attention, pipe);
                            for (int n = 0; n < areas.jobs[k]->grid().count(); ++n) todo.emplace_back(k, n);
                        }
                srup_tile_result spent{};
                auto finish = [&] {  // the tiles that wait for nothing any more
                    for (const int i : order) {
                        if (J.has(i) || !J.area_needs(areas, i).empty()) continue;
                        bind_job(J, *e, t, att_name);
                        J.store_of_areas(areas, i);
                        srup_tile_result res = tile_result(g, i, sl.device);
                        res.bicubic_ms = spent.bicubic_ms, res.encode_ms = spent.encode_ms, res.predict_ms = spent.predict_ms, res.decode_ms = spent.decode_ms;
                        spent = {};
                        if (o.on_tile) o.on_tile(o.user, job, &res);
                    }
                };
                auto keep = [&](srup_tile_result& r, std::unique_ptr<uint16_t[]> px) {
                    gate.release();
                    sl.ran = true;
                    spent.bicubic_ms += r.bicubic_ms, spent.encode_ms += r.encode_ms, spent.predict_ms += r.predict_ms, spent.decode_ms += r.decode_ms;
                    const auto [k, n] = todo[r.index];
                    Job& A = *areas.jobs[k];
                    bind_job(A, *e, t, att_name);
                    A.store(n, std::move(px));
                    if (A.done() < A.grid().count()) return;
                    J.area_made(areas, k, cf);
                    finish();
                };
                finish();
                size_t at = 0;
                auto more = [&]() -> int { return at < todo.size() ? static_cast<int>(at++) : -1; };
                for (int i = more(); i >= 0; i = more()) {
                    check_cancel(cf);
                    if (pipe) {
                        run_pipeline(sl, [&](int q) { return PipelineTile{areas.jobs[todo[q].first].get(), todo[q].second}; }, t, i, more, keep);
                        continue;
                    }
                    const Job& A = *areas.jobs[todo[i].first];
                    srup_tile_result r = tile_result(A.grid(), todo[i].second, sl.device);
                    std::unique_ptr<uint16_t[]> px = compute_tile(sl, A, todo[i].second, t, r, cf);
                    r.index = i;
                    keep(r, std::move(px));
                }
            };
            // before a tile of the job itself
            auto ready = [&] {
                if (std::exchange(others, false)) pipelined = prepare_memory(*e, sl, J, s.attention, o.tile_pipeline != 0);
            };
            for (;;) {  // again after a pipeline that ended on tiles still in progress (run_pipeline)
                check_cancel(cf);
                const int idx = step();
                if (idx < 0 && laid < 0) break;
                if (idx < 0) {
                    lay(std::exchange(laid, -1));
                    continue;
                }
                ready();
                if (pipelined) {
                    run_pipeline(sl, J, t, idx, step, store);
                    continue;
                }
                srup_tile_result res = tile_result(g, idx % count, sl.device);
                std::unique_ptr<uint16_t[]> px = compute_tile(sl, idx < count ? J : *B, idx % count, t, res, cf);
                res.index = idx;
                store(res, std::move(px));
            }
        } catch (const CudaError& ce) {
            if (is_sticky_cuda_error(ce.code())) sl.lost = true, e->lost = true;
            throw;
        }
        return SRUP_OK;
    });
}

srup_status srup_engine_set_adapter(srup_engine* e, const wchar_t* path, const wchar_t* vae_path, srup_cancel* cancel) {
    return api_guard([&] {
        if (!e) throw ApiError(SRUP_E_INVALID_ARGUMENT, "engine is null");
        BusyFlag eb(e->busy, "the engine");
        e->busy_thread.store(current_thread_id());
        if (e->abort.load()) throw Cancelled();
        if (e->lost) throw ApiError(SRUP_E_DEVICE_LOST, "the device was lost; destroy the engine and release the device");
        EngineSlot& sl = *e->slots[0];
        select_device(sl.device);
        if (!path) {
            drop_adapters(*e, sl);
            return SRUP_OK;
        }
        try {
            put_adapter(*e, sl, path, vae_path, cancel);
        } catch (const std::exception& ex) {
            const std::exception_ptr ep = std::current_exception();
            if (const auto* ce = dynamic_cast<const CudaError*>(&ex); ce && is_sticky_cuda_error(ce->code())) sl.lost = true, e->lost = true;
            try {
                drop_adapters(*e, sl);
            } catch (...) {  // the first error is the one that counts
            }
            std::rethrow_exception(ep);
        }
        return SRUP_OK;
    });
}

srup_status srup_engine_set_upscale_adapter(srup_engine* e, const wchar_t* path, srup_cancel* cancel) {
    return api_guard([&] {
        if (!e) throw ApiError(SRUP_E_INVALID_ARGUMENT, "engine is null");
        BusyFlag eb(e->busy, "the engine");
        e->busy_thread.store(current_thread_id());
        if (e->abort.load()) throw Cancelled();
        if (e->lost) throw ApiError(SRUP_E_DEVICE_LOST, "the device was lost; destroy the engine and release the device");
        if (!path) {
            drop_upscale_adapter(*e);
            return SRUP_OK;
        }
        try {
            put_upscale_adapter(*e, path, cancel);
        } catch (const std::exception& ex) {
            const std::exception_ptr ep = std::current_exception();
            if (const auto* ce = dynamic_cast<const CudaError*>(&ex); ce && is_sticky_cuda_error(ce->code())) e->lost = true;
            try {
                drop_upscale_adapter(*e);
            } catch (...) {  // the first error is the one that counts
            }
            std::rethrow_exception(ep);
        }
        return SRUP_OK;
    });
}

void srup_adapter_run_options_init(srup_adapter_run_options* o) {
    if (!o) return;
    std::memset(o, 0, sizeof *o);
    o->size = sizeof *o;
    o->tiling = SRUP_TILING_FITTED;
    o->focus_x = o->focus_y = -1;
}

namespace {

// A run of the engine's adapter on the first device: fn(slot, the VAE to use, the gate it may release early), with the
// checks, the memory and the attention kernel every such run has. It returns whether a step was made, or nothing: one was. size: the largest pass,
// from the recipe.
extern "C++" template <typename Size, typename F>
void adapter_run(srup_engine* e, bool colorizing, srup_cancel* cancel, Size&& size, F&& fn) {
    BusyFlag eb(e->busy, "the engine");
    e->busy_thread.store(current_thread_id());
    if (e->abort.load()) throw Cancelled();
    if (e->lost) throw ApiError(SRUP_E_DEVICE_LOST, "the device was lost; destroy the engine and release the device");
    if (!e->adapter) throw ApiError(SRUP_E_NOT_FOUND, "the engine has no adapter (srup_engine_set_adapter)");
    const AdapterRecipe& recipe = e->adapter->info.recipe;
    if (!(colorizing ? recipe.two_passes() : recipe.kind != AdapterKind::Colorize))  // Guided: its first pass, then its tiles
        throw ApiError(SRUP_E_MISMATCH, "the adapter \"" + e->adapter->info.id + "\" has the recipe \"" + recipe.name +
                                            "\", which is not run this way");
    const CancelFlag cf(cancel ? &cancel->flag : nullptr, &e->abort);
    CancelScope cancel_scope(cf);
    check_cancel(cf);
    require_system_commit();

    EngineSlot& sl = *e->slots[0];
    select_device(sl.device);
    const auto [w, h] = size(recipe);
    // held until the first step is done: by then the working memory is allocated
    GrowthGate gate(sl.device);
    SpillGuard spill_guard;
    try {
        prepare_adapter_memory(*e, sl, w, h);
        // always the same way, whatever the last upscale was asked for
        std::string name;
        Vae& vae = sl.color_vae ? *sl.color_vae : *sl.up->vae();
        sl.up->transformer()->set_attention(resolve_attention(SRUP_ATTENTION_DEFAULT, &name));
        vae.set_exact_input(false);
        if constexpr (std::is_same_v<decltype(fn(sl, vae, gate)), bool>) {
            if (fn(sl, vae, gate)) sl.ran = true;
        } else {
            fn(sl, vae, gate);
            sl.ran = true;
        }
    } catch (const CudaError& ce) {
        if (is_sticky_cuda_error(ce.code())) sl.lost = true, e->lost = true;
        throw;
    }
}

}  // namespace

srup_status srup_engine_adapter_pass(srup_engine* e, const float* rgb, int32_t width, int32_t height, int32_t grey, float* seen,
                                     float* made, size_t count, srup_cancel* cancel) {
    return api_guard([&] {
        if (!e || !rgb || !seen || !made) throw ApiError(SRUP_E_INVALID_ARGUMENT, "engine, rgb, seen or made is null");
        if (width < 1 || height < 1) throw ApiError(SRUP_E_INVALID_ARGUMENT, "the picture is empty");
        auto size = [&](const AdapterRecipe& r) {
            if (r.kind == AdapterKind::Strokes)
                throw ApiError(SRUP_E_MISMATCH, "\"" + e->adapter->info.id + "\" is for color strokes (srup_engine_color_strokes)");
            if (grey && !adapter_takes_grey(r.kind))
                throw ApiError(SRUP_E_MISMATCH, "only an adapter for tones, or one that paints, may be shown a greyed photo");
            if (!grey && r.grey_only) throw ApiError(SRUP_E_MISMATCH, adapter_needs_grey(e->adapter->info.id));
            int w = 0, h = 0;
            adapter_first_size(r, width, height, w, h);
            if (count < static_cast<size_t>(3) * w * h)
                throw ApiError(SRUP_E_INVALID_ARGUMENT, "seen and made need 3 floats for each pixel of srup_adapter_first_size");
            return std::pair((w + 15) / 16 * 16, (h + 15) / 16 * 16);
        };
        adapter_run(e, false, cancel, size, [&](EngineSlot& sl, Vae& vae, GrowthGate&) {
            adapter_pass(*sl.up->transformer(), vae, e->adapter->info.recipe, rgb, width, height, grey != 0, seen, made,
                         adapter_pass_dump);
        });
        return SRUP_OK;
    });
}

srup_status srup_engine_color_strokes(srup_engine* e, const float* rgb, int32_t width, int32_t height, const srup_stroke_wish* wishes,
                                      int32_t wish_count, float* plain, int32_t* plain_known, float* layer, size_t count, srup_cancel* cancel) {
    return api_guard([&] {
        if (!e || !rgb || !layer || wish_count < 0 || (wish_count && !wishes) || !plain != !plain_known)
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "engine, rgb, wishes, plain, plain_known or layer is null");
        if (width < 1 || height < 1) throw ApiError(SRUP_E_INVALID_ARGUMENT, "the picture is empty");
        std::vector<StrokeWish> list = stroke_wishes(wishes, wish_count);
        auto size = [&](const AdapterRecipe& r) {
            if (r.kind != AdapterKind::Strokes)
                throw ApiError(SRUP_E_MISMATCH, "the adapter \"" + e->adapter->info.id + "\" does not read color strokes");
            int w = 0, h = 0;
            adapter_first_size(r, width, height, w, h);
            if (count < static_cast<size_t>(3) * w * h)
                throw ApiError(SRUP_E_INVALID_ARGUMENT, "layer needs 3 floats for each pixel of srup_adapter_first_size");
            return std::pair(adapter_padded(w), adapter_padded(h));
        };
        adapter_run(e, false, cancel, size, [&](EngineSlot& sl, Vae& vae, GrowthGate& gate) {
            return adapter_strokes(*sl.up->transformer(), vae, e->adapter->info.recipe, rgb, width, height, std::move(list), plain, plain_known,
                                   layer, [&] { gate.release(); });
        });
        return SRUP_OK;
    });
}

srup_status srup_engine_paint_strokes(srup_engine* e, const float* rgb, int32_t width, int32_t height, const float* strokes, float* seen,
                                      float* made, size_t count, srup_cancel* cancel) {
    return api_guard([&] {
        if (!e || !rgb || !strokes || !seen || !made) throw ApiError(SRUP_E_INVALID_ARGUMENT, "engine, rgb, strokes, seen or made is null");
        if (width < 1 || height < 1) throw ApiError(SRUP_E_INVALID_ARGUMENT, "the picture is empty");
        auto size = [&](const AdapterRecipe& r) {
            if (r.kind != AdapterKind::Strokes && (r.kind != AdapterKind::Paint || r.neutral))
                throw ApiError(SRUP_E_MISMATCH, "the adapter \"" + e->adapter->info.id + "\" does not color photos with strokes on them");
            int w = 0, h = 0;
            adapter_first_size(r, width, height, w, h);
            const size_t n = static_cast<size_t>(w) * h;
            if (count < 3 * n) throw ApiError(SRUP_E_INVALID_ARGUMENT, "seen and made need 3 floats for each pixel of srup_adapter_first_size");
            if (!std::all_of(strokes, strokes + 2 * n, [](float v) { return v >= -128 && v <= 128; }))
                throw ApiError(SRUP_E_INVALID_ARGUMENT, "a* and b* of the strokes go from -128 to 128");
            return std::pair(adapter_padded(w), adapter_padded(h));
        };
        adapter_run(e, false, cancel, size, [&](EngineSlot& sl, Vae& vae, GrowthGate&) {
            adapter_paint_strokes(*sl.up->transformer(), vae, e->adapter->info.recipe, rgb, width, height, strokes, seen, made);
        });
        return SRUP_OK;
    });
}

// ---- colouring the finished upscale: an earlier method (old_color.h; without it these are in api_old_color_off.cpp) ----
#if SRUP_OLD_COLOR

struct srup_adapter_progress {
    srup::AdapterColorProgress made;
};

namespace {

srup_status colorize(srup_engine* e, const float* rgb, int32_t width, int32_t height, const srup_adapter_run_options* opt,
                     bool first_only, float* ab, size_t ab_count, srup_cancel* cancel) {
    return api_guard([&] {
        if (!e || !rgb || !ab) throw ApiError(SRUP_E_INVALID_ARGUMENT, "engine, rgb or ab is null");
        if (width < 1 || height < 1 || (!first_only && ab_count < static_cast<size_t>(2) * width * height))
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "ab needs 2 * width * height floats");
        srup_adapter_run_options d;
        srup_adapter_run_options_init(&d);
        const srup_adapter_run_options o = read_struct(opt, d);
        if (o.tiling != SRUP_TILING_FITTED && o.tiling != SRUP_TILING_GRID1024)
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "colour runs use fitted tiles or the 1024 grid");
        AdapterColorizeOptions co;
        co.fixed_tiles = o.tiling == SRUP_TILING_GRID1024;
        co.first_only = first_only;
        co.focus_x = o.focus_x, co.focus_y = o.focus_y;
        co.progress = o.progress ? &o.progress->made : nullptr;
        co.first_ab = o.first_ab, co.first_w = o.first_width, co.first_h = o.first_height;
        int before = 0;  // how many steps were there already
        auto size = [&](const AdapterRecipe& r) {
            if (r.kind != AdapterKind::Guided && o.first_ab)
                throw ApiError(SRUP_E_MISMATCH, "only a guided colouriser takes first colours");
            if (r.kind == AdapterKind::Guided && first_only)
                throw ApiError(SRUP_E_MISMATCH, "a guided colouriser's first pass is srup_engine_adapter_pass");
            if (r.kind == AdapterKind::Guided && (!o.first_ab || o.first_width < 1 || o.first_height < 1))
                throw ApiError(SRUP_E_INVALID_ARGUMENT, "a guided colouriser needs the colours of its first pass (srup_engine_adapter_pass)");
            if (first_only) {
                int fw = 0, fh = 0;
                adapter_first_size(r, width, height, fw, fh);
                if (ab_count < static_cast<size_t>(2) * fw * fh)
                    throw ApiError(SRUP_E_INVALID_ARGUMENT, "ab needs 2 floats for each pixel of srup_adapter_first_size");
            }
            const AdapterPlan plan = adapter_plan(r, width, height, co.fixed_tiles);
            const bool first = first_only || plan.first_w * plan.first_h > plan.tile_w * plan.tile_h;
            return first ? std::pair(plan.first_w, plan.first_h) : std::pair(plan.tile_w, plan.tile_h);
        };
        adapter_run(e, true, cancel, size, [&](EngineSlot& sl, Vae& vae, GrowthGate& gate) {
            co.adapter = e->adapter->info.id;
            co.on_step = [&](int done, int total) {
                if (before == 0) before = done;
                else gate.release();  // the first tile is done: every kind of pass this run has was there
                if (o.on_step) o.on_step(o.user, done, total);
            };
            if (o.on_colors)
                co.on_colors = [&](const AdapterColors& c) {
                    const srup_adapter_colors s{sizeof(srup_adapter_colors), c.full_w, c.full_h, {c.x, c.y, c.w, c.h}, c.a, c.b};
                    o.on_colors(o.user, &s);
                };
            adapter_colorize(*sl.up->transformer(), vae, e->adapter->info.recipe, rgb, width, height, co, ab);
        });
        return SRUP_OK;
    });
}

}  // namespace

srup_status srup_adapter_progress_create(srup_adapter_progress** out) {
    return api_guard([&] {
        if (!out) throw ApiError(SRUP_E_INVALID_ARGUMENT, "out is null");
        *out = new srup_adapter_progress();
        return SRUP_OK;
    });
}
void srup_adapter_progress_destroy(srup_adapter_progress* p) { delete p; }

srup_status srup_engine_colorize(srup_engine* e, const float* rgb, int32_t width, int32_t height,
                                 const srup_adapter_run_options* opt, float* ab, size_t ab_count, srup_cancel* cancel) {
    return colorize(e, rgb, width, height, opt, false, ab, ab_count, cancel);
}

srup_status srup_engine_colorize_first(srup_engine* e, const float* rgb, int32_t width, int32_t height, float* ab,
                                       size_t ab_count, srup_cancel* cancel) {
    return colorize(e, rgb, width, height, nullptr, true, ab, ab_count, cancel);
}

#endif  // SRUP_OLD_COLOR

}  // extern "C"
