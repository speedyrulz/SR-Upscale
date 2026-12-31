// C interface: status, cancellation, and the queries that need no GPU context and no weights.
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <new>
#include <vector>

#include <cuda_runtime.h>

#include "adapter.h"
#include "adapter_colorize.h"
#include "adapter_palette.h"
#include "adapter_pass.h"
#include "api_internal.h"
#include "api_memory.h"
#include "cuda_text.h"
#include "hash.h"
#include "model_info.h"
#include "w8a8.h"
#include "safetensors.h"
#include "tiling.h"

#ifndef SRUP_VERSION_STRING
#define SRUP_VERSION_STRING "0.0.0"
#endif

namespace srup {

namespace {
thread_local std::string t_message;
thread_local uint64_t t_oom_needed = 0, t_oom_free = 0;
}

srup_status api_fail(srup_status s, const std::string& msg) {
    t_message = msg;
    return s;
}

void api_clear_error() {
    t_message.clear();
    t_oom_needed = t_oom_free = 0;
}
void api_set_message(const std::string& msg) { t_message = msg; }

bool is_sticky_cuda_error(cudaError_t e) {
    switch (e) {
        case cudaErrorIllegalAddress:
        case cudaErrorLaunchFailure:
        case cudaErrorMisalignedAddress:
        case cudaErrorIllegalInstruction:
        case cudaErrorInvalidAddressSpace:
        case cudaErrorInvalidPc:
        case cudaErrorHardwareStackError:
        case cudaErrorAssert:
        case cudaErrorLaunchTimeout:
        case cudaErrorECCUncorrectable:
        case cudaErrorDevicesUnavailable:
        case cudaErrorUnknown:
        case cudaErrorContextIsDestroyed:
            return true;
        default:
            return false;
    }
}

srup_status api_status_from_current_exception() {
    try {
        throw;
    } catch (const ApiError& e) {
        return api_fail(e.status(), e.what());
    } catch (const Cancelled&) {
        return api_fail(SRUP_CANCELLED, "cancelled");
    } catch (const DeviceOutOfMemory& e) {
        t_oom_needed = e.needed();
        t_oom_free = e.free_bytes();
        return api_fail(SRUP_E_DEVICE_OUT_OF_MEMORY, e.what());
    } catch (const CudaError& e) {
        if (e.code() == cudaErrorNoDevice || e.code() == cudaErrorInsufficientDriver ||
            e.code() == cudaErrorStartupFailure)
            return api_fail(SRUP_E_NO_DEVICE, e.what());
        if (e.code() == cudaErrorNoKernelImageForDevice || e.code() == cudaErrorUnsupportedPtxVersion)
            return api_fail(SRUP_E_DEVICE_UNSUPPORTED, e.what());
        if (is_sticky_cuda_error(e.code())) return api_fail(SRUP_E_DEVICE_LOST, e.what());
        return api_fail(SRUP_E_INTERNAL, e.what());
    } catch (const std::bad_alloc&) {
        return api_fail(SRUP_E_HOST_OUT_OF_MEMORY, "out of host memory");
    } catch (const HostOutOfMemory& e) {
        return api_fail(SRUP_E_HOST_OUT_OF_MEMORY, e.what());
    } catch (const std::invalid_argument& e) {
        return api_fail(SRUP_E_INVALID_ARGUMENT, e.what());
    } catch (const std::exception& e) {
        return api_fail(SRUP_E_INTERNAL, e.what());
    } catch (...) {
        return api_fail(SRUP_E_INTERNAL, "unknown exception");
    }
}

namespace {

void copy_str(char* dst, size_t cap, const std::string& s) {
    const size_t n = std::min(cap - 1, s.size());
    std::memcpy(dst, s.data(), n);
    dst[n] = '\0';
}

// SHA-256 of the file size, the 8-byte header length and the JSON header, and three 1 MiB samples of the data
// section (start, middle, end; the whole section when it is shorter than 3 MiB).
std::string fingerprint(const SafeTensors& st) {
    Sha256 h;
    const uint64_t size = st.file_size();
    h.update(&size, sizeof size);
    h.update(st.raw(), st.data_offset());
    const uint64_t d0 = st.data_offset(), dn = size - d0;
    constexpr uint64_t kSample = 1ull << 20;
    if (dn <= 3 * kSample) {
        h.update(st.raw() + d0, dn);
    } else {
        for (uint64_t off : {uint64_t(0), (dn - kSample) / 2, dn - kSample}) h.update(st.raw() + d0 + off, kSample);
    }
    return "sha256:" + h.hex();
}

Tiling to_tiling(srup_tiling t) {
    switch (t) {
        case SRUP_TILING_FITTED: return Tiling::Fitted;
        case SRUP_TILING_GRID1024: return Tiling::Grid1024;
        case SRUP_TILING_WHOLE: return Tiling::Whole;
        case SRUP_TILING_AREA: return Tiling::Area;
    }
    throw ApiError(SRUP_E_INVALID_ARGUMENT, "unknown tiling");
}

// The engine's grid of a caller's srup_grid (made from its inputs again, or kept from the last call).
std::shared_ptr<const Grid> grid_of(const srup_grid* grid) {
    const srup_grid gi = read_struct(grid, srup_grid{});
    return shared_grid(gi.width, gi.height, gi.scale, gi.overlap, to_tiling(gi.tiling), gi.shrink > 1 ? gi.shrink : 1);
}

}  // namespace

AdapterInfo open_adapter(const wchar_t* path, SafeTensors& st) {
    const std::filesystem::path p(path);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(p, ec))
        throw ApiError(SRUP_E_NOT_FOUND, "adapter not found: " + utf8_from_wide(p.wstring()));
    try {
        st.open(p);
        return read_adapter_info(st);
    } catch (const AdapterUnsupported& e) {
        throw ApiError(SRUP_E_UNSUPPORTED_SETTING, e.what());
    } catch (const HostOutOfMemory&) {
        throw;  // the system has no memory left: that says nothing of the file
    } catch (const std::bad_alloc&) {
        throw;
    } catch (const std::exception& e) {
        throw ApiError(SRUP_E_UNSUPPORTED_FILE, e.what());
    }
}

srup_grid grid_struct(const Grid& g) {
    srup_grid r{};
    r.size = sizeof r;
    r.width = g.W, r.height = g.H, r.scale = g.scale, r.overlap = g.overlap;
    r.tile = std::max(g.tile_w, g.tile_h), r.input_tile = r.tile / g.scale, r.stride = g.stride;
    r.padded_width = g.Wp, r.padded_height = g.Hp;
    r.output_width = g.outW, r.output_height = g.outH;
    r.rows = g.rows, r.cols = g.cols, r.tile_count = g.count();
    r.tile_width = g.tile_w, r.tile_height = g.tile_h;
    r.tiling = g.tiling == Tiling::Fitted  ? SRUP_TILING_FITTED
               : g.tiling == Tiling::Whole ? SRUP_TILING_WHOLE
               : g.tiling == Tiling::Area  ? SRUP_TILING_AREA
                                           : SRUP_TILING_GRID1024;
    r.tile_pixels = static_cast<int64_t>(g.total_pixels()) * g.shrink * g.shrink;
    r.shrink = g.shrink;
    return r;
}

}  // namespace srup

using namespace srup;

extern "C" {

uint32_t srup_api_version(void) { return SRUP_API_VERSION; }

const char* srup_engine_version(void) { return SRUP_VERSION_STRING; }

const char* srup_status_name(srup_status s) {
    switch (s) {
        case SRUP_OK: return "SRUP_OK";
        case SRUP_CANCELLED: return "SRUP_CANCELLED";
        case SRUP_E_INVALID_ARGUMENT: return "SRUP_E_INVALID_ARGUMENT";
        case SRUP_E_BUSY: return "SRUP_E_BUSY";
        case SRUP_E_NOT_FOUND: return "SRUP_E_NOT_FOUND";
        case SRUP_E_IO: return "SRUP_E_IO";
        case SRUP_E_EXISTS: return "SRUP_E_EXISTS";
        case SRUP_E_UNSUPPORTED_FILE: return "SRUP_E_UNSUPPORTED_FILE";
        case SRUP_E_UNSUPPORTED_SETTING: return "SRUP_E_UNSUPPORTED_SETTING";
        case SRUP_E_MISMATCH: return "SRUP_E_MISMATCH";
        case SRUP_E_TILES_MISSING: return "SRUP_E_TILES_MISSING";
        case SRUP_E_IMAGE_DECODE: return "SRUP_E_IMAGE_DECODE";
        case SRUP_E_NO_DEVICE: return "SRUP_E_NO_DEVICE";
        case SRUP_E_DEVICE_UNSUPPORTED: return "SRUP_E_DEVICE_UNSUPPORTED";
        case SRUP_E_DEVICE_OUT_OF_MEMORY: return "SRUP_E_DEVICE_OUT_OF_MEMORY";
        case SRUP_E_HOST_OUT_OF_MEMORY: return "SRUP_E_HOST_OUT_OF_MEMORY";
        case SRUP_E_DEVICE_LOST: return "SRUP_E_DEVICE_LOST";
        case SRUP_E_RECORD: return "SRUP_E_RECORD";
        case SRUP_E_INTERNAL: return "SRUP_E_INTERNAL";
    }
    return "SRUP_E_UNKNOWN";
}

const char* srup_last_error_message(void) { return t_message.c_str(); }

void srup_last_error_memory(uint64_t* needed_bytes, uint64_t* free_bytes) {
    if (needed_bytes) *needed_bytes = t_oom_needed;
    if (free_bytes) *free_bytes = t_oom_free;
}

srup_status srup_cancel_create(srup_cancel** out) {
    return api_guard([&] {
        if (!out) throw ApiError(SRUP_E_INVALID_ARGUMENT, "out is null");
        *out = new srup_cancel();
        return SRUP_OK;
    });
}
void srup_cancel_request(srup_cancel* c) {
    if (c) c->flag.store(1, std::memory_order_relaxed);
}
void srup_cancel_reset(srup_cancel* c) {
    if (c) c->flag.store(0, std::memory_order_relaxed);
}
int32_t srup_cancel_requested(const srup_cancel* c) { return c && c->flag.load(std::memory_order_relaxed) ? 1 : 0; }
void srup_cancel_destroy(srup_cancel* c) { delete c; }

void srup_file_info_init(srup_file_info* info) {
    if (!info) return;
    std::memset(info, 0, sizeof *info);
    info->size = sizeof *info;
}

srup_status srup_identify_file(const wchar_t* path, srup_file_info* out) {
    return api_guard([&] {
        if (!path || !size_ok(out)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "path or out is null");
        srup_file_info r;
        srup_file_info_init(&r);
        const std::filesystem::path p(path);
        std::error_code ec;
        if (!std::filesystem::is_regular_file(p, ec))
            throw ApiError(SRUP_E_NOT_FOUND, "no such file: " + utf8_from_wide(p.wstring()));
        SafeTensors st;
        try {
            st.open(p);
        } catch (const HostOutOfMemory&) {
            throw;  // the system, not the file
        } catch (const std::exception& e) {
            // not a safetensors file at all (or unreadable): unknown, with the reason
            r.file_bytes = std::filesystem::file_size(p, ec);
            copy_str(r.reason, sizeof r.reason, e.what());
            write_struct(out, r);
            return SRUP_OK;
        }
        r.file_bytes = st.file_size();
        copy_str(r.fingerprint, sizeof r.fingerprint, fingerprint(st));
        const ModelInfo mi = identify(st);
        if (mi.kind == FileKind::Transformer) {
            const TransformerInfo& t = mi.transformer;
            std::string why;
            if (t.head_dim != 128) why = "head size " + std::to_string(t.head_dim) + " (128 expected)";
            else if (t.in_channels != 16) why = "latent channels " + std::to_string(t.in_channels) + " (16 expected)";
            else if (t.scales.empty()) why = "no upscale factor has all nine creativity timesteps baked";
            if (!why.empty()) {
                copy_str(r.reason, sizeof r.reason, "unusable transformer: " + why);
            } else {
                r.kind = SRUP_FILE_TRANSFORMER;
                r.variant = t.flash ? SRUP_VARIANT_FLASH
                            : t.blocks == 50 && t.model_dim == 2560 && t.heads == 20 && t.ff_dim == 10240
                                ? SRUP_VARIANT_4B
                                : SRUP_VARIANT_OTHER;
                r.generation = t.generation == 'A' ? SRUP_GEN_A : SRUP_GEN_B;
                r.precision = t.precision == Precision::BF16 ? SRUP_PRECISION_BF16 : SRUP_PRECISION_INT8_CONVROT;
                for (int s : t.scales) r.scales |= s == 1 ? SRUP_SCALE_X1 : s == 2 ? SRUP_SCALE_X2 : SRUP_SCALE_X4;
                r.device_bytes = transformer_device_bytes(t, true);
                r.device_bytes_dequant = transformer_device_bytes(t, false);
            }
        } else if (mi.kind == FileKind::Vae) {
            if (mi.vae.latent_channels != 16) {
                copy_str(r.reason, sizeof r.reason,
                         "unusable VAE: " + std::to_string(mi.vae.latent_channels) +
                             " latent channels; this model needs the 16-channel Flux VAE");
            } else {
                r.kind = SRUP_FILE_VAE;
                r.vae_layout = mi.vae.layout == VaeLayout::BFL     ? SRUP_VAE_BFL
                               : mi.vae.layout == VaeLayout::Taef1 ? SRUP_VAE_TAEF1
                                                                   : SRUP_VAE_DIFFUSERS;
                r.device_bytes = r.device_bytes_dequant = vae_device_bytes(r.vae_layout == SRUP_VAE_TAEF1);
            }
        } else {
            copy_str(r.reason, sizeof r.reason, mi.reason);
        }
        write_struct(out, r);
        return SRUP_OK;
    });
}

srup_status srup_get_timesteps(const wchar_t* path, int32_t list, float* out, int32_t capacity, int32_t* count) {
    return api_guard([&] {
        if (!count) throw ApiError(SRUP_E_INVALID_ARGUMENT, "count is null");
        *count = 0;
        if (capacity < 0 || (!out && capacity != 0)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "out is null with a capacity");
        std::vector<float> values;
        if (list == 1 || list == 2 || list == 4) {
            values = creativity_timesteps(list);
        } else if (list == SRUP_TIMESTEPS_BAKED) {
            if (!path) throw ApiError(SRUP_E_INVALID_ARGUMENT, "path is null");
            const std::filesystem::path p(path);
            std::error_code ec;
            if (!std::filesystem::is_regular_file(p, ec))
                throw ApiError(SRUP_E_NOT_FOUND, "no such file: " + utf8_from_wide(p.wstring()));
            SafeTensors st;
            try {
                st.open(p);
                values = require_transformer(st).timesteps;
            } catch (const HostOutOfMemory&) {
                throw;
            } catch (const std::bad_alloc&) {
                throw;
            } catch (const std::exception& e) {
                throw ApiError(SRUP_E_UNSUPPORTED_FILE, e.what());
            }
        } else {
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "list " + std::to_string(list) + " (0 for the baked timesteps, 1, 2 or 4)");
        }
        *count = static_cast<int32_t>(values.size());
        if (out) {
            if (capacity < *count)
                throw ApiError(SRUP_E_INVALID_ARGUMENT, "capacity " + std::to_string(capacity) + " below " + std::to_string(*count));
            std::copy(values.begin(), values.end(), out);
        }
        return SRUP_OK;
    });
}

srup_status srup_grid_compute(int32_t width, int32_t height, int32_t scale, double overlap, srup_grid* out) {
    return srup_grid_compute_ex(width, height, scale, overlap, SRUP_TILING_FITTED, out);
}

srup_status srup_grid_compute_ex(int32_t width, int32_t height, int32_t scale, double overlap, srup_tiling tiling,
                                 srup_grid* out) {
    return api_guard([&] {
        if (!size_ok(out)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "out is null");
        write_struct(out, grid_struct(*shared_grid(width, height, scale, overlap, to_tiling(tiling))));
        return SRUP_OK;
    });
}

srup_status srup_grid_tile(const srup_grid* grid, int32_t index, int64_t job_seed, srup_tile_info* out) {
    return api_guard([&] {
        if (!size_ok(grid) || !size_ok(out)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "grid or out is null");
        const std::shared_ptr<const Grid> kept = grid_of(grid);
        const Grid& g = *kept;
        if (index < 0 || index >= g.count()) throw ApiError(SRUP_E_INVALID_ARGUMENT, "tile index out of range");
        srup_tile_info r{};
        r.size = sizeof r;
        r.index = index, r.row = g.tiles[index].strip, r.col = g.tiles[index].place;
        auto conv = [](const Rect& a) { return srup_rect{a.x, a.y, a.w, a.h}; };
        r.input = conv(g.input_rect(index));
        r.output = conv(g.output_rect(index));
        r.visible = conv(g.visible_rect(index));
        r.border = g.border(index);
        r.seed = tile_seed(job_seed, r.row, r.col);
        write_struct(out, r);
        return SRUP_OK;
    });
}

srup_status srup_grid_order_nearest(const srup_grid* grid, int32_t x, int32_t y, int32_t* indices, int32_t count) {
    return api_guard([&] {
        if (!size_ok(grid) || !indices) throw ApiError(SRUP_E_INVALID_ARGUMENT, "grid or indices is null");
        const std::shared_ptr<const Grid> kept = grid_of(grid);
        const Grid& g = *kept;
        if (count != g.count()) throw ApiError(SRUP_E_INVALID_ARGUMENT, "count must equal the grid's tile count");
        std::vector<std::pair<double, int>> d(g.count());
        for (int i = 0; i < g.count(); ++i) {
            const Rect v = g.visible_rect(i);
            const double cx = v.x + v.w * 0.5, cy = v.y + v.h * 0.5;
            d[i] = {(cx - x) * (cx - x) + (cy - y) * (cy - y), i};
        }
        std::stable_sort(d.begin(), d.end());
        for (int i = 0; i < g.count(); ++i) indices[i] = d[i].second;
        return SRUP_OK;
    });
}

srup_status srup_estimate_memory(const srup_file_info* transformer, const srup_file_info* vae, srup_int8_path int8,
                                 srup_attention attention, const srup_grid* grid, srup_memory_estimate* out) {
    return api_guard([&] {
        if (!size_ok(transformer) || !size_ok(vae) || !size_ok(out))
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "transformer, vae or out is null");
        const srup_file_info t = read_struct(transformer, srup_file_info{});
        const srup_file_info v = read_struct(vae, srup_file_info{});
        if (t.kind != SRUP_FILE_TRANSFORMER || v.kind != SRUP_FILE_VAE)
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "need the file information of a transformer and of a VAE");
        const bool int8_file = t.precision == SRUP_PRECISION_INT8_CONVROT;
        const bool fused = int8_file && int8 != SRUP_INT8_DEQUANT;
        srup_memory_estimate r{};
        r.size = sizeof r;
        r.device_weights = (fused || !int8_file ? t.device_bytes : t.device_bytes_dequant) + v.device_bytes;
        const bool tiny = v.vae_layout == SRUP_VAE_TAEF1;
        r.device_scratch = scratch_device_bytes(fused, attention, tiny);
        if (grid && grid->size >= sizeof(uint32_t)) {
            const std::shared_ptr<const Grid> kept = grid_of(grid);
            const Grid& g = *kept;
            r.host_job = job_host_bytes(g);
            r.device_scratch = g.tiling == Tiling::Whole
                                   ? whole_device_bytes(flash_model_shape(), g.W, g.H, g.scale, fused && have_w8a8(), tiny)
                                   : scratch_device_bytes(fused, attention, tiny, g.tile_w, g.tile_h) + shape_device_bytes(g);
        }
        r.device_runtime = runtime_device_bytes(fused && have_w8a8());
        r.device_total = r.device_weights + r.device_scratch + r.device_runtime + device_margin_bytes();
        write_struct(out, r);
        return SRUP_OK;
    });
}

void srup_adapter_info_init(srup_adapter_info* info) {
    if (!info) return;
    std::memset(info, 0, sizeof *info);
    info->size = sizeof *info;
}

srup_status srup_adapter_palette(const wchar_t* path, srup_palette_color* colors, int32_t capacity, int32_t* count) {
    static_assert(SRUP_PALETTE_COLORS == kPaletteColors && sizeof srup_palette_color::name > 4 * kPaletteNameLength);
    return api_guard([&] {
        if (!path || !count || capacity < 0 || (!colors && capacity)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "path, colors or count is null, or capacity is below 0");
        SafeTensors st;
        open_adapter(path, st);
        const auto text = st.metadata().find("palette");
        const std::vector<PaletteColor> all = text == st.metadata().end() ? std::vector<PaletteColor>() : read_palette(text->second);
        for (size_t i = 0; i < std::min(all.size(), static_cast<size_t>(capacity)); ++i) {
            colors[i] = {all[i].l, all[i].a, all[i].b, {}};
            copy_str(colors[i].name, sizeof colors[i].name, all[i].name);
        }
        *count = static_cast<int32_t>(all.size());
        return SRUP_OK;
    });
}

srup_status srup_adapter_identify(const wchar_t* path, srup_adapter_info* out) {
    return api_guard([&] {
        if (!path || !size_ok(out)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "path or out is null");
        SafeTensors st;
        const AdapterInfo a = open_adapter(path, st);
        srup_adapter_info r{};
        srup_adapter_info_init(&r);
        copy_str(r.id, sizeof r.id, a.id);
        copy_str(r.name, sizeof r.name, a.name);
        copy_str(r.description, sizeof r.description, a.description);
        copy_str(r.recipe, sizeof r.recipe, a.recipe.name);
        copy_str(r.base_model, sizeof r.base_model, a.base_model);
        r.recipe_version = a.recipe.version;
        r.weight_bytes = adapter_weight_bytes(st);
        r.first_long_side = a.recipe.first_long_side, r.tile_side = a.recipe.tile_side;
        r.tile_overlap = a.recipe.tile_overlap, r.min_long_side = a.recipe.min_long_side;
        r.kind = static_cast<int32_t>(a.recipe.kind);
        const ToneNumbers& t = a.recipe.tone;
        const RestoreNumbers& g = a.recipe.restore;
        std::vector<double> numbers;
        if (a.recipe.kind == AdapterKind::Tone)
            numbers = {t.from, t.to, double(t.radius), double(t.lay_radius), t.color_from, t.color_to};
        if (a.recipe.kind == AdapterKind::Restore)
            numbers = {double(g.steps), double(g.radius), g.eps, double(g.remainder), g.saturation};
        if (a.recipe.kind == AdapterKind::Guided) numbers = {double(a.recipe.curve_steps)};
        if (a.recipe.kind == AdapterKind::Paint)
            numbers = {double(a.recipe.curve_steps), !a.recipe.draws ? 0.0 : a.light ? 2.0 : 1.0, a.recipe.tone_share, a.recipe.neutral ? 1.0 : 0.0,
                       a.recipe.tone_sigma, double(a.recipe.draw_scale), double(a.recipe.draw_least), double(a.recipe.draw_most)};
        if (const StrokeRule& s = a.recipe.strokes; a.recipe.kind == AdapterKind::Strokes)
            numbers = {s.shown, s.mark_a, s.mark_b, double(s.cell), s.mark_below, s.mark_none};
        if (a.recipe.kind == AdapterKind::Upscale) numbers = {a.recipe.keep_sigma, a.recipe.keep_gain};
        r.strokes_shown = static_cast<float>(a.recipe.kind == AdapterKind::Strokes ? a.recipe.strokes.shown : a.recipe.strokes_shown);
        r.form = a.form == AdapterForm::Signal ? SRUP_ADAPTER_SIGNAL : SRUP_ADAPTER_LORA;
        for (const int s : a.recipe.scales) r.scales |= scale_bit(s);
        r.variant = SRUP_VARIANT_4B;  // no other is read (adapter.cpp)
        r.pass_input = a.recipe.grey_only  ? SRUP_PASS_INPUT_GREY
                       : a.recipe.sees_own ? SRUP_PASS_INPUT_OWN
                                           : SRUP_PASS_INPUT_ANY;
        std::transform(numbers.begin(), numbers.end(), r.numbers, [](double v) { return static_cast<float>(v); });
        write_struct(out, r);
        return SRUP_OK;
    });
}

srup_status srup_adapter_first_size(const srup_adapter_info* info, int32_t width, int32_t height, int32_t* first_width,
                                    int32_t* first_height) {
    return api_guard([&] {
        if (!size_ok(info) || !first_width || !first_height || width < 1 || height < 1)
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "info or a size is null, or the picture is empty");
        srup_adapter_info d;
        srup_adapter_info_init(&d);
        AdapterRecipe r;
        r.first_long_side = read_struct(info, d).first_long_side;
        if (r.first_long_side < 16) throw ApiError(SRUP_E_INVALID_ARGUMENT, "info is not from srup_adapter_identify");
        int w = 0, h = 0;
        adapter_first_size(r, width, height, w, h);
        *first_width = w, *first_height = h;
        return SRUP_OK;
    });
}

srup_status srup_adapter_step_count(const srup_adapter_info* info, int32_t width, int32_t height, srup_tiling tiling,
                                    int32_t* count) {
    return api_guard([&] {
        if (!size_ok(info) || !count || width < 1 || height < 1)
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "info or count is null, or the picture is empty");
        if (tiling != SRUP_TILING_FITTED && tiling != SRUP_TILING_GRID1024)
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "colour runs use fitted tiles or the 1024 grid");
        srup_adapter_info d;
        srup_adapter_info_init(&d);
        const srup_adapter_info i = read_struct(info, d);
        const bool one_pass = i.kind == SRUP_ADAPTER_TONE || i.kind == SRUP_ADAPTER_RESTORE || i.kind == SRUP_ADAPTER_PAINT ||
                              i.kind == SRUP_ADAPTER_STROKES;
        if (one_pass && i.first_long_side >= 16) {  // and no tiles
            *count = 1;
            return SRUP_OK;
        }
        if (i.first_long_side < 16 || i.tile_side < 16 || i.tile_overlap < 1 || i.tile_overlap >= i.tile_side)
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "info is not from srup_adapter_identify");
        AdapterRecipe r;
        r.first_long_side = i.first_long_side, r.tile_side = i.tile_side;
        r.tile_overlap = i.tile_overlap, r.min_long_side = i.min_long_side;
        *count = 1 + adapter_plan(r, width, height, tiling == SRUP_TILING_GRID1024).tiles;
        return SRUP_OK;
    });
}

srup_status srup_estimate_adapter_memory(const srup_adapter_info* info, const srup_file_info* transformer,
                                         const srup_file_info* vae, srup_int8_path int8, srup_attention attention,
                                         const srup_grid* grid, srup_memory_estimate* out) {
    return api_guard([&] {
        if (!size_ok(info) || !size_ok(out)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "info or out is null");
        srup_memory_estimate r{};
        r.size = sizeof r;
        const srup_status s = srup_estimate_memory(transformer, vae, int8, attention, grid, &r);
        if (s != SRUP_OK) throw ApiError(s, srup_last_error_message());
        srup_adapter_info d;
        srup_adapter_info_init(&d);
        const srup_file_info t = read_struct(transformer, srup_file_info{}), v = read_struct(vae, srup_file_info{});
        const srup_adapter_info i = read_struct(info, d);
        r.device_weights += i.weight_bytes;
        if (i.kind == SRUP_ADAPTER_UPSCALE) {  // no pass of its own: it runs in the tiles
            r.device_total += i.weight_bytes;
            if (i.form == SRUP_ADAPTER_LORA) {
                const bool fused = t.precision == SRUP_PRECISION_INT8_CONVROT && int8 != SRUP_INT8_DEQUANT, tiny = v.vae_layout == SRUP_VAE_TAEF1;
                int w = kMaxTileOut, h = kMaxTileOut;
                if (grid && grid->size >= sizeof(uint32_t)) {
                    const std::shared_ptr<const Grid> g = grid_of(grid);
                    w = g->tile_w, h = g->tile_h;
                }
                const uint64_t with = scratch_device_bytes(fused, attention, tiny, w, h, false, true);
                if (with > r.device_scratch) r.device_total += with - r.device_scratch, r.device_scratch = with;
            }
            write_struct(out, r);
            return SRUP_OK;
        }
        if (v.vae_layout == SRUP_VAE_TAEF1) r.device_weights += vae_device_bytes(false);  // the official one beside it
        const bool fused = t.precision == SRUP_PRECISION_INT8_CONVROT && int8 != SRUP_INT8_DEQUANT;
        const bool tiles = i.kind == SRUP_ADAPTER_COLORIZE || i.kind == SRUP_ADAPTER_GUIDED;
        const int side = tiles ? kMaxTileOut : (std::clamp(i.first_long_side, 16, kMaxTileOut) + 15) / 16 * 16;
        r.device_scratch = std::max(r.device_scratch, adapter_scratch_bytes(fused, side, side));
        r.device_total = r.device_weights + r.device_scratch + r.device_runtime + device_margin_bytes();
        write_struct(out, r);
        return SRUP_OK;
    });
}

srup_status srup_device_count(int32_t* count) {
    return api_guard([&] {
        if (!count) throw ApiError(SRUP_E_INVALID_ARGUMENT, "count is null");
        *count = 0;
        int n = 0;
        const cudaError_t e = cudaGetDeviceCount(&n);
        if (e == cudaErrorNoDevice) {
            cudaGetLastError();
            return SRUP_OK;
        }
        if (e != cudaSuccess) {
            cudaGetLastError();
            throw ApiError(SRUP_E_NO_DEVICE, "no usable CUDA driver: " + cuda_error_text(e));
        }
        *count = n;
        return SRUP_OK;
    });
}

srup_status srup_device_get_info(int32_t index, srup_device_info* out) {
    return api_guard([&] {
        if (!size_ok(out)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "out is null");
        int n = 0;
        cudaError_t e = cudaGetDeviceCount(&n);
        if (e != cudaSuccess || index < 0 || index >= n) {
            cudaGetLastError();
            throw ApiError(SRUP_E_NO_DEVICE, "no CUDA device " + std::to_string(index));
        }
        cudaDeviceProp p{};
        e = cudaGetDeviceProperties(&p, index);
        if (e != cudaSuccess) {
            cudaGetLastError();
            throw ApiError(SRUP_E_NO_DEVICE, "device query failed: " + cuda_error_text(e));
        }
        srup_device_info r{};
        r.size = sizeof r;
        r.index = index;
        copy_str(r.name, sizeof r.name, p.name);
        r.cc_major = p.major, r.cc_minor = p.minor;
        r.total_bytes = p.totalGlobalMem;
        std::memcpy(r.luid, p.luid, sizeof r.luid);
        static_assert(sizeof r.uuid == sizeof p.uuid.bytes, "the device UUID is 16 bytes");
        std::memcpy(r.uuid, p.uuid.bytes, sizeof r.uuid);
        r.supported = device_supported(p.major, p.minor) ? 1 : 0;
        write_struct(out, r);
        return SRUP_OK;
    });
}

}  // extern "C"
