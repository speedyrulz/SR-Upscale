// C interface: finished tiles in other jobs (srup.h, srup_tile), and the job's part of it.
#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>

#include "api_internal.h"
#include "api_objects.h"
#include "hash.h"
#include "job.h"
#include "parallel.h"

namespace srup {

namespace {

std::string make_key(const Job& job, int i) {
    if (!job.touched(i)) return job.before()->tile_key(i);  // it is that one
    Sha256 h;
    auto put = [&](auto v) {
        static_assert(std::is_arithmetic_v<decltype(v)>);  // (no padding bytes)
        h.update(&v, sizeof v);
    };
    const Grid& g = job.grid();
    const srup_job_settings& s = job.settings();
    const Rect in = g.input_rect(i), &out = g.output_rect(i);
    for (const int v : {static_cast<int>(g.tiling), g.W, g.H, g.scale, i, in.x, in.y, in.w, in.h, out.x, out.y, out.w, out.h}) put(v);
    put(job.timestep());
    put(static_cast<int>(s.attention));
    put(static_cast<int>(s.exact_input != 0));
    put(s.seed);
    put(job.signal_share);
    put(static_cast<int>(job.signal_light));
    if (g.tiling == Tiling::Whole && job.holds_colors()) put(1);  // the one tile has no wavelet step in it then
    const std::string adapter = s.upscale_adapter;
    put(static_cast<int>(adapter.size()));
    h.update(adapter.data(), adapter.size());
    if (const FinerPicture* f = job.finer()) {
        const RgbImage& from = f->from();
        const Rect r = f->reads(i);
        for (const int v : {f->shrink(), from.width, from.height, r.x, r.y, r.w, r.h}) put(v);
        for (int y = r.y; y < r.y + r.h; ++y) h.update(from.rgb.data() + (static_cast<size_t>(y) * from.width + r.x) * 3, static_cast<size_t>(r.w) * 3);
    } else for (int c = 0; c < 3; ++c)
        for (int y = in.y; y < in.y + in.h; ++y)
            h.update(job.padded().data() + (static_cast<size_t>(c) * g.Hp + y) * g.Wp + in.x, static_cast<size_t>(in.w) * sizeof(float));
    if (const Job::Outside* o = job.outside()) {
        const std::string& other = o->before->tile_key(i);
        h.update(other.data(), other.size());
        const MaskPart p = mask_part(g, out, o->w, o->h);
        for (const int v : {p.mask_w, p.mask_h, p.x, p.y, p.w, p.h}) put(v);
        const std::vector<float> values = cut_mask(o->mask, p);
        h.update(values.data(), values.size() * sizeof(float));
    }
    return h.hex();
}

// Whether tiles of both may be in one job: what srup_engine_run asks of a job that has tiles, and what the settings leave open.
}  // namespace

bool same_model(const ModelBinding& a, const ModelBinding& b) {
    return a.transformer_fp == b.transformer_fp && a.vae_fp == b.vae_fp && a.int8_path == b.int8_path && a.vae_precision == b.vae_precision &&
           a.attention == b.attention && a.timestep == b.timestep && a.upscale_adapter_sha256 == b.upscale_adapter_sha256;
}

namespace {

void check_index(const Job& job, int i) {
    if (i < 0 || i >= job.grid().count()) throw ApiError(SRUP_E_INVALID_ARGUMENT, "tile index " + std::to_string(i) + " out of range");
}

}  // namespace

const std::string& Job::tile_key(int i) const {
    if (imported()) throw ApiError(SRUP_E_TILES_MISSING, "the result was imported whole: there are no single tiles");
    std::call_once(keys_made_, [&] {
        std::vector<std::string> keys(grid_.count());
        parallel_strided(grid_.count(), static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u)),
                         [&](int k) { keys[k] = make_key(*this, k); });
        keys_ = std::move(keys);
    });
    return keys_[i];
}

SharedTile Job::share(int i) const {
    check_index(*this, i);
    SharedTile t;
    t.pixels = pixels(i);  // (an imported layer has none)
    if (!t.pixels) throw ApiError(SRUP_E_TILES_MISSING, "tile " + std::to_string(i) + " is not computed");
    {
        std::lock_guard lk(binding_mutex);
        t.made_with = binding;
    }
    t.key = tile_key(i);
    t.drift = drift(i);
    if (outside_ && touched(i) && evens_tones()) t.tones = tones({i})[i];
    return t;
}

void Job::take(int i, const SharedTile& t) {
    check_index(*this, i);
    if (imported()) throw ApiError(SRUP_E_EXISTS, "the job has an imported layer, which takes no tiles");
    if (t.key != tile_key(i))
        throw ApiError(SRUP_E_MISMATCH, "the tile was made of other pixels, for another place or with other settings than tile " + std::to_string(i));
    const bool with_tones = !finer_ && outside_ && touched(i) && grid_.tiling == Tiling::Area && grid_.count() > 1 && !set_.own_tones &&
                            (t.made_with.transformer.variant != SRUP_VARIANT_FLASH || t.tones);  // (Flash's: with the colors held)
    if (with_tones && !t.tones) throw ApiError(SRUP_E_MISMATCH, "the tile comes without its tones");
    {
        ModelBinding theirs = t.made_with;  // (copied first: bound to all of it or not at all when memory runs out)
        std::lock_guard lk(binding_mutex);
        if (!binding.bound) binding = std::move(theirs);
        else if (!same_model(binding, t.made_with)) throw ApiError(SRUP_E_MISMATCH, "the tile was computed with another model than the job's tiles");
    }
    if (with_tones) {
        std::lock_guard lk(tones_m_);
        if (!has(i)) tones_[i] = t.tones;
    }
    if (t.drift && !has(i)) set_drift(i, t.drift);
    store(i, t.pixels);
}

}  // namespace srup

using namespace srup;

extern "C" {

srup_status srup_job_share_tile(const srup_job* job, int32_t index, srup_tile** out) {
    return api_guard([&] {
        if (!job || !out) throw ApiError(SRUP_E_INVALID_ARGUMENT, "job or out is null");
        *out = nullptr;
        UserCount u(job->job->users);
        auto t = std::make_unique<srup_tile>();
        t->tile = job->job->share(index);
        *out = t.release();
        return SRUP_OK;
    });
}

srup_status srup_job_take_tile(srup_job* job, int32_t index, const srup_tile* tile) {
    return api_guard([&] {
        if (!job || !tile) throw ApiError(SRUP_E_INVALID_ARGUMENT, "job or tile is null");
        Job& J = *job->job;
        BusyFlag jb(J.running, "the job");
        if (J.users.load() > 0) throw ApiError(SRUP_E_BUSY, "the job is in use by another call");
        J.take(index, tile->tile);
        return SRUP_OK;
    });
}

srup_status srup_tile_destroy(srup_tile* tile) {
    return api_guard([&] {
        delete tile;
        return SRUP_OK;
    });
}

}  // extern "C"
