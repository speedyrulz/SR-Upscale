#include "job.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <thread>

#include "api_internal.h"
#include "area_plan.h"
#include "cielab.h"
#include "model_info.h"
#include "parallel.h"
#include "seam_texture.h"
#include "upscale_kernels.h"
#include "upscaler.h"
#include "wavelet.h"

// The blend must give the GPU blend's bytes on every machine: plain IEEE float32 operations in a fixed order, no
// contraction into fused multiply-add (and the engine is built without /arch, so x64's SSE2 baseline is used and no
// FMA or AVX code path exists), no fast-math.
#pragma fp_contract(off)

namespace srup {

namespace {

#include "window_table.inc"  // kWindowBits[1024]: the GPU kernel's hann(i, 1024) values, as float bits

float bits_to_float(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct WindowTable {
    float v[kTileOut];
    WindowTable() {
        for (int i = 0; i < kTileOut; ++i) v[i] = bits_to_float(kWindowBits[i]);
    }
};

// hann(i, T) of the blend kernel for any T: for T = 1024 the GPU kernel's values (the table); otherwise the same
// float32 steps, with the cosine in double rounded to float (the GPU's cosf is within 2 ulp of it).
std::vector<float> window_values(int T) {
    std::vector<float> v(T);
    if (T == kTileOut) {
        static const WindowTable t;
        std::copy(t.v, t.v + kTileOut, v.begin());
        return v;
    }
    for (int i = 0; i < T; ++i) {
        const float a = (static_cast<float>(i) * 6.283185307179586f) / static_cast<float>(T);
        const float c = static_cast<float>(std::cos(static_cast<double>(a)));
        v[i] = 0.5f - 0.5f * c;
    }
    return v;
}

// The grids' weights along one axis, as earlier versions and the reference blend: hann(i, T), and 1 on a half that lies
// towards the picture's edge.
std::vector<float> window_weights(int T, bool first_one, bool second_one) {
    std::vector<float> v = window_values(T);
    if (first_one) std::fill(v.begin(), v.begin() + T / 2, 1.0f);
    if (second_one) std::fill(v.begin() + T / 2, v.end(), 1.0f);
    return v;
}

// Tiling::Area's: 1, with a step from 0 to 1 in the middle of the overlap with the neighbour before, and one back in the
// overlap with the neighbour after (0: there is none). The step is kBlendBand pixels wide, or as wide as the overlap
// where that is narrower; the rest of the overlap only gives the model a wider view. A tile's pixels near its edge are the
// worst it has, and the mean of two tiles is softer than either, so a narrow step far from the edges keeps the most
// texture. The steps of two neighbours add up to 1.
constexpr int kBlendBand = 64;
std::vector<float> band_weights(int T, int before, int after) {
    // the step over an overlap of n pixels, at the centre of its pixel i
    auto step = [](int i, int n) {
        const int band = std::min(kBlendBand, n);
        const double u = std::clamp((i + 0.5 - (n - band) * 0.5) / band, 0.0, 1.0);
        return static_cast<float>(u * u * (3.0 - 2.0 * u));
    };
    std::vector<float> v(T, 1.0f);
    for (int i = 0; i < before; ++i) v[i] = step(i, before);
    for (int i = 0; i < after; ++i) v[T - after + i] = v[T - after + i] * (1.0f - step(i, after));
    return v;
}

// the pipeline's pixel value of a stored tile element: (clamp(v) + 1) * 0.5 in float32 (v already clamped), v held in
// BF16 or (the FP16 VAE) in FP16
inline float tile_value(uint16_t b, bool f16) {
    const float v = f16 ? f16_to_f32(b) : bits_to_float(static_cast<uint32_t>(b) << 16);
    return (v + 1.0f) * 0.5f;
}

int thread_count(int n) { return std::max(1, std::min<int>({static_cast<int>(std::thread::hardware_concurrency()), 16, n})); }

template <typename F>
void parallel_for(int n, F&& fn) {
    parallel_strided(n, thread_count(n), fn);  // an exception in a worker is rethrown here, not std::terminate
}

void put_pixel(srup_pixel_format fmt, uint8_t* row, int x, float r, float g, float b) {
    switch (fmt) {
        case SRUP_FORMAT_RGB8:
            row[3 * x] = to_u8(r), row[3 * x + 1] = to_u8(g), row[3 * x + 2] = to_u8(b);
            break;
        case SRUP_FORMAT_BGRA8:
            row[4 * x] = to_u8(b), row[4 * x + 1] = to_u8(g), row[4 * x + 2] = to_u8(r), row[4 * x + 3] = 255;
            break;
        default: {
            float* f = reinterpret_cast<float*>(row) + 3 * x;
            f[0] = r, f[1] = g, f[2] = b;
        }
    }
}

constexpr char kNoTiles[] = "the result was imported whole: there are no single tiles";

size_t format_bytes(srup_pixel_format fmt) {
    switch (fmt) {
        case SRUP_FORMAT_RGB8: return 3;
        case SRUP_FORMAT_BGRA8: return 4;
        case SRUP_FORMAT_RGB_F32: return 12;
    }
    throw ApiError(SRUP_E_INVALID_ARGUMENT, "unknown pixel format");
}

}  // namespace

uint8_t to_u8(float v) {
    // reference: tensor.mul(255).clamp(0, 255).to(uint8), i.e. truncation
    const float s = std::min(std::max(v * 255.0f, 0.0f), 255.0f);
    return static_cast<uint8_t>(s);
}

float fixed_value(uint16_t v, int low_bits) {
    // half a step in units of 1/256; the sum is exact, the division rounds once
    const float half = low_bits == 8 ? 0.5f : low_bits == 4 ? 8.0f : 0.0f;
    return std::min((static_cast<float>(v) + half) / (256.0f * 255.0f), 1.0f);
}

const float* window_table() {
    static const WindowTable t;
    return t.v;
}

int window_formula_mismatches(int T) {
    std::vector<float> gpu(T);
    blend_window_table(gpu.data(), T);
    std::vector<float> host(T);
    for (int i = 0; i < T; ++i) {
        const float a = (static_cast<float>(i) * 6.283185307179586f) / static_cast<float>(T);
        host[i] = 0.5f - 0.5f * static_cast<float>(std::cos(static_cast<double>(a)));
    }
    int bad = 0;
    for (int i = 0; i < T; ++i)
        if (std::memcmp(&gpu[i], &host[i], 4) != 0) ++bad;
    return bad;
}

int window_table_mismatches() {
    std::vector<float> gpu(kTileOut);
    blend_window_table(gpu.data(), kTileOut);
    int bad = 0;
    for (int i = 0; i < kTileOut; ++i)
        if (std::memcmp(&gpu[i], &window_table()[i], 4) != 0) ++bad;
    return bad;
}

float Job::timestep() const {
    if (set_.timestep > 0.0f) return set_.timestep;
    return (set_.gentle ? gentle_timesteps(set_.scale) : creativity_timesteps(set_.scale)).at(set_.creativity);
}

Job::Job(const uint8_t* rgb, int W, int H, const srup_job_settings& s) : set_(s) {
    grid_ = make_grid(W, H, s.scale, s.overlap,
                      s.tiling == SRUP_TILING_GRID1024 ? Tiling::Grid1024
                      : s.tiling == SRUP_TILING_WHOLE  ? Tiling::Whole
                      : s.tiling == SRUP_TILING_AREA   ? Tiling::Area
                                                       : Tiling::Fitted);
    // (the grids' weights depend on which sides have a neighbour, not on how far it overlaps)
    const bool area = grid_.tiling == Tiling::Area;
    std::map<std::array<int, 3>, int> made;
    auto profile = [&](int T, int before, int after) {
        if (!area) before = before != 0, after = after != 0;
        const auto [it, fresh] = made.try_emplace({T, before, after}, static_cast<int>(profiles_.size()));
        if (fresh) {
            Profile p;
            p.w = area ? band_weights(T, before, after) : window_weights(T, !before, !after);
            p.hi = T;
            while (p.lo < p.hi && p.w[p.lo] == 0.0f) ++p.lo;
            while (p.hi > p.lo && p.w[p.hi - 1] == 0.0f) --p.hi;
            profiles_.push_back(std::move(p));
        }
        return it->second;
    };
    for (const Tile& t : grid_.tiles) weights_.push_back({profile(t.out.w, t.left, t.right), profile(t.out.h, t.top, t.bottom)});
    set_.overlap = grid_.overlap;  // what the tiles have, for the record
    if (area) {
        // The seams between the tiles of a strip, and those between strips, which run through the whole picture: the first
        // end where the others begin. (Next to nothing is computed twice.)
        const Rect all{0, 0, grid_.outW, grid_.outH};
        auto put = [&](int x0, int y0, int x1, int y1) {
            if (const Rect r = common({x0, y0, x1 - x0, y1 - y0}, all); r.w > 0 && r.h > 0) seams_.push_back(r);
        };
        for (int i = 0; i + 1 < grid_.count(); ++i) {
            const Tile &t = grid_.tiles[i], &n = grid_.tiles[i + 1];
            const Rect a = support(i), b = support(i + 1);
            const bool standing = n.strip == t.strip ? n.out.y != t.out.y : t.right != 0;  // the strips are columns
            constexpr int k = kTextureReach;
            if (n.strip != t.strip) {
                if (standing) put(b.x - k, 0, a.x + a.w + k, all.h);
                else put(0, b.y - k, all.w, a.y + a.h + k);
            } else if (standing) {
                put(t.left ? a.x + kBlendBand + k : a.x, b.y - k, t.right ? a.x + a.w - kBlendBand - k : a.x + a.w, a.y + a.h + k);
            } else {
                put(b.x - k, t.top ? a.y + kBlendBand + k : a.y, a.x + a.w + k, t.bottom ? a.y + a.h - kBlendBand - k : a.y + a.h);
            }
        }
    }
    // planar float32 v / 255 (as the reference's NumPy conversion), padded to hold every tile
    float unit[256];
    for (int v = 0; v < 256; ++v) unit[v] = static_cast<float>(v) / 255.0f;
    const int reach = area ? kAreaOver / grid_.scale : 0;
    const std::vector<int> xs = pad_places(grid_.padX, W, grid_.Wp, reach), ys = pad_places(grid_.padY, H, grid_.Hp, reach);
    padded_.resize(static_cast<size_t>(3) * grid_.Hp * grid_.Wp);
    parallel_for(grid_.Hp, [&](int y) {
        const uint8_t* row = rgb + static_cast<size_t>(ys[y]) * W * 3;
        for (int c = 0; c < 3; ++c) {
            float* to = padded_.data() + (static_cast<size_t>(c) * grid_.Hp + y) * grid_.Wp;
            for (int x = 0; x < grid_.Wp; ++x) to[x] = unit[row[static_cast<size_t>(xs[x]) * 3 + c]];
        }
    });
    tiles_.resize(grid_.count());
    tones_.resize(grid_.count());
}

Rect Job::support(int i) const {
    const Rect& t = grid_.output_rect(i);
    const Profile &px = profiles_[weights_[i].x], &py = profiles_[weights_[i].y];
    return common({t.x + px.lo, t.y + py.lo, px.hi - px.lo, py.hi - py.lo}, {0, 0, grid_.outW, grid_.outH});
}

bool Job::has(int i) const {
    std::shared_lock lk(m_);
    return i >= 0 && i < static_cast<int>(tiles_.size()) && (layer_ || tiles_[i]);
}

const uint16_t* Job::tile(int i) const {
    std::shared_lock lk(m_);
    return i >= 0 && i < static_cast<int>(tiles_.size()) ? tiles_[i].get() : nullptr;
}

void Job::store(int i, TilePixels t) {
    std::unique_lock lk(m_);
    if (layer_ || tiles_[i]) return;  // tiles are immutable once stored
    tiles_[i] = std::move(t);
    done_.fetch_add(1);
}

const Job::Layer* Job::layer() const {
    std::shared_lock lk(m_);
    return layer_.get();
}

void Job::import_layer(ModelBinding b, const uint16_t* pixels, size_t stride, int low_bits, CancelFlag cancel) {
    const size_t row = static_cast<size_t>(3) * grid_.outW;  // elements
    auto l = std::make_unique<Layer>();
    l->low_bits = low_bits;
    l->pixels.reset(new uint16_t[row * grid_.outH]);  // not cleared first
    const unsigned rest = 0xFFu >> low_bits;
    std::atomic<bool> clean{true};
    parallel_for(grid_.outH, [&](int y) {
        if (cancel_requested(cancel)) return;
        uint16_t* d = l->pixels.get() + static_cast<size_t>(y) * row;
        std::memcpy(d, reinterpret_cast<const uint8_t*>(pixels) + static_cast<size_t>(y) * stride, row * 2);
        unsigned all = 0;
        for (size_t i = 0; i < row; ++i) all |= d[i];
        if (all & rest) clean.store(false);
    });
    check_cancel(cancel);
    if (!clean.load())
        throw ApiError(SRUP_E_INVALID_ARGUMENT,
                       "the pixels have bits set below their " + std::to_string(low_bits) + " low bits");
    // Nothing below fails. The model first, as for a tile: who sees the tiles done can write the record.
    b.bound = true;
    {
        std::lock_guard lk(binding_mutex);
        binding = std::move(b);
    }
    std::unique_lock lk(m_);
    layer_ = std::move(l);
    done_.store(grid_.count());
}

TilePixels Job::pixels(int i) const {
    std::shared_lock lk(m_);
    if (layer_) throw ApiError(SRUP_E_TILES_MISSING, kNoTiles);
    return tiles_[i];
}

bool Job::tiles_f16() const {
    std::lock_guard lk(binding_mutex);
    return binding.bound && binding.vae_precision == SRUP_VAE_FP16;
}

bool Job::evens_tones() const {
    if (grid_.tiling != Tiling::Area || grid_.count() < 2 || set_.own_tones || imported()) return false;
    std::lock_guard lk(binding_mutex);
    return binding.bound && binding.transformer.variant != SRUP_VARIANT_FLASH;
}

std::vector<std::shared_ptr<const TileTones>> Job::tones(const std::vector<int>& which) const {
    std::vector<std::shared_ptr<const TileTones>> out(grid_.count());
    std::vector<int> fresh, mixed;
    {
        std::lock_guard lk(tones_m_);
        for (const int i : which)
            if (!(out[i] = tones_[i])) fresh.push_back(i);
    }
    if (fresh.empty()) return out;
    // (Two threads may make the same one: it is the same.)
    const bool f16 = tiles_f16();
    std::vector<std::shared_ptr<ToneField>> made;
    std::vector<TilePixels> px;
    std::vector<std::pair<int, int>> rows;  // which of them, and the row of cells
    for (const int i : fresh) {
        px.push_back(pixels(i));
        if (!px.back()) throw ApiError(SRUP_E_TILES_MISSING, "tile " + std::to_string(i) + " is not computed");
        made.push_back(std::make_shared<ToneField>(grid_.output_rect(i)));
        for (int y = 0; y < made.back()->h; ++y) rows.emplace_back(static_cast<int>(made.size()) - 1, y);
        if (outside_ && touched(i)) mixed.push_back(i);
    }
    parallel_for(static_cast<int>(rows.size()), [&](int k) {
        const auto [n, y] = rows[k];
        const int i = fresh[n];
        // (a tile that the mask leaves alone is the other job's, made of its picture)
        const std::vector<float>& picture = touched(i) ? padded_ : outside_->before->padded_;
        tone_difference(px[n].get(), f16, grid_.output_rect(i), picture.data(), static_cast<size_t>(grid_.Hp) * grid_.Wp, grid_.Wp, grid_.input_rect(i), grid_.scale, y,
                        *made[n]);
    });
    parallel_for(static_cast<int>(fresh.size()), [&](int n) { tone_blur(*made[n]); });
    std::vector<std::shared_ptr<const TileTones>> before;
    if (!mixed.empty()) before = outside_->before->tones(mixed);
    for (size_t n = 0; n < fresh.size(); ++n) {
        const int i = fresh[n];
        auto t = std::make_shared<TileTones>();
        t->now = made[n];
        if (outside_ && touched(i)) {
            t->was = before[i]->now;
            t->part = mask_part(grid_, grid_.output_rect(i), outside_->w, outside_->h);
            t->mask = cut_mask(outside_->mask, t->part);
        }
        out[i] = std::move(t);
    }
    std::lock_guard lk(tones_m_);
    for (const int i : fresh) tones_[i] = out[i];
    return out;
}

void Job::tile_pixels(int i, srup_pixel_format fmt, void* dst, size_t stride) const {
    if (i < 0 || i >= grid_.count()) throw ApiError(SRUP_E_INVALID_ARGUMENT, "tile index out of range");
    const size_t px = format_bytes(fmt);
    const int tw = grid_.output_rect(i).w, th = grid_.output_rect(i).h;
    if (!dst || stride < px * tw) throw ApiError(SRUP_E_INVALID_ARGUMENT, "destination or stride too small");
    if (layer()) throw ApiError(SRUP_E_TILES_MISSING, kNoTiles);
    const uint16_t* t = tile(i);
    if (!t) throw ApiError(SRUP_E_TILES_MISSING, "tile " + std::to_string(i) + " is not computed");
    const size_t n = grid_.pixels(i);
    const bool f16 = tiles_f16();
    parallel_for(th, [&](int y) {
        uint8_t* row = static_cast<uint8_t*>(dst) + static_cast<size_t>(y) * stride;
        for (int x = 0; x < tw; ++x) {
            const size_t o = static_cast<size_t>(y) * tw + x;
            put_pixel(fmt, row, x, tile_value(t[o], f16), tile_value(t[n + o], f16), tile_value(t[2 * n + o], f16));
        }
    });
}

void Job::need_tiles(const Rect& r) const {
    int missing = 0;
    for (int i = 0; i < grid_.count(); ++i)
        if (const Rect c = common(grid_.output_rect(i), r); c.w > 0 && c.h > 0 && !tile(i)) ++missing;
    if (missing) throw ApiError(SRUP_E_TILES_MISSING, std::to_string(missing) + " tile(s) covering the region are not computed");
}

void Job::blend(const srup_blend_options& options, CancelFlag cancel) const {
    srup_blend_options o = options;
    const Grid& g = grid_;
    const size_t px = format_bytes(o.format);
    Rect r{o.region.x, o.region.y, o.region.width, o.region.height};
    if (r.w == 0 || r.h == 0) r = Rect{0, 0, g.outW, g.outH};
    // (in 64 bits: a region from the caller can be near INT_MAX)
    if (r.x < 0 || r.y < 0 || r.w < 0 || r.h < 0 || static_cast<int64_t>(r.x) + r.w > g.outW ||
        static_cast<int64_t>(r.y) + r.h > g.outH)
        throw ApiError(SRUP_E_INVALID_ARGUMENT, "region outside the result");
    if (!o.pixels || o.stride < px * r.w) throw ApiError(SRUP_E_INVALID_ARGUMENT, "destination or stride too small");
    if (o.coverage && o.coverage_stride < static_cast<size_t>(r.w))
        throw ApiError(SRUP_E_INVALID_ARGUMENT, "coverage stride too small");
    if (o.mode != SRUP_BLEND_FINAL && o.mode != SRUP_BLEND_PARTIAL)
        throw ApiError(SRUP_E_INVALID_ARGUMENT, "unknown blend mode");
    if (o.layer != SRUP_LAYER_MODEL && o.layer != SRUP_LAYER_BICUBIC)
        throw ApiError(SRUP_E_INVALID_ARGUMENT, "unknown layer");
    const bool bicubic = o.layer == SRUP_LAYER_BICUBIC;
    // Looked up once: an import during this call then changes nothing for it (below, only stored tiles count).
    const Layer* const imported = layer();
    if (imported && !bicubic) {
        blend_layer(*imported, o, r, cancel);
        return;
    }
    if (imported) o.mode = SRUP_BLEND_FINAL;  // every tile is there
    const bool partial = o.mode == SRUP_BLEND_PARTIAL;
    // Before anything else is read: a tile stays once it is there, and the job is bound to its model before its first one, so
    // the steps below see the same tiles and the right model while others are being stored.
    if (!partial && !bicubic) need_tiles(r);
    const bool any_tile = done() > 0;  // then the job is bound. Not yet: a tile that comes from now on may be of either model
    bool flash = false;
    {
        std::lock_guard lk(binding_mutex);
        flash = binding.bound && binding.transformer.variant == SRUP_VARIANT_FLASH;
    }
    // (a whole picture's one tile has had the wavelet step on the device: flash_pipeline.h)
    const bool ends_with_wavelet = flash && !bicubic && !hold_ && g.tiling != Tiling::Whole;
    bool wavelet = ends_with_wavelet;
    if (wavelet && partial) {
        // only where every tile the step reads is present
        const Rect reads = grown(r, kWaveletReach + (seams_.empty() ? 0 : kTextureReach));
        for (int i = 0; i < g.count(); ++i)
            if (const Rect c = common(g.output_rect(i), reads); c.w > 0 && c.h > 0 && !tile(i)) wavelet = false;
    }
    if (bicubic || (!hold_ && !hints_)) return blend_out(o, r, wavelet, cancel, {});

    std::vector<Rect> tiles(g.count());
    for (int i = 0; i < g.count(); ++i) tiles[i] = g.visible_rect(i);
    const auto there = [this](int i) { return tile(i) != nullptr; };
    std::shared_ptr<const ColorHold::Now> broad;
    if (hold_) {
        hold_->measure(tiles, there, [&](const Rect& part, const RowSink& sink) { blend_rows(part, true, false, cancel, sink, false); });
        broad = hold_->now();
    }
    std::shared_ptr<const HintHold::Now> even;
    if (hints_) {
        // What is measured stays, so not before the model is known: the next blend does it then.
        if (any_tile) hints_->measure(tiles, there, ends_with_wavelet ? kWaveletReach : 0, [&](const Rect& part, const RowSink& sink) {
            if (ends_with_wavelet) blend_wavelet(part, true, cancel, sink, false);
            else blend_rows(part, true, false, cancel, sink, false);
        });
        even = hints_->now(r, hold_.get(), broad);
    }
    blend_out(o, r, wavelet, cancel, [&](int y, float* rgb, const uint8_t* any) {
        std::vector<float> more(even ? 2 * static_cast<size_t>(r.w) : 0);
        const bool hinted = even && hints_->row(*even, y, r.x, r.w, more.data());
        if (hold_) return hold_->row(*broad, y, r.x, r.w, any, rgb, hinted ? more.data() : nullptr);
        for (int x = 0; hinted && x < r.w; ++x) {
            if (!any[x] || (more[2 * x] == 0 && more[2 * x + 1] == 0)) continue;
            float* const p = rgb + 3 * static_cast<size_t>(x);
            float l, a, b;
            lab_from_srgb(p[0], p[1], p[2], l, a, b);
            srgb_from_lab(l, a + more[2 * x], b + more[2 * x + 1], p);
        }
    });
}

void Job::blend_out(const srup_blend_options& o, const Rect& r, bool wavelet, CancelFlag cancel,
                    const std::function<void(int y, float* rgb, const uint8_t* any)>& alter) const {
    const RowSink out = [&](int y, const float* v, const uint8_t* any) {
        std::vector<float> altered;
        if (alter) {
            altered.assign(v, v + static_cast<size_t>(3) * r.w);
            alter(y, altered.data(), any);
            v = altered.data();
        }
        uint8_t* row = static_cast<uint8_t*>(o.pixels) + static_cast<size_t>(y - r.y) * o.stride;
        uint8_t* cov = o.coverage ? o.coverage + static_cast<size_t>(y - r.y) * o.coverage_stride : nullptr;
        for (int j = 0; j < r.w; ++j) {
            if (!any[j]) {
                if (cov) cov[j] = 0;
                continue;
            }
            put_pixel(o.format, row, j, v[3 * j], v[3 * j + 1], v[3 * j + 2]);
            if (cov) cov[j] = 1;
        }
    };
    if (wavelet) blend_wavelet(r, false, cancel, out);
    else blend_rows(r, o.mode == SRUP_BLEND_PARTIAL, o.layer == SRUP_LAYER_BICUBIC, cancel, out);
}

// An imported layer's pixels as they are: the blend and Flash's wavelet step were done where it was computed.
void Job::blend_layer(const Layer& l, const srup_blend_options& o, const Rect& r, CancelFlag cancel) const {
    parallel_for(r.h, [&](int y) {
        if (cancel_requested(cancel)) return;
        const uint16_t* s = l.pixels.get() + 3 * (static_cast<size_t>(r.y + y) * grid_.outW + r.x);
        uint8_t* row = static_cast<uint8_t*>(o.pixels) + static_cast<size_t>(y) * o.stride;
        for (int j = 0; j < r.w; ++j)
            put_pixel(o.format, row, j, fixed_value(s[3 * j], l.low_bits), fixed_value(s[3 * j + 1], l.low_bits),
                      fixed_value(s[3 * j + 2], l.low_bits));
        if (o.coverage) std::memset(o.coverage + static_cast<size_t>(y) * o.coverage_stride, 1, r.w);
    });
    check_cancel(cancel);
}

// Flash's final blend, and a partial one with every tile present: in bands of output rows, the blend of the band grown
// by the wavelet step's reach (31 px, less at the picture's edges), the whole-picture bicubic enlargement of the same
// rectangle, the wavelet step, and the band's own pixels given out. `partial`: there may be tiles missing, and what lies as near
// to them as that reach is of no use.
void Job::blend_wavelet(const Rect& r, bool partial, CancelFlag cancel, const RowSink& sink, bool texture) const {
    const Grid& g = grid_;
    constexpr int kBand = 512;
    const int x0 = std::max(0, r.x - kWaveletReach), x1 = std::min(g.outW, r.x + r.w + kWaveletReach);
    const int w = x1 - x0;
    std::vector<float> sr, ref;
    const std::vector<uint8_t> any(r.w, 1);
    for (int by = r.y; by < r.y + r.h; by += kBand) {
        check_cancel(cancel);
        const int by1 = std::min(r.y + r.h, by + kBand);
        const int y0 = std::max(0, by - kWaveletReach), y1 = std::min(g.outH, by1 + kWaveletReach);
        const int h = y1 - y0;
        const size_t plane = static_cast<size_t>(h) * w;
        sr.assign(3 * plane, 0.0f);
        ref.resize(3 * plane);
        blend_rows(Rect{x0, y0, w, h}, partial, false, cancel, [&](int y, const float* v, const uint8_t*) {
            const size_t off = static_cast<size_t>(y - y0) * w;
            for (int j = 0; j < w; ++j)
                for (int c = 0; c < 3; ++c) sr[c * plane + off + j] = v[3 * j + c];
        }, texture);
        check_cancel(cancel);
        bicubic_region(padded_.data() + static_cast<size_t>(g.padY) * g.Wp + g.padX, g.Hp, g.Wp, g.H, g.W, g.scale, x0, y0, w, h, ref.data());
        wavelet_correct(sr.data(), ref.data(), w, h);
        parallel_for(by1 - by, [&](int k) {
            const int y = by + k;
            const size_t off = static_cast<size_t>(y - y0) * w + (r.x - x0);
            std::vector<float> row(static_cast<size_t>(3) * r.w);
            for (int j = 0; j < r.w; ++j) row[3 * j] = sr[off + j], row[3 * j + 1] = sr[plane + off + j], row[3 * j + 2] = sr[2 * plane + off + j];
            sink(y, row.data(), any.data());
        });
    }
}

void Job::blend_seam(const Rect& r, const std::vector<int>& tiles, const std::vector<const uint16_t*>& stored, bool f16,
                     const std::vector<std::shared_ptr<const TileTones>>& tones, float* rgb) const {
    const Rect all{0, 0, grid_.outW, grid_.outH}, near_by = common(grown(r, kTextureReach), all);
    Planes sum(near_by);
    std::vector<float> wanted(static_cast<size_t>(r.w) * r.h), energy, light;
    for (const int idx : tiles) {
        const Rect part = common(support(idx), near_by);
        if (!stored[idx] || part.w == 0 || part.h == 0) continue;
        const Rect& t = grid_.output_rect(idx);
        const Profile &px = profiles_[weights_[idx].x], &py = profiles_[weights_[idx].y];
        const Rect whole = grid_.visible_rect(idx);
        Planes p(common(whole, near_by));
        const size_t n = grid_.pixels(idx);
        for (int c = 0; c < 3; ++c)
            for (int y = p.at.y; y < p.at.y + p.at.h; ++y) {
                const uint16_t* s = stored[idx] + c * n + static_cast<size_t>(y - t.y) * t.w + (p.at.x - t.x);
                float* d = p.row(c, y);
                for (int x = 0; x < p.at.w; ++x) d[x] = tile_value(s[x], f16);
            }
        if (!tones.empty()) {
            light.resize(p.at.w);
            for (int y = p.at.y; y < p.at.y + p.at.h; ++y) {
                tones[idx]->row(y - t.y, p.at.x - t.x, p.at.w, light.data());
                for (int c = 0; c < 3; ++c) {
                    float* d = p.row(c, y);
                    for (int x = 0; x < p.at.w; ++x) d[x] = std::clamp(d[x] + light[x], 0.0f, 1.0f);
                }
            }
        }
        for (int c = 0; c < 3; ++c)
            for (int y = part.y; y < part.y + part.h; ++y) {
                const float hy = py.w[y - t.y];
                const float *s = p.row(c, y) + (part.x - p.at.x), *hx = px.w.data() + (part.x - t.x);
                float* d = sum.row(c, y) + (part.x - near_by.x);
                for (int x = 0; x < part.w; ++x) {  // as blend_rows
                    const float wgt = hy * hx[x];
                    const float prod = s[x] * wgt;
                    d[x] = d[x] + prod;
                }
            }
        const Rect in = common(part, r);
        if (in.w == 0 || in.h == 0) continue;
        texture_energy(p, whole, in, energy);
        for (int y = 0; y < in.h; ++y) {
            const float hy = py.w[in.y + y - t.y];
            const float *e = energy.data() + static_cast<size_t>(y) * in.w, *hx = px.w.data() + (in.x - t.x);
            float* d = wanted.data() + static_cast<size_t>(in.y + y - r.y) * r.w + (in.x - r.x);
            for (int x = 0; x < in.w; ++x) {
                const float wgt = hy * hx[x];
                const float prod = e[x] * wgt;
                d[x] = d[x] + prod;
            }
        }
    }
    raise_texture(sum, all, r, wanted, rgb);
}

void Job::blend_rows(const Rect& r, bool partial, bool bicubic, CancelFlag cancel, const RowSink& sink, bool texture) const {
    const Grid& g = grid_;
    // Area's weights add up to 1 where every tile is there, and are 0 over much of an overlap; the grids' are divided by
    // their sum, and every tile takes part in it with whatever weight it has.
    const bool area = g.tiling == Tiling::Area;
    // the seams whose texture is raised, and the tiles that cover the region, by index, or what the seams read around it
    std::vector<Rect> seams;
    if (texture && !bicubic)
        for (const Rect& s : seams_)
            if (const Rect c = common(s, r); c.w > 0 && c.h > 0) seams.push_back(c);
    std::vector<int> covering;
    for (int i = 0; i < g.count(); ++i) {
        const Rect a = common(g.output_rect(i), r), b = seams.empty() ? Rect{} : common(support(i), grown(r, kTextureReach));
        if ((a.w > 0 && a.h > 0) || (b.w > 0 && b.h > 0)) covering.push_back(i);
    }

    // which of them are present; the final blend needs all
    std::vector<const uint16_t*> stored(g.count(), nullptr);
    {
        std::shared_lock lk(m_);
        for (const int i : covering) stored[i] = tiles_[i].get();
    }
    const bool f16 = tiles_f16();  // after the tiles: the job is bound before its first one is stored
    std::vector<std::shared_ptr<const TileTones>> even;  // empty: the tiles as they are
    if (!bicubic && evens_tones()) {
        std::vector<int> there;
        for (const int i : covering)
            if (stored[i]) there.push_back(i);
        even = tones(there);
    }
    auto present = [&](int idx) { return bicubic ? (!partial || stored[idx] != nullptr) : stored[idx] != nullptr; };
    if (!partial) {
        const auto missing = std::count_if(covering.begin(), covering.end(), [&](int i) { return !present(i); });
        if (missing)
            throw ApiError(SRUP_E_TILES_MISSING, std::to_string(missing) + " tile(s) covering the region are not computed");
    }

    // Bands of output rows over which the set of covering tiles does not change.
    std::vector<int> cuts{r.y, r.y + r.h};
    for (const int i : covering)
        for (int e : {g.output_rect(i).y, g.output_rect(i).y + g.output_rect(i).h})
            if (e > r.y && e < r.y + r.h) cuts.push_back(e);
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());

    // Near a tile that is not there the seams stay as they are: what is changed then has its final value.
    std::vector<Rect> unknown;
    if (!seams.empty())
        for (const int i : covering)
            if (!stored[i]) unknown.push_back(grown(support(i), kTextureReach));

    struct Raised {
        Rect at;
        std::vector<float> rgb;
    };
    std::map<std::pair<int, int>, std::vector<CubicTaps>> taps;  // of the bicubic tiles' sides, by input and output length
    if (bicubic)
        for (const int i : covering) {
            const Rect in = g.input_rect(i), &out = g.output_rect(i);
            for (const auto& side : {std::pair(in.w, out.w), std::pair(in.h, out.h)})
                if (taps[side].empty()) taps[side] = cubic_taps(side.first, side.second);
        }
    // One output row: the tiles of its band, then the pieces of the seams that lie in it.
    auto blend_row = [&](int y, const std::vector<int>& here, const std::vector<Raised>& raised) {
        const int w = r.w;
        std::vector<float> acc(3 * static_cast<size_t>(w), 0.0f), ws(w, 0.0f), first(3 * static_cast<size_t>(w));
        std::vector<uint8_t> any(w, 0), complete(w, 1);
        std::vector<float> bt(bicubic ? 3 * static_cast<size_t>(w) : 0);  // a bicubic tile's part of the row (planar)
        std::vector<float> light;
        for (const int idx : here) {
            const Rect& t = g.output_rect(idx);
            const Profile &px = profiles_[weights_[idx].x], &py = profiles_[weights_[idx].y];
            const int ty = y - t.y;
            const float hy = py.w[ty];
            int xa = std::max(r.x, t.x), xb = std::min(r.x + r.w, t.x + t.w);
            const bool there = present(idx);
            if (area && (!partial || !there)) {  // only where it weighs something
                if (hy == 0.0f) continue;
                xa = std::max(xa, t.x + px.lo), xb = std::min(xb, t.x + px.hi);
            }
            if (!there) {
                for (int x = xa; x < xb; ++x) complete[x - r.x] = 0;
                continue;
            }
            if (xb <= xa) continue;
            const size_t n = g.pixels(idx), row_off = static_cast<size_t>(ty) * t.w;
            const uint16_t* st = bicubic ? nullptr : stored[idx];
            if (bicubic) {
                const Rect in = g.input_rect(idx);
                bicubic_row(padded_.data() + static_cast<size_t>(in.y) * g.Wp + in.x, g.Hp, g.Wp, taps.at({in.w, t.w}).data() + (xa - t.x), taps.at({in.h, t.h})[ty], xb - xa, bt.data(), w);
            }
            if (!even.empty()) light.resize(std::max(0, xb - xa)), even[idx]->row(ty, xa - t.x, xb - xa, light.data());
            for (int x = xa; x < xb; ++x) {
                const int tx = x - t.x;
                const float hx = px.w[tx];
                const float wgt = hy * hx;
                const size_t e = row_off + tx;
                float v[3];
                for (int c = 0; c < 3; ++c) v[c] = bicubic ? bt[c * static_cast<size_t>(w) + x - xa] : tile_value(st[c * n + e], f16);
                if (!even.empty())
                    for (float& u : v) u = std::clamp(u + light[x - xa], 0.0f, 1.0f);
                const int j = x - r.x;
                if (!any[j]) {
                    any[j] = 1;
                    first[3 * j] = v[0], first[3 * j + 1] = v[1], first[3 * j + 2] = v[2];
                }
                for (int c = 0; c < 3; ++c) {
                    const float prod = v[c] * wgt;
                    acc[3 * j + c] = acc[3 * j + c] + prod;
                }
                ws[j] = ws[j] + wgt;
            }
        }
        // the blended row, in place of the sums (interleaved RGB; `any` marks the pixels a present tile covers)
        for (int j = 0; j < w; ++j) {
            if (!any[j]) continue;
            if (partial && ws[j] == 0.0f && !complete[j]) {
                // next to a missing neighbour, where a tile weighs nothing: the tile's own value
                for (int c = 0; c < 3; ++c) acc[3 * j + c] = first[3 * j + c];
            } else if (!area || !complete[j]) {
                // (the GPU blend and the reference divide by at least 1e-6, which darkens the pixels that weigh less)
                const float d = ws[j] > 0.0f ? ws[j] : 1e-6f;
                for (int c = 0; c < 3; ++c) acc[3 * j + c] = acc[3 * j + c] / d;
            }
        }
        for (const Raised& p : raised) {
            if (y < p.at.y || y >= p.at.y + p.at.h) continue;
            const float* v = p.rgb.data() + static_cast<size_t>(3) * (y - p.at.y) * p.at.w;
            if (unknown.empty()) {
                std::copy(v, v + static_cast<size_t>(3) * p.at.w, acc.data() + static_cast<size_t>(3) * (p.at.x - r.x));
                continue;
            }
            for (int x = p.at.x; x < p.at.x + p.at.w; ++x, v += 3)
                if (std::none_of(unknown.begin(), unknown.end(), [&](const Rect& u) { return x >= u.x && x < u.x + u.w && y >= u.y && y < u.y + u.h; }))
                    std::copy(v, v + 3, acc.data() + static_cast<size_t>(3) * (x - r.x));
        }
        sink(y, acc.data(), any.data());
    };

    std::vector<std::vector<int>> bands(cuts.size() - 1);  // the tiles of each
    for (size_t b = 0; b < bands.size(); ++b)
        for (const int i : covering)
            if (g.output_rect(i).y < cuts[b + 1] && g.output_rect(i).y + g.output_rect(i).h > cuts[b]) bands[b].push_back(i);

    // So many rows at a time, for the memory of the seams' pieces; one set of threads does those and then the rows.
    constexpr int kRows = 2048, kPiece = 160;
    for (int y0 = r.y; y0 < r.y + r.h; y0 += kRows) {
        const int y1 = std::min(r.y + r.h, y0 + kRows);
        std::vector<Raised> raised;
        for (const Rect& s : seams) {
            const Rect c = common(s, {r.x, y0, r.w, y1 - y0});
            for (int y = 0; y < c.h; y += kPiece)
                for (int x = 0; x < c.w; x += kPiece)
                    raised.push_back({{c.x + x, c.y + y, std::min(kPiece, c.w - x), std::min(kPiece, c.h - y)}, {}});
        }
        const int nt = thread_count(y1 - y0);
        std::atomic<size_t> next{0};
        parallel_team(nt, [&](int k, auto& sync) {
            for (size_t i; (i = next.fetch_add(1)) < raised.size() && !cancel_requested(cancel);) {
                raised[i].rgb.resize(static_cast<size_t>(3) * raised[i].at.w * raised[i].at.h);
                blend_seam(raised[i].at, covering, stored, f16, even, raised[i].rgb.data());
            }
            if (!sync()) return;
            size_t b = 0;
            for (int y = y0 + k; y < y1 && !cancel_requested(cancel); y += nt) {
                while (y >= cuts[b + 1]) ++b;
                blend_row(y, bands[b], raised);
            }
        });
        check_cancel(cancel);
    }
}

}  // namespace srup
