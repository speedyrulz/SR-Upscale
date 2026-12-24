#include "job.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <thread>

#include "api_internal.h"
#include "parallel.h"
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

// hann(i, T, first_half_one, second_half_one) of the blend kernel, from a table of hann(i, T)
inline float window(const std::vector<float>& t, int i, bool first_one, bool second_one) {
    const int T = static_cast<int>(t.size());
    if (i < T / 2 && first_one) return 1.0f;
    if (i >= T / 2 && second_one) return 1.0f;
    return t[i];
}

// the pipeline's pixel value of a stored tile element: (clamp(v) + 1) * 0.5 in float32 (v already clamped), v held in
// BF16 or (the FP16 VAE) in FP16
inline float tile_value(uint16_t b, bool f16) {
    const float v = f16 ? f16_to_f32(b) : bits_to_float(static_cast<uint32_t>(b) << 16);
    return (v + 1.0f) * 0.5f;
}

template <typename F>
void parallel_for(int n, F&& fn) {
    const int nt = std::max(1, std::min<int>({static_cast<int>(std::thread::hardware_concurrency()), 16, n}));
    parallel_strided(n, nt, fn);  // an exception in a worker is rethrown here, not std::terminate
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

Job::Job(const uint8_t* rgb, int W, int H, const srup_job_settings& s) : set_(s) {
    grid_ = make_grid(W, H, s.scale, s.overlap,
                      s.tiling == SRUP_TILING_GRID1024 ? Tiling::Grid1024
                      : s.tiling == SRUP_TILING_WHOLE  ? Tiling::Whole
                                                       : Tiling::Fitted);
    win_x_ = window_values(grid_.tile_w);
    win_y_ = grid_.tile_h == grid_.tile_w ? win_x_ : window_values(grid_.tile_h);
    // planar float32 v / 255 (as the reference's NumPy conversion), replicate-padded to at least one tile
    std::vector<float> planar(static_cast<size_t>(3) * W * H);
    const size_t n = static_cast<size_t>(W) * H;
    for (size_t i = 0; i < n; ++i)
        for (int c = 0; c < 3; ++c) planar[c * n + i] = static_cast<float>(rgb[i * 3 + c]) / 255.0f;
    padded_ = pad_replicate(std::move(planar), H, W, grid_.Hp, grid_.Wp);
    tiles_.resize(grid_.count());
}

bool Job::has(int i) const {
    std::shared_lock lk(m_);
    return i >= 0 && i < static_cast<int>(tiles_.size()) && (layer_ || tiles_[i]);
}

const uint16_t* Job::tile(int i) const {
    std::shared_lock lk(m_);
    return i >= 0 && i < static_cast<int>(tiles_.size()) ? tiles_[i].get() : nullptr;
}

void Job::store(int i, std::unique_ptr<uint16_t[]> t) {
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

bool Job::tiles_f16() const {
    std::lock_guard lk(binding_mutex);
    return binding.bound && binding.vae_precision == SRUP_VAE_FP16;
}

void Job::tile_pixels(int i, srup_pixel_format fmt, void* dst, size_t stride) const {
    if (i < 0 || i >= grid_.count()) throw ApiError(SRUP_E_INVALID_ARGUMENT, "tile index out of range");
    const size_t px = format_bytes(fmt);
    const int tw = grid_.tile_w, th = grid_.tile_h;
    if (!dst || stride < px * tw) throw ApiError(SRUP_E_INVALID_ARGUMENT, "destination or stride too small");
    if (layer()) throw ApiError(SRUP_E_TILES_MISSING, "the result was imported whole: there are no single tiles");
    const uint16_t* t = tile(i);
    if (!t) throw ApiError(SRUP_E_TILES_MISSING, "tile " + std::to_string(i) + " is not computed");
    const size_t n = grid_.tile_pixels();
    const bool f16 = tiles_f16();
    parallel_for(th, [&](int y) {
        uint8_t* row = static_cast<uint8_t*>(dst) + static_cast<size_t>(y) * stride;
        for (int x = 0; x < tw; ++x) {
            const size_t o = static_cast<size_t>(y) * tw + x;
            put_pixel(fmt, row, x, tile_value(t[o], f16), tile_value(t[n + o], f16), tile_value(t[2 * n + o], f16));
        }
    });
}

void Job::blend(const srup_blend_options& o, CancelFlag cancel) const {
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
    const bool partial = o.mode == SRUP_BLEND_PARTIAL && !imported;  // with an imported layer every tile is there
    bool flash = false;
    {
        std::lock_guard lk(binding_mutex);
        flash = binding.bound && binding.transformer.variant == SRUP_VARIANT_FLASH;
    }
    // (a whole picture's one tile has had the wavelet step on the device: flash_pipeline.h)
    if (flash && !bicubic && g.tiling != Tiling::Whole) {
        // partial: only where every tile the step reads is present
        bool complete = true;
        for (int i = 0; partial && i < g.count(); ++i) {
            const int x = g.lefts[i % g.cols()] * g.scale, y = g.tops[i / g.cols()] * g.scale;
            if (x < r.x + r.w + kWaveletReach && x + g.tile_w > r.x - kWaveletReach && y < r.y + r.h + kWaveletReach &&
                y + g.tile_h > r.y - kWaveletReach && !tile(i))
                complete = false;
        }
        if (complete) {
            blend_wavelet(o, r, cancel);
            return;
        }
    }
    blend_rows(r, partial, bicubic, cancel, [&](int y, const float* v, const uint8_t* any) {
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
    });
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
// rectangle, the wavelet step, and the band's own pixels written. Float until put_pixel.
void Job::blend_wavelet(const srup_blend_options& o, const Rect& r, CancelFlag cancel) const {
    const Grid& g = grid_;
    constexpr int kBand = 512;
    const int x0 = std::max(0, r.x - kWaveletReach), x1 = std::min(g.outW, r.x + r.w + kWaveletReach);
    const int w = x1 - x0;
    std::vector<float> sr, ref;
    for (int by = r.y; by < r.y + r.h; by += kBand) {
        check_cancel(cancel);
        const int by1 = std::min(r.y + r.h, by + kBand);
        const int y0 = std::max(0, by - kWaveletReach), y1 = std::min(g.outH, by1 + kWaveletReach);
        const int h = y1 - y0;
        const size_t plane = static_cast<size_t>(h) * w;
        sr.assign(3 * plane, 0.0f);
        ref.resize(3 * plane);
        blend_rows(Rect{x0, y0, w, h}, false, false, cancel, [&](int y, const float* v, const uint8_t*) {
            const size_t off = static_cast<size_t>(y - y0) * w;
            for (int j = 0; j < w; ++j)
                for (int c = 0; c < 3; ++c) sr[c * plane + off + j] = v[3 * j + c];
        });
        check_cancel(cancel);
        bicubic_region(padded_.data(), g.Hp, g.Wp, g.H, g.W, g.scale, x0, y0, w, h, ref.data());
        wavelet_correct(sr.data(), ref.data(), w, h);
        parallel_for(by1 - by, [&](int k) {
            const int y = by + k;
            uint8_t* row = static_cast<uint8_t*>(o.pixels) + static_cast<size_t>(y - r.y) * o.stride;
            uint8_t* cov = o.coverage ? o.coverage + static_cast<size_t>(y - r.y) * o.coverage_stride : nullptr;
            const size_t off = static_cast<size_t>(y - y0) * w + (r.x - x0);
            for (int j = 0; j < r.w; ++j) {
                put_pixel(o.format, row, j, sr[off + j], sr[plane + off + j], sr[2 * plane + off + j]);
                if (cov) cov[j] = 1;
            }
        });
    }
}

void Job::blend_rows(const Rect& r, bool partial, bool bicubic, CancelFlag cancel, const RowSink& sink) const {
    const Grid& g = grid_;
    const int TW = g.tile_w, TH = g.tile_h;
    // tiles covering the region along each axis (output coordinates)
    auto covering = [](const std::vector<int>& pos, int scale, int T, int a, int b) {
        std::vector<int> v;
        for (int i = 0; i < static_cast<int>(pos.size()); ++i)
            if (pos[i] * scale < b && pos[i] * scale + T > a) v.push_back(i);
        return v;
    };
    const std::vector<int> rows = covering(g.tops, g.scale, TH, r.y, r.y + r.h);
    const std::vector<int> cols = covering(g.lefts, g.scale, TW, r.x, r.x + r.w);

    // which covering tiles are present; the final blend needs all of them
    const bool f16 = tiles_f16();
    std::vector<const uint16_t*> stored(g.count(), nullptr);
    {
        std::shared_lock lk(m_);
        for (int ri : rows)
            for (int ci : cols) stored[ri * g.cols() + ci] = tiles_[ri * g.cols() + ci].get();
    }
    auto present = [&](int idx) { return bicubic ? (!partial || stored[idx] != nullptr) : stored[idx] != nullptr; };
    if (!partial) {
        int missing = 0;
        for (int ri : rows)
            for (int ci : cols)
                if (!present(ri * g.cols() + ci)) ++missing;
        if (missing)
            throw ApiError(SRUP_E_TILES_MISSING, std::to_string(missing) + " tile(s) covering the region are not computed");
    }

    // Bands of output rows over which the set of covering tile rows does not change; bicubic tiles are computed for
    // one band's tile rows at a time.
    std::vector<int> cuts{r.y, r.y + r.h};
    for (int ri : rows)
        for (int e : {g.tops[ri] * g.scale, g.tops[ri] * g.scale + TH})
            if (e > r.y && e < r.y + r.h) cuts.push_back(e);
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());

    std::map<int, std::vector<float>> bic;  // bicubic tiles of the current band (planar float32 [3, TH, TW])
    const size_t n = g.tile_pixels();
    for (size_t b = 0; b + 1 < cuts.size(); ++b) {
        check_cancel(cancel);
        const int y0 = cuts[b], y1 = cuts[b + 1];
        std::vector<int> brows;
        for (int ri : rows)
            if (g.tops[ri] * g.scale < y1 && g.tops[ri] * g.scale + TH > y0) brows.push_back(ri);
        if (bicubic) {
            std::map<int, std::vector<float>> next;
            for (int ri : brows)
                for (int ci : cols) {
                    const int idx = ri * g.cols() + ci;
                    if (!present(idx)) continue;
                    auto it = bic.find(idx);
                    if (it != bic.end()) {
                        next[idx] = std::move(it->second);
                        continue;
                    }
                    std::vector<float> t(3 * n);
                    bicubic_tile(padded_.data(), g.Hp, g.Wp, g.tops[ri], g.lefts[ci], g.lq_w, g.lq_h, TW, TH, t.data());
                    next[idx] = std::move(t);
                    check_cancel(cancel);
                }
            bic = std::move(next);
        }
        parallel_for(y1 - y0, [&](int k) {
            if (cancel_requested(cancel)) return;
            const int y = y0 + k;
            const int w = r.w;
            std::vector<float> acc(3 * static_cast<size_t>(w), 0.0f), ws(w, 0.0f), first(3 * static_cast<size_t>(w));
            std::vector<uint8_t> any(w, 0), complete(w, 1);
            for (int ri : brows) {
                const int ty = y - g.tops[ri] * g.scale;
                const float hy = window(win_y_, ty, ri == 0, ri + 1 == g.rows());
                for (int ci : cols) {
                    const int idx = ri * g.cols() + ci;
                    const int left = g.lefts[ci] * g.scale;
                    const int xa = std::max(r.x, left), xb = std::min(r.x + r.w, left + TW);
                    if (!present(idx)) {
                        for (int x = xa; x < xb; ++x) complete[x - r.x] = 0;
                        continue;
                    }
                    const size_t row_off = static_cast<size_t>(ty) * TW;
                    const uint16_t* st = bicubic ? nullptr : stored[idx];
                    const float* bt = bicubic ? bic.find(idx)->second.data() : nullptr;
                    for (int x = xa; x < xb; ++x) {
                        const int tx = x - left;
                        const float hx = window(win_x_, tx, ci == 0, ci + 1 == g.cols());
                        const float wgt = hy * hx;
                        const size_t e = row_off + tx;
                        float v[3];
                        for (int c = 0; c < 3; ++c) v[c] = bicubic ? bt[c * n + e] : tile_value(st[c * n + e], f16);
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
            }
            // the blended row, in place of the sums (interleaved RGB; `any` marks the pixels a present tile covers)
            for (int j = 0; j < w; ++j) {
                if (!any[j]) continue;
                if (partial && ws[j] == 0.0f && !complete[j]) {
                    // a tile's first row or column next to a missing neighbour: the tile's own value
                    for (int c = 0; c < 3; ++c) acc[3 * j + c] = first[3 * j + c];
                } else {
                    // (the GPU blend and the reference divide by at least 1e-6, which darkens the pixels that weigh less)
                    const float d = ws[j] > 0.0f ? ws[j] : 1e-6f;
                    for (int c = 0; c < 3; ++c) acc[3 * j + c] = acc[3 * j + c] / d;
                }
            }
            sink(y, acc.data(), any.data());
        });
        check_cancel(cancel);
    }
}

}  // namespace srup
