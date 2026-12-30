#include "upscaler.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <thread>

#include "dit_kernels.h"
#include "parallel.h"
#include "tiling.h"
#include "upscale_kernels.h"

// The bicubic weights and sums must round exactly like PyTorch's CPU kernel: no fused multiply-add.
#pragma fp_contract(off)

namespace srup {

namespace {

constexpr int kTile = 1024;  // output tile edge (128 x 128 latent)

float cubic1(float x, float A) { return ((A + 2) * x - (A + 3)) * x * x + 1; }
float cubic2(float x, float A) { return ((A * x - 5 * A) * x + 8 * A) * x - 4 * A; }

// o = clamp(a w[0] + b w[1] + c w[2] + d w[3], 0, 1), added in this order and written out so that it vectorizes
void add_rows(const float* __restrict a, const float* __restrict b, const float* __restrict c, const float* __restrict d, const float* w, int n,
              float* __restrict o) {
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (int x = 0; x < n; ++x) {
        const float v = a[x] * w0 + b[x] * w1 + c[x] * w2 + d[x] * w3;
        const float low = v < 0.0f ? 0.0f : v;
        o[x] = 1.0f < low ? 1.0f : low;
    }
}

}  // namespace

// PyTorch HelperInterpCubic::compute_indices_weights (align_corners = false, no explicit scale)
std::vector<CubicTaps> cubic_taps(int in, int out) {
    std::vector<CubicTaps> taps(out);
    const float scale = static_cast<float>(in) / static_cast<float>(out);
    const float A = -0.75f;
    for (int i = 0; i < out; ++i) {
        const float real = scale * (static_cast<float>(i) + 0.5f) - 0.5f;
        const int64_t ii = std::min<int64_t>(static_cast<int64_t>(std::floor(real)), in - 1);
        const float t = std::min(std::max(real - static_cast<float>(ii), 0.0f), 1.0f);
        CubicTaps& c = taps[i];
        const float x1 = t;
        c.w[0] = cubic2(x1 + 1.0f, A);
        c.w[1] = cubic1(x1, A);
        const float x2 = 1.0f - t;
        c.w[2] = cubic1(x2, A);
        c.w[3] = cubic2(x2 + 1.0f, A);
        for (int j = 0; j < 4; ++j)
            c.idx[j] = static_cast<int>(std::max<int64_t>(std::min<int64_t>(ii - 1 + j, in - 1), 0));
    }
    return taps;
}

namespace {

// fn(first, last): each thread a block of rows, which lie one below the other
template <typename F>
void parallel_rows(int rows, F&& fn) {
    const int nt = std::max(1, std::min({static_cast<int>(std::thread::hardware_concurrency()), 16, rows}));
    const auto from = [&](int k) { return static_cast<int>(static_cast<int64_t>(rows) * k / nt); };
    parallel_strided(nt, nt, [&](int k) { fn(from(k), from(k + 1)); });  // an exception in a worker is rethrown here
}

}  // namespace

std::vector<int> tile_positions(int length, int tile, int stride) {
    if (length <= tile) return {0};
    std::vector<int> p;
    for (int v = 0; v < length - tile; v += stride) p.push_back(v);
    if (p.back() + tile < length) p.push_back(length - tile);
    return p;
}

std::vector<float> pad_to_min_tile(const std::vector<float>& img, int H, int W, int tile, int& Hp, int& Wp) {
    Hp = std::max(H, tile);
    Wp = std::max(W, tile);
    if (Hp == H && Wp == W) return img;
    std::vector<float> out(static_cast<size_t>(3) * Hp * Wp);
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < Hp; ++y)
            for (int x = 0; x < Wp; ++x)
                out[(static_cast<size_t>(c) * Hp + y) * Wp + x] =
                    img[(static_cast<size_t>(c) * H + std::min(y, H - 1)) * W + std::min(x, W - 1)];
    return out;
}

std::vector<float> pad_to_min_tile(std::vector<float>&& img, int H, int W, int tile, int& Hp, int& Wp) {
    Hp = std::max(H, tile);
    Wp = std::max(W, tile);
    if (Hp == H && Wp == W) return std::move(img);  // nothing to pad: no second copy of the picture
    return pad_to_min_tile(static_cast<const std::vector<float>&>(img), H, W, tile, Hp, Wp);
}

std::vector<float> pad_replicate(std::vector<float>&& img, int H, int W, int Hp, int Wp) {
    if (Hp == H && Wp == W) return std::move(img);
    std::vector<float> out(static_cast<size_t>(3) * Hp * Wp);
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < Hp; ++y)
            for (int x = 0; x < Wp; ++x)
                out[(static_cast<size_t>(c) * Hp + y) * Wp + x] =
                    img[(static_cast<size_t>(c) * H + std::min(y, H - 1)) * W + std::min(x, W - 1)];
    return out;
}

std::vector<int> pad_places(int before, int length, int total, int reach) {
    std::vector<int> v(static_cast<size_t>(total));
    for (int i = 0; i < total; ++i) {
        int k = std::clamp(i - before, -reach, length - 1 + reach) % (2 * length);
        if (k < 0) k += 2 * length;
        v[static_cast<size_t>(i)] = k < length ? k : 2 * length - 1 - k;
    }
    return v;
}

BicubicRows::BicubicRows(const float* img, int Hp, int Wp, const CubicTaps* taps_x, int n)
    : img_(img), plane_(static_cast<size_t>(Hp) * Wp), Wp_(Wp), taps_x_(taps_x), n_(n), lines_(static_cast<size_t>(12) * n) {}

void BicubicRows::row(const CubicTaps& ty, float* dst, size_t stride) {
    const size_t n = static_cast<size_t>(n_);
    int slot[4];
    for (int i = 0; i < 4; ++i) {
        const int* const has = std::find(kept_, kept_ + 4, ty.idx[i]);
        slot[i] = static_cast<int>(has - kept_);
        if (slot[i] < 4) continue;
        // in place of one that this row does not read
        slot[i] = static_cast<int>(std::find_if(kept_, kept_ + 4, [&](int r) { return std::find(ty.idx, ty.idx + 4, r) == ty.idx + 4; }) - kept_);
        kept_[slot[i]] = ty.idx[i];
        for (int c = 0; c < 3; ++c) {
            const float* const row = img_ + c * plane_ + static_cast<size_t>(ty.idx[i]) * Wp_;
            float* const line = lines_.data() + (static_cast<size_t>(3) * slot[i] + c) * n;
            for (int x = 0; x < n_; ++x) {
                const CubicTaps& tx = taps_x_[x];
                float s = row[tx.idx[0]] * tx.w[0];
                s += row[tx.idx[1]] * tx.w[1];
                s += row[tx.idx[2]] * tx.w[2];
                s += row[tx.idx[3]] * tx.w[3];
                line[x] = s;
            }
        }
    }
    for (int c = 0; c < 3; ++c) {
        const float* line[4];
        for (int i = 0; i < 4; ++i) line[i] = lines_.data() + (static_cast<size_t>(3) * slot[i] + c) * n;
        add_rows(line[0], line[1], line[2], line[3], ty.w, n_, dst + c * stride);
    }
}

void bicubic_tile(const float* img, int Hp, int Wp, int top, int left, int lq_w, int lq_h, int out_w, int out_h,
                  float* dst) {
    auto clamp01 = [](float v) { return std::min(std::max(v, 0.0f), 1.0f); };
    if (out_w == lq_w && out_h == lq_h) {
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < lq_h; ++y)
                for (int x = 0; x < lq_w; ++x)
                    dst[(static_cast<size_t>(c) * out_h + y) * out_w + x] =
                        clamp01(img[(static_cast<size_t>(c) * Hp + top + y) * Wp + left + x]);
        return;
    }
    const std::vector<CubicTaps> taps_y = cubic_taps(lq_h, out_h);
    const std::vector<CubicTaps> taps_x = out_w == out_h && lq_w == lq_h ? taps_y : cubic_taps(lq_w, out_w);
    parallel_rows(out_h, [&](int y0, int y1) {
        BicubicRows rows(img + static_cast<size_t>(top) * Wp + left, Hp, Wp, taps_x.data(), out_w);
        for (int y = y0; y < y1; ++y) rows.row(taps_y[y], dst + static_cast<size_t>(y) * out_w, static_cast<size_t>(out_h) * out_w);
    });
}

void bicubic_region(const float* img, int Hp, int Wp, int H, int W, int scale, int x0, int y0, int w, int h,
                    float* dst) {
    auto clamp01 = [](float v) { return std::min(std::max(v, 0.0f), 1.0f); };
    if (scale == 1) {
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x)
                    dst[(static_cast<size_t>(c) * h + y) * w + x] =
                        clamp01(img[(static_cast<size_t>(c) * Hp + y0 + y) * Wp + x0 + x]);
        return;
    }
    // the taps of the whole enlargement (indices within the W x H picture), used for the rectangle's rows and columns
    const std::vector<CubicTaps> all_y = cubic_taps(H, H * scale);
    const std::vector<CubicTaps> all_x = cubic_taps(W, W * scale);
    parallel_rows(h, [&](int first, int last) {
        BicubicRows rows(img, Hp, Wp, all_x.data() + x0, w);
        for (int y = first; y < last; ++y) rows.row(all_y[y0 + y], dst + static_cast<size_t>(y) * w, static_cast<size_t>(h) * w);
    });
}

Upscaler::Upscaler(const std::filesystem::path& transformer, const std::filesystem::path& vae, Int8Path int8,
                   VaePrecision vae_precision) {
    open(transformer, vae, int8, vae_precision);
}

void Upscaler::open(const std::filesystem::path& transformer, const std::filesystem::path& vae, Int8Path int8,
                    VaePrecision vae_precision) {
    if (!transformer.empty()) {
        tr_ = std::make_unique<Transformer>();
        tr_->open(transformer, int8);
    }
    if (!vae.empty()) {
        vae_ = std::make_unique<Vae>();
        vae_->open(vae, vae_precision);
    }
    // The VAE and the transformer run one after the other on each tile and never at the same time (each call leases
    // the arena; see SharedArena), so they share one scratch arena, sized by the larger of the two.
    if (tr_ && vae_) {
        arena_ = std::make_shared<SharedArena>();
        tr_->set_arena(arena_);
        vae_->set_arena(arena_);
    }
}

void Upscaler::set_separate_vae_arena(bool on) {
    if (!arena_ || on == static_cast<bool>(vae_arena_)) return;
    if (on) {
        vae_arena_ = std::make_shared<SharedArena>();
        vae_->set_arena(vae_arena_);
        arena_->free();  // sized by the VAE's lease until now: the transformer's own lease sizes it again
    } else {
        vae_->set_arena(arena_);
        vae_arena_.reset();
    }
}

float Upscaler::resolve_timestep(const UpscaleOptions& o) const {
    if (o.t > 0.0f) return o.t;
    const auto& ts = creativity_timesteps(o.scale);
    SRUP_REQUIRE(o.creativity >= 0 && o.creativity < static_cast<int>(ts.size()), "creativity must be 0..8");
    return ts[o.creativity];
}

std::vector<float> Upscaler::run(const std::vector<float>& img, int H, int W, const UpscaleOptions& o,
                                 StageTimes* times) {
    SRUP_REQUIRE(o.scale == 1 || o.scale == 2 || o.scale == 4, "scale must be 1, 2 or 4");
    SRUP_REQUIRE(o.overlap > 0.0 && o.overlap < 1.0, "overlap must lie in (0, 1)");
    StageTimes st;
    Stopwatch total;
    st.mem_resident = mem_stats().current;
    reset_peak();
    float t = 0.f;
    if (!o.identity) {
        SRUP_REQUIRE(tr_ && vae_, "upscale needs a transformer and a VAE");
        const auto& sc = tr_->info().scales;
        if (std::find(sc.begin(), sc.end(), o.scale) == sc.end())
            throw std::runtime_error("this transformer file does not support x" + std::to_string(o.scale));
        t = resolve_timestep(o);
        tr_->timestep_index(t);  // throws if not baked
    }
    const int lq = kTile / o.scale;
    // the same checks as the grid of a job (tile count, a stride that leaves the tiles overlapping); throws
    // std::invalid_argument
    const int stride = make_grid(W, H, o.scale, o.overlap, Tiling::Grid1024).stride;
    int Hp = 0, Wp = 0;
    const std::vector<float> padded = pad_to_min_tile(img, H, W, lq, Hp, Wp);
    const std::vector<int> tops = tile_positions(Hp, lq, stride), lefts = tile_positions(Wp, lq, stride);
    const int outH = Hp * o.scale, outW = Wp * o.scale;

    const size_t plane = static_cast<size_t>(outH) * outW;
    DeviceBuffer acc(3 * plane * 4), wts(plane * 4);
    SRUP_CUDA(cudaMemset(acc.get(), 0, acc.bytes()));
    SRUP_CUDA(cudaMemset(wts.get(), 0, wts.bytes()));
    const size_t tile_n = static_cast<size_t>(3) * kTile * kTile;
    const size_t lat_n = static_cast<size_t>(16) * (kTile / 8) * (kTile / 8);
    DeviceBuffer d_tile(tile_n * 4), d_out(tile_n * 4), d_mode(lat_n * 2), d_lq(lat_n * 4), d_pred(lat_n * 4),
        d_corr(lat_n * 4);
    std::vector<float> h_tile(tile_n);
    cudaStream_t s = nullptr;
    st.mem_blend = acc.bytes() + wts.bytes();
    st.mem_tile_io = d_tile.bytes() + d_out.bytes() + d_mode.bytes() + d_lq.bytes() + d_pred.bytes() + d_corr.bytes();

    for (size_t r = 0; r < tops.size(); ++r)
        for (size_t c = 0; c < lefts.size(); ++c) {
            Stopwatch sw;
            bicubic_tile(padded.data(), Hp, Wp, tops[r], lefts[c], lq, kTile, h_tile.data());
            SRUP_CUDA(cudaMemcpyAsync(d_tile.get(), h_tile.data(), tile_n * 4, cudaMemcpyHostToDevice, s));
            st.bicubic += sw.seconds();
            const float* result = d_tile.as<float>();
            if (!o.identity) {
                SRUP_CUDA(cudaStreamSynchronize(s));
                sw = Stopwatch();
                vae_->encode(d_tile.as<float>(), kTile, kTile, d_mode.as<bf16>(), d_lq.as<float>(), s);
                SRUP_CUDA(cudaStreamSynchronize(s));
                st.encode += sw.seconds();
                sw = Stopwatch();
                tr_->predict(d_lq.as<float>(), t, d_pred.as<float>(), s);
                dit_correct(d_lq.as<float>(), d_pred.as<float>(), t, d_corr.as<float>(), lat_n, s);
                SRUP_CUDA(cudaStreamSynchronize(s));
                st.predict += sw.seconds();
                sw = Stopwatch();
                vae_->decode(d_corr.as<float>(), kTile / 8, kTile / 8, d_out.as<float>(), s);
                SRUP_CUDA(cudaStreamSynchronize(s));
                st.decode += sw.seconds();
                result = d_out.as<float>();
            }
            sw = Stopwatch();
            blend_tile(acc.as<float>(), wts.as<float>(), outH, outW, result, kTile, tops[r] * o.scale,
                       lefts[c] * o.scale, r == 0, r + 1 == tops.size(), c == 0, c + 1 == lefts.size(), s);
            SRUP_CUDA(cudaStreamSynchronize(s));
            st.blend += sw.seconds();
            ++st.tiles;
        }
    const int H2 = H * o.scale, W2 = W * o.scale;
    DeviceBuffer d_final(static_cast<size_t>(3) * H2 * W2 * 4);
    st.mem_blend += d_final.bytes();
    blend_finalize(acc.as<float>(), wts.as<float>(), outH, outW, d_final.as<float>(), H2, W2, s);
    std::vector<float> out = download_f32(d_final.as<float>(), static_cast<size_t>(3) * H2 * W2);
    st.total = total.seconds();
    st.mem_peak = mem_stats().peak;
    if (times) *times = st;
    return out;
}

}  // namespace srup
