// The tiled one-step upscaling pipeline: tiling, bicubic upsampling, encode, predict, decode, blending.
#pragma once

#include <filesystem>
#include <memory>
#include <vector>

#include "dit.h"
#include "vae.h"

namespace srup {

struct UpscaleOptions {
    int scale = 4;
    int creativity = 4;
    float t = -1.0f;  // explicit timestep; < 0: from the creativity preset
    double overlap = 0.10;  // in (0, 1)
    bool identity = false;  // test switch: skip encode/predict/decode (a tile's output is its bicubic input)
};

struct StageTimes {
    double bicubic = 0, encode = 0, predict = 0, decode = 0, blend = 0, total = 0;
    int tiles = 0;
    // device memory, bytes: what was resident when the run started (weights and their small tables), the blend
    // accumulators and the final image, the per-tile input/output buffers, and the run's peak; the rest of the
    // peak is activation slots and scratch (transformer, VAE, GEMM workspace)
    size_t mem_resident = 0, mem_blend = 0, mem_tile_io = 0, mem_peak = 0;
};

// Reference tiling helpers (CPU).
std::vector<int> tile_positions(int length, int tile, int stride);
// Replicate-pads planar [3, H, W] on the bottom/right to at least `tile` in each dimension.
std::vector<float> pad_to_min_tile(const std::vector<float>& img, int H, int W, int tile, int& Hp, int& Wp);
// The same, taking the picture over: when no padding is needed it is moved into the result, not copied.
std::vector<float> pad_to_min_tile(std::vector<float>&& img, int H, int W, int tile, int& Hp, int& Wp);
// Replicate-pads planar [3, H, W] on the bottom/right to Hp x Wp (each at least H, W); moves when no padding is needed.
std::vector<float> pad_replicate(std::vector<float>&& img, int H, int W, int Hp, int Wp);
// The same on both sides, of a row or column of `length` pixels that starts at `before` of `total`: which pixel each place
// gets. For the first `reach` pixels past an edge it is mirrored: 2 1 0 | 0 1 2; from there on the last of them is
// repeated. A row repeated from the edge on has no texture, and the model
// makes a smooth border of it; a small picture mirrored over most of a tile gets a web of fine lines (Kandinsky 4B).
std::vector<int> pad_places(int before, int length, int total, int reach);
// Bicubic (PyTorch CPU upsample_bicubic2d, A = -0.75, align_corners = false) of the lq_w x lq_h crop at (top, left)
// of planar [3, Hp, Wp] to out_w x out_h (planar [3, out_h, out_w]), then clamped to [0, 1]. An output the size of
// the crop copies it.
void bicubic_tile(const float* img, int Hp, int Wp, int top, int left, int lq_w, int lq_h, int out_w, int out_h,
                  float* dst);
// The rectangle (x0, y0, w, h) of the whole picture's bicubic enlargement by `scale`, clamped to [0, 1]: the
// W x H picture at the top left of planar [3, Hp, Wp], enlarged to W * scale x H * scale as the reference's
// F.interpolate(scale_factor=scale) does (taps clamped to the picture, not to the padding). dst: planar [3, h, w].
// Scale 1 copies.
void bicubic_region(const float* img, int Hp, int Wp, int H, int W, int scale, int x0, int y0, int w, int h,
                    float* dst);
// The square form: lq x lq to out x out.
inline void bicubic_tile(const float* img, int Hp, int Wp, int top, int left, int lq, int out, float* dst) {
    bicubic_tile(img, Hp, Wp, top, left, lq, lq, out, out, dst);
}

// One output sample of a bicubic enlargement from `in` to `out` samples: four input samples and their weights, as
// PyTorch's CPU upsample_bicubic2d (A = -0.75, align_corners = false).
struct CubicTaps {
    int idx[4];
    float w[4];
};
std::vector<CubicTaps> cubic_taps(int in, int out);
// Rows of bicubic_tile, n pixels of each: img at the crop's corner, taps_x from the first pixel on (it must outlive this). What a
// row of the input gives along x is kept while the next rows still need it, so go down the picture; for one thread.
class BicubicRows {
public:
    BicubicRows(const float* img, int Hp, int Wp, const CubicTaps* taps_x, int n);
    // The row with these taps (of cubic_taps of the crop's height). dst: planar [3, n], the planes `stride` apart.
    void row(const CubicTaps& taps_y, float* dst, size_t stride);

private:
    const float* img_;
    size_t plane_;
    int Wp_;
    const CubicTaps* taps_x_;
    int n_;
    int kept_[4] = {-1, -1, -1, -1};  // the rows of the input that lines_ holds
    std::vector<float> lines_;        // [4, 3, n]
};

class Upscaler {
public:
    // transformer / vae may be empty paths only for identity runs.
    Upscaler(const std::filesystem::path& transformer, const std::filesystem::path& vae,
             Int8Path int8 = Int8Path::Fused, VaePrecision vae_precision = VaePrecision::Fp16);
    // Two-phase form, as Transformer: if open() throws, the parts loaded so far stay for the caller to release.
    Upscaler() = default;
    void open(const std::filesystem::path& transformer, const std::filesystem::path& vae,
              Int8Path int8 = Int8Path::Fused, VaePrecision vae_precision = VaePrecision::Fp16);
    Transformer* transformer() { return tr_.get(); }
    Vae* vae() { return vae_.get(); }
    // The tile pipeline runs the VAE beside the transformer: the VAE then has a scratch arena of its own (on) instead
    // of sharing the transformer's (off, as opened; frees the VAE's own arena). Not while either one runs.
    void set_separate_vae_arena(bool on);
    // Gives another VAE the transformer's arena (a colour run's official VAE beside TAEF1).
    void share_arena(Vae& vae) { vae.set_arena(arena_); }

    float resolve_timestep(const UpscaleOptions& o) const;
    // img: planar fp32 [3, H, W] in [0, 1]; returns planar fp32 [3, H*scale, W*scale].
    std::vector<float> run(const std::vector<float>& img, int H, int W, const UpscaleOptions& o, StageTimes* times);

private:
    std::unique_ptr<Transformer> tr_;
    std::unique_ptr<Vae> vae_;
    std::shared_ptr<SharedArena> arena_;      // the transformer's, and the VAE's unless it has its own
    std::shared_ptr<SharedArena> vae_arena_;  // the VAE's own (set_separate_vae_arena)
};

}  // namespace srup
