// A job of the C interface: one image with one set of pixel-affecting settings, its tile grid and its tile cache
// (host memory only), and the CPU blend of cached tiles. In place of tiles it can hold the whole result, computed on
// another machine (srup_job_import_layer).
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>

#include "common.h"
#include "srup.h"
#include "tiling.h"

namespace srup {

// The model a job's tiles were computed with: set by the first tile or the imported layer, checked by every later run.
struct ModelBinding {
    bool bound = false;
    std::string transformer_fp, vae_fp;
    int int8_path = 0;  // resolved: 1 fused, 2 dequant, 0 BF16 file
    srup_file_info transformer{}, vae{};
    std::string transformer_name, vae_name;  // file names, no folders
    float timestep = 0;
    std::string attention;                   // resolved backend name
    srup_vae_precision vae_precision = SRUP_VAE_FP16;  // the VAE's: the stored tiles hold BF16 or FP16 values
    std::string engine_version;              // of the engine that computed an imported layer; empty: this one
};

class Job {
public:
    Job(const uint8_t* rgb, int W, int H, const srup_job_settings& s);

    const Grid& grid() const { return grid_; }
    const srup_job_settings& settings() const { return set_; }
    const std::vector<float>& padded() const { return padded_; }  // planar [3, Hp, Wp], v / 255

    bool has(int i) const;  // also every tile of an imported layer, for which tile() is null
    int done() const { return done_.load(); }
    // The tile's stored pixels (BF16 planar [3, tile_h, tile_w], clamp(v, -1, 1)), or null. Stable once stored.
    const uint16_t* tile(int i) const;
    void store(int i, std::unique_ptr<uint16_t[]> t);
    // The finished result and its model (see srup_job_import_layer), for a job without tiles. The caller holds `running`
    // and has checked b. On an exception (a cancel too) the job is as it was.
    void import_layer(ModelBinding b, const uint16_t* pixels, size_t stride, int low_bits, CancelFlag cancel);

    // Tile pixels of one tile in an output format.
    void tile_pixels(int i, srup_pixel_format fmt, void* dst, size_t stride) const;
    // The CPU blend (see srup_job_blend).
    void blend(const srup_blend_options& o, CancelFlag cancel) const;

    // in-use accounting for the C interface: a run (exclusive) and readers (blend, tile reads)
    std::atomic<bool> running{false};
    std::atomic<int> users{0};
    ModelBinding binding;  // written only by the run or import holding `running`
    mutable std::mutex binding_mutex;

private:
    // The blend of the present tiles over r, one output row at a time: sink(y, rgb, any) with rgb interleaved
    // [3 * r.w] and any[j] = 1 where a present tile covers the pixel (rows in any order, from several threads).
    using RowSink = std::function<void(int y, const float* rgb, const uint8_t* any)>;
    void blend_rows(const Rect& r, bool partial, bool bicubic, CancelFlag cancel, const RowSink& sink) const;
    bool tiles_f16() const;  // the stored tiles hold FP16 values (the job is bound to an FP16 VAE)
    // The final blend of a Flash job's model layer (also a partial one with every tile present): the blend, then the
    // wavelet step (wavelet.h).
    void blend_wavelet(const srup_blend_options& o, const Rect& r, CancelFlag cancel) const;
    struct Layer {
        std::unique_ptr<uint16_t[]> pixels;  // interleaved RGB, outW x outH, read by fixed_value
        int low_bits = 0;
    };
    const Layer* layer() const;  // null without one; stable once there
    void blend_layer(const Layer& l, const srup_blend_options& o, const Rect& r, CancelFlag cancel) const;

    Grid grid_;
    srup_job_settings set_{};
    std::vector<float> padded_;
    std::vector<float> win_x_, win_y_;  // hann(i, tile_w), hann(i, tile_h) of the blend
    mutable std::shared_mutex m_;
    std::vector<std::unique_ptr<uint16_t[]>> tiles_;
    std::unique_ptr<const Layer> layer_;  // in place of tiles
    std::atomic<int> done_{0};
};

// The blend window's base values for T = 1024, as the GPU blend kernel computes them.
const float* window_table();
// Checks window_table() against the GPU kernel (test aid); returns the number of differing entries.
int window_table_mismatches();
// The host formula for hann(i, T) against the GPU kernel at length T (test aid): the number of differing entries.
int window_formula_mismatches(int T);

// Writes float32 pixel values in an output format (truncating conversion for 8-bit formats, as the reference).
uint8_t to_u8(float v);

// The value of an imported layer's element: v * 255 with low_bits (0, 4 or 8) bits after the point, in the upper bits of
// v (the rest 0). In the middle of its step, or without low bits at its lower end, and at most 1; to_u8 of it is v >> 8.
float fixed_value(uint16_t v, int low_bits);

}  // namespace srup
