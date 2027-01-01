// From speedyrulz's fork (github.com/speedyrulz/SR-Upscale, v0.2.5, MIT), adapted for this engine: the result is
// returned in BF16 (the job's tile format), and the transformer is this engine's (Transformer::predict_whole).
// The Flash (2B) pipeline: one pass over the whole picture, as the reference's fast.run_flash. The picture is
// upscaled bicubically and replicate-padded to at least 496 pixels and a multiple of 16 per side; the VAE encodes it
// in tiles of at most 1024 pixels (overlap 0.25, boundary-aware Hann blend); the transformer predicts the whole
// latent at once; the VAE decodes it the same way; the result is cropped and its low frequencies are taken from the
// bicubic picture (the wavelet colour fix).
#pragma once

#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

#include "model_info.h"

#include "dit.h"

namespace srup {

class Vae;

// The padded length of the Flash pipeline for a side of n pixels (after the bicubic upscale): 496 if n < 496, else
// n rounded up to a multiple of 16.
int flash_padded(int n);

// The reference's vae_grid: the tile origins along a side of n pixels (multiples of 16) and the tile length.
struct FlashAxis {
    std::vector<int> pos;
    int len = 0;
};
FlashAxis flash_vae_grid(int n, int side = 1024, double overlap = 0.25);

struct FlashTimes {
    double bicubic = 0, encode = 0, predict = 0, decode = 0;  // seconds; decode includes the colour fix
};

// What the pass runs with: a signal (Transformer::predict), and whether the broad colors are taken from the picture at the end (not where they are held).
struct FlashWith {
    AdapterUse use = AdapterUse::None;
    float share = 1.0f;
    bool light = false, wavelet = true;
};

// img: host planar float32 [3, H, W] in [0, 1]; out: host planar 16-bit [3, H * s, W * s] of 2 v - 1, v in [0, 1] the
// reference's result before its 8-bit conversion: the job keeps tiles in the decoder's range, [-1, 1], in the VAE's
// precision (FP16 bits with the FP16 VAE; BF16 with the BF16 VAE and TAEF1). t must be baked into the transformer.
// Cancel points: the transformer's and the VAE's, and between the stages (the scope's flag, see CancelScope).
void flash_upscale(Transformer& tr, Vae& vae, const float* img, int H, int W, int s, float t, uint16_t* out,
                   FlashTimes* times, cudaStream_t stream = nullptr, const FlashWith& with = {});

// Device memory flash_upscale allocates for itself (outside the shared arena), at its largest, for an H x W picture.
uint64_t flash_buffer_bytes(int H, int W, int s);
// The shared arena's size during the run: the transformer's lease (see Transformer::flash_scratch_bytes) or the
// VAE's for its largest tile, whichever is larger. vae_arena: the VAE's figure for a 1024 x 1024 tile.
uint64_t flash_arena_bytes(const TransformerInfo& t, int H, int W, int s, bool w8a8, uint64_t vae_arena);

}  // namespace srup
