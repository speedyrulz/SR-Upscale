// A tile of a photo of which only a part is to change (Job::keep_outside): where the mask is 0 it is the tile of the photo as it was, to the
// last bit, and in between it is mixed. The mask is small, of the whole picture; the weight at a pixel is bilinear in it. The same
// arithmetic on the card (merge_kernels.cu) and on the processor.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#ifdef __CUDACC__
#define SRUP_BOTH __host__ __device__ __forceinline__
#else
#define SRUP_BOTH inline
#endif

namespace srup {

// The part of the mask that a tile needs, and where the tile lies in the result.
struct MaskPart {
    int mask_w = 0, mask_h = 0;         // the whole mask
    int x = 0, y = 0, w = 0, h = 0;     // the part of it that `values` holds, row by row
    int out_w = 0, out_h = 0;           // the result
    int tile_x = 0, tile_y = 0, tile_w = 0, tile_h = 0;
};

SRUP_BOTH int mask_at(float u, int n) { return u <= 0 ? 0 : u >= static_cast<float>(n - 1) ? n - 1 : static_cast<int>(u); }

// The weight at the tile's pixel (px, py): 0 exactly where all of the mask around it is 0, and 1 where it is 1.
SRUP_BOTH float mask_weight(const MaskPart& p, const float* values, int px, int py) {
    const float u = (static_cast<float>(p.tile_x + px) + 0.5f) * (static_cast<float>(p.mask_w) / static_cast<float>(p.out_w)) - 0.5f;
    const float v = (static_cast<float>(p.tile_y + py) + 0.5f) * (static_cast<float>(p.mask_h) / static_cast<float>(p.out_h)) - 0.5f;
    const int x0 = mask_at(u, p.mask_w), y0 = mask_at(v, p.mask_h);
    const int x1 = x0 + 1 < p.mask_w ? x0 + 1 : x0, y1 = y0 + 1 < p.mask_h ? y0 + 1 : y0;
    const float fx = u <= 0 ? 0.0f : u - static_cast<float>(x0), fy = v <= 0 ? 0.0f : v - static_cast<float>(y0);
    const float *a = values + static_cast<long long>(y0 - p.y) * p.w - p.x, *b = values + static_cast<long long>(y1 - p.y) * p.w - p.x;
    const float top = a[x0] + (a[x1] - a[x0]) * fx, bottom = b[x0] + (b[x1] - b[x0]) * fx;
    return top + (bottom - top) * fy;
}

// To FP16, for a value of -1..1.
uint16_t f32_to_f16(float v);

// tile, planar [3, tile_h, tile_w], BF16 or FP16 (f16): mixed with `before`, of the same form, on the card. All three on the device.
void mix_tile(const uint16_t* before, const float* mask, const MaskPart& part, uint16_t* tile, bool f16, cudaStream_t stream);

}  // namespace srup
