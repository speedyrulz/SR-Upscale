#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "device.h"
#include "merge_tile.h"

namespace srup {

namespace {

__device__ __forceinline__ float value(uint16_t b, bool f16) {
    if (f16) return __half2float(*reinterpret_cast<const __half*>(&b));
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b));
}
__device__ __forceinline__ uint16_t bits(float v, bool f16) {
    if (f16) {
        const __half h = __float2half_rn(v);
        return *reinterpret_cast<const uint16_t*>(&h);
    }
    const __nv_bfloat16 h = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&h);
}

__global__ void mix_kernel(const uint16_t* __restrict__ before, const float* __restrict__ mask, MaskPart p, uint16_t* __restrict__ tile, bool f16) {
    const size_t n = static_cast<size_t>(p.tile_w) * p.tile_h;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const float w = mask_weight(p, mask, static_cast<int>(i % p.tile_w), static_cast<int>(i / p.tile_w));
        if (w >= 1.0f) continue;
        for (int c = 0; c < 3; ++c) {
            const uint16_t was = before[c * n + i];
            uint16_t& v = tile[c * n + i];
            if (w <= 0.0f) v = was;
            else {
                const float a = value(was, f16);
                v = bits(a + (value(v, f16) - a) * w, f16);
            }
        }
    }
}

}  // namespace

void mix_tile(const uint16_t* before, const float* mask, const MaskPart& part, uint16_t* tile, bool f16, cudaStream_t stream) {
    const size_t blocks = (static_cast<size_t>(part.tile_w) * part.tile_h + 255) / 256;
    mix_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(before, mask, part, tile, f16);
    SRUP_CHECK_LAUNCH();
}

}  // namespace srup
