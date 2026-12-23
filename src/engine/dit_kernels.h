// Kernels of the diffusion transformer (DiT): layout, normalization, rotary embedding and element-wise steps.
// Each follows the reference's order of operations and its points of BF16 rounding.
#pragma once

#include <cuda_runtime.h>

#include "device.h"

namespace srup {

// Latent fp32 planar [C, h, w] -> BF16 tokens [(h/2)*(w/2), 4*C]; feature index (ph*2 + pw)*C + c.
void dit_patchify(const float* lq, bf16* tokens, int C, int h, int w, cudaStream_t stream);

// Tokens [(h/2)*(w/2), 4*C] (feature index c*4 + ph*2 + pw) -> fp32 planar [C, h, w].
void dit_unpatchify(const bf16* tokens, float* out, int C, int h, int w, cudaStream_t stream);

// y = bf16(LayerNorm(x) * (scale + 1) + shift) per row of D, LayerNorm without weights, float32 math.
void dit_ln_modulate(const bf16* x, bf16* y, int rows, int D, const bf16* shift, const bf16* scale, float eps,
                     cudaStream_t stream);

// In place on the Q and K parts of qkv [L, ld] (Q at column 0, K at column heads*128):
// bf16(RMSNorm(x) * weight), then bf16(RoPE(...)) with rope [L, 64] = (cos, sin) per pair of adjacent elements.
void dit_qk_norm_rope(bf16* qkv, int L, int heads, int ld, const bf16* q_weight, const bf16* k_weight,
                      const float2* rope, float eps, cudaStream_t stream);

// rope [L, 64]: cos and sin of args [L, 64] (float32).
void dit_rope_table(const float* args, float2* rope, size_t n, cudaStream_t stream);

// x = bf16(x + gate * y); then, if bias is given, x = bf16(x + bias). Rows of D; gate BF16 [D], bias fp32 [D].
void dit_gated_residual(bf16* x, const bf16* y, const bf16* gate, const float* bias, int rows, int D,
                        cudaStream_t stream);

// dit_gated_residual, then dit_ln_modulate of the updated x into h, in one pass over the rows (bit-identical).
void dit_gated_residual_ln_modulate(bf16* x, const bf16* y, const bf16* gate, const float* bias, bf16* h, int rows,
                                    int D, const bf16* shift, const bf16* scale, float eps, cudaStream_t stream);

// dst[r, c] = float(src[r * ld_src + c]) for rows x cols; and the reverse with BF16 rounding.
void dit_bf16_to_f32_2d(const bf16* src, int64_t ld_src, float* dst, int rows, int cols, cudaStream_t stream);
void dit_f32_to_bf16(const float* src, bf16* dst, size_t n, cudaStream_t stream);
// INT8 ConvRot weight [N, K] with per-row float32 scale -> BF16 [N, K]: W = (q * scale) @ H per group of `group`
// input features, H the normalized regular Hadamard matrix (Kronecker power of the 4x4 one; symmetric and
// orthogonal), computed in float32 as comfy-kitchen's dequantize_int8_convrot_weight, then rounded to BF16.
// group: a power of 4 from 4 to 1024.
// Cosine similarity of two BF16 vectors on the device (double accumulation).
double dit_cosine_bf16(const bf16* a, const bf16* b, size_t n, cudaStream_t stream);
void dit_dequant_convrot(const int8_t* q, const float* scale, int N, int K, int group, bf16* out,
                         cudaStream_t stream);

// y = bf16(y + r) in place (an adapter's output onto its layer's).
void dit_add(bf16* y, const bf16* r, size_t n, cudaStream_t stream);

// x = bf16(gelu_exact(x)) in place.
void dit_gelu(bf16* x, size_t n, cudaStream_t stream);

// out = bf16(silu(x)) (float32 math).
void dit_silu_to_bf16(const float* x, bf16* out, size_t n, cudaStream_t stream);

// out = lq - t * pred (float32, two roundings).
void dit_correct(const float* lq, const float* pred, float t, float* out, size_t n, cudaStream_t stream);

}  // namespace srup
