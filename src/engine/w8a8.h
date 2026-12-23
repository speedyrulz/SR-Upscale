// INT8 ConvRot linear layers with INT8 weights resident on the GPU: comfy-kitchen's ConvRot activation
// quantizer (256-point Hadamard rotation per group, per-row absmax scale, INT8) followed by its CUTLASS INT8
// GEMM with the dequantizing epilogue, the route the reference takes for these layers.
#pragma once

#include <cstdint>

#include "device.h"

namespace srup {

// Whether this build contains the kernels (SRUP_INT8=ON).
bool have_w8a8();

// Once per device before the first linear on it (the GELU table of w8a8_linear_gelu); not while a stream captures.
void w8a8_init();

// Y[M,N] = bf16((acc[m,n] * xs[m]) * ws[n] + bias[n]) in float32, acc = INT8 GEMM of the quantized rotated X
// [M,K] (BF16) with Wq [N,K] (INT8, already rotated). bias may be null. xq [M,K] and xs [M] are scratch.
void w8a8_linear(const bf16* X, const int8_t* Wq, const float* ws, const bf16* bias, bf16* Y, int8_t* xq,
                 float* xs, int M, int N, int K, int group, cudaStream_t stream);

// gelu(w8a8_linear(X) without bias): the GELU kernel's exact-erf GELU (dit_gelu) of each BF16 output, applied in the
// GEMM's epilogue where the shape runs on one of the tile configurations it has (else the GEMM, then dit_gelu).
void w8a8_linear_gelu(const bf16* X, const int8_t* Wq, const float* ws, bf16* Y, int8_t* xq, float* xs, int M, int N,
                      int K, int group, cudaStream_t stream);

// bf16(w8a8_linear(X) + add): an adapter's output `add` [M,N] put onto the layer's in the GEMM's epilogue. ones: at
// least N times the BF16 value 1 (the factor the epilogue has on the layer's own output).
void w8a8_linear_add(const bf16* X, const int8_t* Wq, const float* ws, const bf16* bias, const bf16* add,
                     const bf16* ones, bf16* Y, int8_t* xq, float* xs, int M, int N, int K, int group,
                     cudaStream_t stream);

// The same as w8a8_linear without bias on one of comfy-kitchen's CUTLASS tile configurations (0 to 13; test aid). False if the
// configuration does not take the shape.
bool w8a8_linear_config(const bf16* X, const int8_t* Wq, const float* ws, bf16* Y, int8_t* xq, float* xs, int M,
                        int N, int K, int group, int config, cudaStream_t stream);

}  // namespace srup
