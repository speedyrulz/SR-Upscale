// Device kernels of the selection network (selection_net.h). Values are float32, NHWC: a map `side` cells square is side * side rows
// of C channels (a multiple of 4). "In windows": the map cut into squares of `window` cells, one square after another, row by row in
// each; where the last squares reach over the edge of the map there are zeros. The whole map is one window of its own size, so
// plain rows are "in windows" too. The matrix multiplies are gemm.h's; biases and sums are skin_finder_kernels.h's.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace srup {

// The picture (4 side x 4 side x 3 bytes) -> its patches, side x side x C: every 4 pixels 7 x 7 of them, normalized, times
// w [147, C], plus b. Added to them their place: share [side, 7] times lines [7, side, C], and window [64, C] again every 8 cells.
void selection_patches(const uint8_t* rgb, int side, int C, const float* w, const float* b, const float* lines, const float* share,
                       const float* window, float* y, cudaStream_t stream);

// LayerNorm (gain g, bias b) of the map x: of its rows in windows, those from `first` on, `rows` of them. y may be x if the map is
// one window.
void selection_norm(const float* x, int side, int window, int first, int rows, int C, const float* g, const float* b, float eps,
                    float* y, cudaStream_t stream);
// The way back: rows y in windows, from `first` on, added to the map x; or, with skip (in windows too), x = skip + y.
void selection_back(const float* y, const float* skip, int side, int window, int first, int rows, int C, float* x, cudaStream_t stream);
// The largest of every 2 x 2 cells inside each of n windows: x [n * window^2, C], a row every ld values -> y [n * window^2 / 4, C].
void selection_halve(const float* x, int ld, int window, int n, int C, float* y, cudaStream_t stream);

// Attention in each of n windows: softmax(q k^T / sqrt(width)) v for each head of `width` channels (96, 32 or 16). A window has nq
// rows of q (one every ldq values) and nk rows of k and of v (one every ldk). out [n * nq, heads * width].
void selection_attention(const float* q, int ldq, const float* k, const float* v, int ldk, int n, int heads, int width, int nq, int nk,
                         float* out, cudaStream_t stream);

// In place: x = GELU(x + b), the exact one (erf). b may be null.
void selection_gelu(float* x, int rows, int C, const float* b, cudaStream_t stream);

// The decoder's maps double: each cell of x has 4 C values, for its 2 x 2 cells of C. y [2 side, 2 side, C] = those + add.
void selection_grow(const float* x, int side, int C, const float* add, float* y, cudaStream_t stream);
// The last doubling and the answer: GELU(those 32 channels + add) times w [3, 32] -> out [3, 2 side, 2 side].
void selection_areas(const float* x, int side, const float* add, const float* w, float* out, cudaStream_t stream);

}  // namespace srup
