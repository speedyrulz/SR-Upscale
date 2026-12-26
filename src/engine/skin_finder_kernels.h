// Device kernels of the skin finder (skin_finder.h). Activations are float32 NHWC (rows of channels), a batch of n
// windows one after another. The matrix multiplies are gemm.h's.
#pragma once

#include <cuda_runtime.h>

namespace srup {

// One window of the picture (h x w x 3, 0..1) at (y, x), `side` pixels square, as the network sees it: out x out x 3, -1..1.
// share, first and count: per output pixel its source pixels along one side (`most` shares each).
void skin_crop(const float* picture, int w, int y, int x, const float* share, const int* first, const int* count, int most,
               int out, float* net, cudaStream_t stream);

// The neighbourhoods of a 3 x 3 convolution as rows of 9 C values: n x (h / stride)^2 rows. The border is TensorFlow's
// SAME: one pixel on every side for stride 1, only right and below for stride 2.
void skin_unfold3(const float* x, int n, int h, int C, int stride, float* y, cudaStream_t stream);
// Depthwise 3 x 3 convolution (weights [9, C]) with bias, the same border, and ReLU if asked for.
void skin_depthwise3(const float* x, int n, int h, int C, int stride, const float* w, const float* b, bool relu, float* y,
                     cudaStream_t stream);
// In place on rows x C: x + b, and ReLU if asked for.
void skin_bias(float* x, int rows, int C, const float* b, bool relu, cudaStream_t stream);
// x += y (and z, if not null).
void skin_add(float* x, const float* y, const float* z, size_t count, cudaStream_t stream);

// The attention over the 4 x 4 patches of a picture h pixels square: pixels at the same place in their patches belong
// together. ctx [n, 16, C] = the sum over the patches of key x softmax(score); then value *= ctx of its place.
void skin_context(const float* score, const float* key, int n, int h, int C, float* ctx, cudaStream_t stream);
void skin_gate(float* value, const float* ctx, int n, int h, int C, cudaStream_t stream);

// y = skip + x enlarged twice by repeating pixels (h: of x).
void skin_double_add(const float* x, const float* skip, int n, int h, int C, float* y, cudaStream_t stream);
// sum += x (h pixels square) enlarged to `to` pixels square, bilinear with half-pixel centres.
void skin_enlarge_add(const float* x, int n, int h, int to, int C, float* sum, cudaStream_t stream);

// The classes' values [n, h, h, 24] (2 x 2 pixels of 6 classes) -> [n, 2 h, 2 h, 2]: skin (body and face) and face alone.
void skin_classes(const float* x, int n, int h, float* out, cudaStream_t stream);
// One window's answer (from x from x 2) enlarged to side x side and added at (y, x) to the planes sum [3, h, w] (skin,
// face, weight), weighted less towards the window's borders.
void skin_gather(const float* answer, int from, int side, int y, int x, int w, int h, float* sum, cudaStream_t stream);
// out [2, h, w] = the first two planes over the third.
void skin_gathered(const float* sum, size_t pixels, float* out, cudaStream_t stream);

}  // namespace srup
