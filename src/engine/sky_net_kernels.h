// The device kernel of the sky model (sky_net.h). Maps are float32, NHWC, one picture. The matrix multiplies are gemm.h's; the rest is
// done by the kernels of the two other small networks (skin_finder_kernels.h, selection_net_kernels.h).
#pragma once

#include <cuda_runtime.h>

namespace srup {

// The neighborhoods of a 3 x 3 convolution of a map `side` cells square as rows of 9 (Ca + Cb) values: those of its cells from `first`
// on, `rows` of them. A neighbor is `apart` cells away; over the edge there are zeros. The map is two joined: a, `from` cells square and
// enlarged to `side` (bilinear, half-pixel centers), and b (Cb 0: a alone).
void sky_rows(const float* a, int from, int Ca, const float* b, int Cb, int side, int apart, int first, int rows, float* y, cudaStream_t stream);

}  // namespace srup
