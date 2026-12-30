// The device kernel of the sky model (sky_net_kernels.h): one thread per output value, float32.
#include "sky_net_kernels.h"

#include <cstddef>

#include "common.h"

namespace srup {
namespace {

constexpr int kThreads = 256;

// the two source cells of a cell, half-pixel centers, and how far it lies between them
__device__ __forceinline__ void between(int i, float scale, int n, int& a, int& b, float& t) {
    const float u = fmaxf((i + 0.5f) * scale - 0.5f, 0.0f);
    a = min(static_cast<int>(u), n - 1);
    b = min(a + 1, n - 1);
    t = u - a;
}

__global__ void rows_kernel(const float* __restrict__ a, int from, int Ca, const float* __restrict__ b, int Cb, int side, int apart,
                            int first, size_t count, float* __restrict__ y) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int C = Ca + Cb, c = static_cast<int>(i % C), r = static_cast<int>(i / C), k = r % 9, p = first + r / 9;
    const int iy = p / side + (k / 3 - 1) * apart, ix = p % side + (k % 3 - 1) * apart;
    float v = 0.0f;
    if (iy >= 0 && ix >= 0 && iy < side && ix < side) {
        if (c >= Ca) {
            v = b[(static_cast<size_t>(iy) * side + ix) * Cb + c - Ca];
        } else if (from == side) {
            v = a[(static_cast<size_t>(iy) * side + ix) * Ca + c];
        } else {
            int ya, yb, xa, xb;
            float ty, tx;
            const float scale = static_cast<float>(from) / side;
            between(iy, scale, from, ya, yb, ty);
            between(ix, scale, from, xa, xb, tx);
            const auto at = [&](int yy, int xx) { return a[(static_cast<size_t>(yy) * from + xx) * Ca + c]; };
            v = (1 - ty) * ((1 - tx) * at(ya, xa) + tx * at(ya, xb)) + ty * ((1 - tx) * at(yb, xa) + tx * at(yb, xb));
        }
    }
    y[i] = v;
}

}  // namespace

void sky_rows(const float* a, int from, int Ca, const float* b, int Cb, int side, int apart, int first, int rows, float* y, cudaStream_t s) {
    const size_t count = static_cast<size_t>(rows) * 9 * (Ca + Cb);
    rows_kernel<<<static_cast<unsigned>((count + kThreads - 1) / kThreads), kThreads, 0, s>>>(a, from, Ca, b, Cb, side, apart, first, count, y);
    SRUP_CHECK_LAUNCH();
}

}  // namespace srup
