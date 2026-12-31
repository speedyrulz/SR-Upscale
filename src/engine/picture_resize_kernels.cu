// The two passes of srup_resize8 (picture_resize.h). In 32 bits, as Pillow: the weights of a pixel, without their signs, add up to at most two.
#include "common.h"
#include "picture_resize.h"

namespace srup::picture_resize_steps {
namespace {

constexpr int kBits = 22, kWide = 64, kHigh = 8;

__device__ __forceinline__ uint8_t clip8(int sum) {
    const int v = sum >> kBits;
    return static_cast<uint8_t>(v < 0 ? 0 : v > 255 ? 255 : v);
}

template <int C>
__global__ void across_k(const uint8_t* in, uint8_t* out, Taps t, int row, int w, int h) {
    const int x = static_cast<int>(blockIdx.x) * kWide + static_cast<int>(threadIdx.x), y = static_cast<int>(blockIdx.y) * kHigh + static_cast<int>(threadIdx.y);
    if (x >= w || y >= h) return;
    int sum[C];
    for (int c = 0; c < C; ++c) sum[c] = 1 << (kBits - 1);
    const uint8_t* p = in + static_cast<size_t>(y) * row + static_cast<size_t>(t.first[x]) * C;
    const int* const k = t.weights + t.start[x];
    for (int i = 0, n = t.count[x]; i < n; ++i, p += C)
        for (int c = 0; c < C; ++c) sum[c] += p[c] * k[i];
    uint8_t* const o = out + (static_cast<size_t>(y) * w + x) * C;
    for (int c = 0; c < C; ++c) o[c] = clip8(sum[c]);
}

__global__ void down_k(const uint8_t* in, uint8_t* out, Taps t, int row, int h, int from, int at) {
    const int x = static_cast<int>(blockIdx.x) * kWide + static_cast<int>(threadIdx.x), y = static_cast<int>(blockIdx.y) * kHigh + static_cast<int>(threadIdx.y);
    if (x >= row || y >= h) return;
    int sum = 1 << (kBits - 1);
    const uint8_t* p = in + static_cast<size_t>(t.first[at + y] - from) * row + x;
    const int* const k = t.weights + t.start[at + y];
    for (int i = 0, n = t.count[at + y]; i < n; ++i, p += row) sum += *p * k[i];
    out[static_cast<size_t>(y) * row + x] = clip8(sum);
}

dim3 grid(int w, int h) { return dim3(static_cast<unsigned>((w + kWide - 1) / kWide), static_cast<unsigned>((h + kHigh - 1) / kHigh)); }

}  // namespace

void across(const uint8_t* in, uint8_t* out, Taps t, int row, int w, int h, int channels, cudaStream_t s) {
    const dim3 block(kWide, kHigh);
    switch (channels) {
        case 1: across_k<1><<<grid(w, h), block, 0, s>>>(in, out, t, row, w, h); break;
        case 3: across_k<3><<<grid(w, h), block, 0, s>>>(in, out, t, row, w, h); break;
        default: across_k<4><<<grid(w, h), block, 0, s>>>(in, out, t, row, w, h);
    }
    SRUP_CHECK_LAUNCH();
}

void down(const uint8_t* in, uint8_t* out, Taps t, int row, int h, int from, int at, cudaStream_t s) {
    const dim3 block(kWide, kHigh);
    down_k<<<grid(row, h), block, 0, s>>>(in, out, t, row, h, from, at);
    SRUP_CHECK_LAUNCH();
}

}  // namespace srup::picture_resize_steps
