// Device kernels of the skin finder (skin_finder_kernels.h): one thread per output value, float32. About 3 billion
// multiply-adds per window are in the matrix multiplies; these are the rest.
#include "skin_finder_kernels.h"

#include <cstddef>

#include "common.h"

namespace srup {
namespace {

constexpr int kThreads = 256;
unsigned blocks_for(size_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }

__device__ __forceinline__ size_t index() { return static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; }

__global__ void crop_kernel(const float* __restrict__ pic, int w, int y, int x, const float* __restrict__ share,
                            const int* __restrict__ first, const int* __restrict__ count, int most, int out,
                            float* __restrict__ net) {
    const size_t i = index();
    if (i >= static_cast<size_t>(out) * out) return;
    const int oy = static_cast<int>(i / out), ox = static_cast<int>(i % out);
    float c[3] = {0, 0, 0};
    for (int k = 0; k < count[oy]; ++k) {
        const float* row = pic + (static_cast<size_t>(y + first[oy] + k) * w + x + first[ox]) * 3;
        float r[3] = {0, 0, 0};
        for (int j = 0; j < count[ox]; ++j, row += 3) {
            const float f = share[ox * most + j];
            r[0] += f * row[0], r[1] += f * row[1], r[2] += f * row[2];
        }
        const float f = share[oy * most + k];
        c[0] += f * r[0], c[1] += f * r[1], c[2] += f * r[2];
    }
    for (int k = 0; k < 3; ++k) net[i * 3 + k] = c[k] * 2.0f - 1.0f;
}

__global__ void unfold3_kernel(const float* __restrict__ x, int n, int h, int C, int stride, float* __restrict__ y) {
    const int o = h / stride, before = stride == 1 ? 1 : 0;
    const size_t i = index();
    if (i >= static_cast<size_t>(n) * o * o * 9 * C) return;
    const int c = static_cast<int>(i % C);
    const size_t r = i / C;
    const int k = static_cast<int>(r % 9);
    const size_t p = r / 9;
    const int ox = static_cast<int>(p % o), oy = static_cast<int>(p / o % o);
    const size_t b = p / (static_cast<size_t>(o) * o);
    const int iy = oy * stride + k / 3 - before, ix = ox * stride + k % 3 - before;
    y[i] = iy < 0 || ix < 0 || iy >= h || ix >= h ? 0.0f : x[((b * h + iy) * h + ix) * C + c];
}

__global__ void depthwise3_kernel(const float* __restrict__ x, int n, int h, int C, int stride, const float* __restrict__ w,
                                  const float* __restrict__ bias, bool relu, float* __restrict__ y) {
    const int o = h / stride, before = stride == 1 ? 1 : 0;
    const size_t i = index();
    if (i >= static_cast<size_t>(n) * o * o * C) return;
    const int c = static_cast<int>(i % C);
    const size_t p = i / C;
    const int ox = static_cast<int>(p % o), oy = static_cast<int>(p / o % o);
    const size_t b = p / (static_cast<size_t>(o) * o);
    float acc = bias[c];
    for (int ky = 0; ky < 3; ++ky) {
        const int iy = oy * stride + ky - before;
        if (iy < 0 || iy >= h) continue;
        for (int kx = 0; kx < 3; ++kx) {
            const int ix = ox * stride + kx - before;
            if (ix < 0 || ix >= h) continue;
            acc += w[(ky * 3 + kx) * C + c] * x[((b * h + iy) * h + ix) * C + c];
        }
    }
    y[i] = relu ? fmaxf(acc, 0.0f) : acc;
}

__global__ void bias_kernel(float* __restrict__ x, size_t count, int C, const float* __restrict__ b, bool relu) {
    const size_t i = index();
    if (i >= count) return;
    const float v = x[i] + b[i % C];
    x[i] = relu ? fmaxf(v, 0.0f) : v;
}

__global__ void add_kernel(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ z, size_t count) {
    const size_t i = index();
    if (i >= count) return;
    x[i] += z ? y[i] + z[i] : y[i];
}

// a block: one place in the patches of one window; a thread: one channel (and, before that, one patch)
constexpr int kPatches = 64;
__global__ void context_kernel(const float* __restrict__ score, const float* __restrict__ key, int h, int C,
                               float* __restrict__ ctx) {
    __shared__ float s[kPatches];
    const int g = h / 4, patches = g * g, t = threadIdx.x;
    const int place = blockIdx.x % 16, iy = place / 4, ix = place % 4;
    const size_t base = static_cast<size_t>(blockIdx.x / 16) * h * h;
    const auto pixel = [&](int q) { return base + static_cast<size_t>(q / g * 4 + iy) * h + q % g * 4 + ix; };
    if (t < patches) s[t] = score[pixel(t)];
    __syncthreads();
    if (t >= C) return;
    float top = s[0];
    for (int q = 1; q < patches; ++q) top = fmaxf(top, s[q]);
    float sum = 0.0f, acc = 0.0f;
    for (int q = 0; q < patches; ++q) {
        const float e = expf(s[q] - top);
        sum += e;
        acc += e * key[pixel(q) * C + t];
    }
    ctx[static_cast<size_t>(blockIdx.x) * C + t] = acc / sum;
}

__global__ void gate_kernel(float* __restrict__ v, const float* __restrict__ ctx, int n, int h, int C) {
    const size_t i = index();
    if (i >= static_cast<size_t>(n) * h * h * C) return;
    const size_t p = i / C;
    const int x = static_cast<int>(p % h), y = static_cast<int>(p / h % h);
    const size_t b = p / (static_cast<size_t>(h) * h);
    v[i] *= ctx[(b * 16 + y % 4 * 4 + x % 4) * C + i % C];
}

__global__ void double_add_kernel(const float* __restrict__ x, const float* __restrict__ skip, int n, int h, int C,
                                  float* __restrict__ y) {
    const int o = 2 * h;
    const size_t i = index();
    if (i >= static_cast<size_t>(n) * o * o * C) return;
    const size_t p = i / C;
    const int ox = static_cast<int>(p % o), oy = static_cast<int>(p / o % o);
    const size_t b = p / (static_cast<size_t>(o) * o);
    y[i] = skip[i] + x[((b * h + oy / 2) * h + ox / 2) * C + i % C];
}

// the two source pixels of an output pixel, half-pixel centres, and how far it lies between them
__device__ __forceinline__ void between(int i, float scale, int n, int& a, int& b, float& t) {
    const float u = fmaxf((i + 0.5f) * scale - 0.5f, 0.0f);
    a = min(static_cast<int>(u), n - 1);
    b = min(a + 1, n - 1);
    t = u - a;
}

__global__ void enlarge_add_kernel(const float* __restrict__ x, int n, int h, int to, int C, float* __restrict__ sum) {
    const size_t i = index();
    if (i >= static_cast<size_t>(n) * to * to * C) return;
    const int c = static_cast<int>(i % C);
    const size_t p = i / C;
    int ya, yb, xa, xb;
    float ty, tx;
    const float scale = static_cast<float>(h) / to;
    between(static_cast<int>(p / to % to), scale, h, ya, yb, ty);
    between(static_cast<int>(p % to), scale, h, xa, xb, tx);
    const float* q = x + p / (static_cast<size_t>(to) * to) * h * h * C;
    const auto at = [&](int yy, int xx) { return q[(static_cast<size_t>(yy) * h + xx) * C + c]; };
    sum[i] += (1 - ty) * ((1 - tx) * at(ya, xa) + tx * at(ya, xb)) + ty * ((1 - tx) * at(yb, xa) + tx * at(yb, xb));
}

__global__ void classes_kernel(const float* __restrict__ x, int n, int h, float* __restrict__ out) {
    const int o = 2 * h;
    const size_t i = index();
    if (i >= static_cast<size_t>(n) * o * o) return;
    const int ox = static_cast<int>(i % o), oy = static_cast<int>(i / o % o);
    const size_t b = i / (static_cast<size_t>(o) * o);
    const float* v = x + ((b * h + oy / 2) * h + ox / 2) * 24 + (oy % 2 * 2 + ox % 2) * 6;
    float top = v[0], sum = 0.0f;
    for (int k = 1; k < 6; ++k) top = fmaxf(top, v[k]);
    for (int k = 0; k < 6; ++k) sum += expf(v[k] - top);
    const float body = expf(v[2] - top) / sum, face = expf(v[3] - top) / sum;
    out[2 * i] = body + face;
    out[2 * i + 1] = face;
}

// 1 in the middle of a window, falling smoothly over 0.4 of its side towards each border (as much as two overlap)
__device__ __forceinline__ float weight(int i, int side) {
    const float t = fminf(fminf(i + 0.5f, side - i - 0.5f) / (0.4f * side), 1.0f);
    return t * t * (3.0f - 2.0f * t) + 1e-3f;
}

__global__ void gather_kernel(const float* __restrict__ a, int from, int side, int y, int x, int w, int h,
                              float* __restrict__ sum) {
    const size_t i = index();
    if (i >= static_cast<size_t>(side) * side) return;
    const int oy = static_cast<int>(i / side), ox = static_cast<int>(i % side);
    int ya, yb, xa, xb;
    float ty, tx;
    const float scale = static_cast<float>(from) / side;
    between(oy, scale, from, ya, yb, ty);
    between(ox, scale, from, xa, xb, tx);
    const float f = weight(oy, side) * weight(ox, side);
    const size_t plane = static_cast<size_t>(w) * h, d = static_cast<size_t>(y + oy) * w + x + ox;
    for (int c = 0; c < 2; ++c) {
        const auto at = [&](int yy, int xx) { return a[(static_cast<size_t>(yy) * from + xx) * 2 + c]; };
        sum[c * plane + d] += f * ((1 - ty) * ((1 - tx) * at(ya, xa) + tx * at(ya, xb)) + ty * ((1 - tx) * at(yb, xa) + tx * at(yb, xb)));
    }
    sum[2 * plane + d] += f;
}

__global__ void gathered_kernel(const float* __restrict__ sum, size_t n, float* __restrict__ out) {
    const size_t i = index();
    if (i >= 2 * n) return;
    out[i] = sum[i] / sum[2 * n + i % n];
}

}  // namespace

void skin_crop(const float* picture, int w, int y, int x, const float* share, const int* first, const int* count, int most,
               int out, float* net, cudaStream_t s) {
    crop_kernel<<<blocks_for(static_cast<size_t>(out) * out), kThreads, 0, s>>>(picture, w, y, x, share, first, count, most, out, net);
    SRUP_CHECK_LAUNCH();
}

void skin_unfold3(const float* x, int n, int h, int C, int stride, float* y, cudaStream_t s) {
    const size_t o = h / stride;
    unfold3_kernel<<<blocks_for(n * o * o * 9 * C), kThreads, 0, s>>>(x, n, h, C, stride, y);
    SRUP_CHECK_LAUNCH();
}

void skin_depthwise3(const float* x, int n, int h, int C, int stride, const float* w, const float* b, bool relu, float* y,
                     cudaStream_t s) {
    const size_t o = h / stride;
    depthwise3_kernel<<<blocks_for(n * o * o * C), kThreads, 0, s>>>(x, n, h, C, stride, w, b, relu, y);
    SRUP_CHECK_LAUNCH();
}

void skin_bias(float* x, int rows, int C, const float* b, bool relu, cudaStream_t s) {
    const size_t n = static_cast<size_t>(rows) * C;
    bias_kernel<<<blocks_for(n), kThreads, 0, s>>>(x, n, C, b, relu);
    SRUP_CHECK_LAUNCH();
}

void skin_add(float* x, const float* y, const float* z, size_t count, cudaStream_t s) {
    add_kernel<<<blocks_for(count), kThreads, 0, s>>>(x, y, z, count);
    SRUP_CHECK_LAUNCH();
}

void skin_context(const float* score, const float* key, int n, int h, int C, float* ctx, cudaStream_t s) {
    SRUP_REQUIRE(h / 4 * (h / 4) <= kPatches && C <= kThreads, "skin finder: attention too large");
    context_kernel<<<static_cast<unsigned>(n) * 16, kThreads, 0, s>>>(score, key, h, C, ctx);
    SRUP_CHECK_LAUNCH();
}

void skin_gate(float* value, const float* ctx, int n, int h, int C, cudaStream_t s) {
    gate_kernel<<<blocks_for(static_cast<size_t>(n) * h * h * C), kThreads, 0, s>>>(value, ctx, n, h, C);
    SRUP_CHECK_LAUNCH();
}

void skin_double_add(const float* x, const float* skip, int n, int h, int C, float* y, cudaStream_t s) {
    double_add_kernel<<<blocks_for(static_cast<size_t>(n) * 4 * h * h * C), kThreads, 0, s>>>(x, skip, n, h, C, y);
    SRUP_CHECK_LAUNCH();
}

void skin_enlarge_add(const float* x, int n, int h, int to, int C, float* sum, cudaStream_t s) {
    enlarge_add_kernel<<<blocks_for(static_cast<size_t>(n) * to * to * C), kThreads, 0, s>>>(x, n, h, to, C, sum);
    SRUP_CHECK_LAUNCH();
}

void skin_classes(const float* x, int n, int h, float* out, cudaStream_t s) {
    classes_kernel<<<blocks_for(static_cast<size_t>(n) * 4 * h * h), kThreads, 0, s>>>(x, n, h, out);
    SRUP_CHECK_LAUNCH();
}

void skin_gather(const float* answer, int from, int side, int y, int x, int w, int h, float* sum, cudaStream_t s) {
    gather_kernel<<<blocks_for(static_cast<size_t>(side) * side), kThreads, 0, s>>>(answer, from, side, y, x, w, h, sum);
    SRUP_CHECK_LAUNCH();
}

void skin_gathered(const float* sum, size_t pixels, float* out, cudaStream_t s) {
    gathered_kernel<<<blocks_for(2 * pixels), kThreads, 0, s>>>(sum, pixels, out);
    SRUP_CHECK_LAUNCH();
}

}  // namespace srup
