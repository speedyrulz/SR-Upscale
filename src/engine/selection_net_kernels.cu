// Device kernels of the selection network (selection_net_kernels.h): one thread per output value or per four of them, float32.
#include "selection_net_kernels.h"

#include "common.h"

namespace srup {
namespace {

constexpr int kThreads = 256;
unsigned blocks_for(size_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }

__device__ __forceinline__ size_t index() { return static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; }
__device__ __forceinline__ const float4* four(const float* p) { return reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float4 plus(float4 a, float f, float4 b) {  // a + f b
    return make_float4(fmaf(f, b.x, a.x), fmaf(f, b.y, a.y), fmaf(f, b.z, a.z), fmaf(f, b.w, a.w));
}
__device__ __forceinline__ float4 times(float4 a, float f) { return make_float4(a.x * f, a.y * f, a.z * f, a.w * f); }
__device__ __forceinline__ float gelu(float v) { return 0.5f * v * (1.0f + erff(v * 0.70710678118654752f)); }

// The cell of the map that is row r in windows, or -1 over its edge.
__device__ __forceinline__ int cell(int r, int side, int window) {
    const int cells = window * window, across = (side + window - 1) / window, w = r / cells, c = r % cells;
    const int y = w / across * window + c / window, x = w % across * window + c % window;
    return y < side && x < side ? y * side + x : -1;
}

__global__ void patches_kernel(const uint8_t* __restrict__ rgb, int side, int C, const float* __restrict__ w, const float* __restrict__ b,
                               const float* __restrict__ lines, const float* __restrict__ share, const float* __restrict__ window,
                               float* __restrict__ y) {
    const float mean[3] = {0.485f, 0.456f, 0.406f}, deviation[3] = {0.229f, 0.224f, 0.225f};
    const size_t i = index();
    const int n4 = C / 4, full = 4 * side;
    if (i >= static_cast<size_t>(side) * side * n4) return;
    const int c = static_cast<int>(i % n4), p = static_cast<int>(i / n4), ox = p % side, oy = p / side;
    float4 a = four(b)[c];
    for (int ky = 0; ky < 7; ++ky) {
        const int iy = 4 * oy + ky - 3;
        if (iy < 0 || iy >= full) continue;
        for (int kx = 0; kx < 7; ++kx) {
            const int ix = 4 * ox + kx - 3;
            if (ix < 0 || ix >= full) continue;
            const uint8_t* s = rgb + (static_cast<size_t>(iy) * full + ix) * 3;
#pragma unroll
            for (int k = 0; k < 3; ++k) a = plus(a, (s[k] / 255.0f - mean[k]) / deviation[k], four(w)[((ky * 7 + kx) * 3 + k) * n4 + c]);
        }
    }
    float4 place = four(window)[(oy % 8 * 8 + ox % 8) * n4 + c];
    for (int k = 0; k < 7; ++k) place = plus(place, share[oy * 7 + k], four(lines)[(k * side + ox) * n4 + c]);
    reinterpret_cast<float4*>(y)[i] = plus(a, 1.0f, place);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// a warp: one row
__global__ void norm_kernel(const float* x, int side, int window, int first, int rows, int C, const float* __restrict__ g,
                            const float* __restrict__ b, float eps, float* y) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31, n4 = C / 4;
    if (row >= rows) return;
    float4* to = reinterpret_cast<float4*>(y + static_cast<size_t>(row) * C);
    const int from = cell(first + row, side, window);
    if (from < 0) {
        for (int k = lane; k < n4; k += 32) to[k] = make_float4(0, 0, 0, 0);
        return;
    }
    const float4* r = four(x + static_cast<size_t>(from) * C);
    float s = 0;
    for (int k = lane; k < n4; k += 32) {
        const float4 v = r[k];
        s += (v.x + v.y) + (v.z + v.w);
    }
    const float mean = warp_sum(s) / C;
    s = 0;
    for (int k = lane; k < n4; k += 32) {
        const float4 v = r[k];
        const float e = v.x - mean, f = v.y - mean, h = v.z - mean, i = v.w - mean;
        s += (e * e + f * f) + (h * h + i * i);
    }
    const float scale = rsqrtf(warp_sum(s) / C + eps);
    for (int k = lane; k < n4; k += 32) {
        const float4 v = r[k], gain = four(g)[k], bias = four(b)[k];
        to[k] = make_float4((v.x - mean) * scale * gain.x + bias.x, (v.y - mean) * scale * gain.y + bias.y,
                            (v.z - mean) * scale * gain.z + bias.z, (v.w - mean) * scale * gain.w + bias.w);
    }
}

__global__ void back_kernel(const float* __restrict__ y, const float* __restrict__ skip, int side, int window, int first, int rows, int C,
                            float* __restrict__ x) {
    const size_t i = index();
    if (i >= static_cast<size_t>(rows) * C) return;
    const int to = cell(first + static_cast<int>(i / C), side, window);
    if (to < 0) return;
    const size_t o = static_cast<size_t>(to) * C + i % C;
    x[o] = (skip ? skip[i] : x[o]) + y[i];
}

__global__ void halve_kernel(const float* __restrict__ x, int ld, int window, size_t count, int C, float* __restrict__ y) {
    const size_t i = index();
    if (i >= count) return;
    const int half = window / 2, c = static_cast<int>(i % C), p = static_cast<int>(i / C), w = p / (half * half), q = p % (half * half);
    const float* r = x + (static_cast<size_t>(w) * window * window + q / half * 2 * window + q % half * 2) * ld + c;
    const size_t down = static_cast<size_t>(window) * ld;
    y[i] = fmaxf(fmaxf(r[0], r[ld]), fmaxf(r[down], r[down + ld]));
}

// A block: 32 rows of q (a lane each) of one head in one window. Each of its 8 warps goes through an eighth of the keys, all lanes at
// the same one, so that a key is read once for the 32 of them. The softmax is summed up while the largest score so far is not known
// to be the largest: a larger one scales down what is there. At the end the warps' parts are brought to one scale and added.
constexpr int kParts = kThreads / 32;
template <int N4>
__global__ void attention_kernel(const float* __restrict__ q, int ldq, const float* __restrict__ k, const float* __restrict__ v, int ldk,
                                 int heads, int nq, int nk, int groups, float scale, float* __restrict__ out) {
    constexpr int kAtOnce = N4 < 8 ? N4 : 8;
    __shared__ float tops[kParts][32], sums[kParts][32];
    __shared__ float4 parts[kParts][kAtOnce][32];
    const int lane = threadIdx.x & 31, part = threadIdx.x / 32;
    const int group = blockIdx.x % groups, head = blockIdx.x / groups % heads, window = blockIdx.x / groups / heads;
    const int row = group * 32 + lane;
    const bool in = row < nq;
    float4 a[N4], sum[N4];
    const float4* from = four(q + (static_cast<size_t>(window) * nq + (in ? row : 0)) * ldq) + head * N4;
#pragma unroll
    for (int e = 0; e < N4; ++e) a[e] = from[e], sum[e] = make_float4(0, 0, 0, 0);
    float top = -INFINITY, all = 0.0f;
    const int step = (nk + kParts - 1) / kParts, end = min(nk, (part + 1) * step);
    for (int j = part * step; j < end; ++j) {
        const size_t at = (static_cast<size_t>(window) * nk + j) * ldk;
        const float4 *kj = four(k + at) + head * N4, *vj = four(v + at) + head * N4;
        float s = 0.0f;
#pragma unroll
        for (int e = 0; e < N4; ++e) {
            const float4 u = kj[e];
            s = fmaf(a[e].x, u.x, fmaf(a[e].y, u.y, fmaf(a[e].z, u.z, fmaf(a[e].w, u.w, s))));
        }
        s *= scale;
        if (s > top) {
            const float f = expf(top - s);
            all *= f;
#pragma unroll
            for (int e = 0; e < N4; ++e) sum[e] = times(sum[e], f);
            top = s;
        }
        const float p = expf(s - top);
        all += p;
#pragma unroll
        for (int e = 0; e < N4; ++e) sum[e] = plus(sum[e], p, vj[e]);
    }
    tops[part][lane] = top, sums[part][lane] = all;
    __syncthreads();
    float most = tops[0][lane], total = 0.0f;
#pragma unroll
    for (int p = 1; p < kParts; ++p) most = fmaxf(most, tops[p][lane]);
#pragma unroll
    for (int p = 0; p < kParts; ++p) total += sums[p][lane] * expf(tops[p][lane] - most);
    const float f = expf(top - most) / total;
    float4* to = reinterpret_cast<float4*>(out + (static_cast<size_t>(window) * nq + row) * heads * N4 * 4) + head * N4;
#pragma unroll
    for (int e = 0; e < N4; e += kAtOnce) {
#pragma unroll
        for (int z = 0; z < kAtOnce; ++z) parts[part][z][lane] = times(sum[e + z], f);
        __syncthreads();
        if (in && part < kAtOnce) {
            float4 o = parts[0][part][lane];
#pragma unroll
            for (int p = 1; p < kParts; ++p) o = plus(o, 1.0f, parts[p][part][lane]);
            to[e + part] = o;
        }
        __syncthreads();
    }
}

__global__ void gelu_kernel(float* __restrict__ x, size_t count, int C, const float* __restrict__ b) {
    const size_t i = index();
    if (i >= count) return;
    x[i] = gelu(b ? x[i] + b[i % C] : x[i]);
}

// Where cell p of a map of 2 side cells square has its C values in the map of `side` that is to double.
__device__ __forceinline__ size_t before_doubling(int p, int side, int C) {
    const int x = p % (2 * side), y = p / (2 * side);
    return ((static_cast<size_t>(y / 2) * side + x / 2) * 4 + y % 2 * 2 + x % 2) * C;
}

__global__ void grow_kernel(const float* __restrict__ x, int side, int C, const float* __restrict__ add, float* __restrict__ y) {
    const size_t i = index();
    if (i >= static_cast<size_t>(side) * side * 4 * C) return;
    y[i] = x[before_doubling(static_cast<int>(i / C), side, C) + i % C] + add[i];
}

__global__ void areas_kernel(const float* __restrict__ x, int side, const float* __restrict__ add, const float* __restrict__ w,
                             float* __restrict__ out) {
    constexpr int kC = 32;
    const size_t i = index(), n = static_cast<size_t>(side) * side * 4;
    if (i >= n) return;
    const float *v = x + before_doubling(static_cast<int>(i), side, kC), *z = add + i * kC;
    float s[3] = {0, 0, 0};
    for (int c = 0; c < kC; ++c) {
        const float g = gelu(v[c] + z[c]);
#pragma unroll
        for (int a = 0; a < 3; ++a) s[a] = fmaf(w[a * kC + c], g, s[a]);
    }
#pragma unroll
    for (int a = 0; a < 3; ++a) out[a * n + i] = s[a];
}

}  // namespace

void selection_patches(const uint8_t* rgb, int side, int C, const float* w, const float* b, const float* lines, const float* share,
                       const float* window, float* y, cudaStream_t s) {
    patches_kernel<<<blocks_for(static_cast<size_t>(side) * side * C / 4), kThreads, 0, s>>>(rgb, side, C, w, b, lines, share, window, y);
    SRUP_CHECK_LAUNCH();
}

void selection_norm(const float* x, int side, int window, int first, int rows, int C, const float* g, const float* b, float eps,
                    float* y, cudaStream_t s) {
    norm_kernel<<<blocks_for(static_cast<size_t>(rows) * 32), kThreads, 0, s>>>(x, side, window, first, rows, C, g, b, eps, y);
    SRUP_CHECK_LAUNCH();
}

void selection_back(const float* y, const float* skip, int side, int window, int first, int rows, int C, float* x, cudaStream_t s) {
    back_kernel<<<blocks_for(static_cast<size_t>(rows) * C), kThreads, 0, s>>>(y, skip, side, window, first, rows, C, x);
    SRUP_CHECK_LAUNCH();
}

void selection_halve(const float* x, int ld, int window, int n, int C, float* y, cudaStream_t s) {
    const size_t count = static_cast<size_t>(n) * (window / 2) * (window / 2) * C;
    halve_kernel<<<blocks_for(count), kThreads, 0, s>>>(x, ld, window, count, C, y);
    SRUP_CHECK_LAUNCH();
}

void selection_attention(const float* q, int ldq, const float* k, const float* v, int ldk, int n, int heads, int width, int nq, int nk,
                         float* out, cudaStream_t s) {
    const int groups = (nq + 31) / 32;
    const unsigned blocks = static_cast<unsigned>(n) * heads * groups;
    const float scale = 1.0f / sqrtf(static_cast<float>(width));
    const auto run = [&](auto kernel) { kernel<<<blocks, kThreads, 0, s>>>(q, ldq, k, v, ldk, heads, nq, nk, groups, scale, out); };
    SRUP_REQUIRE(width == 96 || width == 32 || width == 16, "selection model: attention of another width");
    if (width == 96) run(attention_kernel<24>);
    else if (width == 32) run(attention_kernel<8>);
    else run(attention_kernel<4>);
    SRUP_CHECK_LAUNCH();
}

void selection_gelu(float* x, int rows, int C, const float* b, cudaStream_t s) {
    const size_t n = static_cast<size_t>(rows) * C;
    gelu_kernel<<<blocks_for(n), kThreads, 0, s>>>(x, n, C, b);
    SRUP_CHECK_LAUNCH();
}

void selection_grow(const float* x, int side, int C, const float* add, float* y, cudaStream_t s) {
    grow_kernel<<<blocks_for(static_cast<size_t>(side) * side * 4 * C), kThreads, 0, s>>>(x, side, C, add, y);
    SRUP_CHECK_LAUNCH();
}

void selection_areas(const float* x, int side, const float* add, const float* w, float* out, cudaStream_t s) {
    areas_kernel<<<blocks_for(static_cast<size_t>(side) * side * 4), kThreads, 0, s>>>(x, side, add, w, out);
    SRUP_CHECK_LAUNCH();
}

}  // namespace srup
