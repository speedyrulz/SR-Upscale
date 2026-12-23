#include "dit_kernels.h"

#include <cmath>

#include "gelu_exact.cuh"
#include "ln_rows.cuh"

namespace srup {

namespace {

constexpr int kThreads = 256;

inline unsigned blocks_for(size_t n, int threads = kThreads) {
    return static_cast<unsigned>((n + threads - 1) / threads);
}

__device__ __forceinline__ float bf(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bf16 tobf(float v) { return __float2bfloat16_rn(v); }

__global__ void patchify_kernel(const float* __restrict__ lq, bf16* __restrict__ tok, int C, int h, int w) {
    const int pw_ = w / 2;
    const size_t n = static_cast<size_t>(h / 2) * pw_ * 4 * C;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int f = static_cast<int>(i % (4 * C));
        const size_t t = i / (4 * C);
        const int ti = static_cast<int>(t / pw_), tj = static_cast<int>(t % pw_);
        const int c = f % C, p = f / C;  // p = ph*2 + pw
        const int y = 2 * ti + p / 2, x = 2 * tj + p % 2;
        tok[i] = tobf(lq[(static_cast<size_t>(c) * h + y) * w + x]);
    }
}

__global__ void unpatchify_kernel(const bf16* __restrict__ tok, float* __restrict__ out, int C, int h, int w) {
    const size_t n = static_cast<size_t>(C) * h * w;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int x = static_cast<int>(i % w);
        const int y = static_cast<int>((i / w) % h);
        const int c = static_cast<int>(i / (static_cast<size_t>(w) * h));
        const size_t t = static_cast<size_t>(y / 2) * (w / 2) + x / 2;
        const int f = c * 4 + (y % 2) * 2 + (x % 2);
        out[i] = bf(tok[t * (4 * C) + f]);
    }
}

template <typename T>
__device__ T block_sum(T v, T* sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    T s = 0;
    for (int i = 0; i < static_cast<int>(blockDim.x / 32); ++i) s += sh[i];
    return s;
}

constexpr int kLnMaxPer = 16;

__global__ void ln_mod_kernel(const bf16* __restrict__ x, bf16* __restrict__ y, int D, const bf16* __restrict__ shift,
                              const bf16* __restrict__ scale, float eps) {
    __shared__ double sh[kThreads / 32];
    const size_t row = blockIdx.x;
    const bf16* xr = x + row * D;
    float v[kLnMaxPer];
    double s = 0.0;
    int k = 0;
    for (int i = threadIdx.x; i < D; i += blockDim.x, ++k) {
        v[k] = bf(xr[i]);
        s += v[k];
    }
    const double mean = block_sum(s, sh) / D;
    double q = 0.0;
    k = 0;
    for (int i = threadIdx.x; i < D; i += blockDim.x, ++k) {
        const double d = v[k] - mean;
        q += d * d;
    }
    const double var = block_sum(q, sh) / D;
    const float rstd = 1.0f / sqrtf(static_cast<float>(var) + eps);
    const float mean_f = static_cast<float>(mean);
    bf16* yr = y + row * D;
    k = 0;
    for (int i = threadIdx.x; i < D; i += blockDim.x, ++k) {
        const float n = __fmul_rn(__fsub_rn(v[k], mean_f), rstd);
        const float t = __fmul_rn(n, __fadd_rn(bf(scale[i]), 1.0f));
        yr[i] = tobf(__fadd_rn(t, bf(shift[i])));
    }
}

// ln_mod_kernel, and with kGated the gated_residual_kernel before it, for rows of up to lnrows::kMaxD: one warp per
// row (see ln_rows.cuh), bit-identical to the two kernels run one after the other. With kGated the row is updated
// in x (BF16, rounded as gated_residual_kernel rounds it) and normalized from the registers.
template <bool kGated>
__global__ void __launch_bounds__(lnrows::kRowsPerBlock * 32, lnrows::kMinBlocks)
    ln_mod_rows_kernel(bf16* __restrict__ x, const bf16* y, const bf16* __restrict__ gate,
                       const float* __restrict__ bias, bf16* h, int rows, int D,
                       const bf16* __restrict__ shift, const bf16* __restrict__ scale, float eps) {
    using namespace lnrows;
    const int row = blockIdx.x * kRowsPerBlock + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= rows) return;
    bf16* xr = x + static_cast<size_t>(row) * D;
    const bf16* yr = kGated ? y + static_cast<size_t>(row) * D : nullptr;
    // y may be the same buffer as h: all of the row's y is read before anything is written
    float v[kVirtWarps][kPer];
    if (kGated) {
#pragma unroll
        for (int k = 0; k < kPer; ++k)
#pragma unroll
            for (int w = 0; w < kVirtWarps; ++w)
                if (elem(w, k, lane) < D) v[w][k] = bf(yr[elem(w, k, lane)]);
    }
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
#pragma unroll
        for (int w = 0; w < kVirtWarps; ++w) {
            const int i = elem(w, k, lane);
            if (i < D) {
                float a = bf(xr[i]);
                if (kGated) {
                    a = bf(tobf(__fadd_rn(a, __fmul_rn(bf(gate[i]), v[w][k]))));
                    if (bias) a = bf(tobf(__fadd_rn(a, bias[i])));
                    xr[i] = tobf(a);
                }
                v[w][k] = a;
            }
        }
    }
    float mean_f, rstd;
    row_stats(v, D, lane, eps, mean_f, rstd);
    bf16* hr = h + static_cast<size_t>(row) * D;
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
#pragma unroll
        for (int w = 0; w < kVirtWarps; ++w) {
            const int i = elem(w, k, lane);
            if (i < D) {
                const float n = __fmul_rn(__fsub_rn(v[w][k], mean_f), rstd);
                const float t = __fmul_rn(n, __fadd_rn(bf(scale[i]), 1.0f));
                hr[i] = tobf(__fadd_rn(t, bf(shift[i])));
            }
        }
    }
}

// One warp per (token, head, q|k); each lane owns 4 consecutive elements (2 rotary pairs) of the 128.
__global__ void qk_norm_rope_kernel(bf16* __restrict__ qkv, int L, int heads, int ld, const bf16* __restrict__ qw,
                                    const bf16* __restrict__ kw, const float2* __restrict__ rope, float eps) {
    const size_t warp = (blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (warp >= static_cast<size_t>(L) * heads * 2) return;
    const int which = static_cast<int>(warp % 2);
    const int head = static_cast<int>((warp / 2) % heads);
    const int tok = static_cast<int>(warp / (2 * heads));
    bf16* p = qkv + static_cast<size_t>(tok) * ld + which * heads * 128 + head * 128 + lane * 4;
    const bf16* wt = (which == 0 ? qw : kw) + lane * 4;
    float v[4];
    float ss = 0.f;
    for (int i = 0; i < 4; ++i) {
        v[i] = bf(p[i]);
        ss += v[i] * v[i];
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float r = rsqrtf(__fadd_rn(ss / 128.0f, eps));
    float n[4];
    for (int i = 0; i < 4; ++i) n[i] = bf(tobf(__fmul_rn(__fmul_rn(v[i], r), bf(wt[i]))));
    const float2* rp = rope + static_cast<size_t>(tok) * 64 + lane * 2;
    for (int j = 0; j < 2; ++j) {
        const float c = rp[j].x, s = rp[j].y;
        const float x0 = n[2 * j], x1 = n[2 * j + 1];
        p[2 * j] = tobf(__fadd_rn(__fmul_rn(c, x0), __fmul_rn(-s, x1)));
        p[2 * j + 1] = tobf(__fadd_rn(__fmul_rn(s, x0), __fmul_rn(c, x1)));
    }
}

__global__ void rope_table_kernel(const float* __restrict__ args, float2* __restrict__ rope, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        rope[i] = make_float2(cosf(args[i]), sinf(args[i]));
}

__global__ void gated_residual_kernel(bf16* __restrict__ x, const bf16* __restrict__ y, const bf16* __restrict__ gate,
                                      const float* __restrict__ bias, size_t n, int D) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int d = static_cast<int>(i % D);
        float v = bf(tobf(__fadd_rn(bf(x[i]), __fmul_rn(bf(gate[d]), bf(y[i])))));
        if (bias) v = bf(tobf(__fadd_rn(v, bias[d])));
        x[i] = tobf(v);
    }
}

__global__ void gelu_kernel(bf16* __restrict__ x, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        x[i] = __ushort_as_bfloat16(gelu_exact_bits(__bfloat16_as_ushort(x[i])));
}

__global__ void add_kernel(bf16* __restrict__ y, const bf16* __restrict__ r, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        y[i] = tobf(bf(y[i]) + bf(r[i]));
}

__global__ void silu_kernel(const float* __restrict__ x, bf16* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        out[i] = tobf(__fdiv_rn(x[i], __fadd_rn(1.0f, expf(-x[i]))));
}

__global__ void correct_kernel(const float* __restrict__ lq, const float* __restrict__ pred, float t,
                               float* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        out[i] = __fsub_rn(lq[i], __fmul_rn(t, pred[i]));
}

__global__ void bf16_to_f32_2d_kernel(const bf16* __restrict__ src, int64_t ld, float* __restrict__ dst, int rows,
                                      int cols) {
    const size_t n = static_cast<size_t>(rows) * cols;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        dst[i] = bf(src[(i / cols) * ld + i % cols]);
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, bf16* __restrict__ dst, size_t n) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        dst[i] = tobf(src[i]);
}

unsigned grid_for(size_t n) {
    const size_t b = (n + kThreads - 1) / kThreads;
    return static_cast<unsigned>(b < 65535 * 16 ? b : 65535 * 16);
}

}  // namespace

void dit_patchify(const float* lq, bf16* tokens, int C, int h, int w, cudaStream_t stream) {
    patchify_kernel<<<grid_for(static_cast<size_t>(C) * h * w), kThreads, 0, stream>>>(lq, tokens, C, h, w);
    SRUP_CHECK_LAUNCH();
}

void dit_unpatchify(const bf16* tokens, float* out, int C, int h, int w, cudaStream_t stream) {
    unpatchify_kernel<<<grid_for(static_cast<size_t>(C) * h * w), kThreads, 0, stream>>>(tokens, out, C, h, w);
    SRUP_CHECK_LAUNCH();
}

void dit_ln_modulate(const bf16* x, bf16* y, int rows, int D, const bf16* shift, const bf16* scale, float eps,
                     cudaStream_t stream) {
    SRUP_REQUIRE(D <= kThreads * kLnMaxPer, "dit_ln_modulate: row too long");
    if (D <= lnrows::kMaxD) {
        ln_mod_rows_kernel<false><<<blocks_for(rows, lnrows::kRowsPerBlock), lnrows::kRowsPerBlock * 32, 0, stream>>>(
            const_cast<bf16*>(x), nullptr, nullptr, nullptr, y, rows, D, shift, scale, eps);
    } else {
        ln_mod_kernel<<<rows, kThreads, 0, stream>>>(x, y, D, shift, scale, eps);
    }
    SRUP_CHECK_LAUNCH();
}

void dit_gated_residual_ln_modulate(bf16* x, const bf16* y, const bf16* gate, const float* bias, bf16* h, int rows,
                                    int D, const bf16* shift, const bf16* scale, float eps, cudaStream_t stream) {
    if (D > lnrows::kMaxD) {
        dit_gated_residual(x, y, gate, bias, rows, D, stream);
        dit_ln_modulate(x, h, rows, D, shift, scale, eps, stream);
        return;
    }
    ln_mod_rows_kernel<true><<<blocks_for(rows, lnrows::kRowsPerBlock), lnrows::kRowsPerBlock * 32, 0, stream>>>(
        x, y, gate, bias, h, rows, D, shift, scale, eps);
    SRUP_CHECK_LAUNCH();
}

void dit_qk_norm_rope(bf16* qkv, int L, int heads, int ld, const bf16* q_weight, const bf16* k_weight,
                      const float2* rope, float eps, cudaStream_t stream) {
    const size_t threads = static_cast<size_t>(L) * heads * 2 * 32;
    qk_norm_rope_kernel<<<blocks_for(threads), kThreads, 0, stream>>>(qkv, L, heads, ld, q_weight, k_weight, rope,
                                                                      eps);
    SRUP_CHECK_LAUNCH();
}

void dit_rope_table(const float* args, float2* rope, size_t n, cudaStream_t stream) {
    rope_table_kernel<<<grid_for(n), kThreads, 0, stream>>>(args, rope, n);
    SRUP_CHECK_LAUNCH();
}

void dit_gated_residual(bf16* x, const bf16* y, const bf16* gate, const float* bias, int rows, int D,
                        cudaStream_t stream) {
    const size_t n = static_cast<size_t>(rows) * D;
    gated_residual_kernel<<<grid_for(n), kThreads, 0, stream>>>(x, y, gate, bias, n, D);
    SRUP_CHECK_LAUNCH();
}

void dit_bf16_to_f32_2d(const bf16* src, int64_t ld_src, float* dst, int rows, int cols, cudaStream_t stream) {
    bf16_to_f32_2d_kernel<<<grid_for(static_cast<size_t>(rows) * cols), kThreads, 0, stream>>>(src, ld_src, dst, rows,
                                                                                            cols);
    SRUP_CHECK_LAUNCH();
}

namespace {
__global__ void dequant_convrot_kernel(const int8_t* __restrict__ q, const float* __restrict__ scale, int K, int G,
                                       float norm, bf16* __restrict__ out) {
    extern __shared__ float xs[];
    const int n = blockIdx.y, g = blockIdx.x, t = threadIdx.x;
    const size_t base = static_cast<size_t>(n) * K + static_cast<size_t>(g) * G;
    const float s = scale[n];
    for (int i = t; i < G; i += blockDim.x) xs[i] = __fmul_rn(static_cast<float>(q[base + i]), s);
    __syncthreads();
    for (int st = 1; st < G; st *= 4) {
        for (int qd = t; qd < G / 4; qd += blockDim.x) {
            const int b = (qd / st) * 4 * st + qd % st;
            const float x0 = xs[b], x1 = xs[b + st], x2 = xs[b + 2 * st], x3 = xs[b + 3 * st];
            xs[b] = x0 + x1 + x2 - x3;
            xs[b + st] = x0 + x1 - x2 + x3;
            xs[b + 2 * st] = x0 - x1 + x2 + x3;
            xs[b + 3 * st] = -x0 + x1 + x2 + x3;
        }
        __syncthreads();
    }
    for (int i = t; i < G; i += blockDim.x) out[base + i] = __float2bfloat16(xs[i] * norm);
}
}  // namespace

namespace {
__global__ void cosine_partial_kernel(const bf16* __restrict__ a, const bf16* __restrict__ b, size_t n,
                                      double* __restrict__ part) {
    __shared__ double sh[3][256];
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const double x = __bfloat162float(a[i]), y = __bfloat162float(b[i]);
        ab += x * y, aa += x * x, bb += y * y;
    }
    sh[0][threadIdx.x] = ab, sh[1][threadIdx.x] = aa, sh[2][threadIdx.x] = bb;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o)
            for (int k = 0; k < 3; ++k) sh[k][threadIdx.x] += sh[k][threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        for (int k = 0; k < 3; ++k) part[blockIdx.x * 3 + k] = sh[k][0];
}
}  // namespace

double dit_cosine_bf16(const bf16* a, const bf16* b, size_t n, cudaStream_t stream) {
    constexpr int kBlocks = 1024;
    DeviceBuffer part(kBlocks * 3 * sizeof(double));
    cosine_partial_kernel<<<kBlocks, 256, 0, stream>>>(a, b, n, part.as<double>());
    SRUP_CHECK_LAUNCH();
    std::vector<double> h(kBlocks * 3);
    SRUP_CUDA(cudaMemcpyAsync(h.data(), part.get(), h.size() * sizeof(double), cudaMemcpyDeviceToHost, stream));
    SRUP_CUDA(cudaStreamSynchronize(stream));
    double ab = 0, aa = 0, bb = 0;
    for (int i = 0; i < kBlocks; ++i) ab += h[3 * i], aa += h[3 * i + 1], bb += h[3 * i + 2];
    return ab / std::sqrt(aa * bb);
}

void dit_dequant_convrot(const int8_t* q, const float* scale, int N, int K, int group, bf16* out,
                         cudaStream_t stream) {
    SRUP_REQUIRE(group >= 4 && group <= 1024 && (group & (group - 1)) == 0 && (group & 0x55555555) != 0,
                 "ConvRot group size must be a power of 4 from 4 to 1024");
    SRUP_REQUIRE(K % group == 0, "ConvRot group size must divide the input features");
    int sq = 1;
    while (sq * sq < group) sq *= 2;  // sqrt(group), a power of 2: the normalization is exact
    dim3 grid(K / group, N);
    const int threads = group / 4 < 32 ? 32 : group / 4;
    dequant_convrot_kernel<<<grid, threads, group * sizeof(float), stream>>>(q, scale, K, group, 1.0f / sq, out);
    SRUP_CHECK_LAUNCH();
}

void dit_f32_to_bf16(const float* src, bf16* dst, size_t n, cudaStream_t stream) {
    f32_to_bf16_kernel<<<grid_for(n), kThreads, 0, stream>>>(src, dst, n);
    SRUP_CHECK_LAUNCH();
}

void dit_add(bf16* y, const bf16* r, size_t n, cudaStream_t stream) {
    add_kernel<<<grid_for(n), kThreads, 0, stream>>>(y, r, n);
    SRUP_CHECK_LAUNCH();
}

void dit_gelu(bf16* x, size_t n, cudaStream_t stream) {
    gelu_kernel<<<grid_for(n), kThreads, 0, stream>>>(x, n);
    SRUP_CHECK_LAUNCH();
}

void dit_silu_to_bf16(const float* x, bf16* out, size_t n, cudaStream_t stream) {
    silu_kernel<<<grid_for(n), kThreads, 0, stream>>>(x, out, n);
    SRUP_CHECK_LAUNCH();
}

void dit_correct(const float* lq, const float* pred, float t, float* out, size_t n, cudaStream_t stream) {
    correct_kernel<<<grid_for(n), kThreads, 0, stream>>>(lq, pred, t, out, n);
    SRUP_CHECK_LAUNCH();
}

}  // namespace srup
