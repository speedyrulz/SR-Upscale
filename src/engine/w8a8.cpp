#include "w8a8.h"

#include <stdexcept>
#include <string>

#include "dit_kernels.h"

namespace srup {

#ifdef SRUP_HAVE_INT8

// Launchers compiled from the pinned comfy-kitchen sources (ops/int8_linear.cu, ops/cutlass_gemm_int8.cu).
extern "C" void launch_quantize_int8_rowwise_convrot64_kernel(const void* input, void* output, void* scales,
                                                              int64_t num_rows, int64_t num_cols, int group_size,
                                                              int input_dtype_code, bool stochastic, int act_code,
                                                              uint64_t seed, const void* act_weight, float act_eps,
                                                              cudaStream_t stream);
extern "C" bool launch_cutlass_int8_dequant_config(const void* A, const void* B, const void* xs, const void* ws,
                                                   void* D, int64_t M, int64_t N, int64_t K, int out_dtype_code,
                                                   int config, cudaStream_t stream);
extern "C" int cutlass_int8_selected_config(int64_t M, int64_t N, int64_t K);
extern "C" bool launch_cutlass_int8_dequant(const void* A, const void* B, const void* xs, const void* ws,
                                            const void* bias, void* D, int64_t M, int64_t N, int64_t K,
                                            int out_dtype_code, cudaStream_t stream);
// D = resid + rscale[n] * bf16(INT8 result + bias): rscale weakens the layer itself, not what is added to it
extern "C" bool launch_cutlass_int8_dequant_residual(const void* A, const void* B, const void* xs, const void* ws,
                                                     const void* bias, const void* rscale, const void* resid, void* D,
                                                     int64_t M, int64_t N, int64_t K, int out_dtype_code,
                                                     cudaStream_t stream);

// w8a8_gelu.cu: the GEMM with the GELU in its epilogue, on tile configurations 0 to 2 (false on any other)
bool int8_gemm_gelu_config(const int8_t* A, const int8_t* B, const float* xs, const float* ws, void* D, int M, int N,
                           int K, int config, cudaStream_t stream);
cudaError_t int8_gemm_gelu_init(cudaStream_t stream);

// cutlass_gemm_int8.cu refers to comfy-kitchen's Turing (sm_75) kernel from an entry point this engine does not
// call; Turing is below the supported GPUs, so the symbol only has to exist.
extern "C" bool launch_cutlass_turing_int8_dequant_strided(const void*, const void*, const void*, const void*,
                                                           const void*, void*, int64_t, int64_t, int64_t, int64_t,
                                                           int, bool, cudaStream_t) {
    return false;
}

namespace {
constexpr int kDtypeBf16 = 2;  // comfy::DTYPE_CODE_BFLOAT16
constexpr int kActNone = 0;    // comfy::kActNone

// comfy-kitchen's tile heuristic sends some shapes of the transformer tiles to its stream-K configuration 13
// (128 x 256, banded), which on the RTX 5090 runs them at half the rate of the plain 128 x 256 (0) or 128 x 128
// (1) tiles: the narrow feed-forward inputs of Flash (N 1280, K 2560) and the feed-forward outputs with K of 3840
// and more (both models). Measured with `srupscale-cli w8a8-check --sweep` at 3136 to 5184 tokens. The INT32
// accumulation is exact and the epilogue the same, so the output is bit-identical whichever tile runs. Only for
// layers without bias (the configuration entry point takes none) and only where the activations stay far below
// L2, so the heuristic's cache-band choice (from 48 MiB of M x K up) is never overridden. -1: keep the heuristic.
int plain_config_instead(int M, int N, int K, const bf16* bias) {
    if (bias != nullptr || static_cast<int64_t>(M) * K > (int64_t(40) << 20)) return -1;
    const int selected = cutlass_int8_selected_config(M, N, K);
    if (selected != 12 && selected != 13) return -1;
    return N >= 2048 ? 0 : 1;
}
}  // namespace

bool have_w8a8() { return true; }

namespace {
// the reference's call: deterministic rounding, no fused input activation, seed 0
void quantize(const bf16* X, int8_t* xq, float* xs, int M, int K, int group, cudaStream_t stream) {
    launch_quantize_int8_rowwise_convrot64_kernel(X, xq, xs, M, K, group, kDtypeBf16, false, kActNone, 0, nullptr,
                                                  0.0f, stream);
    SRUP_CUDA(cudaGetLastError());
}

void gemm(const int8_t* xq, const int8_t* Wq, const float* xs, const float* ws, const bf16* bias, bf16* Y, int M,
          int N, int K, cudaStream_t stream) {
    const int plain = plain_config_instead(M, N, K, bias);
    if (plain >= 0 && launch_cutlass_int8_dequant_config(xq, Wq, xs, ws, Y, M, N, K, kDtypeBf16, plain, stream)) return;
    if (launch_cutlass_int8_dequant(xq, Wq, xs, ws, bias, Y, M, N, K, kDtypeBf16, stream)) return;
    // CUTLASS has taken the last error: the stream still knows a lost device, which must be a CudaError
    SRUP_CUDA(cudaStreamSynchronize(stream));
    throw std::runtime_error("INT8 GEMM: no CUTLASS configuration accepted M=" + std::to_string(M) +
                             " N=" + std::to_string(N) + " K=" + std::to_string(K));
}
}  // namespace

void w8a8_init() {
    SRUP_CUDA(int8_gemm_gelu_init(nullptr));
    SRUP_CUDA(cudaStreamSynchronize(nullptr));
}

void w8a8_linear(const bf16* X, const int8_t* Wq, const float* ws, const bf16* bias, bf16* Y, int8_t* xq,
                 float* xs, int M, int N, int K, int group, cudaStream_t stream) {
    quantize(X, xq, xs, M, K, group, stream);
    gemm(xq, Wq, xs, ws, bias, Y, M, N, K, stream);
}

void w8a8_linear_gelu(const bf16* X, const int8_t* Wq, const float* ws, bf16* Y, int8_t* xq, float* xs, int M, int N,
                      int K, int group, cudaStream_t stream) {
    quantize(X, xq, xs, M, K, group, stream);
    // the tile w8a8_linear would run (any tile gives the same bits: exact INT32 sums, the same epilogue per value)
    int config = plain_config_instead(M, N, K, nullptr);
    if (config < 0) config = cutlass_int8_selected_config(M, N, K);
    if (int8_gemm_gelu_config(xq, Wq, xs, ws, Y, M, N, K, config, stream)) return;
    SRUP_CUDA(cudaGetLastError());
    gemm(xq, Wq, xs, ws, nullptr, Y, M, N, K, stream);
    dit_gelu(Y, static_cast<size_t>(M) * N, stream);
}

void w8a8_linear_add(const bf16* X, const int8_t* Wq, const float* ws, const bf16* bias, const bf16* add,
                     const bf16* ones, bf16* Y, int8_t* xq, float* xs, int M, int N, int K, int group,
                     cudaStream_t stream) {
    quantize(X, xq, xs, M, K, group, stream);
    if (launch_cutlass_int8_dequant_residual(xq, Wq, xs, ws, bias, ones, add, Y, M, N, K, kDtypeBf16, stream)) return;
    SRUP_CUDA(cudaGetLastError());
    gemm(xq, Wq, xs, ws, bias, Y, M, N, K, stream);
    dit_add(Y, add, static_cast<size_t>(M) * N, stream);
}

bool w8a8_linear_config(const bf16* X, const int8_t* Wq, const float* ws, bf16* Y, int8_t* xq, float* xs, int M,
                        int N, int K, int group, int config, cudaStream_t stream) {
    launch_quantize_int8_rowwise_convrot64_kernel(X, xq, xs, M, K, group, kDtypeBf16, false, kActNone, 0, nullptr,
                                                  0.0f, stream);
    SRUP_CUDA(cudaGetLastError());
    return launch_cutlass_int8_dequant_config(xq, Wq, xs, ws, Y, M, N, K, kDtypeBf16, config, stream);
}

#else

bool have_w8a8() { return false; }

void w8a8_init() {}

bool w8a8_linear_config(const bf16*, const int8_t*, const float*, bf16*, int8_t*, float*, int, int, int, int, int,
                        cudaStream_t) {
    return false;
}

void w8a8_linear(const bf16*, const int8_t*, const float*, const bf16*, bf16*, int8_t*, float*, int, int, int, int,
                 cudaStream_t) {
    throw std::runtime_error("this build has no INT8 kernels (SRUP_INT8=OFF)");
}

void w8a8_linear_add(const bf16*, const int8_t*, const float*, const bf16*, const bf16*, const bf16*, bf16*, int8_t*,
                     float*, int, int, int, int, cudaStream_t) {
    throw std::runtime_error("this build has no INT8 kernels (SRUP_INT8=OFF)");
}

void w8a8_linear_gelu(const bf16*, const int8_t*, const float*, bf16*, int8_t*, float*, int, int, int, int,
                      cudaStream_t) {
    throw std::runtime_error("this build has no INT8 kernels (SRUP_INT8=OFF)");
}

#endif

}  // namespace srup
