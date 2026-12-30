// Matrix multiplies on CUTLASS: BF16 tensor-core kernels with float32 accumulation, and a plain float32 kernel.
#pragma once

#include <cstdint>

#include "device.h"

namespace srup {

enum class OutType { BF16, F32 };
// F32: A and B are float32 (plain fp32 math, no TF32). F16: A, B, the bias and a 16-bit output are FP16 (in the
// bf16-typed fields), float32 accumulation; the same shapes as BF16 (OutType::BF16 then means FP16 output).
enum class InType { BF16, F32, F16 };

// Row-major description of C[M,N] = alpha * A[M,K] * op(B) (+ bias[N]).
// trans_b = true:  B is [N,K] (a linear layer weight, y = x W^T).
// trans_b = false: B is [K,N].
// Supported: BF16 inputs with trans_b = true (BF16 output with an optional bias, or float32 output; batched or not)
// or trans_b = false (BF16 output, no bias, not batched); float32 inputs with trans_b = false (float32 output).
struct GemmDesc {
    int M = 0, N = 0, K = 0;
    const bf16* A = nullptr;
    int64_t lda = 0;
    const bf16* B = nullptr;
    int64_t ldb = 0;
    bool trans_b = true;
    void* C = nullptr;
    int64_t ldc = 0;
    OutType out = OutType::BF16;
    const bf16* bias = nullptr;  // BF16 output only
    float alpha = 1.0f;
    float beta = 0.0f;  // must stay 0
    int batch = 1;
    int64_t stride_a = 0, stride_b = 0, stride_c = 0;
    InType in = InType::BF16;  // with F32, A and B point to float data
};

class Gemm {
public:
    // The stream-K kernels' workspace: the VAE's attention (probabilities times V), which lends its own to run(), and
    // the transformer's linears with the stream-K test kernels. The other kernels need none (data-parallel tiles, no
    // split-K).
    static constexpr size_t kWorkspace = 64ull << 20;
    // workspace_bytes 0 for a Gemm whose callers never run a stream-K kernel without lending it a workspace (one would
    // throw): no GPU memory held
    explicit Gemm(size_t workspace_bytes = kWorkspace);
    Gemm(const Gemm&) = delete;
    Gemm& operator=(const Gemm&) = delete;

    // workspace: lent for this product in place of the object's own (any content; free again once the stream is past it)
    void run(const GemmDesc& d, cudaStream_t stream, void* workspace = nullptr, size_t workspace_bytes = 0);
    // The workspace of the stream-K kernels, lent to the transformer's tile linears on the same stream.
    void* workspace() const { return workspace_.get(); }
    size_t workspace_bytes() const { return workspace_.bytes(); }

    // Convenience: Y[M,N] = X[M,K] W[N,K]^T + bias, contiguous rows.
    void linear(const bf16* X, const bf16* W, const bf16* bias, bf16* Y, int M, int N, int K, cudaStream_t stream) {
        GemmDesc d;
        d.M = M, d.N = N, d.K = K, d.A = X, d.lda = K, d.B = W, d.ldb = K, d.trans_b = true, d.C = Y, d.ldc = N;
        d.bias = bias;
        run(d, stream);
    }

private:
    DeviceBuffer workspace_;
};

}  // namespace srup
