// Every matrix multiply of the engine, on CUTLASS: the general GEMM (Gemm::run) and the kernel choice for the
// transformer's per-tile linears (cutlass_linear, see linear_backend.h). Sm80 kernels, compiled for sm_86, sm_89 and
// sm_120 (the pinned CUTLASS's SM120 collective builder takes only FP8/FP6/FP4 operands): tensor-core mma.sync
// 16x8x16 with float32 accumulation for BF16 inputs, SIMT for float32 inputs. A linear layer is layout TN (X
// row-major [M,K], W row-major [N,K]); its bias is the epilogue's source C with row stride 0 (beta 1), so the
// epilogue computes alpha * acc + bias with one rounding, as cuBLASLt's bias epilogue did.
// All kernels live in this one file: the same kernel type instantiated in two translation units exists twice on the
// device, and CUTLASS's one-time shared-memory setup for one copy would not cover a launch of the other.
#include "gemm.h"
#include "linear_backend.h"

#include <stdexcept>
#include <string>

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/device/gemm_universal.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle_streamk.h"

namespace srup {

namespace {

using cutlass::layout::ColumnMajor;
using cutlass::layout::RowMajor;
using Identity = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>;
using StreamK = cutlass::gemm::threadblock::ThreadblockSwizzleStreamK;

// false if the shape does not fit the kernel or the workspace is too small; throws if the kernel fails
template <class Op>
bool try_launch(const typename Op::Arguments& a, void* ws, size_t ws_bytes, cudaStream_t s) {
    if (Op::can_implement(a) != cutlass::Status::kSuccess) return false;
    if (Op::get_workspace_size(a) > ws_bytes) return false;
    Op op;
    const cutlass::Status st = op(a, ws, s);
    if (st != cutlass::Status::kSuccess) {
        // CUTLASS has taken the last error, but the stream still knows a lost device, which must be a CudaError
        SRUP_CUDA(cudaStreamSynchronize(s));
        throw std::runtime_error(std::string("CUTLASS GEMM failed: ") + cutlassGetStatusString(st));
    }
    return true;
}

template <class Op>
void launch(const typename Op::Arguments& a, void* ws, size_t ws_bytes, cudaStream_t s, const char* what) {
    if (!try_launch<Op>(a, ws, ws_bytes, s))
        throw std::runtime_error(std::string("CUTLASS cannot run the GEMM (") + what + ") M=" +
                                 std::to_string(a.problem_size.m()) + " N=" + std::to_string(a.problem_size.n()) +
                                 " K=" + std::to_string(a.problem_size.k()));
}

// BF16 (or FP16) A (row-major) times B (LayoutB: ColumnMajor = [N,K] rows, RowMajor = [K,N] rows), C in ElementC,
// float32 accumulation
template <class LayoutB, class ElementC, int TM, int TN, int TK, int WM, int WN, int WK, int Stages, class Swizzle,
          class E = cutlass::bfloat16_t>
struct Tc {
    static constexpr int kAlignC = 128 / cutlass::sizeof_bits<ElementC>::value;
    using Epi = cutlass::epilogue::thread::LinearCombination<ElementC, kAlignC, float, float>;
    using Op = cutlass::gemm::device::GemmUniversal<E, RowMajor, E, LayoutB, ElementC, RowMajor, float,
                                                    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
                                                    cutlass::gemm::GemmShape<TM, TN, TK>,
                                                    cutlass::gemm::GemmShape<WM, WN, WK>,
                                                    cutlass::gemm::GemmShape<16, 8, 16>, Epi, Swizzle, Stages, 8, 8>;

    static typename Op::Arguments args(const GemmDesc& d) {
        const bool batched = d.batch > 1;
        return typename Op::Arguments(
            batched ? cutlass::gemm::GemmUniversalMode::kBatched : cutlass::gemm::GemmUniversalMode::kGemm,
            cutlass::gemm::GemmCoord(d.M, d.N, d.K), batched ? d.batch : 1, {d.alpha, d.bias ? 1.0f : 0.0f},
            static_cast<const void*>(d.A), static_cast<const void*>(d.B),
            d.bias ? static_cast<const void*>(d.bias) : d.C, d.C, d.stride_a, d.stride_b,
            d.bias ? 0 : d.stride_c, d.stride_c, d.lda, d.ldb, d.bias ? 0 : d.ldc, d.ldc);
    }
    static bool try_run(const GemmDesc& d, void* ws, size_t ws_bytes, cudaStream_t s) {
        return try_launch<Op>(args(d), ws, ws_bytes, s);
    }
    static void run(const GemmDesc& d, void* ws, size_t ws_bytes, cudaStream_t s, const char* what) {
        launch<Op>(args(d), ws, ws_bytes, s, what);
    }
};

// float32 A [M,K] times B [K,N], both row-major, plain fp32 FMA (no TF32)
struct SimtF32 {
    using Epi = cutlass::epilogue::thread::LinearCombination<float, 1, float, float>;
    using Op = cutlass::gemm::device::GemmUniversal<float, RowMajor, float, RowMajor, float, RowMajor, float,
                                                    cutlass::arch::OpClassSimt, cutlass::arch::Sm50,
                                                    cutlass::gemm::GemmShape<128, 128, 8>,
                                                    cutlass::gemm::GemmShape<32, 64, 8>,
                                                    cutlass::gemm::GemmShape<1, 1, 1>, Epi, Identity, 2, 1, 1>;

    static void run(const GemmDesc& d, void* ws, size_t ws_bytes, cudaStream_t s) {
        const bool batched = d.batch > 1;
        typename Op::Arguments a(batched ? cutlass::gemm::GemmUniversalMode::kBatched
                                         : cutlass::gemm::GemmUniversalMode::kGemm,
                                 cutlass::gemm::GemmCoord(d.M, d.N, d.K), batched ? d.batch : 1, {d.alpha, 0.0f}, d.A,
                                 d.B, d.C, d.C, d.stride_a, d.stride_b, d.stride_c, d.stride_c, d.lda, d.ldb, d.ldc,
                                 d.ldc);
        launch<Op>(a, ws, ws_bytes, s, "float32");
    }
};

using bf16_t = cutlass::bfloat16_t;
// Linear layers, BF16 output (optional bias). The transformer's per-tile linears: the fastest per layer in the
// stand-alone benchmark (RTX 5090); data-parallel ...
using DP128x128 = Tc<ColumnMajor, bf16_t, 128, 128, 32, 64, 64, 32, 3, Identity>;
using DP128x256 = Tc<ColumnMajor, bf16_t, 128, 256, 32, 64, 64, 32, 3, Identity>;
using DP64x64 = Tc<ColumnMajor, bf16_t, 64, 64, 64, 32, 32, 64, 5, Identity>;
// ... and stream-K
using SK256x128 = Tc<ColumnMajor, bf16_t, 256, 128, 32, 64, 64, 32, 3, StreamK>;
using SK128x256 = Tc<ColumnMajor, bf16_t, 128, 256, 32, 64, 64, 32, 3, StreamK>;
using SK64x64 = Tc<ColumnMajor, bf16_t, 64, 64, 64, 32, 32, 64, 5, StreamK>;
// float32 output (attention scores, the VAE encoder's attention output linear)
using LinF32 = Tc<ColumnMajor, float, 128, 128, 32, 64, 64, 32, 3, Identity>;
// B in [K,N] rows: the VAE's attention probabilities times V (decoder 1024 rows, encoder 2048 rows per chunk; few
// output tiles over a long K, 16384, so stream-K; the faster of the two per row count on the RTX 5090)
using NnSmall = Tc<RowMajor, bf16_t, 64, 64, 64, 32, 32, 64, 5, StreamK>;
using NnLarge = Tc<RowMajor, bf16_t, 128, 128, 64, 64, 64, 64, 3, StreamK>;
// The same shapes with FP16 operands (the FP16 VAE's attention), float32 accumulation
using f16_t = cutlass::half_t;
using HDP128x128 = Tc<ColumnMajor, f16_t, 128, 128, 32, 64, 64, 32, 3, Identity, f16_t>;
using HDP64x64 = Tc<ColumnMajor, f16_t, 64, 64, 64, 32, 32, 64, 5, Identity, f16_t>;
using HLinF32 = Tc<ColumnMajor, float, 128, 128, 32, 64, 64, 32, 3, Identity, f16_t>;
using HNnSmall = Tc<RowMajor, f16_t, 64, 64, 64, 32, 32, 64, 5, StreamK, f16_t>;
using HNnLarge = Tc<RowMajor, f16_t, 128, 128, 64, 64, 64, 64, 3, StreamK, f16_t>;

}  // namespace

Gemm::Gemm(size_t workspace_bytes) {
    if (workspace_bytes) workspace_.alloc(workspace_bytes);
}

void Gemm::run(const GemmDesc& d, cudaStream_t stream, void* workspace, size_t workspace_bytes) {
    if (d.M == 0 || d.N == 0) return;
    SRUP_REQUIRE(d.beta == 0.0f, "gemm: beta must be 0");
    SRUP_REQUIRE(!(d.bias && d.out != OutType::BF16), "gemm: bias epilogue only with BF16 output");
    SRUP_REQUIRE(!(d.bias && d.batch > 1), "gemm: no bias in a batched GEMM");
    void* ws = workspace ? workspace : workspace_.get();
    const size_t wsb = workspace ? workspace_bytes : workspace_.bytes();
    if (d.in == InType::F32) {
        SRUP_REQUIRE(!d.trans_b && d.out == OutType::F32 && !d.bias, "gemm: float32 inputs need [K,N] B, F32 output");
        SimtF32::run(d, ws, wsb, stream);
        return;
    }
    if (d.in == InType::F16) {
        if (!d.trans_b) {
            SRUP_REQUIRE(d.out == OutType::BF16 && !d.bias && d.batch == 1, "gemm: [K,N] B only plain FP16 output");
            if (d.M <= 1024) HNnSmall::run(d, ws, wsb, stream, "NN FP16");
            else HNnLarge::run(d, ws, wsb, stream, "NN FP16");
        } else if (d.out == OutType::F32) {
            HLinF32::run(d, ws, wsb, stream, "TN FP16, float32 output");
        } else if (d.M < 128 || d.N < 128) {
            HDP64x64::run(d, ws, wsb, stream, "TN FP16 small");
        } else {
            HDP128x128::run(d, ws, wsb, stream, "TN FP16");
        }
        return;
    }
    if (!d.trans_b) {
        SRUP_REQUIRE(d.out == OutType::BF16 && !d.bias && d.batch == 1, "gemm: [K,N] B only plain BF16 output");
        if (d.M <= 1024) NnSmall::run(d, ws, wsb, stream, "NN");
        else NnLarge::run(d, ws, wsb, stream, "NN");
        return;
    }
    if (d.out == OutType::F32) {
        LinF32::run(d, ws, wsb, stream, "TN float32 output");
        return;
    }
    if (d.M < 128 || d.N < 128) DP64x64::run(d, ws, wsb, stream, "TN small");
    else DP128x128::run(d, ws, wsb, stream, "TN");
}

bool cutlass_linear(LinearBackend b, const bf16* X, const bf16* W, const bf16* bias, bf16* Y, int M, int N, int K,
                    void* ws, size_t ws_bytes, cudaStream_t s) {
    GemmDesc d;
    d.M = M, d.N = N, d.K = K, d.A = X, d.lda = K, d.B = W, d.ldb = K, d.trans_b = true, d.C = Y, d.ldc = N;
    d.bias = bias;
    const bool sk = b == LinearBackend::CutlassStreamK;
    // output layer (N = 64)
    if (N < 128) return sk ? SK64x64::try_run(d, ws, ws_bytes, s) : DP64x64::try_run(d, ws, ws_bytes, s);
    // patch embedding (K = 64): data-parallel 128 x 128 is the fastest of both families
    if (K < 256) return DP128x128::try_run(d, ws, ws_bytes, s);
    if (!sk) {
        // attention output and feed-forward out (N = model width): 128 x 256; qkv and feed-forward in: 128 x 128
        if (N <= 4096) return DP128x256::try_run(d, ws, ws_bytes, s);
        return DP128x128::try_run(d, ws, ws_bytes, s);
    }
    // attention output (N = K = model width): data-parallel 128 x 256 beat stream-K
    if (N == K) return DP128x256::try_run(d, ws, ws_bytes, s);
    // feed-forward in (N = 4 K): stream-K 128 x 256; qkv and feed-forward out: stream-K 256 x 128
    if (N >= 4 * K) return SK128x256::try_run(d, ws, ws_bytes, s);
    return SK256x128::try_run(d, ws, ws_bytes, s);
}

}  // namespace srup
