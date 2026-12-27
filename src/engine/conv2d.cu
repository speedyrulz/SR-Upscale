#include "conv2d.h"

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "cutlass/conv/conv2d_problem_size.h"
#include "cutlass/conv/device/implicit_gemm_convolution.h"
#include "cutlass/conv/kernel/default_conv2d_fprop.h"
#include "cutlass/conv/kernel/default_conv2d_fprop_with_broadcast.h"
#include "cutlass/conv/kernel/default_conv2d_dgrad.h"
#include "cutlass/conv/threadblock/threadblock_swizzle.h"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"

namespace srup {

namespace {

using Element = cutlass::bfloat16_t;
using Layout = cutlass::layout::TensorNHWC;
using EpilogueOp = cutlass::epilogue::thread::LinearCombination<Element, 8, float, float>;

using EpilogueOp32 = cutlass::epilogue::thread::LinearCombination<float, 4, float, float>;

// Epilogue for a convolution followed by a residual connection, with the separate kernels' roundings:
// BF16: z = bf16(float(res) + float(bf16(acc + bias))); float32: z = res + (acc + bias).
// The residual is the C (source) tensor and may be the output itself: each element is read before it is written by
// the same thread. The bias is the epilogue's broadcast vector.
template <typename Out, int N>
struct ResidualAddOp {
    static bool const kIsSingleSource = true;
    using ElementOutput = Out;
    using ElementC = Out;
    using ElementAccumulator = float;
    using ElementCompute = float;
    using ElementVector = Out;
    static int const kElementsPerAccess = N;
    static int const kCount = N;
    using FragmentAccumulator = cutlass::Array<float, N>;
    using FragmentCompute = cutlass::Array<float, N>;
    using FragmentC = cutlass::Array<Out, N>;
    using FragmentOutput = cutlass::Array<Out, N>;
    using ElementZ = Out;
    using ElementT = Out;
    using FragmentZ = cutlass::Array<Out, N>;
    using FragmentT = cutlass::Array<Out, N>;
    static bool const kIsHeavy = false;
    static bool const kStoreZ = true;
    static bool const kStoreT = false;
    struct Params {};

    CUTLASS_HOST_DEVICE ResidualAddOp(Params const&) {}
    CUTLASS_HOST_DEVICE bool is_source_needed() const { return true; }
    CUTLASS_HOST_DEVICE void set_k_partition(int, int) {}

    CUTLASS_DEVICE void operator()(FragmentZ& z, FragmentT&, FragmentAccumulator const& ab, FragmentC const& res,
                                   FragmentCompute const& bias) const {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < N; ++i) {
            const float h = __fadd_rn(ab[i], bias[i]);
            if constexpr (std::is_same_v<Out, float>) {
                z[i] = __fadd_rn(res[i], h);
            } else {
                z[i] = Out(__fadd_rn(static_cast<float>(res[i]), static_cast<float>(Out(h))));
            }
        }
    }
    CUTLASS_DEVICE void operator()(FragmentZ&, FragmentT&, FragmentAccumulator const&, FragmentCompute const&) const {}
};

template <cutlass::conv::IteratorAlgorithm Algo, typename TB, typename Warp, int Stages, typename Out>
struct ConvResKernel {
    using Kernel = typename cutlass::conv::kernel::DefaultConv2dFpropWithBroadcast<
        Element, Layout, Element, Layout, Out, Layout, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, TB,
        Warp, cutlass::gemm::GemmShape<16, 8, 16>, ResidualAddOp<Out, 128 / cutlass::sizeof_bits<Out>::value>,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<4>, Stages, cutlass::arch::OpMultiplyAdd,
        Algo>::Kernel;
    using Op = cutlass::conv::device::ImplicitGemmConvolution<Kernel>;
};

template <cutlass::conv::IteratorAlgorithm Algo, typename TB, typename Warp, int Stages, typename Out = Element,
          typename Epi = EpilogueOp>
struct ConvKernel {
    using Kernel = typename cutlass::conv::kernel::DefaultConv2dFprop<
        Element, Layout, Element, Layout, Out, Layout, float, cutlass::arch::OpClassTensorOp,
        cutlass::arch::Sm80, TB, Warp, cutlass::gemm::GemmShape<16, 8, 16>, Epi,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<4>, Stages, cutlass::arch::OpMultiplyAdd,
        Algo>::Kernel;
    using Op = cutlass::conv::device::ImplicitGemmConvolution<Kernel>;
};

// 3 stages (48 KiB of shared memory) let two threadblocks share an SM, which evens out the last wave; the
// stride-2 convolutions measured faster with 4. The stage count does not change the summation order.
constexpr int kBigStages = 3;

using BigOpt = ConvKernel<cutlass::conv::IteratorAlgorithm::kOptimized, cutlass::gemm::GemmShape<128, 128, 32>,
                          cutlass::gemm::GemmShape<64, 64, 32>, kBigStages>::Op;
using BigAna = ConvKernel<cutlass::conv::IteratorAlgorithm::kAnalytic, cutlass::gemm::GemmShape<128, 128, 32>,
                          cutlass::gemm::GemmShape<64, 64, 32>, kBigStages>::Op;
using SmallN = ConvKernel<cutlass::conv::IteratorAlgorithm::kOptimized, cutlass::gemm::GemmShape<128, 32, 32>,
                          cutlass::gemm::GemmShape<64, 32, 32>, 4>::Op;
using BigOpt32 = ConvKernel<cutlass::conv::IteratorAlgorithm::kOptimized, cutlass::gemm::GemmShape<128, 128, 32>,
                            cutlass::gemm::GemmShape<64, 64, 32>, kBigStages, float, EpilogueOp32>::Op;
using BigOpt32S4 = ConvKernel<cutlass::conv::IteratorAlgorithm::kOptimized, cutlass::gemm::GemmShape<128, 128, 32>,
                              cutlass::gemm::GemmShape<64, 64, 32>, 4, float, EpilogueOp32>::Op;
using BigAna32 = ConvKernel<cutlass::conv::IteratorAlgorithm::kAnalytic, cutlass::gemm::GemmShape<128, 128, 32>,
                            cutlass::gemm::GemmShape<64, 64, 32>, kBigStages, float, EpilogueOp32>::Op;
using SmallN32 = ConvKernel<cutlass::conv::IteratorAlgorithm::kOptimized, cutlass::gemm::GemmShape<128, 32, 32>,
                            cutlass::gemm::GemmShape<64, 32, 32>, 4, float, EpilogueOp32>::Op;

using ResOpt = ConvResKernel<cutlass::conv::IteratorAlgorithm::kOptimized, cutlass::gemm::GemmShape<128, 128, 32>,
                             cutlass::gemm::GemmShape<64, 64, 32>, kBigStages, Element>::Op;
using ResAna = ConvResKernel<cutlass::conv::IteratorAlgorithm::kAnalytic, cutlass::gemm::GemmShape<128, 128, 32>,
                             cutlass::gemm::GemmShape<64, 64, 32>, kBigStages, Element>::Op;
using ResOpt32 = ConvResKernel<cutlass::conv::IteratorAlgorithm::kOptimized, cutlass::gemm::GemmShape<128, 128, 32>,
                               cutlass::gemm::GemmShape<64, 64, 32>, kBigStages, float>::Op;
using ResAna32 = ConvResKernel<cutlass::conv::IteratorAlgorithm::kAnalytic, cutlass::gemm::GemmShape<128, 128, 32>,
                               cutlass::gemm::GemmShape<64, 64, 32>, kBigStages, float>::Op;

// ---- FP16 operands, FP16 accumulator (Conv2dArgs::f16) ----------------------------------------------------------
// The tensor cores sum FP16 products into an FP16 accumulator; the epilogue turns the accumulator into float32 and
// adds the bias (and the residual) there, then rounds once to the output type.
using EH = cutlass::half_t;
using EpiH = cutlass::epilogue::thread::LinearCombination<EH, 8, EH, float>;
using EpiH32 = cutlass::epilogue::thread::LinearCombination<float, 4, EH, float>;

// z = Out(res + (float(acc) + bias)), one rounding (FP16 output) or none (float32 output).
template <typename Out, int N>
struct ResidualAddOpH {
    static bool const kIsSingleSource = true;
    using ElementOutput = Out;
    using ElementC = Out;
    using ElementAccumulator = EH;
    using ElementCompute = float;
    using ElementVector = Out;
    static int const kElementsPerAccess = N;
    static int const kCount = N;
    using FragmentAccumulator = cutlass::Array<EH, N>;
    using FragmentCompute = cutlass::Array<float, N>;
    using FragmentC = cutlass::Array<Out, N>;
    using FragmentOutput = cutlass::Array<Out, N>;
    using ElementZ = Out;
    using ElementT = Out;
    using FragmentZ = cutlass::Array<Out, N>;
    using FragmentT = cutlass::Array<Out, N>;
    static bool const kIsHeavy = false;
    static bool const kStoreZ = true;
    static bool const kStoreT = false;
    struct Params {};

    CUTLASS_HOST_DEVICE ResidualAddOpH(Params const&) {}
    CUTLASS_HOST_DEVICE bool is_source_needed() const { return true; }
    CUTLASS_HOST_DEVICE void set_k_partition(int, int) {}

    CUTLASS_DEVICE void operator()(FragmentZ& z, FragmentT&, FragmentAccumulator const& ab, FragmentC const& res,
                                   FragmentCompute const& bias) const {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < N; ++i) {
            const float h = __fadd_rn(static_cast<float>(ab[i]), bias[i]);
            z[i] = Out(__fadd_rn(static_cast<float>(res[i]), h));
        }
    }
    CUTLASS_DEVICE void operator()(FragmentZ&, FragmentT&, FragmentAccumulator const&, FragmentCompute const&) const {}
};

template <cutlass::conv::IteratorAlgorithm Algo, typename TB, typename Warp, int Stages, typename Out = EH,
          typename Epi = EpiH>
struct ConvKernelH {
    using Kernel = typename cutlass::conv::kernel::DefaultConv2dFprop<
        EH, Layout, EH, Layout, Out, Layout, EH, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, TB, Warp,
        cutlass::gemm::GemmShape<16, 8, 16>, Epi, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<4>, Stages,
        cutlass::arch::OpMultiplyAdd, Algo>::Kernel;
    using Op = cutlass::conv::device::ImplicitGemmConvolution<Kernel>;
};

template <cutlass::conv::IteratorAlgorithm Algo, typename TB, typename Warp, int Stages, typename Out>
struct ConvResKernelH {
    using Kernel = typename cutlass::conv::kernel::DefaultConv2dFpropWithBroadcast<
        EH, Layout, EH, Layout, Out, Layout, EH, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, TB, Warp,
        cutlass::gemm::GemmShape<16, 8, 16>, ResidualAddOpH<Out, 128 / cutlass::sizeof_bits<Out>::value>,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<4>, Stages, cutlass::arch::OpMultiplyAdd,
        Algo>::Kernel;
    using Op = cutlass::conv::device::ImplicitGemmConvolution<Kernel>;
};

using TB128 = cutlass::gemm::GemmShape<128, 128, 32>;
using W64 = cutlass::gemm::GemmShape<64, 64, 32>;
constexpr auto kOpt = cutlass::conv::IteratorAlgorithm::kOptimized;
constexpr auto kAna = cutlass::conv::IteratorAlgorithm::kAnalytic;

using HBigOpt = ConvKernelH<kOpt, TB128, W64, kBigStages>::Op;
using HBigAna = ConvKernelH<kAna, TB128, W64, kBigStages>::Op;
using HSmallN = ConvKernelH<kOpt, cutlass::gemm::GemmShape<128, 32, 32>, cutlass::gemm::GemmShape<64, 32, 32>, 4>::Op;
using HBigOpt32 = ConvKernelH<kOpt, TB128, W64, kBigStages, float, EpiH32>::Op;
using HBigOpt32S4 = ConvKernelH<kOpt, TB128, W64, 4, float, EpiH32>::Op;
using HBigAna32 = ConvKernelH<kAna, TB128, W64, kBigStages, float, EpiH32>::Op;
using HSmallN32 = ConvKernelH<kOpt, cutlass::gemm::GemmShape<128, 32, 32>, cutlass::gemm::GemmShape<64, 32, 32>, 4,
                              float, EpiH32>::Op;
using HResOpt = ConvResKernelH<kOpt, TB128, W64, kBigStages, EH>::Op;
using HResAna = ConvResKernelH<kAna, TB128, W64, kBigStages, EH>::Op;
using HResOpt32 = ConvResKernelH<kOpt, TB128, W64, kBigStages, float>::Op;
using HResAna32 = ConvResKernelH<kAna, TB128, W64, kBigStages, float>::Op;

// The FP16 kernels with a K step of 64: about 3 % faster than 128x128x32 on the stride-1 layers with at least 64
// input channels (measured in the VAE, RTX 5090: decode 34.3 against 35.2 ms of convolutions per 1024 tile); the
// stride-2 and narrow-input layers keep 128x128x32.
using TB128K64 = cutlass::gemm::GemmShape<128, 128, 64>;
using W64K64 = cutlass::gemm::GemmShape<64, 64, 64>;
using HDeepOpt = ConvKernelH<kOpt, TB128K64, W64K64, 3>::Op;
using HDeepOpt32 = ConvKernelH<kOpt, TB128K64, W64K64, 3, float, EpiH32>::Op;
using HDeepResOpt = ConvResKernelH<kOpt, TB128K64, W64K64, 3, EH>::Op;
using HDeepResOpt32 = ConvResKernelH<kOpt, TB128K64, W64K64, 3, float>::Op;
inline bool f16_deep(const Conv2dArgs& a) { return a.stride == 1 && a.C >= 64 && a.K > 32; }

// Convolution + bias + residual (Conv2dArgs::res / res32).
template <typename Op>
cutlass::Status try_run_res(const Conv2dArgs& a, cudaStream_t stream) {
    cutlass::conv::Conv2dProblemSize ps(a.N, a.H, a.W, a.C, a.K, a.R, a.S, a.P, a.Q, a.pad_top < 0 ? a.pad : a.pad_top,
                                        a.pad, a.stride, a.stride, 1, 1, cutlass::conv::Mode::kCrossCorrelation, 1, 1);
    Layout lx = Layout::packed({a.N, a.H, a.W, a.C});
    Layout lw = Layout::packed({a.K, a.R, a.S, a.C});
    Layout ly = Layout::packed({a.N, a.P, a.Q, a.K});
    using Out = typename Op::ElementC;
    constexpr bool f32 = std::is_same_v<Out, float>;
    const void* bias = f32 ? static_cast<const void*>(a.bias32) : static_cast<const void*>(a.bias);
    const void* res = f32 ? static_cast<const void*>(a.res32) : static_cast<const void*>(a.res);
    void* y = f32 ? static_cast<void*>(a.y32) : static_cast<void*>(a.y);
    using In = typename Op::ElementA;  // BF16 or FP16 (the bits are in the 16-bit buffers)
    typename Op::Arguments args(ps, {reinterpret_cast<In*>(const_cast<bf16*>(a.x)), lx},
                                {reinterpret_cast<In*>(const_cast<bf16*>(a.w)), lw},
                                {static_cast<Out*>(const_cast<void*>(res)), ly}, {static_cast<Out*>(y), ly}, {},
                                cutlass::conv::SplitKMode::kSerial, const_cast<void*>(bias), nullptr, 0, 0);
    Op op;
    cutlass::Status st = op.can_implement(args);
    if (st != cutlass::Status::kSuccess) return st;
    SRUP_REQUIRE(op.get_workspace_size(args) == 0, "conv2d: unexpected workspace requirement");
    st = op.initialize(args, nullptr, stream);
    if (st != cutlass::Status::kSuccess) return st;
    return op(stream);
}

template <typename Op>
cutlass::Status try_run(const Conv2dArgs& a, cudaStream_t stream) {
    cutlass::conv::Conv2dProblemSize ps(a.N, a.H, a.W, a.C, a.K, a.R, a.S, a.P, a.Q, a.pad_top < 0 ? a.pad : a.pad_top,
                                        a.pad, a.stride, a.stride, 1, 1, cutlass::conv::Mode::kCrossCorrelation, 1, 1);
    Layout lx = Layout::packed({a.N, a.H, a.W, a.C});
    Layout lw = Layout::packed({a.K, a.R, a.S, a.C});
    Layout ly = Layout::packed({a.N, a.P, a.Q, a.K});
    // Bias is read as a C tensor whose spatial strides are zero, so every output pixel sees bias[k].
    Layout lb{Layout::Stride(0)};
    using Out = typename Op::ElementC;
    constexpr bool f32 = std::is_same_v<Out, float>;
    const void* bias = f32 ? static_cast<const void*>(a.bias32) : static_cast<const void*>(a.bias);
    void* y = f32 ? static_cast<void*>(a.y32) : static_cast<void*>(a.y);
    float beta = bias ? 1.0f : 0.0f;
    using In = typename Op::ElementA;
    typename Op::Arguments args{
        ps,
        {reinterpret_cast<In*>(const_cast<bf16*>(a.x)), lx},
        {reinterpret_cast<In*>(const_cast<bf16*>(a.w)), lw},
        {static_cast<Out*>(const_cast<void*>(bias ? bias : y)), bias ? lb : ly},
        {static_cast<Out*>(y), ly},
        {1.0f, beta}};
    Op op;
    cutlass::Status st = op.can_implement(args);
    if (st != cutlass::Status::kSuccess) return st;
    SRUP_REQUIRE(op.get_workspace_size(args) == 0, "conv2d: unexpected workspace requirement");
    st = op.initialize(args, nullptr, stream);
    if (st != cutlass::Status::kSuccess) return st;
    st = op(stream);
    return st;
}

// Nearest 2x upsampling followed by a 3x3 convolution (pad 1), computed as a stride-2 transposed convolution with
// a 4x4 kernel: CUTLASS strided dgrad, which runs the four output phases (2x2 taps each) as separate GEMM tiles and
// writes each phase's pixels to their places in the output.
template <cutlass::conv::IteratorAlgorithm Algo, typename E = Element, typename Acc = float, typename Epi = EpilogueOp,
          typename TB = cutlass::gemm::GemmShape<128, 128, 32>, typename W = cutlass::gemm::GemmShape<64, 64, 32>,
          int Stages = 4>
struct UpKernel {
    using Kernel = typename cutlass::conv::kernel::DefaultConv2dDgrad<
        E, Layout, E, Layout, E, Layout, Acc, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, TB, W,
        cutlass::gemm::GemmShape<16, 8, 16>, Epi, cutlass::conv::threadblock::StridedDgradIdentityThreadblockSwizzle<4>,
        Stages, cutlass::arch::OpMultiplyAdd, Algo, cutlass::conv::StrideSupport::kStrided>::Kernel;
    using Op = cutlass::conv::device::ImplicitGemmConvolution<Kernel>;
};
using UpOpt = UpKernel<cutlass::conv::IteratorAlgorithm::kOptimized>::Op;
using UpAna = UpKernel<cutlass::conv::IteratorAlgorithm::kAnalytic>::Op;
using HUpOpt = UpKernel<cutlass::conv::IteratorAlgorithm::kOptimized, EH, EH, EpiH>::Op;
using HUpAna = UpKernel<cutlass::conv::IteratorAlgorithm::kAnalytic, EH, EH, EpiH>::Op;
// FP16 upsampling in 256x128x32 tiles: 4.72 against 4.86 ms per 1024 decode (128x128x32, 4 stages)
using HUpOpt256 = UpKernel<cutlass::conv::IteratorAlgorithm::kOptimized, EH, EH, EpiH, cutlass::gemm::GemmShape<256, 128, 32>,
                           cutlass::gemm::GemmShape<64, 64, 32>, 3>::Op;

template <typename Op>
cutlass::Status try_run_up(const UpConv2xArgs& a, cudaStream_t stream) {
    // dgrad names: dx [1, 2H, 2W, Cout] (output), dy [1, H, W, Cin] (input), filter [Cin, 4, 4, Cout]
    cutlass::conv::Conv2dProblemSize ps(1, 2 * a.H, 2 * a.W, a.Cout, a.Cin, 4, 4, a.H, a.W, 1, 1, 2, 2, 1, 1,
                                        cutlass::conv::Mode::kCrossCorrelation, 1, 1);
    Layout ldy = Layout::packed({1, a.H, a.W, a.Cin});
    Layout lw = Layout::packed({a.Cin, 4, 4, a.Cout});
    Layout ldx = Layout::packed({1, 2 * a.H, 2 * a.W, a.Cout});
    Layout lb{Layout::Stride(0)};
    using E = typename Op::ElementA;
    typename Op::Arguments args{ps,
                                {reinterpret_cast<E*>(const_cast<bf16*>(a.x)), ldy},
                                {reinterpret_cast<E*>(const_cast<bf16*>(a.w4)), lw},
                                {reinterpret_cast<E*>(const_cast<bf16*>(a.bias)), lb},
                                {reinterpret_cast<E*>(a.y), ldx},
                                {1.0f, 1.0f}};
    Op op;
    cutlass::Status st = op.can_implement(args);
    if (st != cutlass::Status::kSuccess) return st;
    SRUP_REQUIRE(op.get_workspace_size(args) == 0, "upconv2x: unexpected workspace requirement");
    st = op.initialize(args, nullptr, stream);
    if (st != cutlass::Status::kSuccess) return st;
    return op(stream);
}

// Blocks of one full wave of the kernel on the current device, cached per device ordinal (several devices, of
// different SM counts and architectures, run at the same time from threads of their own).
template <typename Op>
int wave_of() {
    using K = typename Op::UnderlyingKernel;
    constexpr int kDevices = 64;
    static std::atomic<int> waves[kDevices];  // zero: not measured yet
    int dev = 0;
    SRUP_CUDA(cudaGetDevice(&dev));
    const bool cacheable = dev >= 0 && dev < kDevices;
    if (cacheable) {
        const int w = waves[dev].load(std::memory_order_relaxed);
        if (w > 0) return w;
    }
    const int smem = int(sizeof(typename K::SharedStorage));
    if (smem >= (48 << 10))
        SRUP_CUDA(cudaFuncSetAttribute(cutlass::Kernel<K>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    int per_sm = 0;
    SRUP_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, cutlass::Kernel<K>, K::kThreadCount, smem));
    int sms = 0;
    SRUP_CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    const int wave = std::max(1, per_sm) * sms;
    if (cacheable) waves[dev].store(wave, std::memory_order_relaxed);
    return wave;
}

}  // namespace

namespace {
ConvLaunchShape launch_shape_f16(const Conv2dArgs& a) {
    ConvLaunchShape r;
    if (f16_deep(a)) {
        if (a.res || a.res32) r.wave = a.y32 ? wave_of<HDeepResOpt32>() : wave_of<HDeepResOpt>();
        else r.wave = a.y32 ? wave_of<HDeepOpt32>() : wave_of<HDeepOpt>();
        return r;
    }
    if (a.res || a.res32) {
        r.wave = a.y32 ? wave_of<HResOpt32>() : wave_of<HResOpt>();
    } else if (a.K <= 32) {
        r.tile_n = 32;
        r.wave = a.y32 ? wave_of<HSmallN32>() : wave_of<HSmallN>();
    } else {
        r.wave = a.y32 ? (a.stride == 2 ? wave_of<HBigOpt32S4>() : wave_of<HBigOpt32>()) : wave_of<HBigOpt>();
    }
    return r;
}

// Before a failure is reported: CUTLASS has taken the last error, but the stream still knows a lost device, which must
// be a CudaError.
void check_lost(cutlass::Status st, cudaStream_t stream) {
    if (st != cutlass::Status::kSuccess) SRUP_CUDA(cudaStreamSynchronize(stream));
}

template <typename Opt, typename Ana>
cutlass::Status run_either(const Conv2dArgs& a, cudaStream_t stream) {
    cutlass::Status st = try_run<Opt>(a, stream);
    if (st != cutlass::Status::kSuccess) st = try_run<Ana>(a, stream);
    return st;
}

void conv2d_f16(const Conv2dArgs& a, cudaStream_t stream) {
    cutlass::Status st;
    const char* what = "conv2d (FP16)";
    const bool deep = f16_deep(a);
    if (a.res || a.res32) {
        SRUP_REQUIRE(a.y32 ? (a.res32 && a.bias32) : (a.res && a.bias), "conv2d: residual needs bias and output of its type");
        if (deep) st = a.y32 ? try_run_res<HDeepResOpt32>(a, stream) : try_run_res<HDeepResOpt>(a, stream);
        else st = a.y32 ? try_run_res<HResOpt32>(a, stream) : try_run_res<HResOpt>(a, stream);
        if (st != cutlass::Status::kSuccess) st = a.y32 ? try_run_res<HResAna32>(a, stream) : try_run_res<HResAna>(a, stream);
        what = "conv2d with residual (FP16)";
    } else if (a.y32) {
        st = cutlass::Status::kErrorNotSupported;
        if (a.K <= 32) st = try_run<HSmallN32>(a, stream);
        else if (deep) st = try_run<HDeepOpt32>(a, stream);
        if (st != cutlass::Status::kSuccess)
            st = a.stride == 2 ? run_either<HBigOpt32S4, HBigAna32>(a, stream) : run_either<HBigOpt32, HBigAna32>(a, stream);
        what = "conv2d (FP16, float32 output)";
    } else {
        st = cutlass::Status::kErrorNotSupported;
        if (a.K <= 32) st = try_run<HSmallN>(a, stream);
        else if (deep) st = try_run<HDeepOpt>(a, stream);
        if (st != cutlass::Status::kSuccess) st = run_either<HBigOpt, HBigAna>(a, stream);
    }
    check_lost(st, stream);
    if (st != cutlass::Status::kSuccess)
        throw std::runtime_error(std::string("CUTLASS ") + what + " failed: " + cutlassGetStatusString(st) +
                                 " (C=" + std::to_string(a.C) + " K=" + std::to_string(a.K) + ")");
    SRUP_CHECK_LAUNCH();
}
}  // namespace

ConvLaunchShape conv2d_launch_shape(const Conv2dArgs& a) {
    if (a.f16) return launch_shape_f16(a);
    ConvLaunchShape r;
    if (a.res || a.res32) {
        r.wave = a.y32 ? wave_of<ResOpt32>() : wave_of<ResOpt>();
    } else if (a.K <= 32) {
        r.tile_n = 32;
        r.wave = a.y32 ? wave_of<SmallN32>() : wave_of<SmallN>();
    } else {
        r.wave = a.y32 ? (a.stride == 2 ? wave_of<BigOpt32S4>() : wave_of<BigOpt32>()) : wave_of<BigOpt>();
    }
    return r;
}

void upconv2x_bf16(const UpConv2xArgs& a, cudaStream_t stream) {
    SRUP_REQUIRE(a.Cin % 8 == 0 && a.Cout % 8 == 0 && a.bias, "upconv2x: Cin and Cout must be multiples of 8, bias needed");
    cutlass::Status st = a.f16 ? try_run_up<HUpOpt256>(a, stream) : try_run_up<UpOpt>(a, stream);
    if (st != cutlass::Status::kSuccess && a.f16) st = try_run_up<HUpOpt>(a, stream);
    if (st != cutlass::Status::kSuccess) st = a.f16 ? try_run_up<HUpAna>(a, stream) : try_run_up<UpAna>(a, stream);
    check_lost(st, stream);
    if (st != cutlass::Status::kSuccess)
        throw std::runtime_error(std::string("CUTLASS upconv2x failed: ") + cutlassGetStatusString(st) +
                                 " (Cin=" + std::to_string(a.Cin) + " Cout=" + std::to_string(a.Cout) + ")");
    SRUP_CHECK_LAUNCH();
}

void conv2d_bf16(const Conv2dArgs& a, cudaStream_t stream) {
    SRUP_REQUIRE(a.C % 8 == 0 && a.K % 8 == 0, "conv2d: C and K must be multiples of 8");
    if (a.f16) {
        conv2d_f16(a, stream);
        return;
    }
    cutlass::Status st;
    if (a.res || a.res32) {
        SRUP_REQUIRE(a.y32 ? (a.res32 && a.bias32) : (a.res && a.bias), "conv2d: residual needs bias and output of its type");
        if (a.y32) {
            st = try_run_res<ResOpt32>(a, stream);
            if (st != cutlass::Status::kSuccess) st = try_run_res<ResAna32>(a, stream);
        } else {
            st = try_run_res<ResOpt>(a, stream);
            if (st != cutlass::Status::kSuccess) st = try_run_res<ResAna>(a, stream);
        }
        check_lost(st, stream);
        if (st != cutlass::Status::kSuccess)
            throw std::runtime_error(std::string("CUTLASS conv2d with residual failed: ") + cutlassGetStatusString(st) +
                                     " (C=" + std::to_string(a.C) + " K=" + std::to_string(a.K) + ")");
        SRUP_CHECK_LAUNCH();
        return;
    }
    if (a.y32) {
        if (a.K <= 32) {
            st = try_run<SmallN32>(a, stream);
            if (st == cutlass::Status::kSuccess) {
                SRUP_CHECK_LAUNCH();
                return;
            }
        }
        st = a.stride == 2 ? try_run<BigOpt32S4>(a, stream) : try_run<BigOpt32>(a, stream);
        if (st != cutlass::Status::kSuccess) st = try_run<BigAna32>(a, stream);
        check_lost(st, stream);
        if (st != cutlass::Status::kSuccess)
            throw std::runtime_error(std::string("CUTLASS conv2d (float32 output) failed: ") +
                                     cutlassGetStatusString(st) + " (C=" + std::to_string(a.C) +
                                     " K=" + std::to_string(a.K) + ")");
        SRUP_CHECK_LAUNCH();
        return;
    }
    if (a.K <= 32) {
        st = try_run<SmallN>(a, stream);
        if (st == cutlass::Status::kSuccess) {
            SRUP_CHECK_LAUNCH();
            return;
        }
    }
    st = try_run<BigOpt>(a, stream);
    if (st != cutlass::Status::kSuccess) st = try_run<BigAna>(a, stream);
    check_lost(st, stream);
    if (st != cutlass::Status::kSuccess)
        throw std::runtime_error(std::string("CUTLASS conv2d failed: ") + cutlassGetStatusString(st) + " (C=" +
                                 std::to_string(a.C) + " K=" + std::to_string(a.K) + ")");
    SRUP_CHECK_LAUNCH();
}

}  // namespace srup
