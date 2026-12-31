// Flux autoencoder (16 latent channels) on the GPU, NHWC, CUTLASS convolutions in one of two precisions:
// - Fp16 (the default): FP16 operands with an FP16 accumulator (twice the tensor-core rate of float32 accumulation on
//   GeForce cards), the bias and residual added in float32; the decoder's activations in FP16; the mid-block
//   attention with FP16 operands and float32 accumulation, its scores and softmax in float32.
// - Bf16: BF16 operands with float32 accumulation; the decoder follows the reference's BF16 autocast. Kept so that
//   earlier results can be reproduced byte for byte.
// In both, the encoder keeps its activations in float32 (each convolution rounds only its input to 16 bits), its
// input pixels are rounded to BF16 as the reference does, and the GroupNorm statistics are float32/double.
#pragma once

#include <array>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "conv2d.h"
#include "device.h"
#include "gemm.h"
#include "kernels.h"
#include "model_info.h"
#include "taef1.h"

namespace srup {

class SafeTensors;
class SafeTensorsWriter;

struct ConvW {
    DeviceBuffer w;  // [K, R, S, Cpad] BF16
    DeviceBuffer b;    // [Kpad] BF16
    DeviceBuffer b32;  // [Kpad] float32 copy (convolutions with float32 output)
    int C = 0, Cpad = 0, K = 0, Kpad = 0, R = 0, S = 0;
};
struct NormW {
    DeviceBuffer gamma, beta;  // float32 copies of the BF16 values
    int C = 0;
};
struct ResnetW {
    NormW norm1, norm2;
    ConvW conv1, conv2;
    bool has_shortcut = false;
    ConvW shortcut;
};
struct AttnW {
    NormW norm;
    DeviceBuffer qkv_w;  // [3*C, C]
    DeviceBuffer qkv_b;  // [3*C]
    DeviceBuffer out_w;  // [C, C]
    DeviceBuffer out_b;  // [C]
    int C = 0;
};

enum class VaePrecision { Fp16, Bf16 };
const char* vae_precision_name(VaePrecision p);  // "fp16", "bf16"

class Vae {
public:
    static constexpr float kScaling = 0.3611f;

    explicit Vae(const std::filesystem::path& file, VaePrecision p = VaePrecision::Fp16);
    Vae() = default;  // two-phase form, as Transformer
    void open(const std::filesystem::path& file, VaePrecision p = VaePrecision::Fp16);
    ~Vae();

    const VaeInfo& info() const { return info_; }
    bool tiny() const { return tiny_ != nullptr; }  // a TAEF1 file
    VaePrecision precision() const { return f16_ ? VaePrecision::Fp16 : VaePrecision::Bf16; }

    // rgb: device fp32 planar [3, H, W] in [0,1] (H, W multiples of 8).
    // mode_out: BF16 planar [16, H/8, W/8]; lq_out: float32 planar latent * 0.3611.
    void encode(const float* rgb, int H, int W, bf16* mode_out, float* lq_out, cudaStream_t stream);
    // z: device fp32 planar [16, h, w] (scaled latent); rgb_out: fp32 planar [3, 8h, 8w] in [0,1]. With bf16_out
    // set, the output goes there instead (rgb_out unused): 16-bit planar [3, 8h, 8w] holding clamp(v, -1, 1) in the
    // VAE's precision (BF16 or FP16 bits), from which (v + 1) * 0.5 in float32 gives rgb_out's values exactly (half
    // the size, lossless).
    void decode(const float* z, int h, int w, float* rgb_out, cudaStream_t stream, bf16* bf16_out = nullptr);

    size_t weight_bytes() const { return weight_bytes_; }
    void release_scratch();
    // The activation memory, by default the VAE's own; the upscaler gives the VAE and the transformer the same one.
    void set_arena(std::shared_ptr<SharedArena> a) {
        if (tiny_) tiny_->set_arena(a);
        arena_ = std::move(a);
    }
    SharedArena& arena() { return *arena_; }
    // Optional "exact input" encoder: the first convolution sees the float32 pixels (high + low BF16 parts)
    // instead of BF16-rounded ones, as the reference does. Off by default.
    void set_exact_input(bool on);
    bool exact_input() const { return exact_input_; }

    // Test aid: when set, encode() stores each stage's activation (float32 NHWC) under its diffusers module name.
    void set_debug_dump(SafeTensorsWriter* w) { dbg_ = w; }
    // Test aid: when on, encode() and decode() count the values that are not finite in every convolution, attention
    // and output tensor; nonfinite() returns the count since the last call to it (it synchronizes).
    void set_check_finite(bool on) { check_finite_ = on; }
    unsigned long long nonfinite();

    // Test aid: when on, encode() and decode() time every operation with CUDA events; take_profile() returns the
    // operations of the last call (name, category, milliseconds, arithmetic work in FLOP).
    struct ProfileEntry {
        std::string name, cat;
        double ms = 0, flop = 0;
    };
    void set_profile(bool on) { profile_ = on; }
    std::vector<ProfileEntry> take_profile();

private:
    CancelPoints cancel_points_{6};
    struct Act {
        bf16* p;
        int H, W, C;
    };
    struct Act32 {
        float* p;
        int H, W, C;
    };
    void load(const SafeTensors& st);
    void resnet32(const ResnetW& r, Act32& x, GnAct act, cudaStream_t stream);
    void attention32(const AttnW& a, Act32& x, cudaStream_t stream);
    const bf16* attention_core(const AttnW& a, const bf16* t, int L, int chunk, cudaStream_t stream);
    void tap32(const std::string& name, const float* p, int H, int W, int C, cudaStream_t stream);
    void resnet(const ResnetW& r, Act& x, GnAct act, cudaStream_t stream);
    void attention(const AttnW& a, Act& x, bool round_gn, cudaStream_t stream);
    void encode_pass(const float* rgb, int H, int W, bf16* mode_out, float* lq_out, cudaStream_t stream);
    void decode_pass(const float* z, int h, int w, float* rgb_out, bf16* bf16_out, cudaStream_t stream);
    template <typename T>
    void gn_stats(const T* x, int H, int W, int C, const NormW& n, cudaStream_t stream);
    // Convolution whose BF16 input is prepared per band of rows from src: GroupNorm apply (+ SiLU) with the
    // statistics in gn_, float32 -> BF16, or nothing (src is the BF16 input, one launch). Each band of output rows
    // reads its input rows plus the halo the kernel needs; the result equals the whole-tensor convolution bit for
    // bit (the same kernel and summation order for every output element). res: residual (see Conv2dArgs).
    enum class Prep { None, Gn, ToBf16 };
    void conv_banded(const ConvW& cw, Prep prep, const void* src, bool src32, GnAct act, int H, int W, void* out,
                     bool out32, int P, int Q, int pad, int stride, const void* res, cudaStream_t stream);
    // precision dispatch for the 16-bit activations (BF16 or FP16 bits in bf16-typed buffers)
    void gn_apply16(const void* x, bool x32, bf16* y, int n, int C, GnAct act, cudaStream_t stream);
    void linear16(const bf16* X, const DeviceBuffer& W, const DeviceBuffer& b, bf16* Y, int M, int N, int K,
                  cudaStream_t stream);
    void check16(const void* p, size_t n, cudaStream_t stream);
    int band_rows_for(const ConvLaunchShape& ls, const Conv2dArgs& a, int H, int P, size_t in_row_bytes) const;
    void check32(const float* p, size_t n, cudaStream_t stream);
    int band_rows(const Conv2dArgs& a, int H, int P, size_t in_row_bytes) const;

    // Activation memory: one arena. The first call of each kind and size runs a planning pass of the same code
    // with no kernel launches, which records every tensor's size and lifetime in program order; offsets are then
    // assigned once (largest first, lowest non-overlapping offset), so the layout is a function of the call's kind
    // and size alone. Real passes take the n-th allocation's planned offset.
    static constexpr size_t kArenaAlign = 256;
    static constexpr size_t kBandBytes = size_t(32) << 20;  // inputs larger than this are prepared in bands
                                                            // (two buffers of half this size)
    static constexpr uintptr_t kPlanBase = uintptr_t(1) << 44;
    struct Rec {
        size_t bytes;
        long long t0, t1;  // allocation and release times in the planning pass
        size_t off;
    };
    struct Plan {
        std::vector<size_t> off, bytes;
        size_t total = 0;
    };
    static Plan assign_offsets(std::vector<Rec> recs);
    void* aalloc(size_t bytes);
    void afree(const void* p);
    template <typename T>
    T* alloc(size_t count) {
        return static_cast<T*>(aalloc(count * sizeof(T)));
    }
    bool live() const { return !plan_; }
    void run_planned(int kind, int H, int W, cudaStream_t stream, const std::function<void()>& pass);
    void tap(const std::string& name, const bf16* p, int H, int W, int C, cudaStream_t stream);

    VaeInfo info_;
    size_t weight_bytes_ = 0;
    bool f16_ = true;  // VaePrecision::Fp16
    bool check_finite_ = false;
    DeviceBuffer nonfinite_;  // unsigned long long counter

    // encoder
    ConvW enc_conv_in, enc_conv_out;
    ConvW enc_conv_in_split_;  // enc_conv_in with its weights repeated in input channels 3-5
    bool exact_input_ = false;
    std::vector<std::vector<ResnetW>> enc_down;  // 4 x 2
    std::vector<ConvW> enc_downsample;           // 3
    ResnetW enc_mid1, enc_mid2;
    AttnW enc_attn;
    NormW enc_norm_out;
    // decoder (diffusers order: up_blocks 0..3)
    ConvW dec_conv_in, dec_conv_out;
    ResnetW dec_mid1, dec_mid2;
    AttnW dec_attn;
    std::vector<std::vector<ResnetW>> dec_up;  // 4 x 3
    std::vector<ConvW> dec_upsample;           // 3
    NormW dec_norm_out;

    std::shared_ptr<SharedArena> arena_ = std::make_shared<SharedArena>();
    char* base_ = nullptr;  // the arena during a real pass
    bool plan_ = false;
    std::vector<Rec> recs_;  // planning pass
    long long clock_ = 0;
    size_t next_ = 0;  // index of the next allocation in the current pass
    std::map<std::array<int, 3>, Plan> plans_;
    const Plan* cur_ = nullptr;
    cudaStream_t side_[2] = {nullptr, nullptr};  // banded convolutions
    cudaEvent_t fork_ev_[3] = {nullptr, nullptr, nullptr};
    GroupNormScratch gn_;
    std::unique_ptr<Gemm> gemm_;  // the Flux VAE's attention (not made for TAEF1); its workspace is in the arena
    std::unique_ptr<TinyVae> tiny_;  // a TAEF1 file: encode and decode run there
    SafeTensorsWriter* dbg_ = nullptr;

    // profiling: a mark opens an interval that the next mark closes
    void pm(const std::string& name, const char* cat, cudaStream_t stream, double flop = 0);
    void pm_reset();
    bool profile_ = false;
    std::string where_;
    std::vector<ProfileEntry> marks_;
    std::vector<cudaEvent_t> events_;
    size_t events_used_ = 0;
};

}  // namespace srup
