#include "api_memory.h"

#include <algorithm>

#include "dit.h"
#include "flash_pipeline.h"
#include "int8_attention.h"
#include "linear_backend.h"
#include "w8a8.h"

namespace srup {

namespace {
constexpr uint64_t kMiB = 1ull << 20;
constexpr int kMaxTile = kMaxTileOut;
constexpr int kPatch = 64;      // 2 x 2 x 16
constexpr int kHeadDim = 128;
// measured (engine allocations, RTX 5090, both VAE files): VAE weights with the 4x4 upsample kernels and float32
// copies, 295.9 MiB loaded minus the two GEMM workspaces of that time
constexpr uint64_t kVaeDevice = 168 * kMiB;
// measured: the VAE's planned encode at 1024 px, the largest lease of the shared arena
constexpr uint64_t kVaeArena = 1056 * kMiB;
// TAEF1: its weights as BF16 with the 4x4 upsampling kernels (4.7 MiB), and its encode or decode at 1024 px: three
// 64-channel BF16 activations and the 8-channel input or output (TinyVae::scratch_bytes)
constexpr uint64_t kTaeDevice = 6 * kMiB;
constexpr uint64_t kTaeArena = 400 * kMiB;
// measured: GroupNorm partial sums and coefficients
constexpr uint64_t kGnScratch = 8 * kMiB;
// the stream-K kernels' workspace: the transformer's, allocated at load, only with the stream-K test kernels; the VAE's
// attention has it in the shared arena, where it counts for small tiles alone (planned: 64.5 MiB for a tile of 64 x 64
// px, 66.0 for 128 x 128; from 256 x 256 on the plan's peak is elsewhere and the same as without it)
constexpr uint64_t kGemmWorkspace = 64 * kMiB;
constexpr uint64_t kVaeArenaMin = kGemmWorkspace + 2 * kMiB;
// measured (RTX 5090, driver 621): process VRAM by DXGI minus the engine's own peak, over a load and a run: the CUDA
// context, kernel images and cuBLASLt. 585.6-589.9 MiB for BF16 weights (both INT8 paths' dequant included);
// 797.5-799.2 MiB with the fused INT8 kernels (146 MiB more at load, 62 MiB more at the first run: comfy-kitchen's
// INT8 kernel images and their local-memory reservation). About 10 MiB margin each; GPUs with fewer SMs need less.
// Measured while the GEMMs were on cuBLASLt; with CUTLASS the estimate stays 6-11 MiB above the measured peak in all
// six memcheck configurations (RTX 5090, 2026-12-17), so the constants are unchanged.
// Since Flash (2026-12-20): the weights estimate counts each weight matrix in whole pages (below), and the 4B
// model's page rounding, which these measurements contained, comes off: 100 MiB with BF16 weights, 250 MiB with
// the fused INT8 ones. The 4B totals are unchanged.
constexpr uint64_t kRuntime = (600 - 100) * kMiB;
constexpr uint64_t kRuntimeFused = (812 - 250) * kMiB;
// The parts of kRuntime that come after the CUDA context (428 MiB measured with the context alone): at the load,
// cuBLASLt and the kernel images, 157 MiB (BF16 kernels) or 303 MiB (with the fused INT8 kernels); at the first run
// beyond the engine's allocations, 4.5 or 66.5 MiB. The load figures contained the 4B model's page rounding (100
// and 250 MiB; most of the difference between them), now counted with the weights.
constexpr uint64_t kLoadExtra = (160 - 100) * kMiB, kLoadExtraFused = (306 - 250) * kMiB;
constexpr uint64_t kRunExtra = 8 * kMiB, kRunExtraFused = 70 * kMiB;
// Safety margin of the dedicated-memory checks: the free figure moves by up to about 150 MiB from one reading to
// the next under memory pressure, and the estimates are within +10 MiB.
constexpr uint64_t kDeviceMargin = 256 * kMiB;
uint64_t align256(uint64_t b) { return (b + 255) / 256 * 256; }
// The device memory a weight matrix takes: on Windows (WDDM) the CUDA allocator gives an allocation above 2 MiB
// whole 2 MiB pages. Flash's blocks of varying width round differently from the 4B model's: measured with
// apihost memcheck, process VRAM outside the engine's own byte count was 82 MiB above the 4B's with BF16
// weights and 70 MiB below with fused INT8 weights, against 81 and 76 MiB from this rule.
constexpr uint64_t kPage = 2 * kMiB;
uint64_t paged(uint64_t b) { return b > kPage ? (b + kPage - 1) / kPage * kPage : b; }
// the per-tile buffers of a run (api_engine.cpp: allocated for the largest tile, whatever the plan)
uint64_t tile_buffer_bytes() {
    const uint64_t P = static_cast<uint64_t>(kMaxTileOut) * kMaxTileOut;
    return 3 * P * 4 + 16 * (P / 64) * (2 + 4 + 4 + 4) + 3 * P * 2;
}
}  // namespace

uint64_t transformer_device_bytes(const TransformerInfo& t, bool fused) {
    const uint64_t D = t.model_dim, F = t.ff_dim, T = t.timesteps.size();
    const bool w8a8 = fused && t.precision == Precision::Int8ConvRot && have_w8a8() && t.convrot_group == 256;
    uint64_t b = D * kPatch * 2 + D * 2 + kPatch * D * 2 + kPatch * 2;  // embedding and output linears
    b += T * 2 * D * 2;                                                 // output modulation table
    b += static_cast<uint64_t>(kMaxTile / 16) * (kMaxTile / 16) * 64 * 8;  // RoPE table (float2)
    if (t.flash) b += D * D * 2 + D * 2;  // bridge
    uint64_t all = 0;
    for (int i = 0; i < t.blocks; ++i) {
        // each block's own widths (equal in every block of the 4B model): attention I = heads x 128, feed-forward
        const uint64_t I = static_cast<uint64_t>(t.block_heads.empty() ? t.heads : t.block_heads[i]) * kHeadDim;
        const uint64_t Fb = t.block_ff.empty() ? F : static_cast<uint64_t>(t.block_ff[i]);
        uint64_t blk = 0;
        // the four weight matrices, each its own allocation (with W8A8, their scales too)
        const uint64_t e = w8a8 ? 1 : 2;
        blk += paged(3 * I * D * e) + paged(D * I * e) + paged(Fb * D * e) + paged(D * Fb * e);
        if (w8a8) blk += 3 * I * 4 + D * 4 + Fb * 4 + D * 4;
        blk += 3 * I * 2 + D * 2 + 2 * kHeadDim * 2;  // biases, query and key norms
        blk += T * D * 4;                              // cross-attention bias table
        blk += T * 6 * D * 2;                          // modulation table
        all += blk;
    }
    return b + all + (linear_backend() == LinearBackend::CutlassStreamK ? kGemmWorkspace : 0);
}

uint64_t vae_device_bytes(bool tiny) { return tiny ? kTaeDevice : kVaeDevice; }

namespace {
// the VAE's lease of the arena: its activations grow with the tile's area (TAEF1's too: TinyVae::scratch_bytes)
uint64_t vae_lease_bytes(bool tiny, int w, int h) {
    const uint64_t b = align256((tiny ? kTaeArena : kVaeArena) * static_cast<uint64_t>(w) * h / (1024ull * 1024));
    return tiny ? b : std::max(b, kVaeArenaMin);
}

// the transformer's lease of the arena, laid out as in Transformer::predict, for the 4B model (Flash's has a float32
// residual beside it, and both stay well below the VAE's at every tile size)
uint64_t transformer_lease_bytes(bool fused, srup_attention attention, int tile_w, int tile_h, bool adapter) {
    const uint64_t L = static_cast<uint64_t>(tile_w / 16) * (tile_h / 16), D = 2560, F = 10240, heads = 20;
    // the feed-forward's values share the attention's memory
    uint64_t tr = align256(L * kPatch * 2) * 2 + align256(L * D * 2) * 2 +
                  std::max(align256(3 * L * D * 2) + align256(L * D * 2), align256(L * F * 2));
    if (fused) tr += align256(L * std::max(D, F)) + align256(L * 4);
    switch (attention) {
        case SRUP_ATTENTION_INT8: tr += align256(int8_attention_scratch_bytes(static_cast<int>(L), heads)); break;
        case SRUP_ATTENTION_NAIVE: tr += align256(5 * L * L * 4) + 2 * align256(L * D * 4); break;
        case SRUP_ATTENTION_MEA: break;
        default: tr += align256(heads * L * 4); break;  // flash2: log-sum-exp
    }
    // an adapter's two products: the narrow one (three layers of up to rank 128 beside each other) and the wide one
    if (adapter) tr += align256(L * 3 * 128 * 2) + align256(L * F * 2);
    return tr;
}
}  // namespace

uint64_t scratch_device_bytes(bool fused, srup_attention attention, bool tiny, int tile_w, int tile_h, bool pipeline, bool lora) {
    const uint64_t tr = transformer_lease_bytes(fused, attention, tile_w, tile_h, lora);
    const uint64_t vae = vae_lease_bytes(tiny, tile_w, tile_h);
    // One stage at a time: one arena for both, by the larger lease. The tile pipeline runs them side by side, each in
    // an arena of its own; there the transformer's counts as Flash's, with its float32 residual.
    const uint64_t residual = align256(static_cast<uint64_t>(tile_w / 16) * (tile_h / 16) * 2560 * 4);
    const uint64_t arena = pipeline ? vae + tr + residual : std::max(vae, tr);
    // per tile, allocated for the largest tile: bicubic input (float32 RGB), mode (BF16), scaled latent,
    // prediction, corrected latent (float32), decoded tile (BF16 RGB); two tiles' with the pipeline
    return arena + tile_buffer_bytes() * (pipeline ? 2 : 1) + (tiny ? 0 : kGnScratch);
}

uint64_t shape_device_bytes(const Grid& g) {
    // (the weights' figure has room for one table of the largest size)
    uint64_t b = 0;
    if (const auto shapes = g.shapes(); shapes.size() > 1)
        for (const auto& [w, h] : shapes) b += static_cast<uint64_t>(w / 16) * (h / 16) * 64 * 8;
    return b;
}

uint64_t adapter_scratch_bytes(bool fused, int w, int h, bool pipeline) {
    const uint64_t P = static_cast<uint64_t>(w) * h;
    const uint64_t tr = transformer_lease_bytes(fused, SRUP_ATTENTION_DEFAULT, w, h, true);
    const uint64_t vae = vae_lease_bytes(false, w, h);
    // the run's own buffers (the picture in and out in float32, four latents), then what an upscale's tiles hold
    return (pipeline ? vae + tr : std::max(vae, tr)) + 2 * 3 * P * 4 + 16 * (P / 64) * (2 + 4 + 4 + 4) + kGnScratch +
           tile_buffer_bytes() * (pipeline ? 2 : 1);
}

uint64_t adapter_weight_bytes(const SafeTensors& st) {
    if (st.has(kSignalModulation))  // the tables' rows for one timestep, in BF16 and float32
        return align256(st.info(kSignalModulation).numel() * 2) + align256(st.info(kSignalBias).numel() * 4);
    uint64_t b = 0;
    for (const auto& [name, t] : st.tensors())  // BF16, the rank (the smaller side) a multiple of 8
        if (t.shape.size() == 2) {
            const uint64_t lo = static_cast<uint64_t>(std::min(t.shape[0], t.shape[1]));
            b += align256((lo + 7) / 8 * 8 * static_cast<uint64_t>(std::max(t.shape[0], t.shape[1])) * 2);
        }
    return b;
}

uint64_t whole_device_bytes(const TransformerInfo& t, int W, int H, int scale, bool fused, bool tiny) {
    // the VAE runs in tiles of at most 1024 px (flash_vae_grid): its lease as for one such tile, TAEF1's when tiny
    return flash_arena_bytes(t, H, W, scale, fused, tiny ? kTaeArena : kVaeArena) + flash_buffer_bytes(H, W, scale) +
           (tiny ? 0 : kGnScratch) + tile_buffer_bytes();
}

const TransformerInfo& flash_model_shape() {
    static const TransformerInfo t = [] {
        TransformerInfo i;
        i.flash = true;
        i.model_dim = 2560;
        i.heads = 20;
        i.ff_dim = 8960;
        i.block_heads = {20};
        i.block_ff = {8960};
        return i;
    }();
    return t;
}

bool whole_within_limits(int W, int H, int scale) {
    return W >= 1 && H >= 1 && W <= 2048 && H <= 2048 && static_cast<int64_t>(W) * scale <= 8192 &&
           static_cast<int64_t>(H) * scale <= 8192;
}

uint64_t whole_headroom_bytes(uint64_t device_total) { return kDeviceMargin + 384 * kMiB + device_total / 20; }

uint64_t runtime_device_bytes(bool fused) { return fused ? kRuntimeFused : kRuntime; }
uint64_t load_extra_bytes(bool fused) { return fused ? kLoadExtraFused : kLoadExtra; }
uint64_t run_extra_bytes(bool fused) { return fused ? kRunExtraFused : kRunExtra; }
uint64_t device_margin_bytes() { return kDeviceMargin; }

uint64_t job_host_bytes(const Grid& g) {
    const uint64_t input = 3ull * g.Wp * g.Hp * 4;
    return input + g.total_pixels() * 3 * 2;
}

bool device_supported(int major, int minor) { return major > 8 || (major == 8 && minor >= 6); }

}  // namespace srup
