// The ImageSR diffusion transformer on the GPU: the 4B model (50 blocks, width 2560, BF16 weights and activations)
// and Flash (47 blocks of their own widths, float32 residual stream, bridge, neighbourhood attention).
#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "adapter.h"
#include "device.h"
#include "gemm.h"
#include "linear_backend.h"
#include "model_info.h"

namespace srup {

class SafeTensorsWriter;

// naive: everything after Q K^T in float32 (scores, softmax, P V), then BF16 (correctness baseline);
// mea: the memory-efficient kernel of PyTorch's SDPA (what the reference runs on Windows).
enum class AttentionKind { Naive, Mea, Flash2, Int8 };
// int8: SageAttention from comfy-kitchen (INT8 Q, K, V; approximate).
// "naive", "mea", "flash2" or "int8"; throws on anything else (or on a backend this build lacks).
AttentionKind parse_attention(const std::string& name);

// How INT8 ConvRot files run. fused: INT8 weights stay resident and each block linear quantizes its input
// per row and multiplies in INT8 (W8A8, the reference's route); dequant: the weights are dequantized to BF16
// at load and the BF16 path runs. BF16 files ignore it.
enum class Int8Path { Fused, Dequant };
// "fused" or "dequant"; throws on anything else (or on fused in a build without the INT8 kernels).
Int8Path parse_int8_path(const std::string& name);

class Transformer {
public:
    static constexpr int kLatent = 128;  // latent edge of a 1024 px tile
    static constexpr int kTokens = (kLatent / 2) * (kLatent / 2);
    static constexpr int kMaxLatent = 144;  // the largest latent edge (1152 px tiles)
    static constexpr int kMaxTokens = (kMaxLatent / 2) * (kMaxLatent / 2);

    explicit Transformer(const std::filesystem::path& file, Int8Path int8 = Int8Path::Fused);
    // Two-phase form: open() loads into an empty transformer; if it throws, the object keeps what was loaded so far,
    // for the caller to release (the C interface releases it on another thread).
    Transformer() = default;
    void open(const std::filesystem::path& file, Int8Path int8 = Int8Path::Fused);

    const TransformerInfo& info() const { return info_; }
    size_t weight_bytes() const { return weight_bytes_; }
    bool w8a8() const { return w8a8_; }
    // Index of t in the file's baked timesteps; throws if t is not baked.
    int timestep_index(float t) const;

    // lq: device fp32 planar [16, h, w] (scaled latent); pred: fp32 planar [16, h, w]. h and w even, at most
    // kMaxLatent. adapted: with the adapter (set_adapter) beside the weights; without it a loaded adapter changes
    // nothing.
    void predict(const float* lq, int h, int w, float t, float* pred, cudaStream_t stream, bool adapted = false);
    void predict(const float* lq, float t, float* pred, cudaStream_t stream) {
        predict(lq, kLatent, kLatent, t, pred, stream);
    }

    // Puts an adapter's weights on the device beside the model's, in place of the one there; the model's own are never
    // touched. The adapter must have exactly the 302 linear layers of the 4B model (six in every block, the patch
    // embedding and the output layer) and timesteps the file has. If it throws, no adapter is loaded. Not during a
    // predict().
    void set_adapter(const SafeTensors& st, const AdapterInfo& info);
    void clear_adapter();
    // A second adapter can wait on the device: swap_adapters() makes it the one that runs, and the other the one that
    // waits (either may be none). set_adapter() and clear_adapter() leave the waiting one alone.
    void swap_adapters() { std::swap(adapter_, spare_); }
    void clear_spare_adapter();
    size_t adapter_bytes() const { return adapter_ ? adapter_->bytes : 0; }

    // Flash over the whole picture (flash_pipeline.h): lq and pred as predict, h and w even and at most
    // kFlashMaxLatent (a result of 8192 x 8192, the largest the model card names). The scratch grows with h * w.
    static constexpr int kFlashMaxLatent = 1024;
    void predict_whole(const float* lq, int h, int w, float t, float* pred, cudaStream_t stream);
    // predict_whole's lease of the scratch arena for an h x w latent.
    static uint64_t flash_scratch_bytes(const TransformerInfo& info, int h, int w, bool w8a8);

    // Test aid: when set, predict() stores intermediate tensors under the reference's dump names.
    void set_debug_dump(SafeTensorsWriter* w, std::vector<int> blocks) {
        dbg_ = w;
        dbg_blocks_ = std::move(blocks);
    }
    void release_scratch();
    // The scratch memory, by default the transformer's own; the upscaler gives the VAE and the transformer the same.
    void set_arena(std::shared_ptr<SharedArena> a) { arena_ = std::move(a); }
    void set_attention(AttentionKind k) { attention_ = k; }
    // CUDA graphs: a predict() whose tile size, timestep, buffers and scratch match one of the last few replays
    // that pass as one captured graph instead of launching its 650 or so kernels one by one (bit-identical; about
    // 2 ms less per 1024 tile). Cancelling then takes effect between passes. On by default.
    void set_graphs(bool on) { graphs_on_ = on; }

private:
    CancelPoints cancel_points_{2};
    // the captured passes, most recent first; the private stream they are captured on (callers may pass the legacy
    // default stream, which cannot be captured)
    struct GraphKey {
        int lh = 0, lw = 0, idx = 0;
        const float* lq = nullptr;
        const float* pred = nullptr;
        const char* scratch = nullptr;
        AttentionKind attention = AttentionKind::Mea;
        uint64_t adapter = 0;  // AdapterWeights::serial, 0: the model alone
        bool operator==(const GraphKey&) const = default;
    };
    class GraphCache {
    public:
        GraphCache() = default;
        ~GraphCache();
        GraphCache(const GraphCache&) = delete;
        GraphCache& operator=(const GraphCache&) = delete;
        cudaGraphExec_t find(const GraphKey& k);
        void add(const GraphKey& k, cudaGraphExec_t exec);
        void drop_adapted(uint64_t serial);  // the passes with this adapter (its memory goes away)
        cudaStream_t capture_stream();

    private:
        static constexpr size_t kEntries = 6;  // an upscale's two sets of tile buffers and the adapters' passes
        std::vector<std::pair<GraphKey, cudaGraphExec_t>> entries_;
        cudaStream_t stream_ = nullptr;
    };
    GraphCache graphs_;
    bool graphs_on_ = true;
    bool capturing_ = false;  // while capturing: no cancel points (they synchronize on events)
    void cancel_point(cudaStream_t stream) {
        if (!capturing_) cancel_points_.point(stream);
    }
    // the kernels of one pass, on the scratch already laid out by predict()
    void predict_pass(const float* lq, int lh, int lw, int idx, float* pred, cudaStream_t stream);
    struct Block {
        int heads = 0, ff = 0;      // this block's attention heads and feed-forward width (I = heads x 128)
        DeviceBuffer qkv_w, qkv_b;  // [3I, D], [3I]
        DeviceBuffer o_w, o_b;      // [D, I], [D]
        DeviceBuffer ff_in, ff_out; // [ff, D], [D, ff]
        // W8A8: the same four weights in INT8 ([N, K], rotated) with one fp32 scale per output row
        DeviceBuffer qkv_q, o_q, ffi_q, ffo_q;
        DeviceBuffer qkv_s, o_s, ffi_s, ffo_s;
        DeviceBuffer q_norm, k_norm;  // [128]
        DeviceBuffer mod;    // BF16 [T, 6D]: attention shift, scale, gate; feed-forward shift, scale, gate
        DeviceBuffer xbias;  // fp32 [T, D]
    };
    // One linear layer's low-rank addition: x A^T B^T. The Q, K and V layers are one matrix here, so their three A are
    // stacked and their B are the parts, each writing its own columns.
    struct Lora {
        struct Part {
            DeviceBuffer b;  // BF16 [n, rank], strength * alpha / rank multiplied in
            int n = 0, rank = 0;
        };
        DeviceBuffer a;  // BF16 [rank, K]
        std::vector<Part> parts;
        int rank = 0;  // of all parts together
    };
    struct AdapterWeights {
        struct Layers {
            Lora qkv, o, ff_in, ff_out;
        };
        std::vector<Layers> blocks;
        Lora emb, out;
        DeviceBuffer ones;  // BF16 1.0, as many as the widest layer has outputs
        int max_rank = 0;
        size_t bytes = 0;
        uint64_t serial = 0;  // never the same twice in a process: a recorded pass is not taken for another adapter's
    };
    void load(const SafeTensors& st, Int8Path int8);
    // lora (or nullptr): added to the layer's output
    void linear(const bf16* X, const DeviceBuffer& w, const DeviceBuffer& wq, const DeviceBuffer& ws,
                const bf16* bias, bf16* Y, int L, int N, int K, cudaStream_t stream, const Lora* lora = nullptr);
    // gelu(linear(X)) without bias, the feed-forward input: with INT8 weights the GELU runs in the GEMM's epilogue
    void linear_gelu(const bf16* X, const DeviceBuffer& w, const DeviceBuffer& wq, const DeviceBuffer& ws, bf16* Y,
                     int L, int N, int K, cudaStream_t stream, const Lora* lora = nullptr);
    // lora_out_[L, N] = the addition for a layer of N outputs and K inputs X
    void run_lora(const Lora& lora, const bf16* X, int L, int N, int K, cudaStream_t stream);
    // A per-tile BF16 linear (L token rows) on the library linear_backend() names.
    void tile_linear(const bf16* X, const bf16* W, const bf16* bias, bf16* Y, int L, int N, int K,
                     cudaStream_t stream);
    void attention(const bf16* qkv, bf16* out, int L, cudaStream_t stream);
    // Flash's blocks on the float32 residual x32_ (tokens th x tw, timestep row idx), ending with the output
    // LayerNorm (modulation final_mod) of the last block's result in h_.
    void flash_blocks(int th, int tw, int idx, const bf16* final_mod, cudaStream_t stream);
    // The RoPE table for an h x w token grid (rebuilt when the grid changes).
    void rope_for(int th, int tw, cudaStream_t stream);
    void tap(const std::string& name, const void* p, DType dt, std::vector<int64_t> shape, size_t bytes,
             cudaStream_t stream);
    bool tap_block(int b) const;

    TransformerInfo info_;
    int D_ = 0, F_ = 0, heads_ = 0, T_ = 0;
    size_t weight_bytes_ = 0;
    bool w8a8_ = false;
    int group_ = 0;
    DeviceBuffer emb_w_, emb_b_;   // [D, 64], [D]
    DeviceBuffer out_w_, out_b_;   // [64, D], [64]
    DeviceBuffer out_mod_;         // BF16 [T, 2D]: shift, scale
    DeviceBuffer bridge_w_, bridge_b_;  // Flash: BF16 [D, D] and [D], added before block kFlashBridgeBlock
    DeviceBuffer rope_;            // float2 [tokens, 64] of the last grid, room for kMaxTokens
    int rope_h_ = 0, rope_w_ = 0;
    std::vector<Block> blocks_;
    std::unique_ptr<AdapterWeights> adapter_, spare_;
    void free_adapter(std::unique_ptr<AdapterWeights>& a);
    const AdapterWeights* active_ = nullptr;  // the adapter of the pass being laid out, or nullptr

    // scratch: one lease of the arena per predict(), laid out in a fixed order
    std::shared_ptr<SharedArena> arena_ = std::make_shared<SharedArena>();
    bf16 *tok_in_ = nullptr, *x_ = nullptr, *h_ = nullptr, *qkv_ = nullptr, *att_ = nullptr, *ff_ = nullptr,
         *tok_out_ = nullptr;
    bf16 *lora_mid_ = nullptr, *lora_out_ = nullptr;  // a pass with the adapter: [L, max_rank], [L, widest output]
    int8_t* xq_ = nullptr;
    float *xs_ = nullptr, *scores_ = nullptr, *v32_ = nullptr, *o32_ = nullptr, *lse_ = nullptr;
    float* x32_ = nullptr;  // Flash: the float32 residual stream [L, D]
    void* att8_ = nullptr;
    // a workspace only for the stream-K test kernels (--gemm cutlass-sk): the default linears and the attention's
    // float32 products need none
    Gemm gemm_{linear_backend() == LinearBackend::CutlassStreamK ? Gemm::kWorkspace : 0};
    // default attention (owner's decision, 2026-12-16): FlashAttention-2 when it is built, else the reference's kernel
#ifdef SRUP_HAVE_FLASH2
    AttentionKind attention_ = AttentionKind::Flash2;
#else
    AttentionKind attention_ = AttentionKind::Mea;
#endif
    // FlashAttention-2 kernel variant for this transformer's device (Flash2Variant), chosen at its first attention;
    // per transformer, not per process: several devices of different architectures run at the same time
    int flash2_variant_ = -1;
    SafeTensorsWriter* dbg_ = nullptr;
    std::vector<int> dbg_blocks_;
};

}  // namespace srup
