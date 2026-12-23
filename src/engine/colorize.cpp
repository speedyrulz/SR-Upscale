// Automatic colourisation (colorize.h): the network on the device, the chroma's application on the CPU.
//
// Order of work for an S x S input (S = 512: encoder stages at 128, 64, 32 and 16 pixels square):
//   input: pooled, L*, tone-matched half way (optional), grey, normalised (cz_prep_input)
//   encoder (ConvNeXt-L): stem 4 x 4 convolution, LayerNorm; per stage its blocks (depthwise 7 x 7 + LayerNorm,
//     linear 4x + GELU, linear back with the layer scale folded in, residual in float32), the hooked LayerNorm of
//     the stage's output, then the next stage's LayerNorm and 2 x 2 convolution
//   pixel decoder: three U-Net blocks (1 x 1 convolution, BatchNorm, ReLU, pixel shuffle x2, blur; concatenated with
//     the hooked feature after its BatchNorm (folded into the hooked LayerNorm) and ReLU; 3 x 3 convolution, ReLU,
//     BatchNorm), then the last pixel shuffle x4 to S x S
//   colour decoder: 100 queries, 9 layers of cross-attention (to the three decoder outputs in turn, with sine
//     position encodings), self-attention and feed-forward, each with a residual and a LayerNorm (post-norm); the
//     queries' small linears run in float32 on CUDA cores, the memory's keys and values on tensor cores
//   output: the colour embedding times the last decoder feature, then the 1 x 1 refinement over the 100 maps and
//     the input, folded into one 2 x 256 matrix applied before the blur (both are linear)
// Weights are kept as the file gives them, transposed or folded where noted, in BF16 for matrices and float32 for
// vectors. The spectral norms were folded at export (tests/colorize/export.py).
#include "colorize.h"

#include <algorithm>
#include <chrono>
#include <functional>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <thread>
#include <vector>

#include "cielab.h"
#include "colorize_kernels.h"
#include "conv2d.h"
#include "device.h"
#include "dit_kernels.h"
#include "gemm.h"
#include "kernels.h"
#include "parallel.h"
#include "api_memory.h"
#include "safetensors.h"

namespace srup {

namespace {

constexpr int kDims[4] = {192, 384, 768, 1536};
constexpr int kDepths[4] = {3, 3, 27, 3};
constexpr int kQueries = 100;
constexpr int kHidden = 256;
constexpr int kFfn = 2048;
constexpr int kLayers = 9;
constexpr float kBnEps = 1e-5f;

// Test switches: SRUP_COLORIZE_NO_GRAPH=1 runs every prediction eagerly (no CUDA graph); SRUP_COLORIZE_LOCAL_BATCH=1 or
// 3 runs the local pass's tiles in batches of that many instead of all 9 at once.
std::string env_value(const char* name) {
    char* v = nullptr;
    size_t n = 0;
    if (_dupenv_s(&v, &n, name) != 0 || !v) return {};
    std::string r(v);
    std::free(v);
    return r;
}
bool getenv_flag(const char* name) {
    const std::string v = env_value(name);
    return !v.empty() && v != "0";
}

std::string meta_value(const SafeTensors& st, const std::string& key) {
    const auto it = st.metadata().find(key);
    return it == st.metadata().end() ? std::string() : it->second;
}

// Tensors of the file, checked against the shapes this architecture needs.
class Reader {
public:
    explicit Reader(const SafeTensors& st) : st_(st) {}
    std::vector<float> get(const std::string& name, std::vector<int64_t> shape) const {
        const TensorInfo* t = st_.find(name);
        if (!t) throw std::runtime_error("colorize model: tensor " + name + " missing");
        if (t->shape != shape) throw std::runtime_error("colorize model: " + name + " has shape " + t->shape_str());
        load_point(t->bytes());
        return st_.read_f32(name);
    }

private:
    const SafeTensors& st_;
};

DeviceBuffer up32(const std::vector<float>& v) { return upload_vec(v); }
DeviceBuffer up16(const std::vector<float>& v) { return upload_vec(to_bf16_host(v)); }

// OIHW -> OHWI (the convolution kernels' layout), input channels padded with zeros to cpad
std::vector<float> ohwi(const std::vector<float>& w, int O, int I, int kh, int kw, int cpad) {
    std::vector<float> r(static_cast<size_t>(O) * kh * kw * cpad, 0.0f);
    for (int o = 0; o < O; ++o)
        for (int i = 0; i < I; ++i)
            for (int y = 0; y < kh; ++y)
                for (int x = 0; x < kw; ++x)
                    r[((static_cast<size_t>(o) * kh + y) * kw + x) * cpad + i] = w[((static_cast<size_t>(o) * I + i) * kh + y) * kw + x];
    return r;
}

// [N, K] -> [K, N]
std::vector<float> transpose(const std::vector<float>& w, int N, int K, int row0 = 0) {
    std::vector<float> r(static_cast<size_t>(K) * N);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k) r[static_cast<size_t>(k) * N + n] = w[static_cast<size_t>(row0 + n) * K + k];
    return r;
}

std::vector<float> slice(const std::vector<float>& v, size_t begin, size_t n) {
    return std::vector<float>(v.begin() + static_cast<std::ptrdiff_t>(begin), v.begin() + static_cast<std::ptrdiff_t>(begin + n));
}

// BatchNorm in evaluation mode as y = s x + t
void bn_fold(const Reader& r, const std::string& p, int C, std::vector<float>& s, std::vector<float>& t) {
    const auto g = r.get(p + ".weight", {C}), b = r.get(p + ".bias", {C});
    const auto m = r.get(p + ".running_mean", {C}), v = r.get(p + ".running_var", {C});
    s.resize(C);
    t.resize(C);
    for (int c = 0; c < C; ++c) {
        s[c] = static_cast<float>(g[c] / std::sqrt(static_cast<double>(v[c]) + kBnEps));
        t[c] = static_cast<float>(b[c] - static_cast<double>(m[c]) * s[c]);
    }
}

// The sine position encoding of the colour decoder (DETR's PositionEmbeddingSine, 128 features per axis,
// normalised), as PyTorch computes it in float32: [h * w, 256], y features then x features.
std::vector<float> sine_positions(int h, int w) {
    constexpr float kTwoPi = 6.283185307179586f;
    float dim_t[128];
    for (int k = 0; k < 128; ++k)
        dim_t[k] = std::pow(10000.0f, static_cast<float>(2 * (k / 2)) / 128.0f);
    std::vector<float> pos(static_cast<size_t>(h) * w * 256);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const float ye = static_cast<float>(y + 1) / (static_cast<float>(h) + 1e-6f) * kTwoPi;
            const float xe = static_cast<float>(x + 1) / (static_cast<float>(w) + 1e-6f) * kTwoPi;
            float* p = pos.data() + (static_cast<size_t>(y) * w + x) * 256;
            for (int k = 0; k < 128; ++k) {
                const float vy = ye / dim_t[k], vx = xe / dim_t[k];
                p[k] = (k & 1) ? std::cos(vy) : std::sin(vy);
                p[128 + k] = (k & 1) ? std::cos(vx) : std::sin(vx);
            }
        }
    return pos;
}

struct Block {
    DeviceBuffer dw, dwb, lng, lnb, w1, b1, w2, b2;
};
struct Stage {
    std::vector<Block> blocks;
    DeviceBuffer down_lng, down_lnb, down_w, down_b;  // the LayerNorm and convolution before the stage (stage > 0)
    DeviceBuffer hook_g, hook_b;                      // the hooked LayerNorm after it (with the skip BatchNorm folded)
};
struct UnetBlock {
    int cin = 0, cout = 0, cskip = 0;
    DeviceBuffer shuf_w, shuf_s, shuf_t, conv_w, conv_s, conv_t;
};
struct DecLayer {
    // cross-attention: Q (transposed, float32 path), K and V ([N, K] for the tensor-core GEMM), output
    DeviceBuffer cq_wt, cq_b, ck_w, ck_b, cv_w, cv_b, co_wt, co_b, c_lng, c_lnb;
    // self-attention: Q and K together, V, output
    DeviceBuffer sqk_wt, sqk_b, sv_wt, sv_b, so_wt, so_b, s_lng, s_lnb;
    DeviceBuffer f1_wt, f1_b, f2_wt, f2_b, f_lng, f_lnb;
};

}  // namespace

// A piece of an arena, with the part of DeviceBuffer's interface the network uses.
struct Span {
    char* p = nullptr;
    size_t n = 0;
    void* get() const { return p; }
    template <typename T>
    T* as() const {
        return reinterpret_cast<T*>(p);
    }
    size_t bytes() const { return n; }
};

// One device allocation cut into spans: reset(), add() each span, then commit() allocates (when it needs more than it
// holds) and places them. One allocation makes the size of a layout known before anything is allocated, and lets
// the whole be written (made resident) and freed at once.
struct Arena {
    DeviceBuffer buf;
    std::vector<std::pair<Span*, size_t>> list;
    size_t total = 0;
    static size_t round(size_t b) { return (b + 255) / 256 * 256; }
    void reset() {
        list.clear();
        total = 0;
    }
    void add(Span& s, size_t bytes) {
        list.emplace_back(&s, bytes);
        total += round(bytes);
    }
    // more device memory a commit() would take (the old block is freed before the new one is allocated)
    size_t extra() const { return total > buf.bytes() ? total - buf.bytes() : 0; }
    void commit() {
        if (buf.bytes() < total) buf.alloc(total);
        size_t off = 0;
        for (auto& [s, b] : list) {
            s->p = buf.as<char>() + off;
            s->n = b;
            off += round(b);
        }
    }
    void release() {
        buf.free();
        for (auto& [s, b] : list) *s = Span{};
    }
};

struct Colorizer::Impl {
    cudaStream_t stream = nullptr;
    Gemm gemm{0};  // linears and batched products (TN) only: no stream-K workspace
    float mean[3] = {0.485f, 0.456f, 0.406f}, std[3] = {0.229f, 0.224f, 0.225f};
    size_t weight_bytes = 0;

    DeviceBuffer stem_w, stem_b, stem_lng, stem_lnb;
    Stage stages[4];
    UnetBlock unet[3];
    DeviceBuffer last_w, last_b;
    DeviceBuffer query_feat, query_embed;
    DeviceBuffer proj_w[3], proj_b[3];
    DecLayer layers[kLayers];
    DeviceBuffer dn_g, dn_b, mlp_wt[3], mlp_b[3];
    DeviceBuffer refine_w, refine_b;

    // Scratch for one input size and up to cap images at once (the local pass's tiles run as one batch): the
    // network's in one arena, the picture-size buffers in another.
    int sh = 0, sw = 0, cap = 0;
    int nb = 1;  // the images the network runs on now (in8, xn in; ab out: nb blocks one after another)
    Arena net, pic;
    Span in8, xn, xs, xs2, tmp, hid, hook3, cat[3], dout[3], shufc, lastc, src[3], srcpos[3], kb, vb, part, lpart, epart,
        lum, lum_q, lum_sorted, sort_temp, qo, qq, qv, att, tq, qh, emb, mm, G, ab;
    DeviceBuffer pos[3];  // the sine positions of the input size (made once per size)
    // the picture (8-bit RGB) and the local pass's picture-size planes: L* (tone-mapped in place), the windowed sums,
    // the global chroma, the result
    Span rgb8, full_l, acc, wsum, abg, lut, ab_full;
    size_t scratch_peak = 0;
    size_t held() const {
        size_t p = net.buf.bytes() + pic.buf.bytes();
        for (const DeviceBuffer& b : pos) p += b.bytes();
        return p;
    }
    const void* graph_key = nullptr;  // the network arena the graphs were captured with
    int graph_key_S = 0, graph_key_cap = 0;

    // The network after the input step as one CUDA graph per batch size (1, and the local pass's tiles): captured at
    // the second run of a size (the first runs eagerly and loads every kernel), launched from then on; captured
    // again when a buffer moves.
    struct GraphSlot {
        cudaGraphExec_t exec = nullptr;
        int batch = 0, eager_runs = 0;
    };
    GraphSlot graphs[2];
    bool graph_failed = false, graph_used = false, timing_marks = false;
    void drop_graph() {
        for (GraphSlot& g : graphs) {
            if (g.exec) cudaGraphExecDestroy(g.exec);
            g = GraphSlot{};
        }
    }

    void load(const SafeTensors& st);
    // The network arena's layout for S_h x S_w and `images` at once (not allocated), then the allocation.
    void net_layout(int S_h, int S_w, int images);
    void prepare(int S_h, int S_w, int images);
    // The picture arena's layout: the picture, and with `local` the local pass's planes.
    void pic_layout(int width, int height, bool local);
    void commit_pic() {
        pic.commit();
        scratch_peak = std::max(scratch_peak, held());
    }
    void run(const uint8_t* rgb, int width, int height, float tone, float* ab_host, float* timings);
    void run_local(const uint8_t* rgb, int width, int height, float tone, float* ab_host);
    int local_batch = 9;  // the local pass's tiles per network run: 9, 3 or 1 (Colorizer::predict chooses)
    void net_pass(const std::function<void(int)>& mark);
    void network(const std::function<void(int)>& mark);
    std::map<std::string, std::vector<float>>* dump = nullptr;
    void keep(const char* name, const bf16* d, size_t n) {
        if (!dump) return;
        SRUP_CUDA(cudaStreamSynchronize(stream));
        (*dump)[name] = download_bf16_as_f32(d, n);
    }
    void keep(const char* name, const float* d, size_t n) {
        if (!dump) return;
        SRUP_CUDA(cudaStreamSynchronize(stream));
        (*dump)[name] = download_f32(d, n);
    }
    // Fine timing (tests): an event after each step, the time since the previous event summed per step name.
    std::map<std::string, double>* fine = nullptr;
    std::vector<cudaEvent_t> events;
    std::vector<const char*> event_names;
    size_t n_events = 0;
    void tick(const char* name) {
        if (!fine) return;
        if (n_events == events.size()) {
            cudaEvent_t e;
            SRUP_CUDA(cudaEventCreate(&e));
            events.push_back(e);
            event_names.push_back(nullptr);
        }
        event_names[n_events] = name;
        SRUP_CUDA(cudaEventRecord(events[n_events++], stream));
    }
    void collect() {
        if (!fine) return;
        SRUP_CUDA(cudaStreamSynchronize(stream));
        for (size_t i = 1; i < n_events; ++i) {
            float ms = 0;
            SRUP_CUDA(cudaEventElapsedTime(&ms, events[i - 1], events[i]));
            (*fine)[event_names[i]] += ms;
        }
        n_events = 0;
    }
    ~Impl() {
        for (cudaEvent_t e : events) cudaEventDestroy(e);
        drop_graph();
    }
};

void Colorizer::Impl::load(const SafeTensors& st) {
    const Reader r(st);
    const std::string E = "encoder.arch.";
    {
        const auto m = r.get("mean", {1, 3, 1, 1}), s = r.get("std", {1, 3, 1, 1});
        for (int c = 0; c < 3; ++c) mean[c] = m[c], std[c] = s[c];
    }
    // stem
    stem_w = up16(ohwi(r.get(E + "downsample_layers.0.0.weight", {192, 3, 4, 4}), 192, 3, 4, 4, 8));
    stem_b = up32(r.get(E + "downsample_layers.0.0.bias", {192}));
    stem_lng = up32(r.get(E + "downsample_layers.0.1.weight", {192}));
    stem_lnb = up32(r.get(E + "downsample_layers.0.1.bias", {192}));
    for (int i = 0; i < 4; ++i) {
        const int C = kDims[i];
        Stage& sg = stages[i];
        if (i > 0) {
            const int Cp = kDims[i - 1];
            const std::string p = E + "downsample_layers." + std::to_string(i) + ".";
            sg.down_lng = up32(r.get(p + "0.weight", {Cp}));
            sg.down_lnb = up32(r.get(p + "0.bias", {Cp}));
            sg.down_w = up16(ohwi(r.get(p + "1.weight", {C, Cp, 2, 2}), C, Cp, 2, 2, Cp));
            sg.down_b = up32(r.get(p + "1.bias", {C}));
        }
        for (int j = 0; j < kDepths[i]; ++j) {
            const std::string p = E + "stages." + std::to_string(i) + "." + std::to_string(j) + ".";
            Block b;
            const auto dw = r.get(p + "dwconv.weight", {C, 1, 7, 7});
            std::vector<float> dwt(static_cast<size_t>(49) * C);
            for (int c = 0; c < C; ++c)
                for (int k = 0; k < 49; ++k) dwt[static_cast<size_t>(k) * C + c] = dw[static_cast<size_t>(c) * 49 + k];
            b.dw = up32(dwt);
            b.dwb = up32(r.get(p + "dwconv.bias", {C}));
            b.lng = up32(r.get(p + "norm.weight", {C}));
            b.lnb = up32(r.get(p + "norm.bias", {C}));
            b.w1 = up16(r.get(p + "pwconv1.weight", {4 * C, C}));
            b.b1 = up16(r.get(p + "pwconv1.bias", {4 * C}));
            auto w2 = r.get(p + "pwconv2.weight", {C, 4 * C});
            auto b2 = r.get(p + "pwconv2.bias", {C});
            const auto gamma = r.get(p + "gamma", {C});
            for (int o = 0; o < C; ++o) {
                for (int k = 0; k < 4 * C; ++k) w2[static_cast<size_t>(o) * 4 * C + k] *= gamma[o];
                b2[o] *= gamma[o];
            }
            b.w2 = up16(w2);
            b.b2 = up32(b2);
            sg.blocks.push_back(std::move(b));
        }
        // hooked LayerNorm; stages 0-2 feed the U-Net blocks through a BatchNorm, folded in here
        auto g = r.get(E + "norm" + std::to_string(i) + ".weight", {C});
        auto bb = r.get(E + "norm" + std::to_string(i) + ".bias", {C});
        if (i < 3) {
            std::vector<float> s, t;
            bn_fold(r, "decoder.layers." + std::to_string(2 - i) + ".bn", C, s, t);
            for (int c = 0; c < C; ++c) {
                bb[c] = bb[c] * s[c] + t[c];
                g[c] *= s[c];
            }
        }
        sg.hook_g = up32(g);
        sg.hook_b = up32(bb);
    }
    // pixel decoder
    const int ucin[3] = {1536, 512, 512}, ucout[3] = {512, 512, 256}, uskip[3] = {768, 384, 192};
    for (int j = 0; j < 3; ++j) {
        UnetBlock& u = unet[j];
        u.cin = ucin[j], u.cout = ucout[j], u.cskip = uskip[j];
        const std::string p = "decoder.layers." + std::to_string(j) + ".";
        u.shuf_w = up16(r.get(p + "shuf.conv.0.weight", {u.cout * 4, u.cin, 1, 1}));
        std::vector<float> s, t;
        bn_fold(r, p + "shuf.conv.1", u.cout * 4, s, t);
        u.shuf_s = up32(s);
        u.shuf_t = up32(t);
        const int ni = u.cout + u.cskip;
        u.conv_w = up16(ohwi(r.get(p + "conv.0.weight", {u.cout, ni, 3, 3}), u.cout, ni, 3, 3, ni));
        bn_fold(r, p + "conv.2", u.cout, s, t);
        u.conv_s = up32(s);
        u.conv_t = up32(t);
    }
    last_w = up16(r.get("decoder.last_shuf.conv.0.weight", {4096, 256, 1, 1}));
    last_b = up16(r.get("decoder.last_shuf.conv.0.bias", {4096}));
    // colour decoder
    const std::string D = "decoder.color_decoder.";
    query_feat = up32(r.get(D + "query_feat.weight", {kQueries, kHidden}));
    query_embed = up32(r.get(D + "query_embed.weight", {kQueries, kHidden}));
    const auto level = r.get(D + "level_embed.weight", {3, kHidden});
    const int pin[3] = {512, 512, 256};
    for (int l = 0; l < 3; ++l) {
        const std::string p = D + "input_proj." + std::to_string(l) + ".";
        proj_w[l] = up16(r.get(p + "weight", {kHidden, pin[l], 1, 1}));
        auto b = r.get(p + "bias", {kHidden});
        for (int c = 0; c < kHidden; ++c) b[c] += level[static_cast<size_t>(l) * kHidden + c];
        proj_b[l] = up16(b);
    }
    for (int i = 0; i < kLayers; ++i) {
        DecLayer& L = layers[i];
        const std::string n = std::to_string(i);
        {
            const std::string p = D + "transformer_cross_attention_layers." + n + ".";
            const auto w = r.get(p + "multihead_attn.in_proj_weight", {3 * kHidden, kHidden});
            const auto b = r.get(p + "multihead_attn.in_proj_bias", {3 * kHidden});
            L.cq_wt = up16(transpose(w, kHidden, kHidden, 0));
            L.cq_b = up32(slice(b, 0, kHidden));
            L.ck_w = up16(slice(w, static_cast<size_t>(kHidden) * kHidden, static_cast<size_t>(kHidden) * kHidden));
            L.ck_b = up16(slice(b, kHidden, kHidden));
            L.cv_w = up16(slice(w, static_cast<size_t>(2) * kHidden * kHidden, static_cast<size_t>(kHidden) * kHidden));
            L.cv_b = up16(slice(b, 2 * kHidden, kHidden));
            L.co_wt = up16(transpose(r.get(p + "multihead_attn.out_proj.weight", {kHidden, kHidden}), kHidden, kHidden));
            L.co_b = up32(r.get(p + "multihead_attn.out_proj.bias", {kHidden}));
            L.c_lng = up32(r.get(p + "norm.weight", {kHidden}));
            L.c_lnb = up32(r.get(p + "norm.bias", {kHidden}));
        }
        {
            const std::string p = D + "transformer_self_attention_layers." + n + ".";
            const auto w = r.get(p + "self_attn.in_proj_weight", {3 * kHidden, kHidden});
            const auto b = r.get(p + "self_attn.in_proj_bias", {3 * kHidden});
            L.sqk_wt = up16(transpose(w, 2 * kHidden, kHidden, 0));
            L.sqk_b = up32(slice(b, 0, 2 * kHidden));
            L.sv_wt = up16(transpose(w, kHidden, kHidden, 2 * kHidden));
            L.sv_b = up32(slice(b, 2 * kHidden, kHidden));
            L.so_wt = up16(transpose(r.get(p + "self_attn.out_proj.weight", {kHidden, kHidden}), kHidden, kHidden));
            L.so_b = up32(r.get(p + "self_attn.out_proj.bias", {kHidden}));
            L.s_lng = up32(r.get(p + "norm.weight", {kHidden}));
            L.s_lnb = up32(r.get(p + "norm.bias", {kHidden}));
        }
        {
            const std::string p = D + "transformer_ffn_layers." + n + ".";
            L.f1_wt = up16(transpose(r.get(p + "linear1.weight", {kFfn, kHidden}), kFfn, kHidden));
            L.f1_b = up32(r.get(p + "linear1.bias", {kFfn}));
            L.f2_wt = up16(transpose(r.get(p + "linear2.weight", {kHidden, kFfn}), kHidden, kFfn));
            L.f2_b = up32(r.get(p + "linear2.bias", {kHidden}));
            L.f_lng = up32(r.get(p + "norm.weight", {kHidden}));
            L.f_lnb = up32(r.get(p + "norm.bias", {kHidden}));
        }
    }
    dn_g = up32(r.get(D + "decoder_norm.weight", {kHidden}));
    dn_b = up32(r.get(D + "decoder_norm.bias", {kHidden}));
    for (int k = 0; k < 3; ++k) {
        const std::string p = D + "color_embed.layers." + std::to_string(k) + ".";
        mlp_wt[k] = up16(transpose(r.get(p + "weight", {kHidden, kHidden}), kHidden, kHidden));
        mlp_b[k] = up32(r.get(p + "bias", {kHidden}));
    }
    refine_w = up32(r.get("refine_net.0.0.weight", {2, kQueries + 3, 1, 1}));
    refine_b = up32(r.get("refine_net.0.0.bias", {2}));
}

// The encoder's second linear (N = C, K = 4 C) has few output tiles at 512 in stages 2 and 3 (48 and 24 of 128 x 128
// for one image): split it over K into float32 slices, added to the residual afterwards, until about 96 tiles. At 512
// on the RTX 5090 that gives splits 1, 1, 2, 4 for one image, the fastest measured (1, 1, 4, 8 and 1, 2, 4, 8 were
// 0.1 ms slower, no split 1.5 ms); a batch of 9 needs none.
static int enc_split(size_t rows, int C) {
    const size_t tiles = ((rows + 127) / 128) * ((C + 127) / 128);
    int sp = 1;
    while (tiles * sp * 2 <= 96 && (4 * C) / (sp * 2) >= 512 && (4 * C) % (sp * 2 * 64) == 0) sp *= 2;
    return sp;
}

void Colorizer::Impl::net_layout(int S_h, int S_w, int images) {
    const size_t b16 = sizeof(bf16), f32 = sizeof(float);
    const size_t P1 = static_cast<size_t>(S_h) * S_w;
    const size_t P = P1 * images;  // over the batch
    const size_t P0 = P / 16;      // stage 0 pixels
    const size_t NQ = static_cast<size_t>(kQueries) * images;
    net.reset();
    const auto take = [&](Span& s, size_t bytes) { net.add(s, bytes); };
    take(in8, P * 8 * b16);
    take(lum, P1 * f32);
    take(lum_q, P1 * f32);
    take(lum_sorted, P1 * f32);
    take(sort_temp, cz_tone_temp_bytes(static_cast<int>(P1)));
    take(xn, P * 3 * f32);
    take(xs, P0 * kDims[0] * f32);
    take(xs2, P0 * kDims[0] * f32);
    take(tmp, P0 * kDims[0] * b16);
    take(hid, P0 * kDims[0] * 4 * b16);
    take(hook3, P / 1024 * kDims[3] * b16);
    size_t shuf = 0;
    for (int j = 0; j < 3; ++j) {
        const size_t hw = P / (1024 >> (2 * (j + 1)));  // the block's output pixels: S/16, S/8, S/4 squared
        take(cat[j], hw * (unet[j].cout + unet[j].cskip) * b16);
        take(dout[j], hw * unet[j].cout * b16);
        shuf = std::max(shuf, hw / 4 * unet[j].cout * 4 * b16);
    }
    take(shufc, shuf);
    take(lastc, P0 * 4096 * b16);
    for (int l = 0; l < 3; ++l) {
        const size_t hw = P / (256 >> (2 * l));
        take(src[l], hw * kHidden * b16);
        take(srcpos[l], hw * kHidden * b16);
    }
    take(kb, P0 * kHidden * b16);
    take(vb, P0 * kHidden * b16);
    take(part, 16 * NQ * (kHidden + 16) * f32);
    {
        const int shapes[4][2] = {{kHidden, kHidden}, {2 * kHidden, kHidden}, {kFfn, kHidden}, {kHidden, kFfn}};
        size_t lp = 0;
        for (const int n : {1, images})
            for (int i = 0; i < 4; ++i)
                lp = std::max(lp, static_cast<size_t>(cz_linear_splits(kQueries * n, shapes[i][0], shapes[i][1])) *
                                      kQueries * n * shapes[i][0]);
        take(lpart, lp * f32);
    }
    {
        size_t ep = 0;
        for (const int n : {1, images})
            for (int i = 0; i < 4; ++i) {
                const size_t rows = P1 * n / (16 << (2 * i));
                const int sp = enc_split(rows, kDims[i]);
                if (sp > 1) ep = std::max(ep, sp * rows * kDims[i]);
            }
        take(epart, std::max<size_t>(ep, 1) * f32);
    }
    take(qo, NQ * kHidden * f32);
    take(qq, NQ * 2 * kHidden * f32);
    take(qv, NQ * kHidden * f32);
    take(att, NQ * kHidden * f32);
    take(tq, NQ * kHidden * f32);
    take(qh, NQ * kFfn * f32);
    take(emb, NQ * kHidden * f32);
    take(mm, images * 2 * kHidden * f32);
    take(G, 2 * P * f32);
    take(ab, 2 * P * f32);
}

void Colorizer::Impl::prepare(int S_h, int S_w, int images) {
    if (S_h != sh || S_w != sw) {
        drop_graph();
        for (int l = 0; l < 3; ++l) {
            const int h = S_h / (16 >> l), w = S_w / (16 >> l);
            pos[l] = up16(sine_positions(h, w));
        }
    }
    net_layout(S_h, S_w, images);
    net.commit();
    // the graphs hold the spans' addresses: captured again when the arena or the layout changed
    if (net.buf.get() != graph_key || S_h != graph_key_S || images != graph_key_cap) drop_graph();
    graph_key = net.buf.get(), graph_key_S = S_h, graph_key_cap = images;
    sh = S_h;
    sw = S_w;
    cap = images;
    scratch_peak = std::max(scratch_peak, held());
}

void Colorizer::Impl::pic_layout(int width, int height, bool local) {
    const size_t n = static_cast<size_t>(width) * height, f32 = sizeof(float);
    pic.reset();
    pic.add(rgb8, n * 3);
    if (!local) return;
    pic.add(full_l, n * f32);
    pic.add(acc, 2 * n * f32);
    pic.add(wsum, n * f32);
    pic.add(ab_full, 2 * n * f32);
    pic.add(abg, 2 * static_cast<size_t>(kColorizeMaxInput) * kColorizeMaxInput * f32);
    pic.add(lut, 1024 * f32);
}

void Colorizer::Impl::run(const uint8_t* rgb, int width, int height, float tone, float* ab_host, float* timings) {
    const cudaStream_t s = stream;
    using clock = std::chrono::steady_clock;
    auto t_last = clock::now();
    auto mark = [&](int k) {
        if (!timings) return;
        SRUP_CUDA(cudaStreamSynchronize(s));
        const auto now = clock::now();
        timings[k] = std::chrono::duration<float, std::milli>(now - t_last).count();
        t_last = now;
    };
    nb = 1;
    const size_t bytes = static_cast<size_t>(width) * height * 3;
    pic_layout(width, height, false);
    commit_pic();
    SRUP_CUDA(cudaMemcpyAsync(rgb8.get(), rgb, bytes, cudaMemcpyHostToDevice, s));
    tick("start");
    CzInputScratch sc;
    sc.L = lum.as<float>(), sc.q = lum_q.as<float>(), sc.q_sorted = lum_sorted.as<float>();
    sc.temp = sort_temp.get(), sc.temp_bytes = sort_temp.bytes();
    cz_prep_input(rgb8.as<uint8_t>(), width, height, sh, sw, mean, std, tone, sc, in8.as<bf16>(), xn.as<float>(), s);
    keep("input_L", lum.as<float>(), static_cast<size_t>(sh) * sw);
    tick("input");
    mark(0);
    net_pass(mark);
    SRUP_CUDA(cudaMemcpyAsync(ab_host, ab.get(), 2 * static_cast<size_t>(sh) * sw * sizeof(float),
                              cudaMemcpyDeviceToHost, s));
    SRUP_CUDA(cudaStreamSynchronize(s));
    collect();
    mark(3);
}

// The network on the prepared input (in8, xn) to ab: eagerly, or as the captured CUDA graph.
void Colorizer::Impl::net_pass(const std::function<void(int)>& mark) {
    const cudaStream_t s = stream;
    const bool eager = fine || dump || graph_failed || getenv_flag("SRUP_COLORIZE_NO_GRAPH") || timing_marks;
    graph_used = false;
    GraphSlot& slot = graphs[nb == 1 ? 0 : 1];
    if (slot.batch != nb) {
        if (slot.exec) cudaGraphExecDestroy(slot.exec);
        slot = GraphSlot{};
        slot.batch = nb;
    }
    cudaGraphExec_t& graph = slot.exec;
    if (eager || slot.eager_runs < 1) {
        network(mark);
        if (!eager) ++slot.eager_runs;
    } else {
        if (!graph) {
            cudaGraph_t g = nullptr;
            SRUP_CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            bool ok = true;
            try {
                network(mark);
            } catch (...) {
                ok = false;
            }
            ok = cudaStreamEndCapture(s, &g) == cudaSuccess && ok;
            ok = ok && cudaGraphInstantiate(&graph, g, 0) == cudaSuccess;
            if (g) cudaGraphDestroy(g);
            if (!ok) {  // the stream is usable again; run eagerly from now on
                (void)cudaGetLastError();
                if (graph) cudaGraphExecDestroy(graph);
                graph = nullptr;
                graph_failed = true;
                network(mark);
            }
        }
        if (graph) {
            SRUP_CUDA(cudaGraphLaunch(graph, s));
            graph_used = true;
        }
    }
}

// The hinted local pass (colorize-finetune/check5.py run_methods, 'local'), for models trained for it: the picture's
// full-resolution L* tone-mapped (check5.tone_map: the mapping from the 512 squash, a 1024-point lookup); the global
// pass on its area squash; then 3 x 3 tiles of half the width and height, each squashed to S x S with the global
// chroma's crop as its a*b* (the hint), the network's a*b* resized back and blended with a sine window. The result is
// width x height (planar a*, b*).
void Colorizer::Impl::run_local(const uint8_t* rgb, int width, int height, float tone, float* ab_host) {
    const cudaStream_t s = stream;
    const size_t n = static_cast<size_t>(width) * height;
    const size_t f32 = sizeof(float);  // the arenas are committed (Colorizer::predict)
    SRUP_CUDA(cudaMemcpyAsync(rgb8.get(), rgb, n * 3, cudaMemcpyHostToDevice, s));
    tick("start");
    const int P = sh * sw;
    float* const Lsq = lum.as<float>();
    cz_full_lum(rgb8.as<uint8_t>(), width, height, full_l.as<float>(), s);
    if (tone > 0.0f) {
        CzInputScratch sc;
        sc.L = Lsq, sc.q = lum_q.as<float>(), sc.q_sorted = lum_sorted.as<float>();
        sc.temp = sort_temp.get(), sc.temp_bytes = sort_temp.bytes();
        cz_area_pool(full_l.as<float>(), width, 0, 0, height, width, sh, sw, Lsq, sc.q, s);
        cz_tone_lut(sc.q, P, tone, sc, lut.as<float>(), s);
        cz_tone_apply(full_l.as<float>(), n, lut.as<float>(), s);
    }
    const auto none = [](int) {};
    nb = 1;
    // global
    cz_area_pool(full_l.as<float>(), width, 0, 0, height, width, sh, sw, Lsq, nullptr, s);
    keep("input_L", Lsq, static_cast<size_t>(P));
    cz_prep_hinted(Lsq, sh, sw, nullptr, 0, 0, nullptr, mean, std, in8.as<bf16>(), xn.as<float>(), s);
    tick("input");
    net_pass(none);
    keep("ab_global", ab.as<float>(), 2 * static_cast<size_t>(P));
    SRUP_CUDA(cudaMemcpyAsync(abg.get(), ab.get(), 2 * static_cast<size_t>(P) * f32, cudaMemcpyDeviceToDevice, s));
    // tiles
    SRUP_CUDA(cudaMemsetAsync(acc.get(), 0, 2 * n * f32, s));
    SRUP_CUDA(cudaMemsetAsync(wsum.get(), 0, n * f32, s));
    const int th = height / 2, tw = width / 2;
    int ty[9], tx[9];
    for (int t = 0; t < 9; ++t) {
        // Python's round() of (i (H - th)) / 2: halves go to the even neighbour
        const auto rnd = [](int num) { return (num / 2) + ((num % 2) && ((num / 2) % 2) ? 1 : 0); };
        ty[t] = rnd((t / 3) * (height - th));
        tx[t] = rnd((t % 3) * (width - tw));
    }
    // the tiles in batches of local_batch (9: all at once)
    for (int t0 = 0; t0 < 9; t0 += local_batch) {
        nb = local_batch;
        for (int k = 0; k < nb; ++k) {
            const int y = ty[t0 + k], x = tx[t0 + k];
            const float box[4] = {static_cast<float>(static_cast<double>(y) / height),
                                  static_cast<float>(static_cast<double>(x) / width),
                                  static_cast<float>(static_cast<double>(y + th) / height),
                                  static_cast<float>(static_cast<double>(x + tw) / width)};
            cz_area_pool(full_l.as<float>(), width, y, x, th, tw, sh, sw, Lsq, nullptr, s);
            cz_prep_hinted(Lsq, sh, sw, abg.as<float>(), sw, sh, box, mean, std,
                           in8.as<bf16>() + static_cast<size_t>(k) * P * 8, xn.as<float>() + static_cast<size_t>(k) * P * 3,
                           s);
        }
        net_pass(none);
        for (int k = 0; k < nb; ++k)
            cz_local_accumulate(ab.as<float>() + static_cast<size_t>(k) * 2 * P, sh, sw, ty[t0 + k], tx[t0 + k], th, tw,
                                width, height, acc.as<float>(), wsum.as<float>(), s);
    }
    nb = 1;
    cz_local_finish(acc.as<float>(), wsum.as<float>(), n, ab_full.as<float>(), s);
    tick("local pass");
    SRUP_CUDA(cudaMemcpyAsync(ab_host, ab_full.get(), 2 * n * f32, cudaMemcpyDeviceToHost, s));
    SRUP_CUDA(cudaStreamSynchronize(s));
    collect();
}

void Colorizer::Impl::network(const std::function<void(int)>& mark) {
    const cudaStream_t s = stream;
    // ---- encoder
    int H = sh / 4, W = sw / 4;
    {
        Conv2dArgs a;
        a.x = in8.as<bf16>(), a.N = nb, a.H = sh, a.W = sw, a.C = 8;
        a.w = stem_w.as<bf16>(), a.K = kDims[0], a.R = 4, a.S = 4, a.stride = 4, a.pad = 0, a.P = H, a.Q = W;
        a.y32 = xs2.as<float>(), a.bias32 = stem_b.as<float>();
        conv2d_bf16(a, s);
        cz_layernorm(xs2.as<float>(), nb * H * W, kDims[0], stem_lng.as<float>(), stem_lnb.as<float>(), 1e-6f, false,
                     xs.as<float>(), kDims[0], s);
        tick("enc stem");
    }
    for (int i = 0; i < 4; ++i) {
        const int C = kDims[i];
        Stage& sg = stages[i];
        if (i > 0) {
            const int Cp = kDims[i - 1];
            cz_layernorm(xs.as<float>(), nb * H * W, Cp, sg.down_lng.as<float>(), sg.down_lnb.as<float>(), 1e-6f, false,
                         tmp.as<bf16>(), Cp, s);
            Conv2dArgs a;
            a.x = tmp.as<bf16>(), a.N = nb, a.H = H, a.W = W, a.C = Cp;
            a.w = sg.down_w.as<bf16>(), a.K = C, a.R = 2, a.S = 2, a.stride = 2, a.pad = 0, a.P = H / 2, a.Q = W / 2;
            a.y32 = xs.as<float>(), a.bias32 = sg.down_b.as<float>();
            conv2d_bf16(a, s);
            tick("enc downsample");
            H /= 2;
            W /= 2;
        }
        const int hw = nb * H * W;  // rows over the batch
        const int sp = enc_split(static_cast<size_t>(hw), C);
        for (const Block& b : sg.blocks) {
            cz_dwconv_ln(xs.as<float>(), nb, H, W, C, b.dw.as<float>(), b.dwb.as<float>(), b.lng.as<float>(),
                         b.lnb.as<float>(), tmp.as<bf16>(), s);
            tick(i == 0 ? "enc dwconv+ln s0" : i == 1 ? "enc dwconv+ln s1" : i == 2 ? "enc dwconv+ln s2" : "enc dwconv+ln s3");
            Conv2dArgs a;
            a.x = tmp.as<bf16>(), a.N = nb, a.H = H, a.W = W, a.C = C;
            a.w = b.w1.as<bf16>(), a.K = 4 * C, a.R = 1, a.S = 1, a.pad = 0, a.P = H, a.Q = W;
            a.bias = b.b1.as<bf16>(), a.y = hid.as<bf16>();
            conv2d_bf16(a, s);
            tick(i == 0 ? "enc linear1 s0" : i == 1 ? "enc linear1 s1" : i == 2 ? "enc linear1 s2" : "enc linear1 s3");
            dit_gelu(hid.as<bf16>(), static_cast<size_t>(hw) * 4 * C, s);
            tick("enc gelu");
            if (sp > 1) {
                const int Ks = 4 * C / sp;
                GemmDesc d;
                d.M = hw, d.N = C, d.K = Ks, d.A = hid.as<bf16>(), d.lda = 4 * C, d.B = b.w2.as<bf16>(), d.ldb = 4 * C;
                d.trans_b = true, d.C = epart.get(), d.ldc = C, d.out = OutType::F32;
                d.batch = sp, d.stride_a = Ks, d.stride_b = Ks, d.stride_c = static_cast<int64_t>(hw) * C;
                gemm.run(d, s);
                cz_linear_reduce(epart.as<float>(), sp, hw, C, b.b2.as<float>(), xs.as<float>(), false, xs.as<float>(),
                                 C, s);
            } else {
                Conv2dArgs c;
                c.x = hid.as<bf16>(), c.N = nb, c.H = H, c.W = W, c.C = 4 * C;
                c.w = b.w2.as<bf16>(), c.K = C, c.R = 1, c.S = 1, c.pad = 0, c.P = H, c.Q = W;
                c.y32 = xs.as<float>(), c.bias32 = b.b2.as<float>(), c.res32 = xs.as<float>();
                conv2d_bf16(c, s);
            }
            tick(i == 0 ? "enc linear2 s0" : i == 1 ? "enc linear2 s1" : i == 2 ? "enc linear2 s2" : "enc linear2 s3");
        }
        if (i < 3) {
            const UnetBlock& u = unet[2 - i];
            const int ni = u.cout + u.cskip;
            cz_layernorm(xs.as<float>(), hw, C, sg.hook_g.as<float>(), sg.hook_b.as<float>(), 1e-6f, true,
                         cat[2 - i].as<bf16>() + u.cout, ni, s);
        } else {
            cz_layernorm(xs.as<float>(), hw, C, sg.hook_g.as<float>(), sg.hook_b.as<float>(), 1e-6f, false,
                         hook3.as<bf16>(), C, s);
        }
    }
    tick("enc norms");
    keep("enc_norm3", hook3.as<bf16>(), static_cast<size_t>(H) * W * kDims[3]);
    mark(1);

    // ---- pixel decoder
    const bf16* up_in = hook3.as<bf16>();
    for (int j = 0; j < 3; ++j) {
        const UnetBlock& u = unet[j];
        const int ni = u.cout + u.cskip;
        gemm.linear(up_in, u.shuf_w.as<bf16>(), nullptr, shufc.as<bf16>(), nb * H * W, u.cout * 4, u.cin, s);
        tick("dec shuffle gemm");
        cz_shuffle_blur(shufc.as<bf16>(), nb, H, W, u.cout, 2, u.shuf_s.as<float>(), u.shuf_t.as<float>(), cat[j].as<bf16>(),
                        ni, s);
        tick("dec shuffle+blur");
        H *= 2;
        W *= 2;
        Conv2dArgs a;
        a.x = cat[j].as<bf16>(), a.N = nb, a.H = H, a.W = W, a.C = ni;
        a.w = u.conv_w.as<bf16>(), a.K = u.cout, a.R = 3, a.S = 3, a.pad = 1, a.P = H, a.Q = W;
        a.y = dout[j].as<bf16>();
        conv2d_bf16(a, s);
        tick("dec conv3x3");
        cz_relu_affine(dout[j].as<bf16>(), nb * H * W, u.cout, u.conv_s.as<float>(), u.conv_t.as<float>(), s);
        tick("dec relu+bn");
        keep(j == 0 ? "dec_out0" : j == 1 ? "dec_out1" : "dec_out2", dout[j].as<bf16>(), static_cast<size_t>(H) * W * u.cout);
        up_in = dout[j].as<bf16>();
    }
    // the last pixel shuffle's convolution (its ReLU, shuffle and blur are applied with the output, below)
    gemm.linear(dout[2].as<bf16>(), last_w.as<bf16>(), last_b.as<bf16>(), lastc.as<bf16>(), nb * H * W, 4096, 256, s);
    tick("dec last gemm");
    mark(2);

    // ---- colour decoder
    int hwl[3];
    for (int l = 0; l < 3; ++l) {
        hwl[l] = (sh / (16 >> l)) * (sw / (16 >> l));
        gemm.linear(dout[l].as<bf16>(), proj_w[l].as<bf16>(), proj_b[l].as<bf16>(), src[l].as<bf16>(), nb * hwl[l],
                    kHidden, unet[l].cout, s);
        const size_t per = static_cast<size_t>(hwl[l]) * kHidden;
        for (int b = 0; b < nb; ++b)
            add_bf16(src[l].as<bf16>() + b * per, pos[l].as<bf16>(), srcpos[l].as<bf16>() + b * per, per, s);
    }
    tick("cd input proj");
    for (int b = 0; b < nb; ++b)
        SRUP_CUDA(cudaMemcpyAsync(qo.as<float>() + static_cast<size_t>(b) * kQueries * kHidden, query_feat.get(),
                                  kQueries * kHidden * sizeof(float), cudaMemcpyDeviceToDevice, s));
    const int NQ = nb * kQueries;
    float* const Q = qo.as<float>();
    const float* const QE = query_embed.as<float>();
    for (int i = 0; i < kLayers; ++i) {
        const DecLayer& L = layers[i];
        const int l = i % 3;
        // cross-attention
        cz_linear(Q, QE, kHidden, L.cq_wt.as<bf16>(), L.cq_b.as<float>(), nullptr, false, qq.as<float>(), kHidden, NQ,
                  kHidden, kHidden, lpart.as<float>(), s, kQueries);
        tick("cd small linears");
        gemm.linear(srcpos[l].as<bf16>(), L.ck_w.as<bf16>(), L.ck_b.as<bf16>(), kb.as<bf16>(), nb * hwl[l], kHidden,
                    kHidden, s);
        gemm.linear(src[l].as<bf16>(), L.cv_w.as<bf16>(), L.cv_b.as<bf16>(), vb.as<bf16>(), nb * hwl[l], kHidden,
                    kHidden, s);
        tick("cd memory K V");
        cz_attention(qq.as<float>(), kHidden, kb.as<bf16>(), kHidden, vb.as<bf16>(), kHidden, nb, kQueries, hwl[l],
                     att.as<float>(), part.as<float>(), 16, s);
        tick("cd cross attention");
        cz_linear_ln(att.as<float>(), kHidden, L.co_wt.as<bf16>(), L.co_b.as<float>(), Q, L.c_lng.as<float>(),
                     L.c_lnb.as<float>(), 1e-5f, Q, NQ, kHidden, lpart.as<float>(), s);
        tick("cd small linears");
        // self-attention
        cz_linear(Q, QE, kHidden, L.sqk_wt.as<bf16>(), L.sqk_b.as<float>(), nullptr, false, qq.as<float>(),
                  2 * kHidden, NQ, 2 * kHidden, kHidden, lpart.as<float>(), s, kQueries);
        cz_linear(Q, nullptr, kHidden, L.sv_wt.as<bf16>(), L.sv_b.as<float>(), nullptr, false, qv.as<float>(), kHidden,
                  NQ, kHidden, kHidden, lpart.as<float>(), s);
        tick("cd small linears");
        cz_attention(qq.as<float>(), 2 * kHidden, qq.as<float>() + kHidden, 2 * kHidden, qv.as<float>(), kHidden, nb,
                     kQueries, kQueries, att.as<float>(), part.as<float>(), 1, s);
        tick("cd self attention");
        cz_linear_ln(att.as<float>(), kHidden, L.so_wt.as<bf16>(), L.so_b.as<float>(), Q, L.s_lng.as<float>(),
                     L.s_lnb.as<float>(), 1e-5f, Q, NQ, kHidden, lpart.as<float>(), s);
        // feed-forward
        cz_linear(Q, nullptr, kHidden, L.f1_wt.as<bf16>(), L.f1_b.as<float>(), nullptr, true, qh.as<float>(), kFfn,
                  NQ, kFfn, kHidden, lpart.as<float>(), s);
        cz_linear_ln(qh.as<float>(), kFfn, L.f2_wt.as<bf16>(), L.f2_b.as<float>(), Q, L.f_lng.as<float>(),
                     L.f_lnb.as<float>(), 1e-5f, Q, NQ, kFfn, lpart.as<float>(), s);
        tick("cd small linears");
    }
    cz_layernorm(Q, NQ, kHidden, dn_g.as<float>(), dn_b.as<float>(), 1e-5f, false, tq.as<float>(), kHidden, s);
    cz_linear(tq.as<float>(), nullptr, kHidden, mlp_wt[0].as<bf16>(), mlp_b[0].as<float>(), nullptr, true,
              att.as<float>(), kHidden, NQ, kHidden, kHidden, lpart.as<float>(), s);
    cz_linear(att.as<float>(), nullptr, kHidden, mlp_wt[1].as<bf16>(), mlp_b[1].as<float>(), nullptr, true,
              tq.as<float>(), kHidden, NQ, kHidden, kHidden, lpart.as<float>(), s);
    cz_linear(tq.as<float>(), nullptr, kHidden, mlp_wt[2].as<bf16>(), mlp_b[2].as<float>(), nullptr, false,
              emb.as<float>(), kHidden, NQ, kHidden, kHidden, lpart.as<float>(), s);
    keep("color_embed", emb.as<float>(), static_cast<size_t>(kQueries) * kHidden);
    cz_fold_refine(refine_w.as<float>(), emb.as<float>(), nb, kQueries, mm.as<float>(), s);
    tick("cd small linears");
    cz_output_ab(lastc.as<bf16>(), nb, sh / 4, sw / 4, mm.as<float>(), refine_w.as<float>(), kQueries,
                 refine_b.as<float>(), xn.as<float>(), G.as<float>(), ab.as<float>(), s);
    tick("output");
}

Colorizer::Colorizer(const std::filesystem::path& path, int device) : impl_(std::make_unique<Impl>()), device_(device) {
    SafeTensors st(path);
    if (meta_value(st, "srup.kind") != "colorize")
        throw std::runtime_error("not a colouriser model (metadata srup.kind is not \"colorize\")");
    if (meta_value(st, "srup.format") != "1")
        throw std::runtime_error("unsupported colouriser model format \"" + meta_value(st, "srup.format") + "\"");
    if (meta_value(st, "srup.arch") != "ddcolor-l")
        throw std::runtime_error("unsupported colouriser architecture \"" + meta_value(st, "srup.arch") + "\"");
    id_ = meta_value(st, "id");
    name_ = meta_value(st, "name");
    description_ = meta_value(st, "description");
    local_pass_ = meta_value(st, "local_pass") == "1";
    if (name_.empty()) name_ = id_;
    GrowthGate gate(device);  // no upscaler allocates meanwhile (and the weights' figure counts only these)
    const size_t before = mem_stats().current;
    impl_->load(st);
    impl_->weight_bytes = mem_stats().current - before;
    SRUP_CUDA(cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking));
    note_held();
    // the working memory kept between predictions goes when the upscaler needs room (trim_others)
    trim_id_ = register_trim(device_, [this] {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(device_);
        cudaStreamSynchronize(impl_->stream);
        impl_->drop_graph();  // instantiated graphs hold device memory of their own
        impl_->net.release();
        impl_->pic.release();
        impl_->cap = 0;
        impl_->graph_key = nullptr;
        note_held();
        cudaSetDevice(prev);
    });
}

// What it holds between calls, counted as another component's for the upscaler's memory figures (add_other_bytes).
void Colorizer::note_held() {
    const long long now = static_cast<long long>(impl_->weight_bytes + impl_->held());
    add_other_bytes(device_, now - noted_);
    noted_ = now;
}

Colorizer::~Colorizer() {
    if (trim_id_) unregister_trim(device_, trim_id_);
    if (impl_ && impl_->stream) {
        cudaStreamSynchronize(impl_->stream);
        cudaStreamDestroy(impl_->stream);
    }
    add_other_bytes(device_, -noted_);
}

size_t Colorizer::weight_bytes() const { return impl_->weight_bytes; }
size_t Colorizer::scratch_bytes() const { return impl_->scratch_peak; }
bool Colorizer::used_graph() const { return impl_->graph_used; }

bool Colorizer::local_pass() const { return local_pass_; }

void Colorizer::chroma_size(int width, int height, int size, bool local, int* out_width, int* out_height) {
    *out_width = local ? width : size;
    *out_height = local ? height : size;
}

namespace {
// Headroom the local pass's batch choice leaves in dedicated memory, beyond the engine's margin
// (device_margin_bytes): 384 MiB plus 5% of the card. Windows lowers a process's budget by up to about 1 GiB once
// memory near it is written, and other programs may take memory meanwhile; the batch is a speed choice, so it errs
// on the side of the smaller one.
size_t local_headroom(size_t total) { return device_margin_bytes() + (size_t{384} << 20) + total / 20; }

// Bilinear resize (align_corners false, as colorize_apply) of planar a*b* from S x S to width x height.
void resize_ab(const float* in, int S, float* out, int width, int height) {
    const auto index = [](int dst, float scale, int n, int& i0, int& i1, float& lam) {
        float v = scale * (static_cast<float>(dst) + 0.5f) - 0.5f;
        if (v < 0) v = 0;
        i0 = static_cast<int>(v);
        i1 = i0 < n - 1 ? i0 + 1 : i0;
        lam = v - static_cast<float>(i0);
    };
    const float sx = static_cast<float>(S) / width, sy = static_cast<float>(S) / height;
    for (int k = 0; k < 2; ++k) {
        const float* p = in + static_cast<size_t>(k) * S * S;
        float* q = out + static_cast<size_t>(k) * width * height;
        for (int y = 0; y < height; ++y) {
            int y0, y1;
            float ly;
            index(y, sy, S, y0, y1, ly);
            for (int x = 0; x < width; ++x) {
                int x0, x1;
                float lx;
                index(x, sx, S, x0, x1, lx);
                q[static_cast<size_t>(y) * width + x] =
                    (1 - ly) * ((1 - lx) * p[y0 * S + x0] + lx * p[y0 * S + x1]) +
                    ly * ((1 - lx) * p[y1 * S + x0] + lx * p[y1 * S + x1]);
            }
        }
    }
}
}  // namespace

void Colorizer::predict(const uint8_t* rgb, int width, int height, int size, float tone, bool local, float* ab,
                        float* timings, int max_batch) {
    SRUP_REQUIRE(rgb && ab && width > 0 && height > 0, "colorize: bad picture");
    SRUP_REQUIRE(size >= 64 && size <= kColorizeMaxInput && size % 32 == 0,
                 "colorize: the input size must be a multiple of 32 from 64 to " + std::to_string(kColorizeMaxInput));
    SRUP_REQUIRE(tone >= 0.0f && tone <= 1.0f, "colorize: the tone matching is 0 to 1");
    Impl& m = *impl_;
    m.dump = dump_;
    m.fine = fine_;
    m.scratch_peak = m.held();
    last_ = LastRun{};
    // No upscaler on this card checks or grows its memory meanwhile (it waits, about 10 to 150 ms); what stays held
    // afterwards is counted as another component's memory for its figures.
    GrowthGate gate(device_);
    struct Noted {
        Colorizer* c;
        ~Noted() { c->note_held(); }
    } noted{this};
    SpillGuard spill_guard;  // an allocation over the dedicated-memory budget fails instead of spilling
    if (!local) {
        m.prepare(size, size, 1);
        m.timing_marks = timings != nullptr;
        m.run(rgb, width, height, tone, ab, timings);
        last_.working = m.scratch_peak;
        return;
    }
    SRUP_REQUIRE(local_pass_, "colorize: this colour model was not trained for the local pass");
    SRUP_REQUIRE(width >= kColorizeLocalMin && height >= kColorizeLocalMin,
                 "colorize: the local pass needs a picture of at least " + std::to_string(kColorizeLocalMin) +
                     " pixels each way");
    m.timing_marks = false;
    // The tiles' batch: the largest of 9, 3 and 1 (at most max_batch, or SRUP_COLORIZE_LOCAL_BATCH for tests) whose
    // working memory fits in dedicated memory with local_headroom() to spare. Its memory is allocated and written
    // (made resident), and the budget read once: over it (another program took memory, or the budget moved), the
    // next smaller batch. The memory stays for the next prediction (about 45 ms faster than allocating it again),
    // counted as another component's for the upscaler, which has it freed before its own memory grows
    // (trim_others). When even batch 1 does not fit: the global pass alone, its chroma resized to the picture
    // (last().fallback).
    int cap_b = max_batch >= 1 && max_batch <= 9 ? max_batch : 9;
    if (const int e = std::atoi(env_value("SRUP_COLORIZE_LOCAL_BATCH").c_str()); e >= 1 && e <= 9) cap_b = std::min(cap_b, e);
    size_t free_b = 0, total = 0;
    SRUP_CUDA(cudaMemGetInfo(&free_b, &total));
    last_.free_before = free_b;
    const bool checks = memory_checks_enabled();
    const size_t headroom = local_headroom(total);
    // the working memory kept from an earlier prediction, freed (as trim_others does)
    const auto give_back = [&] {
        m.drop_graph();
        m.net.release();
        m.pic.release();
        m.cap = 0;
        m.graph_key = nullptr;
    };
    for (const int b : {9, 3, 1}) {
        if (b > cap_b) continue;
        // what this batch needs beyond what is held (a growing arena frees its block first)
        m.net_layout(size, size, b);
        m.pic_layout(width, height, true);
        const size_t need = m.net.extra() + m.pic.extra();
        SRUP_CUDA(cudaMemGetInfo(&free_b, &total));  // again: a larger batch that failed has freed its memory
        if (checks && need + headroom > free_b) {
            // too little beside what is held: with that given back (a larger batch's may be kept), it may fit
            if (m.net.total + m.pic.total + headroom > free_b + m.net.buf.bytes() + m.pic.buf.bytes()) continue;
            give_back();
        }
        try {
            m.prepare(size, size, b);
            m.pic_layout(width, height, true);
            m.commit_pic();
            // write it all, then read the budget: Windows counts written memory only
            SRUP_CUDA(cudaMemsetAsync(m.net.buf.get(), 0, m.net.buf.bytes(), m.stream));
            SRUP_CUDA(cudaMemsetAsync(m.pic.buf.get(), 0, m.pic.buf.bytes(), m.stream));
            SRUP_CUDA(cudaStreamSynchronize(m.stream));
            const size_t low = dedicated_free_bytes();
            last_.free_low = low;
            if (checks && low < device_margin_bytes())
                throw DeviceOutOfMemory("colorize: batch " + std::to_string(b) + " leaves too little dedicated memory",
                                        need, low);
            m.local_batch = b;
            m.run_local(rgb, width, height, tone, ab);
            last_.local = true;
            last_.batch = b;
            last_.working = m.scratch_peak;
            // kept for the next prediction (counted as another component's memory, given back when the upscaler
            // needs room: trim_others)
            return;
        } catch (const DeviceOutOfMemory&) {
            (void)cudaGetLastError();
            m.net.release();
            m.pic.release();
            m.cap = 0;
        }
    }
    // the global pass alone, resized to the picture
    if (m.net.buf.bytes() > m.net.total) give_back();  // a larger batch's memory is not kept for this
    std::vector<float> small(2 * static_cast<size_t>(size) * size);
    m.prepare(size, size, 1);
    m.run(rgb, width, height, tone, small.data(), nullptr);
    m.pic.release();
    resize_ab(small.data(), size, ab, width, height);
    last_.fallback = true;
    last_.working = m.scratch_peak;
}

// ---- applying the chroma (CPU) --------------------------------------------------------------------------------------

namespace {

// PyTorch's source index for bilinear resizing without corner alignment
inline void src_index(int dst, float scale, int in, int& i0, int& i1, float& lam) {
    float s = scale * (static_cast<float>(dst) + 0.5f) - 0.5f;
    if (s < 0) s = 0;
    i0 = static_cast<int>(s);
    i1 = i0 < in - 1 ? i0 + 1 : i0;
    lam = s - static_cast<float>(i0);
}

}  // namespace

void colorize_apply(const float* ab, int aw, int ah, float strength, float* rgb, int width, int height, int x0, int y0,
                    int full_width, int full_height) {
    if (width <= 0 || height <= 0) return;
    const float sx = static_cast<float>(aw) / static_cast<float>(full_width);
    const float sy = static_cast<float>(ah) / static_cast<float>(full_height);
    const float* A = ab;
    const float* B = ab + static_cast<size_t>(aw) * ah;
    std::vector<int> xi0(width), xi1(width);
    std::vector<float> xl(width);
    for (int x = 0; x < width; ++x) src_index(x0 + x, sx, aw, xi0[x], xi1[x], xl[x]);
    const unsigned hc = std::thread::hardware_concurrency();
    const int nt = static_cast<int>(std::min(hc == 0 ? 4u : hc, 32u));
    parallel_strided(height, nt, [&](int y) {
        int r0, r1;
        float ly;
        src_index(y0 + y, sy, ah, r0, r1, ly);
        float* p = rgb + static_cast<size_t>(y) * width * 3;
        for (int x = 0; x < width; ++x, p += 3) {
            const float r = std::min(std::max(p[0], 0.0f), 1.0f), g = std::min(std::max(p[1], 0.0f), 1.0f),
                        b = std::min(std::max(p[2], 0.0f), 1.0f);
            const float Y = 0.212671f * srgb_lin(r) + 0.715160f * srgb_lin(g) + 0.072169f * srgb_lin(b);
            const float fy = Y > 0.008856f ? std::cbrt(std::max(Y, 1e-12f)) : 7.787f * Y + 16.0f / 116.0f;
            const float lx = xl[x];
            const size_t i00 = static_cast<size_t>(r0) * aw + xi0[x], i01 = static_cast<size_t>(r0) * aw + xi1[x];
            const size_t i10 = static_cast<size_t>(r1) * aw + xi0[x], i11 = static_cast<size_t>(r1) * aw + xi1[x];
            const float a = (1 - ly) * ((1 - lx) * A[i00] + lx * A[i01]) + ly * ((1 - lx) * A[i10] + lx * A[i11]);
            const float bb = (1 - ly) * ((1 - lx) * B[i00] + lx * B[i01]) + ly * ((1 - lx) * B[i10] + lx * B[i11]);
            // L = 116 fy - 16, so the Lab -> XYZ step starts from fy itself
            const float X = lab_finv(fy + strength * a / 500.0f) * 0.95047f;
            const float Yv = lab_finv(fy);
            const float Z = lab_finv(fy - strength * bb / 200.0f) * 1.08883f;
            for (int c = 0; c < 3; ++c) {
                const float lin = kLab.minv[3 * c] * X + kLab.minv[3 * c + 1] * Yv + kLab.minv[3 * c + 2] * Z;
                p[c] = std::min(std::max(lin_srgb(lin), 0.0f), 1.0f);
            }
        }
    });
}

}  // namespace srup
