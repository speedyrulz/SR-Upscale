#include "dit.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cstdio>
#include <cmath>
#include <stdexcept>

#include "dit_kernels.h"
#include "flash_kernels.h"
#include "kernels.h"
#include "mea_attention.h"
#ifdef SRUP_HAVE_FLASH2
#include "flash2.h"
#endif
#include "safetensors.h"
#include "int8_attention.h"
#include "linear_backend.h"
#include "w8a8.h"

namespace srup {

namespace {

constexpr int kHeadDim = 128;
constexpr int kPatchFeatures = 64;  // 2 x 2 x 16
constexpr float kLnEps = 1e-5f;
constexpr int kHeadsPerChunk = 5;  // naive attention: 5 score matrices of 4096 x 4096 fp32 at a time

// BF16 copy of a tensor on the device (F32 tensors are rounded to BF16, as autocast does; INT8 ConvRot
// linear weights are dequantized, with their `.weight_scale` rows and the given rotation group).
void put_bf16(const SafeTensors& st, const std::string& name, size_t numel, bf16* dst, int convrot_group = 0) {
    const TensorInfo& ti = st.info(name);
    if (static_cast<size_t>(ti.numel()) != numel)
        throw std::runtime_error("transformer: tensor " + name + " has shape " + ti.shape_str());
    if (ti.dtype == DType::I8) {
        const std::string suffix = ".weight";
        if (convrot_group <= 0 || ti.shape.size() != 2 || name.size() <= suffix.size() ||
            name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0)
            throw std::runtime_error("transformer: unexpected INT8 tensor " + name);
        const std::string scale_name = name.substr(0, name.size() - suffix.size()) + ".weight_scale";
        const TensorInfo& si = st.info(scale_name);
        const int N = static_cast<int>(ti.shape[0]), K = static_cast<int>(ti.shape[1]);
        if (si.dtype != DType::F32 || si.numel() != N)
            throw std::runtime_error("transformer: " + scale_name + " must be float32 with one value per row");
        DeviceBuffer q(ti.bytes()), s(si.bytes());
        SRUP_CUDA(cudaMemcpy(q.get(), st.data(ti), ti.bytes(), cudaMemcpyHostToDevice));
        SRUP_CUDA(cudaMemcpy(s.get(), st.data(si), si.bytes(), cudaMemcpyHostToDevice));
        dit_dequant_convrot(static_cast<const int8_t*>(q.get()), s.as<float>(), N, K, convrot_group, dst, nullptr);
        SRUP_CUDA(cudaDeviceSynchronize());
        return;
    }
    if (ti.dtype == DType::BF16) {
        SRUP_CUDA(cudaMemcpy(dst, st.data(ti), ti.bytes(), cudaMemcpyHostToDevice));
    } else {
        auto h = to_bf16_host(st.read_f32(name));
        SRUP_CUDA(cudaMemcpy(dst, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    }
}

// An INT8 ConvRot linear weight [N, K] as stored (already rotated) and its per-row fp32 scales.
void put_i8(const SafeTensors& st, const std::string& name, int64_t N, int64_t K, int8_t* q, float* s) {
    const TensorInfo& ti = st.info(name + ".weight");
    const TensorInfo& si = st.info(name + ".weight_scale");
    if (ti.dtype != DType::I8 || ti.shape.size() != 2 || ti.shape[0] != N || ti.shape[1] != K)
        throw std::runtime_error("transformer: " + name + ".weight must be INT8 [" + std::to_string(N) + ", " +
                                 std::to_string(K) + "], found " + ti.shape_str());
    if (si.dtype != DType::F32 || si.numel() != N)
        throw std::runtime_error("transformer: " + name + ".weight_scale must be float32 with one value per row");
    SRUP_CUDA(cudaMemcpy(q, st.data(ti), ti.bytes(), cudaMemcpyHostToDevice));
    SRUP_CUDA(cudaMemcpy(s, st.data(si), si.bytes(), cudaMemcpyHostToDevice));
}

DeviceBuffer up_bf16(const SafeTensors& st, const std::string& name, size_t numel, size_t& total,
                     int convrot_group = 0) {
    DeviceBuffer b(numel * 2);
    put_bf16(st, name, numel, b.as<bf16>(), convrot_group);
    total += numel * 2;
    return b;
}

}  // namespace

Int8Path parse_int8_path(const std::string& name) {
    if (name == "dequant") return Int8Path::Dequant;
    if (name == "fused") {
        if (!have_w8a8()) throw std::runtime_error("this build has no INT8 kernels (SRUP_INT8=OFF); use --int8 dequant");
        return Int8Path::Fused;
    }
    throw std::runtime_error("unknown INT8 path " + name + " (fused|dequant)");
}

Transformer::Transformer(const std::filesystem::path& file, Int8Path int8) { open(file, int8); }

void Transformer::open(const std::filesystem::path& file, Int8Path int8) {
    SafeTensors st(file);
    info_ = require_transformer(st);
    D_ = info_.model_dim;
    F_ = info_.ff_dim;
    heads_ = info_.heads;
    T_ = static_cast<int>(info_.timesteps.size());
    SRUP_REQUIRE(info_.head_dim == kHeadDim, "transformer: head size must be 128");
    SRUP_REQUIRE(info_.in_channels == 16, "transformer: 16 latent channels expected");
    load(st, int8);
}

int Transformer::timestep_index(float t) const {
    for (int i = 0; i < T_; ++i)
        if (std::fabs(info_.timesteps[i] - t) <= 1e-6f) return i;
    std::string list;
    for (float v : info_.timesteps) list += (list.empty() ? "" : ", ") + std::to_string(v);
    throw std::runtime_error("timestep " + std::to_string(t) + " is not baked into this file; available: " + list);
}

void Transformer::load(const SafeTensors& st, Int8Path int8) {
    const size_t D = D_, F = F_;
    size_t& tot = weight_bytes_;
    // INT8 ConvRot files: the block linears either stay INT8 (W8A8) or are dequantized to BF16 at load
    const bool int8_file = info_.precision == Precision::Int8ConvRot;
    w8a8_ = int8_file && int8 == Int8Path::Fused && have_w8a8();
    if (w8a8_) w8a8_init();
    group_ = info_.convrot_group;
    if (w8a8_ && group_ != 256)
        throw std::runtime_error("transformer: the fused INT8 path needs ConvRot group 256, the file has " +
                                 std::to_string(group_) + "; use --int8 dequant");
    const int cg = int8_file && !w8a8_ ? info_.convrot_group : 0;
    cudaStream_t s = nullptr;
    emb_w_ = up_bf16(st, "visual_embeddings.in_layer.weight", D * kPatchFeatures, tot);
    emb_b_ = up_bf16(st, "visual_embeddings.in_layer.bias", D, tot);
    out_w_ = up_bf16(st, "out_layer.out_layer.weight", kPatchFeatures * D, tot);
    out_b_ = up_bf16(st, "out_layer.out_layer.bias", kPatchFeatures, tot);

    // SiLU(time embedding) in BF16, the input of every modulation linear under autocast
    const size_t tdim = info_.time_dim;
    DeviceBuffer te = upload_vec(st.read_f32("time_embed_table"));
    DeviceBuffer te_silu(T_ * tdim * 2);
    dit_silu_to_bf16(te.as<float>(), te_silu.as<bf16>(), T_ * tdim, s);

    // Output-layer modulation, one row per timestep (the reference evaluates one timestep at a time)
    {
        DeviceBuffer w = up_bf16(st, "out_layer.modulation.out_layer.weight", 2 * D * tdim, tot);
        DeviceBuffer b = up_bf16(st, "out_layer.modulation.out_layer.bias", 2 * D, tot);
        tot -= (2 * D * tdim + 2 * D) * 2;
        out_mod_.alloc(T_ * 2 * D * 2);
        for (int i = 0; i < T_; ++i)
            gemm_.linear(te_silu.as<bf16>() + i * tdim, w.as<bf16>(), b.as<bf16>(), out_mod_.as<bf16>() + i * 2 * D,
                         1, static_cast<int>(2 * D), static_cast<int>(tdim), s);
        weight_bytes_ += out_mod_.bytes();
    }

    blocks_.resize(info_.blocks);
    DeviceBuffer gen_a_w, gen_a_b, gen_a_row;
    auto i8 = [&](DeviceBuffer& q, DeviceBuffer& s, const std::string& name, size_t N, size_t K) {
        q.alloc(N * K);
        s.alloc(N * 4);
        put_i8(st, name, N, K, q.as<int8_t>(), s.as<float>());
        tot += N * K + N * 4;
    };
    for (int bi = 0; bi < info_.blocks; ++bi) {
        Block& B = blocks_[bi];
        B.heads = info_.block_heads[bi];
        B.ff = info_.block_ff[bi];
        const std::string p = "visual_transformer_blocks." + std::to_string(bi) + ".";
        const std::string a = p + "self_attention.";
        if (info_.flash) {
            // Flash: a fused qkv linear [3I, D] with its bias, an output linear [D, I], a feed-forward of its own
            const size_t I = static_cast<size_t>(B.heads) * kHeadDim, Fb = B.ff;
            if (w8a8_) {
                i8(B.qkv_q, B.qkv_s, a + "qkv", 3 * I, D);
                i8(B.o_q, B.o_s, a + "out_layer", D, I);
                i8(B.ffi_q, B.ffi_s, p + "feed_forward.in_layer", Fb, D);
                i8(B.ffo_q, B.ffo_s, p + "feed_forward.out_layer", D, Fb);
            } else {
                B.qkv_w = up_bf16(st, a + "qkv.weight", 3 * I * D, tot, cg);
                B.o_w = up_bf16(st, a + "out_layer.weight", D * I, tot, cg);
                B.ff_in = up_bf16(st, p + "feed_forward.in_layer.weight", Fb * D, tot, cg);
                B.ff_out = up_bf16(st, p + "feed_forward.out_layer.weight", D * Fb, tot, cg);
            }
            B.qkv_b = up_bf16(st, a + "qkv.bias", 3 * I, tot);
        } else if (w8a8_) {
            // Q, K and V quantize the same input identically, so one GEMM over the stacked rows computes
            // exactly the three separate linears of the reference
            B.qkv_q.alloc(3 * D * D);
            B.qkv_s.alloc(3 * D * 4);
            const char* qkv_names[3] = {"to_query", "to_key", "to_value"};
            for (int j = 0; j < 3; ++j)
                put_i8(st, a + qkv_names[j], D, D, B.qkv_q.as<int8_t>() + j * D * D, B.qkv_s.as<float>() + j * D);
            tot += 3 * D * D + 3 * D * 4;
            i8(B.o_q, B.o_s, a + "out_layer", D, D);
            i8(B.ffi_q, B.ffi_s, p + "feed_forward.in_layer", F, D);
            i8(B.ffo_q, B.ffo_s, p + "feed_forward.out_layer", D, F);
        } else {
            B.qkv_w.alloc(3 * D * D * 2);
            put_bf16(st, a + "to_query.weight", D * D, B.qkv_w.as<bf16>(), cg);
            put_bf16(st, a + "to_key.weight", D * D, B.qkv_w.as<bf16>() + D * D, cg);
            put_bf16(st, a + "to_value.weight", D * D, B.qkv_w.as<bf16>() + 2 * D * D, cg);
            tot += 3 * D * D * 2;
            B.o_w = up_bf16(st, a + "out_layer.weight", D * D, tot, cg);
            B.ff_in = up_bf16(st, p + "feed_forward.in_layer.weight", F * D, tot, cg);
            B.ff_out = up_bf16(st, p + "feed_forward.out_layer.weight", D * F, tot, cg);
        }
        if (!info_.flash) {
            B.qkv_b.alloc(3 * D * 2);
            put_bf16(st, a + "to_query.bias", D, B.qkv_b.as<bf16>());
            put_bf16(st, a + "to_key.bias", D, B.qkv_b.as<bf16>() + D);
            put_bf16(st, a + "to_value.bias", D, B.qkv_b.as<bf16>() + 2 * D);
            tot += 3 * D * 2;
        }
        B.o_b = up_bf16(st, a + "out_layer.bias", D, tot);
        B.q_norm = up_bf16(st, a + "query_norm.weight", kHeadDim, tot);
        B.k_norm = up_bf16(st, a + "key_norm.weight", kHeadDim, tot);
        const auto xb = st.read_f32(p + "xattn_bias_table");
        SRUP_REQUIRE(xb.size() == T_ * D, "transformer: unexpected size of " + p + "xattn_bias_table");
        B.xbias = upload_vec(xb);
        tot += B.xbias.bytes();
        if (info_.generation == 'B') {
            B.mod = up_bf16(st, p + "visual_modulation_table", T_ * 6 * D, tot);
        } else {
            // generation A: modulation = Linear(SiLU(time_embed)) -> 9*D; keep attention (0..3D) and
            // feed-forward (6D..9D) parameters, as the reference's baking does.
            gen_a_w.ensure(9 * D * tdim * 2);
            gen_a_b.ensure(9 * D * 2);
            gen_a_row.ensure(9 * D * 2);
            put_bf16(st, p + "visual_modulation.out_layer.weight", 9 * D * tdim, gen_a_w.as<bf16>());
            put_bf16(st, p + "visual_modulation.out_layer.bias", 9 * D, gen_a_b.as<bf16>());
            B.mod.alloc(T_ * 6 * D * 2);
            for (int i = 0; i < T_; ++i) {
                gemm_.linear(te_silu.as<bf16>() + i * tdim, gen_a_w.as<bf16>(), gen_a_b.as<bf16>(),
                             gen_a_row.as<bf16>(), 1, static_cast<int>(9 * D), static_cast<int>(tdim), s);
                bf16* dst = B.mod.as<bf16>() + static_cast<size_t>(i) * 6 * D;
                SRUP_CUDA(cudaMemcpyAsync(dst, gen_a_row.as<bf16>(), 3 * D * 2, cudaMemcpyDeviceToDevice, s));
                SRUP_CUDA(cudaMemcpyAsync(dst + 3 * D, gen_a_row.as<bf16>() + 6 * D, 3 * D * 2,
                                          cudaMemcpyDeviceToDevice, s));
            }
            tot += B.mod.bytes();
        }
    }
    if (info_.flash) {
        // BF16 as the reference loads them (bridge_bias is float32 in the file and rounded, like the norms)
        bridge_w_ = up_bf16(st, "bridge.weight", D * D, tot);
        bridge_b_ = up_bf16(st, "bridge_bias", D, tot);
    }
    SRUP_CUDA(cudaDeviceSynchronize());

    rope_for(kLatent / 2, kLatent / 2, s);
    SRUP_CUDA(cudaDeviceSynchronize());
}

namespace {
// The RoPE angles of a th x tw token grid, [th * tw, 64] (dit_rope_table turns them into cos and sin).
std::vector<float> rope_angles(int th, int tw) {
    // RoPE: axes (t, h, w) with (32, 48, 48) dims -> (16, 24, 24) rotary pairs, positions (0, row, col)
    const int ax[3] = {16, 24, 24};
    const float neg_log = static_cast<float>(-std::log(10000.0));
    std::vector<float> freq[3];
    for (int a2 = 0; a2 < 3; ++a2)
        for (int k = 0; k < ax[a2]; ++k)
            freq[a2].push_back(std::exp((neg_log * static_cast<float>(k)) / static_cast<float>(ax[a2])));
    std::vector<float> args(static_cast<size_t>(th) * tw * 64);
    for (int i = 0; i < th; ++i)
        for (int j = 0; j < tw; ++j) {
            float* r = &args[(static_cast<size_t>(i) * tw + j) * 64];
            int o = 0;
            for (int k = 0; k < ax[0]; ++k) r[o++] = 0.0f * freq[0][k];
            for (int k = 0; k < ax[1]; ++k) r[o++] = static_cast<float>(i) * freq[1][k];
            for (int k = 0; k < ax[2]; ++k) r[o++] = static_cast<float>(j) * freq[2][k];
        }
    return args;
}
}  // namespace

void Transformer::rope_for(int th, int tw, cudaStream_t s) {
    const auto kept = std::find_if(ropes_.begin(), ropes_.end(), [&](const RopeTable& r) { return r.h == th && r.w == tw; });
    if (kept != ropes_.end()) {
        std::rotate(ropes_.begin(), kept, kept + 1);
        rope_ = ropes_.front().table.as<float2>();
        return;
    }
    SRUP_REQUIRE(th > 0 && tw > 0 && static_cast<size_t>(th) * tw <= static_cast<size_t>(kMaxTokens),
                 "transformer: token grid too large");
    if (ropes_.size() == kRopeTables) {
        SRUP_CUDA(cudaDeviceSynchronize());  // no queued pass still reads it
        graphs_.drop_size(2 * ropes_.back().h, 2 * ropes_.back().w);
        ropes_.pop_back();
    }
    RopeTable made{th, tw, DeviceBuffer(static_cast<size_t>(th) * tw * 64 * sizeof(float2))};
    const std::vector<float> args = rope_angles(th, tw);
    // uploaded on the caller's stream: a copy on the legacy stream is not ordered before the table's kernel when
    // the caller's stream does not synchronize with it (cudaStreamNonBlocking)
    DeviceBuffer dargs(args.size() * sizeof(float));
    SRUP_CUDA(cudaMemcpyAsync(dargs.get(), args.data(), args.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    dit_rope_table(dargs.as<float>(), made.table.as<float2>(), args.size(), s);
    SRUP_CUDA(cudaStreamSynchronize(s));  // dargs is freed on return
    ropes_.insert(ropes_.begin(), std::move(made));
    rope_ = ropes_.front().table.as<float2>();
}

void Transformer::prepare_shapes(const std::vector<std::pair<int, int>>& latents) {
    for (size_t i = 0; i < std::min(latents.size(), kRopeTables); ++i) rope_for(latents[i].first / 2, latents[i].second / 2, nullptr);
}

// ---- adapters ----------------------------------------------------------------------------------------------------

void Transformer::free_adapter(std::unique_ptr<AdapterWeights>& a) {
    if (!a) return;
    SRUP_CUDA(cudaDeviceSynchronize());  // no queued pass still reads its weights
    graphs_.drop_adapted(a->serial);
    active_ = nullptr;
    signal_ = nullptr;
    a.reset();
}

void Transformer::clear_adapter() { free_adapter(adapter_); }
void Transformer::clear_spare_adapter() { free_adapter(spare_); }
void Transformer::clear_tile_adapter() { free_adapter(tiles_); }

void Transformer::set_adapter(const SafeTensors& st, const AdapterInfo& info) {
    clear_adapter();
    if (!info.recipe.whole_photo()) throw AdapterUnsupported("adapter: it is for the tiles of an upscale");
    adapter_ = read_adapter(st, info);
}

void Transformer::set_tile_adapter(const SafeTensors& st, const AdapterInfo& info) {
    clear_tile_adapter();
    if (!info.recipe.in_tiles()) throw AdapterUnsupported("adapter: it is for whole photos, not for the tiles of an upscale");
    tiles_ = read_adapter(st, info);
}

std::unique_ptr<Transformer::Signal> Transformer::read_signal(const SafeTensors& st, const AdapterInfo& info) {
    auto s = std::make_unique<Signal>();
    const int64_t n = static_cast<int64_t>(blocks_.size()), D = D_;
    auto read = [&](const char* name, int64_t width) {
        const std::vector<int64_t>& shape = st.info(name).shape;
        if (shape != std::vector<int64_t>{n, width})
            throw std::runtime_error("adapter: " + std::string(name) + " has the shape " + st.info(name).shape_str() + ", not " +
                                     std::to_string(n) + " x " + std::to_string(width));
        std::vector<float> v = st.read_f32(name);
        for (float& x : v) {
            x *= info.recipe.strength;
            if (!std::isfinite(x)) throw std::runtime_error("adapter: " + std::string(name) + " is damaged");
        }
        return v;
    };
    s->mod = read(kSignalModulation, 6 * D), s->bias = read(kSignalBias, D);
    if (info.light) s->light_mod = read(kSignalLightModulation, 6 * D), s->light_bias = read(kSignalLightBias, D);
    s->mod_row.alloc(s->mod.size() * 2), s->bias_row.alloc(s->bias.size() * 4);
    return s;
}

void Transformer::signal_rows(Signal& s, int idx, float share, bool light) {
    if (s.idx == idx && s.share == share && s.light == light) return;
    SRUP_REQUIRE(!light || !s.light_mod.empty(), "transformer: the signal has no numbers for the lightness");
    SRUP_CUDA(cudaDeviceSynchronize());  // no queued pass still reads the rows
    s.idx = -1;
    const size_t M = static_cast<size_t>(6) * D_, D = static_cast<size_t>(D_);
    std::vector<uint16_t> mod(s.mod.size());
    std::vector<float> bias(s.bias.size());
    for (size_t bi = 0; bi < blocks_.size(); ++bi) {  // the model's own, then the sums
        SRUP_CUDA(cudaMemcpy(mod.data() + bi * M, blocks_[bi].mod.as<bf16>() + idx * M, M * 2, cudaMemcpyDeviceToHost));
        SRUP_CUDA(cudaMemcpy(bias.data() + bi * D, blocks_[bi].xbias.as<float>() + idx * D, D * 4, cudaMemcpyDeviceToHost));
    }
    for (size_t i = 0; i < mod.size(); ++i) mod[i] = f32_to_bf16(bf16_to_f32(mod[i]) + share * (light ? s.light_mod : s.mod)[i]);
    for (size_t i = 0; i < bias.size(); ++i) bias[i] += share * (light ? s.light_bias : s.bias)[i];
    SRUP_CUDA(cudaMemcpy(s.mod_row.get(), mod.data(), mod.size() * 2, cudaMemcpyHostToDevice));
    SRUP_CUDA(cudaMemcpy(s.bias_row.get(), bias.data(), bias.size() * 4, cudaMemcpyHostToDevice));
    s.idx = idx, s.share = share, s.light = light;
}

std::unique_ptr<Transformer::AdapterWeights> Transformer::read_adapter(const SafeTensors& st, const AdapterInfo& info) {
    if (info_.flash != info.flash)
        throw AdapterUnsupported(std::string("adapter: made for the ") + (info.flash ? "2B" : "4B") + " model, not for the " + (info_.flash ? "2B" : "4B"));
    if (info.flash && info.form != AdapterForm::Signal) throw AdapterUnsupported("adapter: only signals are run with the 2B model");
    if (info.recipe.whole_photo()) timestep_index(info.recipe.first_t);
    if (info.recipe.two_passes()) timestep_index(info.recipe.tile_t);
    static std::atomic<uint64_t> serial{0};
    auto ad = std::make_unique<AdapterWeights>();
    if (info.form == AdapterForm::Signal) {
        ad->signal = read_signal(st, info);
        ad->bytes = ad->signal->mod_row.bytes() + ad->signal->bias_row.bytes();
        ad->serial = ++serial;
        return ad;
    }
    size_t used = 0;
    // layers: the names of the layers this matrix is made of (one below the other), N outputs each, K inputs
    auto put = [&](Lora& lo, const std::vector<std::string>& layers, int N, int K) {
        std::vector<std::vector<float>> down;
        for (const std::string& layer : layers) {
            const auto al = info.alphas.find(layer);
            if (al == info.alphas.end()) throw std::runtime_error("adapter: the layer " + layer + " is missing");
            const std::string na = layer + ".lora_A.weight", nb = layer + ".lora_B.weight";
            const std::vector<int64_t>&sa = st.info(na).shape, &sb = st.info(nb).shape;
            if (sa.size() != 2 || sb.size() != 2 || sa[1] != K || sb[0] != N || sa[0] != sb[1] || sa[0] < 1 || sa[0] > 1024)
                throw std::runtime_error("adapter: " + layer + " has the shapes " + st.info(na).shape_str() + " and " +
                                         st.info(nb).shape_str() + ", which do not fit a layer of " + std::to_string(K) +
                                         " inputs and " + std::to_string(N) + " outputs");
            const int r = static_cast<int>(sa[0]), r8 = (r + 7) / 8 * 8;  // the GEMMs take multiples of 8: zeros below
            std::vector<float> a = st.read_f32(na), b = st.read_f32(nb), wide(static_cast<size_t>(N) * r8);
            const float f = static_cast<float>(info.recipe.strength * al->second / r);
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < r; ++j) wide[static_cast<size_t>(i) * r8 + j] = b[static_cast<size_t>(i) * r + j] * f;
            a.resize(static_cast<size_t>(r8) * K);
            down.push_back(std::move(a));
            Lora::Part p;
            p.b = upload_vec(to_bf16_host(wide));
            p.n = N, p.rank = r8;
            ad->bytes += p.b.bytes();
            lo.parts.push_back(std::move(p));
            lo.rank += r8;
            ++used;
        }
        for (size_t i = 1; i < down.size(); ++i) down[0].insert(down[0].end(), down[i].begin(), down[i].end());
        lo.a = upload_vec(to_bf16_host(down[0]));
        ad->bytes += lo.a.bytes();
        ad->max_rank = std::max(ad->max_rank, lo.rank);
    };
    put(ad->emb, {"visual_embeddings.in_layer"}, D_, kPatchFeatures);
    put(ad->out, {"out_layer.out_layer"}, kPatchFeatures, D_);
    ad->blocks.resize(blocks_.size());
    for (size_t bi = 0; bi < blocks_.size(); ++bi) {
        const std::string p = "visual_transformer_blocks." + std::to_string(bi) + ".", a = p + "self_attention.";
        AdapterWeights::Layers& l = ad->blocks[bi];
        put(l.qkv, {a + "to_query", a + "to_key", a + "to_value"}, D_, D_);
        put(l.o, {a + "out_layer"}, D_, D_);
        put(l.ff_in, {p + "feed_forward.in_layer"}, F_, D_);
        put(l.ff_out, {p + "feed_forward.out_layer"}, D_, F_);
    }
    if (used != info.alphas.size())
        throw std::runtime_error("adapter: it has " + std::to_string(info.alphas.size()) + " layers, the model " +
                                 std::to_string(used) + " that an adapter can change");
    ad->ones = upload_vec(to_bf16_host(std::vector<float>(std::max(3 * D_, F_), 1.0f)));
    ad->bytes += ad->ones.bytes();
    ad->serial = ++serial;
    return ad;
}

void Transformer::run_lora(const Lora& lora, const bf16* X, int L, int N, int K, cudaStream_t stream) {
    tile_linear(X, lora.a.as<bf16>(), nullptr, lora_mid_, L, lora.rank, K, stream);
    int r0 = 0, n0 = 0;
    for (const Lora::Part& p : lora.parts) {
        GemmDesc d;
        d.M = L, d.N = p.n, d.K = p.rank;
        d.A = lora_mid_ + r0, d.lda = lora.rank;
        d.B = p.b.as<bf16>(), d.ldb = p.rank, d.trans_b = true;
        d.C = lora_out_ + n0, d.ldc = N;
        gemm_.run(d, stream);
        r0 += p.rank, n0 += p.n;
    }
}

void Transformer::release_scratch() {
    arena_->free();
}

bool Transformer::tap_block(int b) const {
    if (!dbg_) return false;
    for (int v : dbg_blocks_)
        if (v == b) return true;
    return false;
}

void Transformer::tap(const std::string& name, const void* p, DType dt, std::vector<int64_t> shape, size_t bytes,
                      cudaStream_t stream) {
    if (!dbg_) return;
    SRUP_CUDA(cudaStreamSynchronize(stream));
    std::vector<uint8_t> h(bytes);
    SRUP_CUDA(cudaMemcpy(h.data(), p, bytes, cudaMemcpyDeviceToHost));
    dbg_->add(name, dt, std::move(shape), h.data(), bytes);
}

AttentionKind parse_attention(const std::string& name) {
    if (name == "naive") return AttentionKind::Naive;
    if (name == "mea") return AttentionKind::Mea;
    if (name == "flash2") {
#ifdef SRUP_HAVE_FLASH2
        return AttentionKind::Flash2;
#else
        throw std::runtime_error("this build has no FlashAttention-2 (SRUP_FLASH_ATTENTION=OFF)");
#endif
    }
    if (name == "int8") {
        if (!have_int8_attention()) throw std::runtime_error("this build has no INT8 kernels (SRUP_INT8=OFF)");
        return AttentionKind::Int8;
    }
    throw std::runtime_error("unknown attention backend " + name + " (naive|mea|flash2|int8)");
}

// Naive attention (the correctness baseline): per group of heads, S = QK^T/sqrt(d) in fp32 (BF16 inputs,
// fp32 accumulation), row softmax in fp32, O = P V in plain fp32 with V widened to fp32, then BF16.
// This is the arithmetic of PyTorch's MATH backend for BF16 inputs.
void Transformer::attention(const bf16* qkv, bf16* out, int L, cudaStream_t stream) {
    const int D = D_;
    if (attention_ == AttentionKind::Mea) {
        // the scale PyTorch passes: 1/sqrt(head size) in double, then float
        mea_attention_bf16_hdim128(qkv, qkv + D, qkv + 2 * D, 3 * D, out, D, L, heads_,
                                   static_cast<float>(1.0 / std::sqrt(static_cast<double>(kHeadDim))), stream);
        return;
    }
    if (attention_ == AttentionKind::Int8) {
        int8_attention_bf16(qkv, qkv + D, qkv + 2 * D, 3 * static_cast<int64_t>(D), out, D, L, heads_,
                            static_cast<float>(1.0 / std::sqrt(static_cast<double>(kHeadDim))), att8_, stream);
        return;
    }
#ifdef SRUP_HAVE_FLASH2
    if (attention_ == AttentionKind::Flash2) {
        if (flash2_variant_ < 0) {  // the device this transformer runs on (its weights live there)
            int dev = 0, major = 0, minor = 0;
            SRUP_CUDA(cudaGetDevice(&dev));
            SRUP_CUDA(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
            SRUP_CUDA(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
            flash2_variant_ = static_cast<int>(flash2_default_variant(major, minor));
        }
        const Flash2Variant variant = static_cast<Flash2Variant>(flash2_variant_);
        Flash2Args a{};
        a.q = qkv, a.k = qkv + D, a.v = qkv + 2 * D, a.o = out;
        a.lse = lse_;
        a.batch = 1, a.heads = heads_, a.seqlen_q = L, a.seqlen_k = L;
        a.q_row_stride = a.k_row_stride = a.v_row_stride = 3 * static_cast<int64_t>(D);
        a.o_row_stride = D;
        a.q_batch_stride = a.k_batch_stride = a.v_batch_stride = 3 * static_cast<int64_t>(D) * L;
        a.o_batch_stride = static_cast<int64_t>(D) * L;
        a.head_stride = kHeadDim;
        a.scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(kHeadDim)));
        a.variant = variant;
        flash2_forward_bf16_hdim128(a, stream);
        return;
    }
#endif
    const int64_t ld = 3 * static_cast<int64_t>(D);
    float* sc = scores_;
    dit_bf16_to_f32_2d(qkv + 2 * D, ld, v32_, L, D, stream);
    for (int h0 = 0; h0 < heads_; h0 += kHeadsPerChunk) {
        const int hc = std::min(kHeadsPerChunk, heads_ - h0);
        GemmDesc s;
        s.M = L, s.N = L, s.K = kHeadDim;
        s.A = qkv + h0 * kHeadDim, s.lda = ld, s.stride_a = kHeadDim;
        s.B = qkv + D + h0 * kHeadDim, s.ldb = ld, s.stride_b = kHeadDim, s.trans_b = true;
        s.C = sc, s.ldc = L, s.stride_c = static_cast<int64_t>(L) * L, s.out = OutType::F32;
        s.alpha = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
        s.batch = hc;
        gemm_.run(s, stream);
        softmax_rows_inplace_f32(sc, hc * L, L, stream);
        GemmDesc o;
        o.in = InType::F32;
        o.M = L, o.N = kHeadDim, o.K = L;
        o.A = reinterpret_cast<const bf16*>(sc), o.lda = L, o.stride_a = static_cast<int64_t>(L) * L;
        o.B = reinterpret_cast<const bf16*>(v32_ + h0 * kHeadDim), o.ldb = D, o.stride_b = kHeadDim;
        o.trans_b = false;
        o.C = o32_ + h0 * kHeadDim, o.ldc = D, o.stride_c = kHeadDim, o.out = OutType::F32;
        o.batch = hc;
        gemm_.run(o, stream);
    }
    dit_f32_to_bf16(o32_, out, static_cast<size_t>(L) * D, stream);
}

void Transformer::linear(const bf16* X, const DeviceBuffer& w, const DeviceBuffer& wq, const DeviceBuffer& ws,
                         const bf16* bias, bf16* Y, int L, int N, int K, cudaStream_t stream, const Lora* lora) {
    if (lora) run_lora(*lora, X, L, N, K, stream);
    if (w8a8_ && lora) {
        w8a8_linear_add(X, wq.as<int8_t>(), ws.as<float>(), bias, lora_out_, active_->ones.as<bf16>(), Y, xq_, xs_, L, N, K,
                        group_, stream);
    } else if (w8a8_) {
        w8a8_linear(X, wq.as<int8_t>(), ws.as<float>(), bias, Y, xq_, xs_, L, N, K, group_, stream);
    } else {
        tile_linear(X, w.as<bf16>(), bias, Y, L, N, K, stream);
        if (lora) dit_add(Y, lora_out_, static_cast<size_t>(L) * N, stream);
    }
}

void Transformer::linear_gelu(const bf16* X, const DeviceBuffer& w, const DeviceBuffer& wq, const DeviceBuffer& ws,
                              bf16* Y, int L, int N, int K, cudaStream_t stream, const Lora* lora) {
    if (lora) {  // the addition goes in before the GELU
        linear(X, w, wq, ws, nullptr, Y, L, N, K, stream, lora);
        dit_gelu(Y, static_cast<size_t>(L) * N, stream);
    } else if (w8a8_) {
        w8a8_linear_gelu(X, wq.as<int8_t>(), ws.as<float>(), Y, xq_, xs_, L, N, K, group_, stream);
    } else {
        tile_linear(X, w.as<bf16>(), nullptr, Y, L, N, K, stream);
        dit_gelu(Y, static_cast<size_t>(L) * N, stream);
    }
}

void Transformer::tile_linear(const bf16* X, const bf16* W, const bf16* bias, bf16* Y, int L, int N, int K,
                              cudaStream_t stream) {
    const LinearBackend b = linear_backend();
    if (cutlass_linear(b, X, W, bias, Y, L, N, K, gemm_.workspace(), gemm_.workspace_bytes(), stream)) return;
    gemm_.linear(X, W, bias, Y, L, N, K, stream);
}

// What a pass of this kind runs with, or nothing; the blocks read its rows, if it is a signal (mod_of, bias_of), and the model's own otherwise.
Transformer::AdapterWeights* Transformer::use_signal(AdapterUse use, int idx, float share, bool light) {
    AdapterWeights* const with = use == AdapterUse::Photo ? adapter_.get() : use == AdapterUse::Tiles ? tiles_.get() : nullptr;
    SRUP_REQUIRE(use == AdapterUse::None || with, "transformer: no adapter is loaded");
    signal_ = with ? with->signal.get() : nullptr;
    if (signal_) signal_rows(*with->signal, idx, share, light);
    return with;
}

void Transformer::predict(const float* lq, int lh, int lw, float t, float* pred, cudaStream_t stream, AdapterUse use,
                          float share, bool light) {
    const int idx = timestep_index(t);
    const AdapterWeights* const with = use_signal(use, idx, share, light);
    active_ = with && !with->signal ? with : nullptr;
    SRUP_REQUIRE(fits(lh, lw), "transformer: latent sides must be even and at most " + std::to_string(kMaxLatent) + ", and their product at most " +
                                   std::to_string(4 * kMaxTokens));
    rope_for(lh / 2, lw / 2, stream);
    const int L = (lh / 2) * (lw / 2), D = D_, F = F_;
    const size_t LD = static_cast<size_t>(L) * D;
    const bool flash = info_.flash;
    // the widest attention of any block: Flash's blocks are at most as wide as the model
    const size_t LI = static_cast<size_t>(L) * std::max(D, heads_ * kHeadDim);
    // scratch: offsets in a fixed order, 256-byte aligned, all of it leased from the arena for this call
    size_t total = 0;
    auto take = [&](size_t bytes) {
        const size_t o = total;
        total += (bytes + 255) / 256 * 256;
        return o;
    };
    const size_t o_tok_in = take(static_cast<size_t>(L) * kPatchFeatures * 2), o_x = take(LD * 2),
                 o_h = take(LD * 2), o_qkv = take(3 * LI * 2), o_att = take(LI * 2);
    // the feed-forward's values lie where the block's attention had its own: those are read for the last time by the
    // attention's output linear, before the feed-forward writes
    const size_t o_ff = o_qkv;
    total = std::max(total, o_ff + (static_cast<size_t>(L) * F * 2 + 255) / 256 * 256);
    const size_t o_tok_out = take(static_cast<size_t>(L) * kPatchFeatures * 2);
    size_t o_xq = 0, o_xs = 0, o_att8 = 0, o_lse = 0, o_scores = 0, o_v32 = 0, o_o32 = 0, o_x32 = 0;
    if (w8a8_) {
        o_xq = take(static_cast<size_t>(L) * std::max(D, F));
        o_xs = take(static_cast<size_t>(L) * 4);
    }
    // Flash runs its own neighbourhood attention (naive or the tensor-core kernel), with no scratch of its own
    const AttentionKind att_kind = flash ? AttentionKind::Mea : attention_;
    if (flash) {
        o_x32 = take(LD * 4);
    } else if (attention_ == AttentionKind::Int8) {
        o_att8 = take(int8_attention_scratch_bytes(L, heads_));
    } else if (attention_ == AttentionKind::Flash2) {
        o_lse = take(static_cast<size_t>(heads_) * L * 4);
    } else if (attention_ == AttentionKind::Naive) {
        o_scores = take(static_cast<size_t>(kHeadsPerChunk) * L * L * 4);
        o_v32 = take(static_cast<size_t>(L) * D * 4);
        o_o32 = take(static_cast<size_t>(L) * D * 4);
    }
    size_t o_lm = 0, o_lo = 0;
    if (active_) {
        o_lm = take(static_cast<size_t>(L) * active_->max_rank * 2);
        o_lo = take(static_cast<size_t>(L) * std::max(3 * D, F) * 2);
    }
    ArenaLease lease(*arena_, total, stream);
    char* base = lease.base();
    lora_mid_ = active_ ? reinterpret_cast<bf16*>(base + o_lm) : nullptr;
    lora_out_ = active_ ? reinterpret_cast<bf16*>(base + o_lo) : nullptr;
    tok_in_ = reinterpret_cast<bf16*>(base + o_tok_in);
    x_ = reinterpret_cast<bf16*>(base + o_x);
    h_ = reinterpret_cast<bf16*>(base + o_h);
    qkv_ = reinterpret_cast<bf16*>(base + o_qkv);
    att_ = reinterpret_cast<bf16*>(base + o_att);
    ff_ = reinterpret_cast<bf16*>(base + o_ff);
    tok_out_ = reinterpret_cast<bf16*>(base + o_tok_out);
    xq_ = w8a8_ ? reinterpret_cast<int8_t*>(base + o_xq) : nullptr;
    xs_ = w8a8_ ? reinterpret_cast<float*>(base + o_xs) : nullptr;
    att8_ = att_kind == AttentionKind::Int8 ? base + o_att8 : nullptr;
    lse_ = att_kind == AttentionKind::Flash2 ? reinterpret_cast<float*>(base + o_lse) : nullptr;
    scores_ = att_kind == AttentionKind::Naive ? reinterpret_cast<float*>(base + o_scores) : nullptr;
    v32_ = att_kind == AttentionKind::Naive ? reinterpret_cast<float*>(base + o_v32) : nullptr;
    o32_ = att_kind == AttentionKind::Naive ? reinterpret_cast<float*>(base + o_o32) : nullptr;
    x32_ = flash ? reinterpret_cast<float*>(base + o_x32) : nullptr;

    cancel_points_.reset();
    if (graphs_on_ && !dbg_) {
        const GraphKey key{lh, lw, idx, lq, pred, base, attention_, with ? with->serial : 0};
        cancel_points_.point(stream);
        cudaGraphExec_t exec = graphs_.find(key);
        if (!exec) {
            // capture the pass on the private stream (nothing runs while capturing), then replay it on the caller's
            cudaStream_t cs = graphs_.capture_stream();
            cudaGraph_t graph = nullptr;
            bool ok = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
            if (ok) {
                capturing_ = true;
                try {
                    predict_pass(lq, lh, lw, idx, pred, cs);
                } catch (...) {
                    ok = false;
                }
                capturing_ = false;
                ok = cudaStreamEndCapture(cs, &graph) == cudaSuccess && ok && graph;
            }
            cudaGraphExec_t e = nullptr;
            if (ok && cudaGraphInstantiate(&e, graph, 0) == cudaSuccess) {
                graphs_.add(key, e);
                exec = e;
            }
            if (graph) cudaGraphDestroy(graph);
            if (!exec) {
                // this pass cannot be captured here: launch the kernels one by one from now on
                (void)cudaGetLastError();
                graphs_on_ = false;
            }
        }
        if (exec) {
            SRUP_CUDA(cudaGraphLaunch(exec, stream));
            return;
        }
    }
    predict_pass(lq, lh, lw, idx, pred, stream);
}

void Transformer::predict_pass(const float* lq, int lh, int lw, int idx, float* pred, cudaStream_t stream) {
    const int L = (lh / 2) * (lw / 2), D = D_, F = F_;
    const size_t LD = static_cast<size_t>(L) * D;
    const bool flash = info_.flash;
    bf16* x = x_;
    bf16* h = h_;
    bf16* qkv = qkv_;
    bf16* att = att_;
    bf16* ff = ff_;

    cancel_point(stream);
    dit_patchify(lq, tok_in_, 16, lh, lw, stream);
    tile_linear(tok_in_, emb_w_.as<bf16>(), emb_b_.as<bf16>(), x, L, D, kPatchFeatures, stream);
    if (active_) {
        run_lora(active_->emb, tok_in_, L, D, kPatchFeatures, stream);
        dit_add(x, lora_out_, LD, stream);
    }
    if (flash) {
        dit_bf16_to_f32_2d(x, D, x32_, L, D, stream);
        tap("patch_embed", x32_, DType::F32, {1, L, D}, LD * 4, stream);
        // the last block's closing update and the output LayerNorm into h run as one kernel
        const bf16* om = out_mod_.as<bf16>() + static_cast<size_t>(idx) * 2 * D;
        flash_blocks(lh / 2, lw / 2, idx, om, stream);
        tap("final_in", x32_, DType::F32, {1, L, D}, LD * 4, stream);
        tile_linear(h, out_w_.as<bf16>(), out_b_.as<bf16>(), tok_out_, L, kPatchFeatures, D, stream);
        dit_unpatchify(tok_out_, pred, 16, lh, lw, stream);
        return;
    }
    tap("patch_embed", x, DType::BF16, {1, L, D}, LD * 2, stream);

    // as in flash_blocks: each gated residual update is fused with the modulated LayerNorm that follows it
    const int nblocks = static_cast<int>(blocks_.size());
    const bf16* om = out_mod_.as<bf16>() + static_cast<size_t>(idx) * 2 * D;
    for (int bi = 0; bi < nblocks; ++bi) {
        cancel_point(stream);
        const Block& B = blocks_[bi];
        const AdapterWeights::Layers* ad = active_ ? &active_->blocks[bi] : nullptr;
        const bf16* m = mod_of(bi, idx);
        const bool tp = bi == 0 && dbg_;
        if (bi == 0) dit_ln_modulate(x, h, L, D, m, m + D, kLnEps, stream);
        if (tp) tap("b0_attn_in", h, DType::BF16, {1, L, D}, LD * 2, stream);
        linear(h, B.qkv_w, B.qkv_q, B.qkv_s, B.qkv_b.as<bf16>(), qkv, L, 3 * D, D, stream, ad ? &ad->qkv : nullptr);
        dit_qk_norm_rope(qkv, L, heads_, 3 * D, B.q_norm.as<bf16>(), B.k_norm.as<bf16>(), rope_,
                         FLT_EPSILON, stream);
        if (tp) tap("b0_qkv", qkv, DType::BF16, {1, L, 3 * D}, 3 * LD * 2, stream);
        attention(qkv, att, L, stream);
        if (tp) tap("b0_attn_core", att, DType::BF16, {1, L, D}, LD * 2, stream);
        linear(att, B.o_w, B.o_q, B.o_s, B.o_b.as<bf16>(), h, L, D, D, stream, ad ? &ad->o : nullptr);
        if (tp) tap("b0_attn_out", h, DType::BF16, {1, L, D}, LD * 2, stream);
        dit_gated_residual_ln_modulate(x, h, m + 2 * D, bias_of(bi, idx), h, L, D,
                                       m + 3 * D, m + 4 * D, kLnEps, stream);
        if (tp) tap("b0_ff_in", h, DType::BF16, {1, L, D}, LD * 2, stream);
        if (tp) {  // the dump has the activation before the GELU
            linear(h, B.ff_in, B.ffi_q, B.ffi_s, nullptr, ff, L, F, D, stream, ad ? &ad->ff_in : nullptr);
            tap("b0_ff_mid", ff, DType::BF16, {1, L, F}, static_cast<size_t>(L) * F * 2, stream);
            dit_gelu(ff, static_cast<size_t>(L) * F, stream);
        } else {
            linear_gelu(h, B.ff_in, B.ffi_q, B.ffi_s, ff, L, F, D, stream, ad ? &ad->ff_in : nullptr);
        }
        if (tp) tap("b0_ff_act", ff, DType::BF16, {1, L, F}, static_cast<size_t>(L) * F * 2, stream);
        linear(ff, B.ff_out, B.ffo_q, B.ffo_s, nullptr, h, L, D, F, stream, ad ? &ad->ff_out : nullptr);
        if (tp) tap("b0_ff_out", h, DType::BF16, {1, L, D}, LD * 2, stream);
        const bf16* next_mod = bi + 1 == nblocks ? om : mod_of(bi + 1, idx);
        dit_gated_residual_ln_modulate(x, h, m + 5 * D, nullptr, h, L, D, next_mod, next_mod + D, kLnEps, stream);
        if (tap_block(bi)) {
            char name[32];
            std::snprintf(name, sizeof name, "block%02d_out", bi);
            tap(name, x, DType::BF16, {1, L, D}, LD * 2, stream);
        }
    }
    tap("final_in", x, DType::BF16, {1, L, D}, LD * 2, stream);
    tile_linear(h, out_w_.as<bf16>(), out_b_.as<bf16>(), tok_out_, L, kPatchFeatures, D, stream);
    if (active_) {
        run_lora(active_->out, h, L, kPatchFeatures, D, stream);
        dit_add(tok_out_, lora_out_, static_cast<size_t>(L) * kPatchFeatures, stream);
    }
    dit_unpatchify(tok_out_, pred, 16, lh, lw, stream);
}

Transformer::GraphCache::~GraphCache() {
    for (auto& e : entries_) cudaGraphExecDestroy(e.second);
    if (stream_) cudaStreamDestroy(stream_);
}

cudaGraphExec_t Transformer::GraphCache::find(const GraphKey& k) {
    for (size_t i = 0; i < entries_.size(); ++i)
        if (entries_[i].first == k) {
            std::rotate(entries_.begin(), entries_.begin() + static_cast<std::ptrdiff_t>(i),
                        entries_.begin() + static_cast<std::ptrdiff_t>(i) + 1);
            return entries_.front().second;
        }
    return nullptr;
}

void Transformer::GraphCache::add(const GraphKey& k, cudaGraphExec_t exec) {
    entries_.insert(entries_.begin(), {k, exec});
    if (entries_.size() > kEntries) {
        // an executable graph still running is freed when it completes
        cudaGraphExecDestroy(entries_.back().second);
        entries_.pop_back();
    }
}

void Transformer::GraphCache::drop_adapted(uint64_t serial) {
    std::erase_if(entries_, [serial](const auto& e) {
        if (e.first.adapter == serial) cudaGraphExecDestroy(e.second);
        return e.first.adapter == serial;
    });
}

void Transformer::GraphCache::drop_size(int lh, int lw) {
    std::erase_if(entries_, [&](const auto& e) {
        const bool gone = e.first.lh == lh && e.first.lw == lw;
        if (gone) cudaGraphExecDestroy(e.second);
        return gone;
    });
}

cudaStream_t Transformer::GraphCache::capture_stream() {
    if (!stream_) SRUP_CUDA(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    return stream_;
}

// fast.predict for Flash: the residual stays float32; each block's inputs are rounded to BF16 after the modulated
// LayerNorm, its outputs added back in float32 (gate, then the cross-attention bias); the bridge before block 35.
void Transformer::flash_blocks(int th, int tw, int idx, const bf16* final_mod, cudaStream_t stream) {
    const int L = th * tw, D = D_;
    const size_t LD = static_cast<size_t>(L) * D;
    float* x = x32_;
    bf16* h = h_;
    bf16* qkv = qkv_;
    bf16* att = att_;
    bf16* ff = ff_;
    const int win = na2d_window(th, tw);
    const float att_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(kHeadDim)));
    const int nblocks = static_cast<int>(blocks_.size());
    // each gated update of x is fused with the modulated LayerNorm that follows it (bit-identical to the two
    // kernels): the feed-forward's update with the next block's first one, or after the last block with the
    // output's; h_ready: h already holds this block's attention input
    bool h_ready = false;
    for (int bi = 0; bi < nblocks; ++bi) {
        cancel_point(stream);
        const Block& B = blocks_[bi];
        const int I = B.heads * kHeadDim, Fb = B.ff;
        const size_t LI = static_cast<size_t>(L) * I;
        if (bi == kFlashBridgeBlock) {
            dit_f32_to_bf16(x, h, LD, stream);
            tile_linear(h, bridge_w_.as<bf16>(), nullptr, att, L, D, D, stream);
            flash_bridge_add(x, att, bridge_b_.as<bf16>(), L, D, stream);
            tap("bridge_out", x, DType::F32, {1, L, D}, LD * 4, stream);
        }
        const bf16* m = mod_of(bi, idx);
        const bool tp = bi == 0 && dbg_;
        if (!h_ready) flash_ln_modulate(x, h, L, D, m, m + D, kLnEps, stream);
        h_ready = false;
        if (tp) tap("b0_attn_in", h, DType::BF16, {1, L, D}, LD * 2, stream);
        linear(h, B.qkv_w, B.qkv_q, B.qkv_s, B.qkv_b.as<bf16>(), qkv, L, 3 * I, D, stream);
        dit_qk_norm_rope(qkv, L, B.heads, 3 * I, B.q_norm.as<bf16>(), B.k_norm.as<bf16>(), rope_,
                         FLT_EPSILON, stream);
        if (tp) tap("b0_qkv", qkv, DType::BF16, {1, L, 3 * I}, 3 * LI * 2, stream);
        // the tensor-core kernel, or with --attention naive the float32 baseline
        (attention_ == AttentionKind::Naive ? na2d_naive_bf16 : na2d_fast_bf16)(
            qkv, qkv + I, qkv + 2 * I, 3 * static_cast<int64_t>(I), att, I, th, tw, B.heads, win, att_scale, stream);
        if (tp) tap("b0_attn_core", att, DType::BF16, {1, L, I}, LI * 2, stream);
        linear(att, B.o_w, B.o_q, B.o_s, B.o_b.as<bf16>(), h, L, D, I, stream);
        if (tp) tap("b0_attn_out", h, DType::BF16, {1, L, D}, LD * 2, stream);
        flash_gated_add_ln_modulate(x, h, m + 2 * D, bias_of(bi, idx), h, L, D,
                                    m + 3 * D, m + 4 * D, kLnEps, stream);
        if (tp) tap("b0_ff_in", h, DType::BF16, {1, L, D}, LD * 2, stream);
        linear_gelu(h, B.ff_in, B.ffi_q, B.ffi_s, ff, L, Fb, D, stream);
        linear(ff, B.ff_out, B.ffo_q, B.ffo_s, nullptr, h, L, D, Fb, stream);
        if (tp) tap("b0_ff_out", h, DType::BF16, {1, L, D}, LD * 2, stream);
        const bf16* next_mod = nullptr;  // the modulation of the LayerNorm that follows, if it can be fused
        if (bi + 1 == nblocks)
            next_mod = final_mod;
        else if (bi + 1 != kFlashBridgeBlock)
            next_mod = mod_of(bi + 1, idx);
        if (next_mod) {
            flash_gated_add_ln_modulate(x, h, m + 5 * D, nullptr, h, L, D, next_mod, next_mod + D, kLnEps, stream);
            h_ready = true;
        } else {
            flash_gated_add(x, h, m + 5 * D, nullptr, L, D, stream);
        }
        if (tap_block(bi)) {
            char name[32];
            std::snprintf(name, sizeof name, "block%02d_out", bi);
            tap(name, x, DType::F32, {1, L, D}, LD * 4, stream);
        }
    }
}


// ---- Flash over the whole picture --------------------------------------------------------------------------------
// After speedyrulz's fork (github.com/speedyrulz/SR-Upscale, v0.2.5, MIT): one pass over the whole latent, the
// scratch in one lease, the feed-forward over row chunks (its rows are independent; the chunk bounds the hidden
// buffer, as the reference's 32768). The block arithmetic is flash_blocks' (the same kernels and roundings).

namespace {

constexpr int kFlashFfRows = 16384;

struct FlashWholeScratch {
    size_t tok_in = 0, x = 0, h = 0, qkv = 0, att = 0, ff = 0, rope = 0, tok_out = 0, xq = 0, xs = 0, total = 0;
};

FlashWholeScratch flash_whole_layout(const TransformerInfo& info, int lh, int lw, bool w8a8) {
    FlashWholeScratch s;
    auto take = [&](size_t bytes) {
        const size_t o = s.total;
        s.total += (bytes + 255) / 256 * 256;
        return o;
    };
    const size_t L = static_cast<size_t>(lh / 2) * (lw / 2), D = info.model_dim;
    size_t I = 0, F = 0;  // the widest attention and feed-forward of any block
    for (int heads : info.block_heads) I = std::max<size_t>(I, static_cast<size_t>(heads) * kHeadDim);
    for (int ff : info.block_ff) F = std::max<size_t>(F, static_cast<size_t>(ff));
    const size_t C = std::min<size_t>(L, kFlashFfRows);
    s.tok_in = take(L * kPatchFeatures * 2);
    s.x = take(L * D * 4);  // the float32 residual stream
    s.h = take(L * D * 2);
    s.qkv = take(3 * L * I * 2);
    s.att = take(L * std::max(D, I) * 2);
    s.ff = take(C * F * 2);
    s.rope = take(L * 64 * sizeof(float2));
    s.tok_out = take(L * kPatchFeatures * 2);
    if (w8a8) {
        s.xq = take(std::max({L * D, L * I, C * F}));
        s.xs = take(L * 4);
    }
    return s;
}

}  // namespace

uint64_t Transformer::flash_scratch_bytes(const TransformerInfo& info, int lh, int lw, bool w8a8) {
    return flash_whole_layout(info, lh, lw, w8a8).total;
}

void Transformer::predict_whole(const float* lq, int lh, int lw, float t, float* pred, cudaStream_t stream, AdapterUse use, float share, bool light) {
    SRUP_REQUIRE(info_.flash, "predict_whole is for Flash transformers");
    SRUP_REQUIRE(lh >= 2 && lw >= 2 && lh % 2 == 0 && lw % 2 == 0 && lh <= kFlashMaxLatent && lw <= kFlashMaxLatent,
                 "predict_whole: the latent's sides must be even and at most " + std::to_string(kFlashMaxLatent));
    const int idx = timestep_index(t);
    use_signal(use, idx, share, light);
    const int gh = lh / 2, gw = lw / 2, L = gh * gw, D = D_;
    const size_t LD = static_cast<size_t>(L) * D;
    const FlashWholeScratch fs = flash_whole_layout(info_, lh, lw, w8a8_);
    // the rotary angles, uploaded before the lease (their buffer is freed when this returns)
    DeviceBuffer dargs = upload_vec(rope_angles(gh, gw));
    ArenaLease lease(*arena_, fs.total, stream);
    char* base = lease.base();
    bf16* tok_in = reinterpret_cast<bf16*>(base + fs.tok_in);
    float* x = reinterpret_cast<float*>(base + fs.x);
    bf16* h = reinterpret_cast<bf16*>(base + fs.h);
    bf16* qkv = reinterpret_cast<bf16*>(base + fs.qkv);
    bf16* att = reinterpret_cast<bf16*>(base + fs.att);
    bf16* ff = reinterpret_cast<bf16*>(base + fs.ff);
    float2* rope = reinterpret_cast<float2*>(base + fs.rope);
    bf16* tok_out = reinterpret_cast<bf16*>(base + fs.tok_out);
    xq_ = w8a8_ ? reinterpret_cast<int8_t*>(base + fs.xq) : nullptr;
    xs_ = w8a8_ ? reinterpret_cast<float*>(base + fs.xs) : nullptr;
    const int win = na2d_window(gh, gw);
    const float att_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(kHeadDim)));
    const int C = std::min(L, kFlashFfRows);

    cancel_points_.reset();
    cancel_points_.point(stream);
    dit_rope_table(dargs.as<float>(), rope, static_cast<size_t>(L) * 64, stream);
    dit_patchify(lq, tok_in, 16, lh, lw, stream);
    tile_linear(tok_in, emb_w_.as<bf16>(), emb_b_.as<bf16>(), h, L, D, kPatchFeatures, stream);
    dit_bf16_to_f32_2d(h, D, x, L, D, stream);
    for (int bi = 0; bi < static_cast<int>(blocks_.size()); ++bi) {
        cancel_points_.point(stream);
        const Block& B = blocks_[bi];
        const int I = B.heads * kHeadDim, Fb = B.ff;
        if (bi == kFlashBridgeBlock) {
            dit_f32_to_bf16(x, h, LD, stream);
            tile_linear(h, bridge_w_.as<bf16>(), nullptr, att, L, D, D, stream);
            flash_bridge_add(x, att, bridge_b_.as<bf16>(), L, D, stream);
        }
        const bf16* m = mod_of(bi, idx);
        flash_ln_modulate(x, h, L, D, m, m + D, kLnEps, stream);
        linear(h, B.qkv_w, B.qkv_q, B.qkv_s, B.qkv_b.as<bf16>(), qkv, L, 3 * I, D, stream);
        dit_qk_norm_rope(qkv, L, B.heads, 3 * I, B.q_norm.as<bf16>(), B.k_norm.as<bf16>(), rope, FLT_EPSILON, stream);
        (attention_ == AttentionKind::Naive ? na2d_naive_bf16 : na2d_fast_bf16)(
            qkv, qkv + I, qkv + 2 * I, 3 * static_cast<int64_t>(I), att, I, gh, gw, B.heads, win, att_scale, stream);
        linear(att, B.o_w, B.o_q, B.o_s, B.o_b.as<bf16>(), h, L, D, I, stream);
        flash_gated_add(x, h, m + 2 * D, bias_of(bi, idx), L, D, stream);
        for (int r0 = 0; r0 < L; r0 += C) {
            const int rows = std::min(C, L - r0);
            float* xr = x + static_cast<size_t>(r0) * D;
            flash_ln_modulate(xr, h, rows, D, m + 3 * D, m + 4 * D, kLnEps, stream);
            linear_gelu(h, B.ff_in, B.ffi_q, B.ffi_s, ff, rows, Fb, D, stream);
            linear(ff, B.ff_out, B.ffo_q, B.ffo_s, nullptr, att, rows, D, Fb, stream);
            flash_gated_add(xr, att, m + 5 * D, nullptr, rows, D, stream);
        }
    }
    const bf16* om = out_mod_.as<bf16>() + static_cast<size_t>(idx) * 2 * D;
    flash_ln_modulate(x, h, L, D, om, om + D, kLnEps, stream);
    tile_linear(h, out_w_.as<bf16>(), out_b_.as<bf16>(), tok_out, L, kPatchFeatures, D, stream);
    dit_unpatchify(tok_out, pred, 16, lh, lw, stream);
    SRUP_CUDA(cudaStreamSynchronize(stream));  // dargs is freed on return
}

}  // namespace srup
