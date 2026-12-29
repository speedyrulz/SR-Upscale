#include "model_info.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

#include "common.h"
#include "json.h"

namespace srup {

namespace {

const std::vector<float> kTimesteps19 = {0.07f, 0.086f, 0.1f,  0.118f, 0.134f, 0.15f,  0.17f,
                                         0.18f, 0.1885f, 0.207f, 0.21f, 0.2255f, 0.244f, 0.27f,
                                         0.278f, 0.3f,  0.312f, 0.346f, 0.38f};
const std::vector<float> kTimesteps26 = {0.005f, 0.01f,  0.015f, 0.02f,  0.025f, 0.035f, 0.05f,
                                         0.07f,  0.086f, 0.1f,   0.118f, 0.134f, 0.15f,  0.17f,
                                         0.18f,  0.1885f, 0.207f, 0.21f, 0.2255f, 0.244f, 0.27f,
                                         0.278f, 0.3f,   0.312f, 0.346f, 0.38f};

std::vector<float> timesteps_from_json(const Json& j) {
    std::vector<float> v;
    for (const auto& x : j.array()) v.push_back(static_cast<float>(x.number()));
    return v;
}

bool contains_timestep(const std::vector<float>& table, float t) {
    for (float x : table)
        if (std::fabs(static_cast<double>(x) - t) <= 1e-6) return true;
    return false;
}

int count_blocks(const SafeTensors& st) {
    std::set<int> idx;
    const std::string prefix = "visual_transformer_blocks.";
    for (const auto& [name, _] : st.tensors()) {
        if (name.rfind(prefix, 0) != 0) continue;
        size_t dot = name.find('.', prefix.size());
        if (dot == std::string::npos) continue;
        idx.insert(std::stoi(name.substr(prefix.size(), dot - prefix.size())));
    }
    if (idx.empty()) return 0;
    if (*idx.begin() != 0 || *idx.rbegin() != static_cast<int>(idx.size()) - 1) return -1;
    return static_cast<int>(idx.size());
}

bool identify_transformer(const SafeTensors& st, TransformerInfo& t, std::string& why) {
    const auto* q4 = st.find("visual_transformer_blocks.0.self_attention.to_query.weight");
    const auto* fq = st.find("visual_transformer_blocks.0.self_attention.qkv.weight");
    t.flash = !q4 && fq && st.has("bridge.weight");
    // the first block's first linear: to_query, or Flash's fused qkv
    const auto* q = t.flash ? fq : q4;
    const auto* tet = st.find("time_embed_table");
    const auto* emb = st.find("visual_embeddings.in_layer.weight");
    const auto* out = st.find("out_layer.out_layer.weight");
    const auto* om = st.find("out_layer.modulation.out_layer.weight");
    if (!q || !tet || !emb || !out || !om) {
        why = "not an ImageSR transformer (missing block, embedding, output or time table tensors)";
        return false;
    }
    t.blocks = count_blocks(st);
    if (t.blocks <= 0) {
        why = "transformer block indices are not contiguous";
        return false;
    }
    // The sizes come from the file's tensor shapes: a shape with too few dimensions, a size of zero or one that does
    // not fit an int is a file that is not usable (and the head count below is a division by head_dim).
    const auto* qn = st.find("visual_transformer_blocks.0.self_attention.query_norm.weight");
    const auto* ff = st.find("visual_transformer_blocks.0.feed_forward.in_layer.weight");
    if (!qn || !ff) {
        why = "not an ImageSR transformer (missing query norm or feed-forward tensor)";
        return false;
    }
    bool shapes_ok = true;
    auto dim = [&](const TensorInfo* x, size_t axis) {
        if (axis >= x->shape.size() || x->shape[axis] <= 0 || x->shape[axis] > INT32_MAX) {
            shapes_ok = false;
            return 1;
        }
        return static_cast<int>(x->shape[axis]);
    };
    t.model_dim = t.flash ? dim(emb, 0) : dim(q, 0);
    t.time_dim = dim(tet, 1);
    const int num_t = dim(tet, 0);
    t.head_dim = dim(qn, 0);
    t.ff_dim = dim(ff, 0);
    t.in_channels = dim(emb, 1) / 4;
    if (!shapes_ok) {
        why = "a tensor shape is missing a dimension or has a size of zero";
        return false;
    }
    if (t.model_dim % t.head_dim != 0) {
        why = "model width " + std::to_string(t.model_dim) + " is not a multiple of the head size " +
              std::to_string(t.head_dim);
        return false;
    }
    t.heads = t.model_dim / t.head_dim;
    if (t.flash) {
        // widths per block from each block's own tensors
        const int D = t.model_dim, hd = t.head_dim;
        t.heads = t.ff_dim = 0;
        for (int b = 0; b < t.blocks; ++b) {
            const std::string p = "visual_transformer_blocks." + std::to_string(b) + ".";
            const auto* qkv = st.find(p + "self_attention.qkv.weight");
            const auto* qkvb = st.find(p + "self_attention.qkv.bias");
            const auto* ow = st.find(p + "self_attention.out_layer.weight");
            const auto* fi = st.find(p + "feed_forward.in_layer.weight");
            const auto* fo = st.find(p + "feed_forward.out_layer.weight");
            if (!qkv || !qkvb || !ow || !fi || !fo) {
                why = "Flash block " + std::to_string(b) + " is missing a tensor";
                return false;
            }
            const int n3 = dim(qkv, 0), ffw = dim(fi, 0);
            if (!shapes_ok || n3 % (3 * hd) != 0 || dim(qkv, 1) != D || dim(ow, 0) != D || dim(ow, 1) != n3 / 3 ||
                dim(fi, 1) != D || dim(fo, 0) != D || dim(fo, 1) != ffw || qkvb->numel() != n3) {
                why = "Flash block " + std::to_string(b) + " has inconsistent shapes";
                return false;
            }
            t.block_heads.push_back(n3 / (3 * hd));
            t.block_ff.push_back(ffw);
            t.heads = std::max(t.heads, t.block_heads.back());
            t.ff_dim = std::max(t.ff_dim, ffw);
        }
        const auto* br = st.find("bridge.weight");
        const auto* bb = st.find("bridge_bias");
        if (t.blocks <= kFlashBridgeBlock || !bb || br->shape.size() != 2 || br->shape[0] != D || br->shape[1] != D ||
            bb->numel() != D) {
            why = "Flash bridge missing or of the wrong shape";
            return false;
        }
    } else {
        t.block_heads.assign(t.blocks, t.heads);
        t.block_ff.assign(t.blocks, t.ff_dim);
    }

    const auto* table = st.find("visual_transformer_blocks.0.visual_modulation_table");
    const auto* lin = st.find("visual_transformer_blocks.0.visual_modulation.out_layer.weight");
    if (table && table->shape.size() == 2 && table->shape[1] == 6 * t.model_dim && table->shape[0] == num_t) {
        t.generation = 'B';
    } else if (lin && lin->shape.size() == 2 && lin->shape[0] == 9 * t.model_dim && lin->shape[1] == t.time_dim) {
        t.generation = 'A';
    } else {
        why = "unknown block modulation layout";
        return false;
    }
    if (t.flash && t.generation != 'B') {
        why = "Flash without modulation tables";
        return false;
    }

    if (q->dtype == DType::BF16) {
        t.precision = Precision::BF16;
    } else if (q->dtype == DType::I8) {
        const std::string first = std::string("visual_transformer_blocks.0.self_attention.") +
                                (t.flash ? "qkv" : "to_query");
        const std::string marker = first + ".comfy_quant";
        if (!st.has(marker) || !st.has(first + ".weight_scale")) {
            why = "INT8 weights without ConvRot scales";
            return false;
        }
        auto bytes = st.read_bytes(marker);
        Json qj = Json::parse(std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
        if (qj["format"].str() != "int8_tensorwise" || !qj.has("convrot") || !qj["convrot"].boolean()) {
            why = "unsupported quantization: " + std::string(bytes.begin(), bytes.end());
            return false;
        }
        t.convrot_group = qj.has("convrot_groupsize") ? static_cast<int>(qj["convrot_groupsize"].number()) : 256;
        if (t.convrot_group != 256) {
            why = "ConvRot group size " + std::to_string(t.convrot_group) + " is not supported (256 only)";
            return false;
        }
        t.precision = Precision::Int8ConvRot;
    } else {
        why = std::string("unsupported linear weight dtype ") + dtype_name(q->dtype);
        return false;
    }

    // Timesteps: header metadata, then a sibling config.json, then the built-in lists.
    const auto& meta = st.metadata();
    if (auto it = meta.find("baked_timesteps"); it != meta.end()) {
        t.timesteps = timesteps_from_json(Json::parse(it->second));
        t.timestep_source = "header metadata (baked_timesteps)";
    } else if (auto it2 = meta.find("kandinsky-imagesr.transformer_config"); it2 != meta.end()) {
        Json cfg = Json::parse(it2->second);
        if (cfg.has("baked_timesteps")) {
            t.timesteps = timesteps_from_json(cfg["baked_timesteps"]);
            t.timestep_source = "header metadata (kandinsky-imagesr.transformer_config)";
        }
    }
    if (t.timesteps.empty()) {
        auto cfg_path = st.path().parent_path() / "config.json";
        std::ifstream in(cfg_path, std::ios::binary);
        if (in) {
            std::stringstream ss;
            ss << in.rdbuf();
            try {
                Json cfg = Json::parse(ss.str());
                if (cfg.has("baked_timesteps")) {
                    auto v = timesteps_from_json(cfg["baked_timesteps"]);
                    if (static_cast<int>(v.size()) == num_t) {
                        t.timesteps = v;
                        t.timestep_source = "sibling config.json";
                    }
                }
            } catch (const std::exception&) {
            }
        }
    }
    if (t.timesteps.empty()) {
        if (num_t == 19) t.timesteps = kTimesteps19;
        else if (num_t == 26) t.timesteps = kTimesteps26;
        t.timestep_source = "built-in list";
    }
    if (static_cast<int>(t.timesteps.size()) != num_t) {
        why = "timestep table has " + std::to_string(num_t) + " rows but " + std::to_string(t.timesteps.size()) +
              " timesteps are known";
        return false;
    }
    for (int s : {1, 2, 4}) {
        bool all = true;
        for (float ts : creativity_timesteps(s)) all = all && contains_timestep(t.timesteps, ts);
        if (all) t.scales.push_back(s);
    }
    return true;
}

bool identify_vae(const SafeTensors& st, VaeInfo& v, std::string& why) {
    if (st.has("encoder.layers.0.weight") && st.has("decoder.layers.0.weight")) {
        // a tiny autoencoder (diffusers AutoencoderTiny, as TAEF1): the latent is the encoder's last output and the
        // decoder's first input
        const auto* dec_in = st.find("decoder.layers.0.weight");
        const auto* enc_out = st.find("encoder.layers.14.weight");
        if (!enc_out || dec_in->shape.size() != 4 || enc_out->shape.size() != 4) {
            why = "unknown tiny autoencoder layout";
            return false;
        }
        v.layout = VaeLayout::Taef1;
        v.dtype = dec_in->dtype;
        v.latent_channels = static_cast<int>(dec_in->shape[1]);
        if (enc_out->shape[0] != v.latent_channels) {
            why = "encoder output does not match the decoder's latent channels";
            return false;
        }
        if (v.dtype != DType::F32 && v.dtype != DType::BF16 && v.dtype != DType::F16) {
            why = std::string("unsupported VAE dtype ") + dtype_name(v.dtype);
            return false;
        }
        return true;
    }
    const auto* conv_in_dec = st.find("decoder.conv_in.weight");
    const auto* conv_out_enc = st.find("encoder.conv_out.weight");
    const auto* conv_in_enc = st.find("encoder.conv_in.weight");
    if (!conv_in_dec || !conv_out_enc || !conv_in_enc) {
        why = "not a VAE (missing encoder/decoder convolutions)";
        return false;
    }
    if (st.has("decoder.mid.attn_1.q.weight") && st.has("encoder.down.0.block.0.conv1.weight")) {
        v.layout = VaeLayout::BFL;
    } else if (st.has("decoder.mid_block.attentions.0.to_q.weight") &&
               st.has("encoder.down_blocks.0.resnets.0.conv1.weight")) {
        v.layout = VaeLayout::Diffusers;
    } else {
        why = "unknown VAE key layout";
        return false;
    }
    v.dtype = conv_in_dec->dtype;
    v.latent_channels = static_cast<int>(conv_in_dec->shape.at(1));
    if (conv_out_enc->shape.at(0) != 2 * v.latent_channels) {
        why = "encoder output does not match the decoder's latent channels";
        return false;
    }
    if (v.dtype != DType::F32 && v.dtype != DType::BF16 && v.dtype != DType::F16) {
        why = std::string("unsupported VAE dtype ") + dtype_name(v.dtype);
        return false;
    }
    return true;
}

}  // namespace

const std::vector<float>& creativity_timesteps(int scale) {
    static const std::vector<float> x1 = {0.005f, 0.015f, 0.025f, 0.035f, 0.05f, 0.07f, 0.086f, 0.10f, 0.118f};
    static const std::vector<float> x2 = {0.07f, 0.086f, 0.118f, 0.134f, 0.15f, 0.18f, 0.21f, 0.27f, 0.30f};
    static const std::vector<float> x4 = {0.17f, 0.1885f, 0.207f, 0.2255f, 0.244f, 0.278f, 0.312f, 0.346f, 0.38f};
    static const std::vector<float> none;
    switch (scale) {
        case 1: return x1;
        case 2: return x2;
        case 4: return x4;
        default: return none;
    }
}

const std::vector<float>& gentle_timesteps(int scale) {
    static const std::vector<float> x2 = {0.015f, 0.025f, 0.035f, 0.05f, 0.07f, 0.086f, 0.10f, 0.118f, 0.15f};
    static const std::vector<float> x4 = {0.05f, 0.07f, 0.086f, 0.10f, 0.118f, 0.134f, 0.15f, 0.17f, 0.207f};
    return scale == 2 ? x2 : scale == 4 ? x4 : creativity_timesteps(scale);
}

ModelInfo identify(const SafeTensors& st) {
    ModelInfo info;
    std::string why_t, why_v;
    try {
        if (identify_transformer(st, info.transformer, why_t)) {
            info.kind = FileKind::Transformer;
            return info;
        }
    } catch (const Cancelled&) {
        throw;  // a load cancelled while the file is examined: not a reason to call the file unusable
    } catch (const HostOutOfMemory&) {
        throw;  // nor is a system out of memory
    } catch (const std::exception& e) {
        why_t = e.what();
    }
    try {
        if (identify_vae(st, info.vae, why_v)) {
            info.kind = FileKind::Vae;
            return info;
        }
    } catch (const Cancelled&) {
        throw;
    } catch (const HostOutOfMemory&) {
        throw;
    } catch (const std::exception& e) {
        why_v = e.what();
    }
    info.reason = "transformer: " + why_t + "; VAE: " + why_v;
    return info;
}

TransformerInfo require_transformer(const SafeTensors& st) {
    TransformerInfo t;
    std::string why;
    if (!identify_transformer(st, t, why))
        throw std::runtime_error(utf8_from_wide(st.path().wstring()) + " is not a supported transformer: " + why);
    return t;
}

VaeInfo require_vae(const SafeTensors& st) {
    VaeInfo v;
    std::string why;
    if (!identify_vae(st, v, why))
        throw std::runtime_error(utf8_from_wide(st.path().wstring()) + " is not a supported VAE: " + why);
    if (v.latent_channels != 16)
        throw std::runtime_error(utf8_from_wide(st.path().wstring()) + " is a VAE with " +
                                 std::to_string(v.latent_channels) +
                                 " latent channels; this model needs the 16-channel Flux VAE");
    return v;
}

std::string describe(const ModelInfo& info) {
    std::ostringstream o;
    if (info.kind == FileKind::Transformer) {
        const auto& t = info.transformer;
        o << "kind:        transformer" << (t.flash ? ", Kandinsky ImageSR 2.0 Flash" : "") << "\n";
        o << "generation:  " << t.generation
          << (t.generation == 'A' ? " (repack: modulation linears, computed at load)" : " (official: modulation tables)")
          << "\n";
        o << "precision:   " << (t.precision == Precision::BF16 ? "BF16" : "INT8 ConvRot (group 256)") << "\n";
        if (t.flash) {
            int heads = 0, ff = 0;
            for (int b = 0; b < t.blocks; ++b) heads += t.block_heads[b], ff += t.block_ff[b];
            o << "shape:       " << t.blocks << " blocks, width " << t.model_dim << ", heads of " << t.head_dim
              << " per block " << *std::min_element(t.block_heads.begin(), t.block_heads.end()) << " to " << t.heads
              << " (sum " << heads << "), feed-forward " << *std::min_element(t.block_ff.begin(), t.block_ff.end())
              << " to " << t.ff_dim << " (sum " << ff << "), bridge before block " << kFlashBridgeBlock
              << ", neighbourhood attention " << kFlashWindow << " x " << kFlashWindow << ", time " << t.time_dim
              << ", latent " << t.in_channels << " channels\n";
        } else {
            o << "shape:       " << t.blocks << " blocks, width " << t.model_dim << ", " << t.heads << " heads of "
              << t.head_dim << ", feed-forward " << t.ff_dim << ", time " << t.time_dim << ", latent "
              << t.in_channels << " channels\n";
        }
        o << "timesteps:   " << t.timesteps.size() << " (" << t.timestep_source << "):";
        for (float x : t.timesteps) o << " " << x;
        o << "\n";
        o << "scales:      ";
        for (size_t i = 0; i < t.scales.size(); ++i) o << (i ? ", " : "") << "x" << t.scales[i];
        o << "\n";
    } else if (info.kind == FileKind::Vae) {
        const auto& v = info.vae;
        o << "kind:        VAE\n";
        o << "layout:      "
          << (v.layout == VaeLayout::BFL         ? "BFL (Flux original keys)"
              : v.layout == VaeLayout::Taef1 ? "tiny autoencoder (TAEF1: faster, less faithful)"
                                             : "diffusers")
          << "\n";
        o << "dtype:       " << dtype_name(v.dtype) << "\n";
        o << "latent:      " << v.latent_channels << " channels";
        if (v.latent_channels != 16) o << "  -> REJECTED: this model needs the 16-channel Flux VAE";
        o << "\n";
    } else {
        o << "kind:        unknown (" << info.reason << ")\n";
    }
    return o.str();
}

}  // namespace srup
