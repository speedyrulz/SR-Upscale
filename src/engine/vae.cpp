#include "vae.h"

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <memory>
#include <regex>
#include <stdexcept>

#include "conv2d.h"
#include "dit_kernels.h"
#include "parallel.h"
#include "safetensors.h"

namespace srup {

namespace {

constexpr int kGroups = 32;
constexpr float kEps = 1e-6f;

// Maps a diffusers key to the file's own key.
std::string map_key(const std::string& k, VaeLayout layout) {
    if (layout == VaeLayout::Diffusers) return k;
    std::string s = k;
    auto rep = [&](const std::string& a, const std::string& b) {
        size_t p = s.find(a);
        if (p != std::string::npos) s.replace(p, a.size(), b);
    };
    rep("conv_norm_out", "norm_out");
    std::smatch m;
    static const std::regex enc_res(R"(encoder\.down_blocks\.(\d+)\.resnets\.(\d+))");
    static const std::regex enc_down(R"(encoder\.down_blocks\.(\d+)\.downsamplers\.0\.conv)");
    static const std::regex dec_res(R"(decoder\.up_blocks\.(\d+)\.resnets\.(\d+))");
    static const std::regex dec_up(R"(decoder\.up_blocks\.(\d+)\.upsamplers\.0\.conv)");
    if (std::regex_search(s, m, enc_res))
        s = m.prefix().str() + "encoder.down." + m[1].str() + ".block." + m[2].str() + m.suffix().str();
    else if (std::regex_search(s, m, enc_down))
        s = m.prefix().str() + "encoder.down." + m[1].str() + ".downsample.conv" + m.suffix().str();
    else if (std::regex_search(s, m, dec_res))
        s = m.prefix().str() + "decoder.up." + std::to_string(3 - std::stoi(m[1].str())) + ".block." + m[2].str() +
            m.suffix().str();
    else if (std::regex_search(s, m, dec_up))
        s = m.prefix().str() + "decoder.up." + std::to_string(3 - std::stoi(m[1].str())) + ".upsample.conv" +
            m.suffix().str();
    rep("mid_block.resnets.0", "mid.block_1");
    rep("mid_block.resnets.1", "mid.block_2");
    rep("mid_block.attentions.0.group_norm", "mid.attn_1.norm");
    rep("mid_block.attentions.0.to_q", "mid.attn_1.q");
    rep("mid_block.attentions.0.to_k", "mid.attn_1.k");
    rep("mid_block.attentions.0.to_v", "mid.attn_1.v");
    rep("mid_block.attentions.0.to_out.0", "mid.attn_1.proj_out");
    rep("conv_shortcut", "nin_shortcut");
    return s;
}

struct Loader {
    const SafeTensors& st;
    VaeLayout layout;
    size_t& bytes;
    // FP16 path: every value keeps the file's own precision (a BF16 file's values are what they are; an F16 or F32
    // file's are not rounded through BF16); the 16-bit operands are then rounded once to FP16. BF16 path: every value
    // rounded to BF16 as the reference's BF16 VAE does.
    bool f16;

    std::vector<float> get(const std::string& key, std::vector<int64_t>* shape = nullptr) {
        const std::string k = map_key(key, layout);
        const TensorInfo& ti = st.info(k);
        if (shape) *shape = ti.shape;
        auto v = st.read_f32(k);
        if (!f16)
            for (float& x : v) x = round_bf16(x);  // the reference runs the VAE in BF16
        return v;
    }
    [[noreturn]] static void unexpected(const std::string& prefix) { throw std::runtime_error("vae: unexpected shape of " + prefix); }
    DeviceBuffer up_bf16(const std::vector<float>& v) {
        auto h = to_bf16_host(v);
        bytes += h.size() * 2;
        return upload_vec(h);
    }
    // the operands' precision: BF16 or FP16
    DeviceBuffer up16(const std::vector<float>& v) {
        if (!f16) return up_bf16(v);
        auto h = to_f16_host(v);
        bytes += h.size() * 2;
        return upload_vec(h);
    }
    DeviceBuffer up_f32(const std::vector<float>& v) {
        bytes += v.size() * 4;
        return upload_vec(v);
    }
    static int threads() { return std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 16); }
    ConvW conv(const std::string& prefix) {
        const TensorInfo& ti = st.info(map_key(prefix + ".weight", layout));
        const std::vector<int64_t>& sh = ti.shape;
        auto b = get(prefix + ".bias");
        if ((sh.size() != 2 && sh.size() != 4) || b.size() != static_cast<size_t>(sh[0])) unexpected(prefix);
        ConvW c;
        c.K = static_cast<int>(sh[0]);
        c.C = static_cast<int>(sh[1]);
        c.R = sh.size() == 4 ? static_cast<int>(sh[2]) : 1;
        c.S = sh.size() == 4 ? static_cast<int>(sh[3]) : 1;
        c.Cpad = (c.C + 7) / 8 * 8;
        c.Kpad = (c.K + 7) / 8 * 8;
        // [K, C, R, S] of the file to [Kpad, R, S, Cpad], zeros in the padding: a filter at a time, straight to 16 bits
        const size_t taps = static_cast<size_t>(c.R) * c.S, in = taps * c.C, row = taps * c.Cpad;
        const auto h = std::make_unique_for_overwrite<uint16_t[]>(c.Kpad * row);
        const int nt = threads();
        parallel_strided(nt, nt, [&](int t) {
            std::vector<float> w(in), wr(row, 0.0f);
            for (int k = t; k < c.Kpad; k += nt) {
                if (k >= c.K) {
                    std::fill_n(h.get() + k * row, row, uint16_t{0});
                    continue;
                }
                st.read_f32(ti, k * in, in, w.data());
                if (!f16)
                    for (float& x : w) x = round_bf16(x);
                for (int ci = 0; ci < c.C; ++ci)
                    for (size_t i = 0; i < taps; ++i) wr[i * c.Cpad + ci] = w[ci * taps + i];
                if (f16) to_f16_host(wr.data(), row, h.get() + k * row);
                else to_bf16_host(wr.data(), row, h.get() + k * row);
            }
        });
        std::vector<float> br(c.Kpad, 0.0f);
        for (int k = 0; k < c.K; ++k) br[k] = b[k];
        bytes += c.Kpad * row * 2;
        c.w = upload(h.get(), c.Kpad * row * 2);
        c.b = up16(br);
        c.b32 = up_f32(br);
        return c;
    }
    // Weights for conv3x3(pad 1) after nearest 2x upsampling, as the 4x4 kernel of a stride-2 transposed
    // convolution: output row 2i+a takes input rows i-1, i (a = 0) or i, i+1 (a = 1) with the 3x3 rows summed, which
    // in transposed-convolution taps (output row = 2p - 1 + r) is r = 0: W2, 1: W1+W2, 2: W0+W1, 3: W0 (columns the
    // same). Sums are exact in double and rounded once to BF16 (or FP16). Layout [Cin, 4, 4, Cout].
    ConvW upconv(const std::string& prefix) {
        std::vector<int64_t> sh;
        auto w = get(prefix + ".weight", &sh);
        auto b = get(prefix + ".bias");
        ConvW c;
        c.K = c.Kpad = static_cast<int>(sh[0]);
        c.C = c.Cpad = static_cast<int>(sh[1]);
        c.R = c.S = 4;
        if (sh.size() != 4 || sh[2] != 3 || sh[3] != 3 || c.C % 8 || c.K % 8 || b.size() != static_cast<size_t>(c.K))
            throw std::runtime_error("vae: unexpected upsample convolution shape for " + prefix);
        static const int taps[4][2] = {{2, -1}, {1, 2}, {0, 1}, {0, -1}};
        std::vector<float> w4(f16 ? 0 : static_cast<size_t>(c.C) * 16 * c.K);
        std::vector<uint16_t> w4h(f16 ? static_cast<size_t>(c.C) * 16 * c.K : 0);
        const CancelFlag cancel = current_cancel();
        parallel_strided(c.C, threads(), [&](int ci) {
            check_cancel(cancel);
            for (int r = 0; r < 4; ++r)
                for (int s = 0; s < 4; ++s)
                    for (int k = 0; k < c.K; ++k) {
                        double sum = 0;
                        for (int r0 : taps[r])
                            for (int s0 : taps[s])
                                if (r0 >= 0 && s0 >= 0)
                                    sum += w[((static_cast<size_t>(k) * c.C + ci) * 3 + r0) * 3 + s0];
                        const size_t o = ((static_cast<size_t>(ci) * 4 + r) * 4 + s) * c.K + k;
                        if (f16) w4h[o] = f64_to_f16(sum);
                        else w4[o] = round_double_to_bf16(sum);
                    }
        });
        if (f16) {
            bytes += w4h.size() * 2;
            c.w = upload_vec(w4h);
        } else {
            c.w = up_bf16(w4);
        }
        c.b = up16(b);
        return c;
    }
    // Nearest BF16 value (ties to even) of a double, rounded once.
    static float round_double_to_bf16(double v) {
        if (v == 0.0 || !std::isfinite(v)) return static_cast<float>(v);
        int e = 0;
        const double m = std::frexp(v, &e);  // 0.5 <= |m| < 1: 8 significant bits are m * 2^8
        return static_cast<float>(std::ldexp(std::nearbyint(std::ldexp(m, 8)), e - 8));
    }
    NormW norm(const std::string& prefix) {
        NormW n;
        auto g = get(prefix + ".weight");
        auto b = get(prefix + ".bias");
        if (b.size() != g.size()) unexpected(prefix);
        n.C = static_cast<int>(g.size());
        n.gamma = up_f32(g);
        n.beta = up_f32(b);
        return n;
    }
    ResnetW resnet(const std::string& prefix) {
        ResnetW r;
        r.norm1 = norm(prefix + ".norm1");
        r.conv1 = conv(prefix + ".conv1");
        r.norm2 = norm(prefix + ".norm2");
        r.conv2 = conv(prefix + ".conv2");
        if (st.has(map_key(prefix + ".conv_shortcut.weight", layout))) {
            r.has_shortcut = true;
            r.shortcut = conv(prefix + ".conv_shortcut");
        }
        return r;
    }
    AttnW attn(const std::string& prefix) {
        AttnW a;
        a.norm = norm(prefix + ".group_norm");
        auto q = get(prefix + ".to_q.weight"), k = get(prefix + ".to_k.weight"), v = get(prefix + ".to_v.weight");
        auto qb = get(prefix + ".to_q.bias"), kb = get(prefix + ".to_k.bias"), vb = get(prefix + ".to_v.bias");
        auto o = get(prefix + ".to_out.0.weight"), ob = get(prefix + ".to_out.0.bias");
        const size_t C = qb.size();
        if (kb.size() != C || vb.size() != C || ob.size() != C || q.size() != C * C || k.size() != C * C ||
            v.size() != C * C || o.size() != C * C)
            unexpected(prefix);
        a.C = static_cast<int>(C);
        std::vector<float> w(q);
        w.insert(w.end(), k.begin(), k.end());
        w.insert(w.end(), v.begin(), v.end());
        std::vector<float> b(qb);
        b.insert(b.end(), kb.begin(), kb.end());
        b.insert(b.end(), vb.begin(), vb.end());
        a.qkv_w = up16(w);
        a.qkv_b = up16(b);
        a.out_w = up16(o);
        a.out_b = up16(ob);
        return a;
    }
};

}  // namespace

const char* vae_precision_name(VaePrecision p) { return p == VaePrecision::Bf16 ? "bf16" : "fp16"; }

Vae::Vae(const std::filesystem::path& file, VaePrecision p) { open(file, p); }

void Vae::open(const std::filesystem::path& file, VaePrecision p) {
    f16_ = p == VaePrecision::Fp16;
    SafeTensors st(file);
    info_ = require_vae(st);
    if (info_.layout == VaeLayout::Taef1) {
        f16_ = false;  // TAEF1 runs in BF16, as in the reference, whatever the precision asked
        tiny_ = std::make_unique<TinyVae>();
        tiny_->set_arena(arena_);
        tiny_->load(st);
        weight_bytes_ = tiny_->weight_bytes();
    } else {
        gemm_ = std::make_unique<Gemm>(0);
        load(st);
    }
    st.close();
}

Vae::~Vae() {
    for (cudaEvent_t e : events_) cudaEventDestroy(e);
    for (cudaEvent_t e : fork_ev_)
        if (e) cudaEventDestroy(e);
    for (cudaStream_t q : side_)
        if (q) cudaStreamDestroy(q);
}

void Vae::pm_reset() {
    if (plan_) return;
    marks_.clear();
    events_used_ = 0;
}

void Vae::pm(const std::string& name, const char* cat, cudaStream_t stream, double flop) {
    if (plan_) return;
    cancel_points_.point(stream);
    if (!profile_) return;
    if (events_used_ == events_.size()) {
        cudaEvent_t e;
        SRUP_CUDA(cudaEventCreate(&e));
        events_.push_back(e);
    }
    SRUP_CUDA(cudaEventRecord(events_[events_used_++], stream));
    marks_.push_back({where_.empty() ? name : where_ + "." + name, cat, 0.0, flop});
}

std::vector<Vae::ProfileEntry> Vae::take_profile() {
    std::vector<ProfileEntry> out;
    if (marks_.size() < 2) return out;
    SRUP_CUDA(cudaEventSynchronize(events_[events_used_ - 1]));
    for (size_t i = 0; i + 1 < marks_.size(); ++i) {
        float ms = 0;
        SRUP_CUDA(cudaEventElapsedTime(&ms, events_[i], events_[i + 1]));
        out.push_back(marks_[i]);
        out.back().ms = ms;
    }
    pm_reset();
    return out;
}

namespace {
std::string conv_label(const ConvW& cw, int H, int W, int P, int stride) {
    return "conv" + std::to_string(cw.R) + "x" + std::to_string(cw.S) + (stride == 2 ? "s2 " : " ") +
           std::to_string(cw.C) + "->" + std::to_string(cw.K) + " " + std::to_string(stride == 2 ? P : H) + "x" +
           std::to_string(stride == 2 ? P : W);
}
double conv_flop(const ConvW& cw, int P, int Q) { return 2.0 * P * Q * cw.Kpad * cw.R * cw.S * cw.Cpad; }
std::string res_label(int H, int W, int C) {
    return std::to_string(C) + "ch " + std::to_string(H) + "x" + std::to_string(W);
}
}  // namespace

void Vae::load(const SafeTensors& st) {
    Loader L{st, info_.layout, weight_bytes_, f16_};
    enc_conv_in = L.conv("encoder.conv_in");
    enc_down.resize(4);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 2; ++j)
            enc_down[i].push_back(L.resnet("encoder.down_blocks." + std::to_string(i) + ".resnets." + std::to_string(j)));
        if (i < 3) enc_downsample.push_back(L.conv("encoder.down_blocks." + std::to_string(i) + ".downsamplers.0.conv"));
    }
    enc_mid1 = L.resnet("encoder.mid_block.resnets.0");
    enc_attn = L.attn("encoder.mid_block.attentions.0");
    enc_mid2 = L.resnet("encoder.mid_block.resnets.1");
    enc_norm_out = L.norm("encoder.conv_norm_out");
    enc_conv_out = L.conv("encoder.conv_out");

    dec_conv_in = L.conv("decoder.conv_in");
    dec_mid1 = L.resnet("decoder.mid_block.resnets.0");
    dec_attn = L.attn("decoder.mid_block.attentions.0");
    dec_mid2 = L.resnet("decoder.mid_block.resnets.1");
    dec_up.resize(4);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 3; ++j)
            dec_up[i].push_back(L.resnet("decoder.up_blocks." + std::to_string(i) + ".resnets." + std::to_string(j)));
        if (i < 3) dec_upsample.push_back(L.upconv("decoder.up_blocks." + std::to_string(i) + ".upsamplers.0.conv"));
    }
    dec_norm_out = L.norm("decoder.conv_norm_out");
    dec_conv_out = L.conv("decoder.conv_out");
}

void Vae::release_scratch() {
    arena_->free();
    gn_.partial.free();
    gn_.coef.free();
}

void* Vae::aalloc(size_t bytes) {
    const size_t need = (std::max<size_t>(bytes, 1) + kArenaAlign - 1) / kArenaAlign * kArenaAlign;
    const size_t n = next_;
    ++next_;
    if (plan_) {
        // record the block's size and lifetime; the pointer is a token, never dereferenced (no kernel runs)
        recs_.push_back(Rec{need, clock_++, -1, 0});
        return reinterpret_cast<void*>(kPlanBase + n * kArenaAlign);
    }
    SRUP_REQUIRE(cur_ && n < cur_->off.size() && cur_->bytes[n] == need, "vae: the pass did not follow its plan");
    return base_ + cur_->off[n];
}

void Vae::afree(const void* p) {
    if (!plan_) return;  // offsets were fixed by the plan
    const size_t n = (reinterpret_cast<uintptr_t>(p) - kPlanBase) / kArenaAlign;
    SRUP_REQUIRE(n < recs_.size() && recs_[n].t1 < 0, "vae: freeing a block the arena does not hold");
    recs_[n].t1 = clock_++;
}

Vae::Plan Vae::assign_offsets(std::vector<Rec> recs) {
    // Offsets for blocks with known lifetimes: largest first (ties: earlier allocation), each at the lowest
    // offset that does not overlap a block already placed whose lifetime overlaps its own.
    std::vector<size_t> order(recs.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return recs[a].bytes > recs[b].bytes; });
    std::vector<size_t> placed;
    Plan plan;
    for (size_t i : order) {
        Rec& r = recs[i];
        std::vector<std::pair<size_t, size_t>> busy;  // [off, end) of placed blocks alive at the same time
        for (size_t j : placed)
            if (recs[j].t0 < r.t1 && r.t0 < recs[j].t1) busy.emplace_back(recs[j].off, recs[j].off + recs[j].bytes);
        std::sort(busy.begin(), busy.end());
        size_t off = 0;
        for (auto& b : busy) {
            if (b.first >= off + r.bytes) break;
            off = std::max(off, b.second);
        }
        r.off = off;
        plan.total = std::max(plan.total, off + r.bytes);
        placed.push_back(i);
    }
    for (const Rec& r : recs) {
        plan.off.push_back(r.off);
        plan.bytes.push_back(r.bytes);
    }
    return plan;
}

void Vae::run_planned(int kind, int H, int W, cudaStream_t stream, const std::function<void()>& pass) {
    // The plan depends only on the call's kind and size, never on earlier calls: a call may follow any other
    // call, or a cancelled one, and every pass starts from an empty arena.
    const std::array<int, 3> key{kind, H, W};
    auto it = plans_.find(key);
    if (it == plans_.end()) {
        plan_ = true;
        recs_.clear();
        next_ = 0;
        clock_ = 0;
        try {
            pass();
        } catch (...) {
            plan_ = false;
            throw;
        }
        plan_ = false;
        for (const Rec& r : recs_) SRUP_REQUIRE(r.t1 >= 0, "vae: the planning pass left a block allocated");
        it = plans_.emplace(key, assign_offsets(std::move(recs_))).first;
        recs_.clear();
    }
    ArenaLease lease(*arena_, it->second.total, stream);
    cancel_points_.reset();
    base_ = lease.base();
    cur_ = &it->second;
    next_ = 0;
    pass();
    SRUP_REQUIRE(next_ == cur_->off.size(), "vae: the pass did not follow its plan");
    cur_ = nullptr;
    base_ = nullptr;
}

void Vae::tap(const std::string& name, const bf16* p, int H, int W, int C, cudaStream_t stream) {
    if (!dbg_ || plan_) return;
    SRUP_CUDA(cudaStreamSynchronize(stream));
    auto v = download_bf16(p, static_cast<size_t>(H) * W * C);
    dbg_->add(name, DType::BF16, {1, H, W, C}, v.data(), v.size() * 2);
}

template <typename T>
void Vae::gn_stats(const T* x, int H, int W, int C, const NormW& n, cudaStream_t stream) {
    pm("gn_stats " + res_label(H, W, C) + (std::is_same_v<T, float> ? " f32in" : f16_ ? " f16in" : " bf16in"), "gn_stats",
       stream);
    if (!live()) return;
    if constexpr (std::is_same_v<T, float>)
        group_norm_stats(x, H * W, C, kGroups, kEps, n.gamma.as<float>(), n.beta.as<float>(), gn_, stream);
    else if (f16_)
        group_norm_stats(reinterpret_cast<const f16*>(x), H * W, C, kGroups, kEps, n.gamma.as<float>(),
                         n.beta.as<float>(), gn_, stream);
    else
        group_norm_stats(x, H * W, C, kGroups, kEps, n.gamma.as<float>(), n.beta.as<float>(), gn_, stream);
}

void Vae::gn_apply16(const void* x, bool x32, bf16* y, int n, int C, GnAct act, cudaStream_t stream) {
    if (f16_) {
        if (x32) group_norm_apply(static_cast<const float*>(x), reinterpret_cast<f16*>(y), n, C, act, gn_, stream);
        else group_norm_apply(static_cast<const f16*>(x), reinterpret_cast<f16*>(y), n, C, act, gn_, stream);
    } else {
        if (x32) group_norm_apply(static_cast<const float*>(x), y, n, C, act, gn_, stream);
        else group_norm_apply(static_cast<const bf16*>(x), y, n, C, act, gn_, stream);
    }
}

void Vae::linear16(const bf16* X, const DeviceBuffer& Wt, const DeviceBuffer& b, bf16* Y, int M, int N, int K,
                   cudaStream_t stream) {
    if (!f16_) {
        gemm_->linear(X, Wt.as<bf16>(), b.as<bf16>(), Y, M, N, K, stream);
        return;
    }
    GemmDesc d;
    d.M = M, d.N = N, d.K = K, d.A = X, d.lda = K, d.B = Wt.as<bf16>(), d.ldb = K, d.trans_b = true, d.C = Y, d.ldc = N;
    d.bias = b.as<bf16>();
    d.in = InType::F16;
    gemm_->run(d, stream);
}

unsigned long long Vae::nonfinite() {
    if (!nonfinite_) return 0;
    unsigned long long n = 0;
    SRUP_CUDA(cudaMemcpy(&n, nonfinite_.get(), sizeof n, cudaMemcpyDeviceToHost));
    SRUP_CUDA(cudaMemset(nonfinite_.get(), 0, sizeof n));
    return n;
}

void Vae::check16(const void* p, size_t n, cudaStream_t stream) {
    if (!check_finite_ || !live()) return;
    if (!nonfinite_) {
        nonfinite_.alloc(sizeof(unsigned long long));
        SRUP_CUDA(cudaMemset(nonfinite_.get(), 0, sizeof(unsigned long long)));
    }
    count_nonfinite16(p, n, f16_, nonfinite_.as<unsigned long long>(), stream);
}

void Vae::check32(const float* p, size_t n, cudaStream_t stream) {
    if (!check_finite_ || !live()) return;
    if (!nonfinite_) {
        nonfinite_.alloc(sizeof(unsigned long long));
        SRUP_CUDA(cudaMemset(nonfinite_.get(), 0, sizeof(unsigned long long)));
    }
    count_nonfinite32(p, n, nonfinite_.as<unsigned long long>(), stream);
}

int Vae::band_rows(const Conv2dArgs& a, int H, int P, size_t in_row_bytes) const {
    // One band when the whole prepared input fits the band budget; otherwise the band height whose launches add
    // up to the fewest waves of threadblocks (ties: fewer bands), so that banding costs no partial waves.
    if (static_cast<size_t>(H) * in_row_bytes <= kBandBytes) return P;
    if (a.f16) {
        // The FP16 kernels' waves differ from BF16's; their band is never taller than the BF16 kernels' choice, so
        // that the band buffers, and the activation peak, do not grow with the precision.
        Conv2dArgs b = a;
        b.f16 = false;
        const int rows_bf16 = band_rows(b, H, P, in_row_bytes);
        return std::min(rows_bf16, band_rows_for(conv2d_launch_shape(a), a, H, P, in_row_bytes));
    }
    return band_rows_for(conv2d_launch_shape(a), a, H, P, in_row_bytes);
}

int Vae::band_rows_for(const ConvLaunchShape& ls, const Conv2dArgs& a, int H, int P, size_t in_row_bytes) const {
    const size_t budget = kBandBytes / 2;  // two band buffers
    const int ntile = (a.K + ls.tile_n - 1) / ls.tile_n;
    int best = 1;
    long long best_waves = -1, best_bands = 0;
    for (int rows = 1; rows <= P; ++rows) {
        const int in_rows = std::min(H, (rows - 1) * a.stride + a.R);
        if (static_cast<size_t>(in_rows) * in_row_bytes > budget) break;
        long long waves = 0, bands = 0;
        for (int r0 = 0; r0 < P; r0 += rows) {
            const long long ctas =
                (static_cast<long long>(std::min(rows, P - r0)) * a.Q + ls.tile_m - 1) / ls.tile_m * ntile;
            waves += (ctas + ls.wave - 1) / ls.wave;
            ++bands;
        }
        if (best_waves < 0 || waves < best_waves || (waves == best_waves && bands <= best_bands)) {
            best = rows;
            best_waves = waves;
            best_bands = bands;
        }
    }
    return best;
}

void Vae::conv_banded(const ConvW& cw, Prep prep, const void* src, bool src32, GnAct act, int H, int W, void* out,
                      bool out32, int P, int Q, int pad, int stride, const void* res, cudaStream_t stream) {
    const int C = cw.Cpad;
    Conv2dArgs a;
    a.N = 1, a.W = W, a.C = C;
    a.w = cw.w.as<bf16>();
    a.K = cw.Kpad, a.R = cw.R, a.S = cw.S;
    if (out32) {
        a.bias32 = cw.b32.as<float>();
        a.y32 = static_cast<float*>(out);
        a.res32 = static_cast<const float*>(res);
    } else {
        a.bias = cw.b.as<bf16>();
        a.y = static_cast<bf16*>(out);
        a.res = static_cast<const bf16*>(res);
    }
    a.Q = Q, a.pad = pad, a.stride = stride;
    a.f16 = f16_;
    const size_t in_row = static_cast<size_t>(W) * C;  // elements per input row
    const size_t out_row = static_cast<size_t>(Q) * cw.Kpad;
    const int rows = prep == Prep::None ? P : band_rows(a, H, P, in_row * 2);
    const std::string label = conv_label(cw, H, W, P, stride) + (out32 ? " f32out" : f16_ ? " f16out" : " bf16out") + (res ? "+res" : "");
    const std::string prep_label = (prep == Prep::Gn ? (act == GnAct::None ? "gn_apply " : "gn_apply_silu ")
                                                     : "to_bf16 ") +
                                   res_label(H, W, C) + (src32 ? " f32in" : f16_ ? " f16in" : " bf16in");
    // Two band buffers, used in turn by two side streams, so that one band's preparation and the tail of its
    // convolution overlap the next band's (the bands write disjoint output rows). With one band everything runs on
    // the caller's stream.
    bf16* band[2] = {nullptr, nullptr};
    const bool multi = prep != Prep::None && rows < P;
    if (prep != Prep::None) {
        const size_t bytes = static_cast<size_t>(std::min(H, (rows - 1) * stride + cw.R)) * in_row;
        band[0] = alloc<bf16>(bytes);
        if (multi) band[1] = alloc<bf16>(bytes);
    }
    const bool fork = multi && live();
    if (multi) {
        // profiled as one operation: the bands overlap, so their preparation and convolutions cannot be timed apart
        double flop = 0;
        for (int r0 = 0; r0 < P; r0 += rows) flop += conv_flop(cw, std::min(rows, P - r0), Q);
        pm(label + " banded, input " + prep_label, "conv", stream, flop);
    }
    if (fork) {
        if (!side_[0]) {
            for (int i = 0; i < 2; ++i) SRUP_CUDA(cudaStreamCreateWithFlags(&side_[i], cudaStreamNonBlocking));
            for (int i = 0; i < 3; ++i) SRUP_CUDA(cudaEventCreateWithFlags(&fork_ev_[i], cudaEventDisableTiming));
        }
        SRUP_CUDA(cudaEventRecord(fork_ev_[0], stream));
        for (int i = 0; i < 2; ++i) SRUP_CUDA(cudaStreamWaitEvent(side_[i], fork_ev_[0], 0));
    }
    int k = 0;
    for (int r0 = 0; r0 < P; r0 += rows, ++k) {
        cudaStream_t st = fork ? side_[k % 2] : stream;
        bf16* buf = band[multi ? k % 2 : 0];
        const int r1 = std::min(P, r0 + rows);
        const int lo = r0 * stride - pad;  // first input row the band reads (negative: top padding)
        const int i0 = std::max(0, lo);
        const int i1 = std::min(H, (r1 - 1) * stride - pad + cw.R);
        const size_t first = static_cast<size_t>(i0) * in_row;
        const size_t n = static_cast<size_t>(i1 - i0) * W;  // pixels
        const bf16* in = nullptr;
        if (prep == Prep::None) {
            in = static_cast<const bf16*>(src) + first;
        } else {
            if (!multi) pm(prep_label, prep == Prep::Gn ? "gn_apply" : "layout", stream);
            if (live()) {
                if (prep == Prep::Gn && src32)
                    gn_apply16(static_cast<const float*>(src) + first, true, buf, static_cast<int>(n), C, act, st);
                else if (prep == Prep::Gn)
                    gn_apply16(static_cast<const bf16*>(src) + first, false, buf, static_cast<int>(n), C, act, st);
                else if (f16_)
                    f32_to_f16(static_cast<const float*>(src) + first, reinterpret_cast<f16*>(buf), n * C, st);
                else
                    dit_f32_to_bf16(static_cast<const float*>(src) + first, buf, n * C, st);
            }
            in = buf;
        }
        a.x = in;
        a.H = i1 - i0;
        a.pad_top = i0 - lo;
        a.P = r1 - r0;
        const size_t o = static_cast<size_t>(r0) * out_row;
        if (out32) {
            a.y32 = static_cast<float*>(out) + o;
            if (res) a.res32 = static_cast<const float*>(res) + o;
        } else {
            a.y = static_cast<bf16*>(out) + o;
            if (res) a.res = static_cast<const bf16*>(res) + o;
        }
        if (!multi) pm(label, "conv", stream, conv_flop(cw, a.P, Q));
        if (live()) conv2d_bf16(a, st);
    }
    if (fork) {
        for (int i = 0; i < 2; ++i) {
            SRUP_CUDA(cudaEventRecord(fork_ev_[1 + i], side_[i]));
            SRUP_CUDA(cudaStreamWaitEvent(stream, fork_ev_[1 + i], 0));
        }
    }
    if (band[1]) afree(band[1]);
    if (band[0]) afree(band[0]);
    if (out32) check32(static_cast<const float*>(out), static_cast<size_t>(P) * out_row, stream);
    else check16(out, static_cast<size_t>(P) * out_row, stream);
}

void Vae::resnet(const ResnetW& r, Act& x, GnAct act, cudaStream_t stream) {
    const int hw = x.H * x.W;
    const int cout = r.conv1.K;
    bf16* h = alloc<bf16>(static_cast<size_t>(hw) * cout);
    gn_stats(x.p, x.H, x.W, x.C, r.norm1, stream);
    conv_banded(r.conv1, Prep::Gn, x.p, false, act, x.H, x.W, h, false, x.H, x.W, 1, 1, nullptr, stream);
    gn_stats(h, x.H, x.W, cout, r.norm2, stream);
    // the output overwrites the residual in place: the shortcut's output, or x itself
    bf16* y = x.p;
    if (r.has_shortcut) {
        y = alloc<bf16>(static_cast<size_t>(hw) * cout);
        conv_banded(r.shortcut, Prep::None, x.p, false, act, x.H, x.W, y, false, x.H, x.W, 0, 1, nullptr, stream);
        afree(x.p);
    }
    conv_banded(r.conv2, Prep::Gn, h, false, act, x.H, x.W, y, false, x.H, x.W, 1, 1, y, stream);
    afree(h);
    x.p = y;
    x.C = cout;
}

const bf16* Vae::attention_core(const AttnW& a, const bf16* t, int L, int chunk, cudaStream_t stream) {
    const int C = a.C;
    // The PV product's K (the keys) must be a multiple of 8. A whole Flash picture's latent can have 4 tokens more
    // (sides multiples of 2): K is then padded with zero probabilities and zero values (after speedyrulz's fork,
    // v0.2.5). Tiles of 32-pixel steps need none.
    const int L8 = (L + 7) / 8 * 8;
    bf16* qkv = alloc<bf16>(static_cast<size_t>(L8) * 3 * C);
    bf16* out = alloc<bf16>(static_cast<size_t>(L) * C);
    pm("attn_qkv_linear", "attn", stream, 2.0 * L * 3 * C * C);
    if (live()) linear16(t, a.qkv_w, a.qkv_b, qkv, L, 3 * C, C, stream);
    if (live() && L8 > L)
        SRUP_CUDA(cudaMemsetAsync(qkv + static_cast<size_t>(L) * 3 * C, 0, static_cast<size_t>(L8 - L) * 3 * C * 2, stream));
    const InType in = f16_ ? InType::F16 : InType::BF16;
    float* scores = alloc<float>(static_cast<size_t>(std::min(chunk, L)) * L);
    char* work = alloc<char>(Gemm::kWorkspace);  // the PV product's; the peak is elsewhere, but for small tiles
    const float scale = 1.0f / std::sqrt(static_cast<float>(C));
    for (int r0 = 0; r0 < L; r0 += chunk) {
        const int rows = std::min(chunk, L - r0);
        GemmDesc s;
        s.M = rows, s.N = L, s.K = C;
        s.A = qkv + static_cast<size_t>(r0) * 3 * C, s.lda = 3 * C;
        s.B = qkv + C, s.ldb = 3 * C, s.trans_b = true;
        s.C = scores, s.ldc = L, s.out = OutType::F32, s.alpha = scale;
        s.in = in;
        pm("attn_qk", "attn", stream, 2.0 * rows * L * C);
        if (live()) gemm_->run(s, stream);
        pm("attn_softmax", "attn", stream);
        if (live()) {
            // float32 scores and softmax; the probabilities in the operands' precision for the PV product
            if (f16_) softmax_rows_inplace_f16(scores, rows, L, stream);
            else softmax_rows_inplace(scores, rows, L, stream);
        }
        if (live() && L8 > L)  // each row's 16-bit probabilities [0, L) (BF16 or FP16) are followed by zeros up to L8
            SRUP_CUDA(cudaMemset2DAsync(reinterpret_cast<bf16*>(scores) + L, static_cast<size_t>(L) * 4, 0,
                                        static_cast<size_t>(L8 - L) * 2, rows, stream));
        GemmDesc o;
        o.M = rows, o.N = C, o.K = L8;
        o.A = reinterpret_cast<const bf16*>(scores), o.lda = 2 * static_cast<int64_t>(L);
        o.B = qkv + 2 * C, o.ldb = 3 * C, o.trans_b = false;
        o.C = out + static_cast<size_t>(r0) * C, o.ldc = C;
        o.in = in;
        if (f16_) o.alpha = 1.0f / kSoftmaxScaleF16;  // the FP16 probabilities are scaled by 2^14
        pm("attn_pv", "attn", stream, 2.0 * rows * L * C);
        if (live()) gemm_->run(o, stream, work, Gemm::kWorkspace);
    }
    afree(work);
    afree(scores);
    afree(qkv);
    check16(out, static_cast<size_t>(L) * C, stream);
    return out;
}

void Vae::attention(const AttnW& a, Act& x, bool /*round_gn*/, cudaStream_t stream) {
    const int L = x.H * x.W;
    const int C = a.C;
    bf16* t = alloc<bf16>(static_cast<size_t>(L) * C);
    gn_stats(x.p, x.H, x.W, C, a.norm, stream);
    pm("gn_apply " + res_label(x.H, x.W, C) + (f16_ ? " f16in" : " bf16in"), "gn_apply", stream);
    if (live()) gn_apply16(x.p, false, t, L, C, GnAct::None, stream);
    // 1024 query rows per chunk: the 64 MiB of float32 scores stay in L2 between the score GEMM, the softmax and
    // the PV GEMM (2048: softmax 1.01 -> 0.59 ms per pass); the decoder's output is the same for any chunk size
    const bf16* o = attention_core(a, t, L, 1024, stream);
    pm("attn_out_linear", "attn", stream, 2.0 * L * C * C);
    if (live()) linear16(o, a.out_w, a.out_b, t, L, C, C, stream);
    afree(o);
    pm("add " + res_label(x.H, x.W, C) + (f16_ ? " f16" : " bf16"), "add", stream);
    if (live()) {
        if (f16_)
            add_f16(reinterpret_cast<const f16*>(t), reinterpret_cast<const f16*>(x.p), reinterpret_cast<f16*>(t),
                    static_cast<size_t>(L) * C, stream);
        else
            add_bf16(t, x.p, t, static_cast<size_t>(L) * C, stream);
    }
    check16(t, static_cast<size_t>(L) * C, stream);
    afree(x.p);
    x.p = t;
}

void Vae::tap32(const std::string& name, const float* p, int H, int W, int C, cudaStream_t stream) {
    if (!dbg_ || plan_) return;
    SRUP_CUDA(cudaStreamSynchronize(stream));
    auto v = download_f32(p, static_cast<size_t>(H) * W * C);
    dbg_->add(name, DType::F32, {1, H, W, C}, v.data(), v.size() * 4);
}

void Vae::resnet32(const ResnetW& r, Act32& x, GnAct act, cudaStream_t stream) {
    const int hw = x.H * x.W;
    const int cout = r.conv1.K;
    float* h = alloc<float>(static_cast<size_t>(hw) * cout);
    gn_stats(x.p, x.H, x.W, x.C, r.norm1, stream);
    conv_banded(r.conv1, Prep::Gn, x.p, true, act, x.H, x.W, h, true, x.H, x.W, 1, 1, nullptr, stream);
    gn_stats(h, x.H, x.W, cout, r.norm2, stream);
    // the output overwrites the residual in place: the shortcut's output, or x itself
    float* y = x.p;
    if (r.has_shortcut) {
        y = alloc<float>(static_cast<size_t>(hw) * cout);
        conv_banded(r.shortcut, Prep::ToBf16, x.p, true, act, x.H, x.W, y, true, x.H, x.W, 0, 1, nullptr, stream);
        afree(x.p);
    }
    conv_banded(r.conv2, Prep::Gn, h, true, act, x.H, x.W, y, true, x.H, x.W, 1, 1, y, stream);
    afree(h);
    x.p = y;
    x.C = cout;
}

void Vae::attention32(const AttnW& a, Act32& x, cudaStream_t stream) {
    const int L = x.H * x.W;
    const int C = a.C;
    bf16* t = alloc<bf16>(static_cast<size_t>(L) * C);
    gn_stats(x.p, x.H, x.W, C, a.norm, stream);
    pm("gn_apply " + res_label(x.H, x.W, C) + " f32in", "gn_apply", stream);
    if (live()) gn_apply16(x.p, true, t, L, C, GnAct::None, stream);
    // the encoder's latent changes slightly with the chunk size (relative 6e-5 at 1024 rows), so it keeps 2048
    const bf16* o = attention_core(a, t, L, 2048, stream);
    afree(t);
    float* y = alloc<float>(static_cast<size_t>(L) * C);
    GemmDesc d;
    d.M = L, d.N = C, d.K = C;
    d.A = o, d.lda = C, d.B = a.out_w.as<bf16>(), d.ldb = C, d.trans_b = true;
    d.C = y, d.ldc = C, d.out = OutType::F32;
    d.in = f16_ ? InType::F16 : InType::BF16;
    pm("attn_out_linear", "attn", stream, 2.0 * L * C * C);
    if (live()) gemm_->run(d, stream);
    afree(o);
    pm("bias_residual " + res_label(x.H, x.W, C) + " f32", "add", stream);
    if (live()) {
        if (f16_) bias_residual_f32(y, a.out_b.as<f16>(), x.p, y, static_cast<size_t>(L) * C, C, stream);
        else bias_residual_f32(y, a.out_b.as<bf16>(), x.p, y, static_cast<size_t>(L) * C, C, stream);
    }
    check32(y, static_cast<size_t>(L) * C, stream);
    afree(x.p);
    x.p = y;
}

void Vae::set_exact_input(bool on) {
    exact_input_ = on;
    if (!on || enc_conv_in_split_.w || tiny_) return;  // TAEF1: its input is BF16, as in the reference
    const ConvW& c = enc_conv_in;
    SRUP_REQUIRE(c.C == 3 && c.Cpad >= 6, "exact input: unexpected encoder input convolution");
    const size_t n = c.w.bytes() / 2;
    std::vector<uint16_t> w = download_bf16(c.w.as<bf16>(), n);
    for (size_t i = 0; i < n; i += c.Cpad)
        for (int k = 0; k < 3; ++k) w[i + 3 + k] = w[i + k];
    ConvW& s = enc_conv_in_split_;
    s.w = upload_vec(w);
    s.b = DeviceBuffer(c.b.bytes());
    s.b32 = DeviceBuffer(c.b32.bytes());
    SRUP_CUDA(cudaMemcpy(s.b.get(), c.b.get(), c.b.bytes(), cudaMemcpyDeviceToDevice));
    SRUP_CUDA(cudaMemcpy(s.b32.get(), c.b32.get(), c.b32.bytes(), cudaMemcpyDeviceToDevice));
    s.C = 6, s.Cpad = c.Cpad, s.K = c.K, s.Kpad = c.Kpad, s.R = c.R, s.S = c.S;
}

void Vae::encode(const float* rgb, int H, int W, bf16* mode_out, float* lq_out, cudaStream_t stream) {
    SRUP_REQUIRE(H % 8 == 0 && W % 8 == 0, "vae encode: size must be a multiple of 8");
    if (tiny_) return tiny_->encode(rgb, H, W, mode_out, lq_out, kScaling, stream);
    run_planned(0, H, W, stream, [&] { encode_pass(rgb, H, W, mode_out, lq_out, stream); });
}

void Vae::encode_pass(const float* rgb, int H, int W, bf16* mode_out, float* lq_out, cudaStream_t stream) {
    pm_reset();
    where_ = "enc";
    pm("input", "io", stream);
    // input: 8-channel NHWC; BF16-rounded as in the reference (BF16 path) or rounded once to FP16 (FP16 path)
    const ConvW& cin = exact_input_ ? enc_conv_in_split_ : enc_conv_in;
    bf16* in = alloc<bf16>(static_cast<size_t>(H) * W * cin.Cpad);
    if (live()) {
        if (f16_ && exact_input_)
            pixels_to_vae_input_split(rgb, reinterpret_cast<f16*>(in), H, W, stream);
        else if (f16_)
            pixels_to_vae_input(rgb, reinterpret_cast<f16*>(in), H, W, stream);
        else if (exact_input_)
            pixels_to_vae_input_split(rgb, in, H, W, stream);
        else
            pixels_to_vae_input(rgb, in, H, W, stream);
    }
    Act32 x{alloc<float>(static_cast<size_t>(H) * W * cin.Kpad), H, W, cin.Kpad};
    where_ = "enc.conv_in";
    conv_banded(cin, Prep::None, in, false, GnAct::None, H, W, x.p, true, H, W, 1, 1, nullptr, stream);
    afree(in);
    tap32("encoder.conv_in", x.p, x.H, x.W, x.C, stream);
    // The reference encoder runs entirely in BF16. Here every convolution and linear layer still takes BF16
    // operands, but activations, GroupNorm, SiLU, residual sums and the moments stay in float32: the latent
    // is then closer to exact arithmetic than the reference's own (phase-2 bar E1, phase-4 bar 4b).
    const GnAct act = GnAct::Silu;
    for (int i = 0; i < 4; ++i) {
        for (size_t j = 0; j < enc_down[i].size(); ++j) {
            where_ = "enc.down" + std::to_string(i) + ".res" + std::to_string(j);
            resnet32(enc_down[i][j], x, act, stream);
            tap32("encoder.down_blocks." + std::to_string(i) + ".resnets." + std::to_string(j), x.p, x.H, x.W, x.C,
                  stream);
        }
        if (i < 3) {
            const ConvW& d = enc_downsample[i];
            where_ = "enc.down" + std::to_string(i) + ".downsample";
            float* o = alloc<float>(static_cast<size_t>(x.H / 2) * (x.W / 2) * d.Kpad);
            // diffusers pads (0,1,0,1) then convolves with stride 2 and no padding
            conv_banded(d, Prep::ToBf16, x.p, true, act, x.H, x.W, o, true, x.H / 2, x.W / 2, 0, 2, nullptr, stream);
            afree(x.p);
            x = Act32{o, x.H / 2, x.W / 2, d.K};
            tap32("encoder.down_blocks." + std::to_string(i) + ".downsamplers.0", x.p, x.H, x.W, x.C, stream);
        }
    }
    where_ = "enc.mid.res0";
    resnet32(enc_mid1, x, act, stream);
    tap32("encoder.mid_block.resnets.0", x.p, x.H, x.W, x.C, stream);
    where_ = "enc.mid.attn";
    attention32(enc_attn, x, stream);
    tap32("encoder.mid_block.attentions.0", x.p, x.H, x.W, x.C, stream);
    where_ = "enc.mid.res1";
    resnet32(enc_mid2, x, act, stream);
    tap32("encoder.mid_block.resnets.1", x.p, x.H, x.W, x.C, stream);
    where_ = "enc.out";
    gn_stats(x.p, x.H, x.W, x.C, enc_norm_out, stream);
    float* moments = alloc<float>(static_cast<size_t>(x.H) * x.W * enc_conv_out.Kpad);
    conv_banded(enc_conv_out, Prep::Gn, x.p, true, act, x.H, x.W, moments, true, x.H, x.W, 1, 1, nullptr, stream);
    afree(x.p);
    tap32("encoder.conv_out", moments, x.H, x.W, enc_conv_out.Kpad, stream);
    pm("moments_to_latent", "io", stream);
    if (live()) moments_to_latent(moments, mode_out, lq_out, x.H, x.W, kScaling, stream);
    afree(moments);
    pm("end", "", stream);
    where_.clear();
}

void Vae::decode(const float* z, int h, int w, float* rgb_out, cudaStream_t stream, bf16* bf16_out) {
    if (tiny_) return tiny_->decode(z, h, w, rgb_out, bf16_out, stream);
    run_planned(1, h, w, stream, [&] { decode_pass(z, h, w, rgb_out, bf16_out, stream); });
}

void Vae::decode_pass(const float* z, int h, int w, float* rgb_out, bf16* bf16_out, cudaStream_t stream) {
    pm_reset();
    where_ = "dec";
    pm("input", "io", stream);
    bf16* in = alloc<bf16>(static_cast<size_t>(h) * w * dec_conv_in.Cpad);
    if (live()) {
        if (f16_) latent_to_decoder_input(z, reinterpret_cast<f16*>(in), h, w, kScaling, stream);
        else latent_to_decoder_input(z, in, h, w, kScaling, stream);
    }
    Act x{alloc<bf16>(static_cast<size_t>(h) * w * dec_conv_in.Kpad), h, w, dec_conv_in.K};
    where_ = "dec.conv_in";
    conv_banded(dec_conv_in, Prep::None, in, false, GnAct::None, h, w, x.p, false, h, w, 1, 1, nullptr, stream);
    afree(in);
    const GnAct act = GnAct::Silu;  // the reference decodes under BF16 autocast: GroupNorm runs in float32
    where_ = "dec.mid.res0";
    resnet(dec_mid1, x, act, stream);
    where_ = "dec.mid.attn";
    attention(dec_attn, x, false, stream);
    where_ = "dec.mid.res1";
    resnet(dec_mid2, x, act, stream);
    for (int i = 0; i < 4; ++i) {
        for (size_t j = 0; j < dec_up[i].size(); ++j) {
            where_ = "dec.up" + std::to_string(i) + ".res" + std::to_string(j);
            resnet(dec_up[i][j], x, act, stream);
        }
        if (i < 3) {
            // nearest 2x upsampling + conv3x3 as one stride-2 transposed convolution (no upsampled tensor)
            const ConvW& cw = dec_upsample[i];
            bf16* o = alloc<bf16>(static_cast<size_t>(2 * x.H) * (2 * x.W) * cw.K);
            where_ = "dec.up" + std::to_string(i) + ".upsample";
            pm("upconv2x " + std::to_string(cw.C) + "->" + std::to_string(cw.K) + " " + std::to_string(2 * x.H) + "x" +
                   std::to_string(2 * x.W),
               "conv", stream, 2.0 * (2 * x.H) * (2 * x.W) * cw.K * 4 * cw.C);
            if (live()) {
                UpConv2xArgs ua;
                ua.x = x.p, ua.H = x.H, ua.W = x.W, ua.Cin = cw.C, ua.Cout = cw.K;
                ua.w4 = cw.w.as<bf16>(), ua.bias = cw.b.as<bf16>(), ua.y = o;
                ua.f16 = f16_;
                upconv2x_bf16(ua, stream);
            }
            check16(o, static_cast<size_t>(2 * x.H) * (2 * x.W) * cw.K, stream);
            afree(x.p);
            x = Act{o, 2 * x.H, 2 * x.W, cw.K};
        }
    }
    where_ = "dec.out";
    gn_stats(x.p, x.H, x.W, x.C, dec_norm_out, stream);
    bf16* o = alloc<bf16>(static_cast<size_t>(x.H) * x.W * dec_conv_out.Kpad);
    conv_banded(dec_conv_out, Prep::Gn, x.p, false, act, x.H, x.W, o, false, x.H, x.W, 1, 1, nullptr, stream);
    afree(x.p);
    pm("output_to_pixels", "io", stream);
    if (live()) {
        if (f16_ && bf16_out)
            decoder_output_to_f16_planar(reinterpret_cast<const f16*>(o), dec_conv_out.Kpad, reinterpret_cast<f16*>(bf16_out),
                                         x.H, x.W, stream);
        else if (f16_)
            decoder_output_to_pixels(reinterpret_cast<const f16*>(o), dec_conv_out.Kpad, rgb_out, x.H, x.W, stream);
        else if (bf16_out)
            decoder_output_to_bf16_planar(o, dec_conv_out.Kpad, bf16_out, x.H, x.W, stream);
        else
            decoder_output_to_pixels(o, dec_conv_out.Kpad, rgb_out, x.H, x.W, stream);
    }
    afree(o);
    pm("end", "", stream);
    where_.clear();
}

}  // namespace srup
