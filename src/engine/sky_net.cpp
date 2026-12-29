// The sky model (sky_net.h).
//
// Eleven stages, each a small U-Net of its own: six down (s1 at 384 x 384 cells, each next one at half the side, s6 at 12) and five up
// again (u5 to u1), which take the stage below, enlarged, joined with that of their own size on the way down. A stage: `in`, a
// convolution to 64 channels; a1, a2 ... of 16 channels, each at half the side of the one before; `mid`, whose neighbors are 2 cells
// apart; and back up, ... b2, b1, each on what lies below it, enlarged, joined with the a of its size; b1 has 64 channels again, and
// what `in` gave is added to it. The stages of 24 and 12 cells keep their size instead, and look 1, 2, 4 and 8 cells far.
// All convolutions are 3 x 3 with a ReLU, but for the six (side1 to side6) that make an answer of what each stage on the way up, and s6,
// has found: those are enlarged and added up.
#include "sky_net.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>

#include "device.h"
#include "gemm.h"
#include "safetensors.h"
#include "selection_net.h"  // selection_copy
#include "selection_net_kernels.h"
#include "skin_finder_kernels.h"
#include "sky_net_kernels.h"
#include "with_room.h"

namespace srup {

namespace {

constexpr int kNet = SkyNet::kPicture;
constexpr size_t kPixels = static_cast<size_t>(kNet) * kNet;
constexpr int kStages = 6;                             // down; one less goes up
constexpr int kLevels[kStages] = {6, 5, 4, 3, 3, 3};   // the a's of a stage
constexpr int kEven = 4;                               // from this stage on they keep their size
constexpr int kWide = 64, kNarrow = 16;                // channels between the stages and inside them
constexpr int kAtOnce = 8 << 20;                       // values of neighborhoods at a time

struct Linear {
    const float *w = nullptr, *b = nullptr;
    int in = 0, out = 0;
};

std::string stage_name(bool up, int i) { return (up ? "u" : "s") + std::to_string(i + 1); }

}  // namespace

struct SkyNet::Impl {
    DeviceBuffer weights;
    std::map<std::string, Linear> parts;
    Gemm gemm{0};
    cudaStream_t s = nullptr;

    struct Map {
        const float* v = nullptr;
        int side = 0, channels = 0;
    };
    // The working memory of a call.
    struct Work {
        DeviceBuffer buf;
        float *picture, *stage[kStages], *in, *a[kLevels[0]], *back[2], *half, *rows, *sum;
        Work() {
            std::vector<std::pair<float**, size_t>> list = {{&picture, kPixels * 3}, {&in, kPixels * kWide}, {&half, kPixels / 4 * kWide},
                                                            {&back[0], kPixels / 4 * kNarrow}, {&back[1], kPixels / 4 * kNarrow},
                                                            {&rows, kAtOnce}, {&sum, kPixels}};
            for (int i = 0; i < kStages; ++i) list.emplace_back(&stage[i], (kPixels >> (2 * i)) * kWide);
            for (int i = 0; i < kLevels[0]; ++i) list.emplace_back(&a[i], (kPixels >> (2 * i)) * kNarrow);
            size_t total = 0;
            for (const auto& [p, n] : list) total += (n + 63) / 64 * 64;
            buf.alloc(total * sizeof(float));
            float* at = buf.as<float>();
            for (const auto& [p, n] : list) *p = at, at += (n + 63) / 64 * 64;
        }
    };

    // y = the convolution of a, or of a and b joined; b has the size of y, and a is enlarged to it. y may not be one of them.
    void conv(const std::string& name, Work& w, Map a, Map b, int side, int apart, float* y, bool relu = true) {
        const Linear& l = parts.at(name);
        const int cells = side * side, step = kAtOnce / l.in;
        for (int first = 0; first < cells; first += step) {
            const int n = std::min(step, cells - first);
            sky_rows(a.v, a.side, a.channels, b.v, b.channels, side, apart, first, n, w.rows, s);
            GemmDesc d;
            d.M = n, d.N = l.out, d.K = l.in;
            d.A = reinterpret_cast<const bf16*>(w.rows), d.lda = l.in;
            d.B = reinterpret_cast<const bf16*>(l.w), d.ldb = l.out, d.trans_b = false;
            d.C = y + static_cast<size_t>(first) * l.out, d.ldc = l.out, d.in = InType::F32, d.out = OutType::F32;
            gemm.run(d, s);
        }
        skin_bias(y, cells, l.out, l.b, relu, s);
    }
    // x at half its side, in w.half
    Map halved(Work& w, Map x) {
        selection_halve(x.v, x.channels, x.side, 1, x.channels, w.half, s);
        return {w.half, x.side / 2, x.channels};
    }
    // y may be b: it is written last.
    void stage(const std::string& name, Work& w, int i, Map a, Map b, float* y) {
        const int side = kNet >> i, levels = kLevels[i];
        const bool even = i >= kEven;
        conv(name + ".in", w, a, b, side, 1, w.in);
        Map x{w.in, side, kWide};
        for (int k = 0; k < levels; ++k) {
            if (k && !even) x = halved(w, x);
            conv(name + ".a" + std::to_string(k + 1), w, x, {}, x.side, even ? 1 << k : 1, w.a[k]);
            x = {w.a[k], x.side, kNarrow};
        }
        conv(name + ".mid", w, x, {}, x.side, even ? 1 << levels : 2, w.back[levels % 2]);
        x.v = w.back[levels % 2];
        for (int k = levels - 1; k >= 0; --k) {
            const Map beside{w.a[k], even ? side : side >> k, kNarrow};
            float* const to = k ? w.back[k % 2] : y;
            conv(name + ".b" + std::to_string(k + 1), w, x, beside, beside.side, even ? 1 << k : 1, to);
            x = {to, beside.side, kNarrow};
        }
        skin_add(y, w.in, nullptr, static_cast<size_t>(side) * side * kWide, s);
    }

    // w.picture -> w.sum
    void run(Work& w) {
        const auto of = [&](int i) { return Map{w.stage[i], kNet >> i, kWide}; };
        for (int i = 0; i < kStages; ++i) stage(stage_name(false, i), w, i, i ? halved(w, of(i - 1)) : Map{w.picture, kNet, 3}, {}, w.stage[i]);
        for (int i = kStages - 2; i >= 0; --i) stage(stage_name(true, i), w, i, of(i + 1), of(i), w.stage[i]);
        SRUP_CUDA(cudaMemsetAsync(w.sum, 0, kPixels * sizeof(float), s));
        for (int i = 0; i < kStages; ++i) {
            conv("side" + std::to_string(i + 1), w, of(i), {}, kNet >> i, 1, w.half, false);
            skin_enlarge_add(w.half, 1, kNet >> i, kNet, 1, w.sum, s);
        }
    }
};

SkyNet::SkyNet(const std::filesystem::path& path, int device) : impl_(std::make_unique<Impl>()), device_(device) {
    const SafeTensors st(path);
    const auto meta = [&](const char* key) {
        const auto it = st.metadata().find(key);
        return it == st.metadata().end() ? std::string() : it->second;
    };
    if (meta("srup.kind") != "sky") throw std::runtime_error("not a sky model (metadata srup.kind is not \"sky\")");
    if (meta("srup.format") != "1") throw std::runtime_error("unsupported sky model format \"" + meta("srup.format") + "\"");
    id_ = meta("id");
    // every layer with its size: a file that differs is refused here
    struct Shape {
        std::string name;
        int in, out;
    };
    std::vector<Shape> shapes;
    const auto layer = [&](const std::string& name, int channels, int out) { shapes.push_back({name, 9 * channels, out}); };
    const auto stage = [&](const std::string& n, int i, int channels) {
        layer(n + ".in", channels, kWide);
        for (int k = 1; k <= kLevels[i]; ++k) layer(n + ".a" + std::to_string(k), k == 1 ? kWide : kNarrow, kNarrow);
        layer(n + ".mid", kNarrow, kNarrow);
        for (int k = kLevels[i]; k >= 1; --k) layer(n + ".b" + std::to_string(k), 2 * kNarrow, k == 1 ? kWide : kNarrow);
    };
    for (int i = 0; i < kStages; ++i) stage(stage_name(false, i), i, i ? kWide : 3);
    for (int i = kStages - 2; i >= 0; --i) stage(stage_name(true, i), i, 2 * kWide);
    for (int i = 0; i < kStages; ++i) layer("side" + std::to_string(i + 1), kWide, 1);

    std::vector<float> all;
    const auto add = [&](const std::string& name, const std::vector<int64_t>& shape) {
        const TensorInfo* t = st.find(name);
        if (!t) throw std::runtime_error("tensor " + name + " missing");
        if (t->shape != shape) throw std::runtime_error(name + " has shape " + t->shape_str());
        const std::vector<float> v = st.read_f32(name);
        const size_t begin = (all.size() + 63) / 64 * 64;
        all.resize(begin);
        all.insert(all.end(), v.begin(), v.end());
        return begin;
    };
    std::vector<std::pair<size_t, size_t>> at;
    for (const Shape& l : shapes) {
        const size_t w = add(l.name + ".w", {l.in, l.out});
        at.emplace_back(w, add(l.name + ".b", {l.out}));
    }
    GrowthGate gate(device_);  // no upscaler allocates meanwhile
    SpillGuard spill_guard;
    Impl& m = *impl_;
    m.weights = upload_vec(all);
    const float* base = m.weights.as<float>();
    for (size_t i = 0; i < shapes.size(); ++i) m.parts[shapes[i].name] = Linear{base + at[i].first, base + at[i].second, shapes[i].in, shapes[i].out};
    SRUP_CUDA(cudaStreamCreateWithFlags(&m.s, cudaStreamNonBlocking));
    add_other_bytes(device_, static_cast<long long>(m.weights.bytes()));
}

SkyNet::~SkyNet() {
    if (impl_->s) {
        cudaStreamSynchronize(impl_->s);
        cudaStreamDestroy(impl_->s);
        add_other_bytes(device_, -static_cast<long long>(impl_->weights.bytes()));
    }
}

size_t SkyNet::weight_bytes() const { return impl_->weights.bytes(); }

void SkyNet::find(const uint8_t* rgb, int width, int height, size_t stride, float* map) {
    constexpr float mean[3] = {0.485f, 0.456f, 0.406f}, deviation[3] = {0.229f, 0.224f, 0.225f};
    std::vector<float> seen[3], most, answer(kPixels);
    for (int i = 0; i < 2; ++i) {
        const std::vector<uint8_t> copy = selection_copy(rgb, width, height, stride, false, kNet, i ? Shrink::Bicubic : Shrink::Area);
        seen[i].resize(copy.size());
        for (size_t k = 0; k < copy.size(); ++k) seen[i][k] = (copy[k] / 255.0f - mean[k % 3]) / deviation[k % 3];
    }
    seen[2].resize(seen[0].size());
    for (size_t k = 0; k < kPixels; ++k) std::copy_n(&seen[0][3 * k], 3, &seen[2][3 * (k / kNet * kNet + kNet - 1 - k % kNet)]);
    Impl& m = *impl_;
    with_room(device_, m.s, [&] {
        most.assign(kPixels, -INFINITY);
        Impl::Work w;
        for (int i = 0; i < 3; ++i) {
            SRUP_CUDA(cudaMemcpyAsync(w.picture, seen[i].data(), seen[i].size() * sizeof(float), cudaMemcpyHostToDevice, m.s));
            m.run(w);
            SRUP_CUDA(cudaMemcpyAsync(answer.data(), w.sum, kPixels * sizeof(float), cudaMemcpyDeviceToHost, m.s));
            SRUP_CUDA(cudaStreamSynchronize(m.s));
            for (size_t k = 0; k < kPixels; ++k) {
                float& v = most[i == 2 ? k / kNet * kNet + kNet - 1 - k % kNet : k];
                v = std::max(v, answer[k]);
            }
        }
    });
    sky_map(most, map);
}

void sky_map(const std::vector<float>& answers, float* map) {
    // A cell covers 1.5 pixels both ways: it is the average of those whose middles lie in it, two and one in turn.
    std::vector<double> p(answers.size());
    for (size_t i = 0; i < p.size(); ++i) p[i] = 1.0 / (1.0 + std::exp(-static_cast<double>(answers[i])));
    const auto from = [](int i) { return (3 * i + 1) / 2; };
    for (int y = 0; y < SkyNet::kSide; ++y)
        for (int x = 0; x < SkyNet::kSide; ++x) {
            double sum = 0.0;
            for (int j = from(y); j < from(y + 1); ++j)
                for (int i = from(x); i < from(x + 1); ++i) sum += p[static_cast<size_t>(j) * kNet + i];
            const double v = std::clamp(sum / ((from(y + 1) - from(y)) * (from(x + 1) - from(x))), 1e-4, 1.0 - 1e-4);
            map[static_cast<size_t>(y) * SkyNet::kSide + x] = static_cast<float>(std::log(v / (1.0 - v)));
        }
}

}  // namespace srup
