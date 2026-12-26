// The skin finder's network and its windows (skin_finder.h).
//
// The network, for windows of 256 x 256 (n of them at once):
//   encoder: a 3 x 3 convolution to 128 x 128; blocks of a 1 x 1 convolution that widens, a depthwise 3 x 3 one (stride 2
//     where the size halves) and a 1 x 1 one that narrows, down to 16 x 16; at 32 x 32 and at 16 x 16 two and four layers
//     of attention over the 4 x 4 patches, linear in their number (a softmax over the patches weighs the keys into one
//     context, which multiplies the values)
//   decoder: the four sizes' features at 64 channels, each added to the next smaller one's enlarged; all brought to
//     128 x 128 and added up
//   head: five depthwise and 1 x 1 convolutions, then six classes at 256 x 256
#include "skin_finder.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <stdexcept>
#include <vector>

#include "device.h"
#include "gemm.h"
#include "safetensors.h"
#include "skin_finder_kernels.h"

namespace srup {

namespace {

constexpr int kNet = 256;       // the network's input side
constexpr int kBatch = 4;       // windows at once; 1 when that much memory is not free
constexpr int kSides[2] = {512, 320};
constexpr int kLeastSide = 32;  // a picture narrower than this in its copy has no window worth looking at

struct Linear {
    const float *w = nullptr, *b = nullptr;
    int in = 0, out = 0;
};

// Shares of the source pixels for one window side -> the network's 256 (a triangle as wide as the reduction).
struct Resize {
    int most = 0;
    std::vector<float> share;
    std::vector<int> first, count;
    explicit Resize(int side) : first(kNet), count(kNet) {
        const double scale = static_cast<double>(side) / kNet, wide = std::max(scale, 1.0);
        most = 2 * static_cast<int>(std::ceil(wide)) + 1;
        share.assign(static_cast<size_t>(kNet) * most, 0.0f);
        for (int i = 0; i < kNet; ++i) {
            const double c = (i + 0.5) * scale;
            const int a = std::max(static_cast<int>(c - wide + 0.5), 0), b = std::min(static_cast<int>(c + wide + 0.5), side);
            double sum = 0.0;
            for (int k = a; k < b; ++k) sum += std::max(0.0, 1.0 - std::abs(k + 0.5 - c) / wide);
            for (int k = a; k < b; ++k)
                share[static_cast<size_t>(i) * most + (k - a)] = static_cast<float>(std::max(0.0, 1.0 - std::abs(k + 0.5 - c) / wide) / sum);
            first[static_cast<size_t>(i)] = a;
            count[static_cast<size_t>(i)] = b - a;
        }
    }
};

}  // namespace

struct SkinFinder::Impl {
    DeviceBuffer weights;
    std::map<std::string, Linear> parts;
    Gemm gemm{0};
    cudaStream_t s = nullptr;

    // the working memory of one call, for n windows
    struct Work {
        DeviceBuffer buf;
        float *net, *wide, *deep, *x, *y, *skip128, *skip64, *skip32, *skip16, *t[4], *ctx, *q, *sum, *answer;
        explicit Work(int n) {
            const size_t k = static_cast<size_t>(n);
            const size_t full = k * 128 * 128 * 64, mid = k * 32 * 32 * 128;
            const std::pair<float**, size_t> list[] = {
                {&net, k * kNet * kNet * 3},   {&wide, k * 128 * 128 * 384}, {&deep, k * 64 * 64 * 768}, {&x, full},
                {&y, full},                    {&skip128, full},             {&skip64, full / 4},        {&skip32, full / 16},
                {&skip16, full / 64},          {&t[0], mid},                 {&t[1], mid},               {&t[2], mid},
                {&t[3], k * 32 * 32},          {&ctx, k * 16 * 192},         {&q, full},                 {&sum, full},
                {&answer, k * kNet * kNet * 2}};
            size_t total = 0;
            for (const auto& [p, c] : list) total += (c + 63) / 64 * 64;
            buf.alloc(total * sizeof(float));
            float* at = buf.as<float>();
            for (const auto& [p, c] : list) *p = at, at += (c + 63) / 64 * 64;
        }
    };

    const Linear& part(const std::string& name) const { return parts.at(name); }

    // y [rows, out] = x [rows, in] w + b, and ReLU if asked for
    void linear(const std::string& name, const float* x, float* y, int rows, bool relu = false) {
        const Linear& l = part(name);
        GemmDesc d;
        d.M = rows, d.N = l.out, d.K = l.in;
        d.A = reinterpret_cast<const bf16*>(x), d.lda = l.in;
        d.B = reinterpret_cast<const bf16*>(l.w), d.ldb = l.out, d.trans_b = false;
        d.C = y, d.ldc = l.out, d.in = InType::F32, d.out = OutType::F32;
        gemm.run(d, s);
        skin_bias(y, rows, l.out, l.b, relu, s);
    }
    void depthwise(const std::string& name, const float* x, float* y, int n, int h, int stride, bool relu) {
        const Linear& l = part(name);
        skin_depthwise3(x, n, h, l.out, stride, l.w, l.b, relu, y, s);
    }
    // h: the side of x
    void block(const std::string& name, Work& w, const float* x, float* y, int n, int h, int stride) {
        const int o = h / stride;
        linear(name + ".expand", x, w.wide, n * h * h, true);
        depthwise(name + ".depth", w.wide, w.deep, n, h, stride, true);
        linear(name + ".project", w.deep, y, n * o * o);
    }
    void attention(const std::string& name, Work& w, const float* x, float* y, int n, int h, int layers) {
        const int rows = n * h * h, wide = part(name + ".in3").in / 9, C = part(name + ".in1").out;
        skin_unfold3(x, n, h, wide, 1, w.wide, s);
        linear(name + ".in3", w.wide, w.t[0], rows, true);
        linear(name + ".in1", w.t[0], w.deep, rows, true);
        for (int l = 0; l < layers; ++l) {
            const std::string p = name + "." + std::to_string(l) + ".";
            linear(p + "score", w.deep, w.t[3], rows);
            linear(p + "key", w.deep, w.t[0], rows);
            skin_context(w.t[3], w.t[0], n, h, C, w.ctx, s);
            linear(p + "value", w.deep, w.t[0], rows, true);
            skin_gate(w.t[0], w.ctx, n, h, C, s);
            linear(p + "out", w.t[0], w.t[1], rows);
            linear(p + "ffn", w.deep, w.t[2], rows);
            skin_add(w.deep, w.t[1], w.t[2], static_cast<size_t>(rows) * C, s);
        }
        linear(name + ".back", w.deep, y, rows);
    }

    // w.net -> w.answer
    void run(Work& w, int n) {
        const int p128 = n * 128 * 128, p64 = p128 / 4, p32 = p128 / 16, p16 = p128 / 64;
        skin_unfold3(w.net, n, kNet, 3, 2, w.wide, s);
        linear("stem", w.wide, w.x, p128, true);
        linear("skip128", w.x, w.skip128, p128);
        block("b0", w, w.x, w.y, n, 128, 1);
        block("b1", w, w.y, w.x, n, 128, 2);
        block("b2", w, w.x, w.y, n, 64, 1);
        skin_add(w.x, w.y, nullptr, static_cast<size_t>(p64) * 128, s);
        linear("skip64", w.x, w.skip64, p64);
        block("b3", w, w.x, w.y, n, 64, 2);
        attention("a0", w, w.y, w.x, n, 32, 2);
        linear("skip32", w.x, w.skip32, p32);
        block("b4", w, w.x, w.y, n, 32, 2);
        attention("a1", w, w.y, w.x, n, 16, 4);
        linear("skip16", w.x, w.skip16, p16);
        // decoder: w.q the features going up, w.x and w.y in turn
        SRUP_CUDA(cudaMemsetAsync(w.sum, 0, static_cast<size_t>(p128) * 64 * sizeof(float), s));
        const auto level = [&](const char* name, const float* q, int h) {
            depthwise(std::string(name) + ".depth", q, w.wide, n, h, 1, false);
            linear(std::string(name) + ".point", w.wide, w.deep, n * h * h);
            skin_enlarge_add(w.deep, n, h, 128, 64, w.sum, s);
        };
        level("dec16", w.skip16, 16);
        skin_double_add(w.skip16, w.skip32, n, 16, 64, w.x, s);
        level("dec32", w.x, 32);
        skin_double_add(w.x, w.skip64, n, 32, 64, w.y, s);
        level("dec64", w.y, 64);
        skin_double_add(w.y, w.skip128, n, 64, 64, w.q, s);
        level("dec128", w.q, 128);
        const float* x = w.sum;
        for (int i = 0; i < 5; ++i) {
            float* o = i % 2 ? w.y : w.x;
            const std::string p = "head" + std::to_string(i);
            depthwise(p + ".depth", x, w.wide, n, 128, 1, true);
            linear(p + ".point", w.wide, o, p128, true);
            x = o;
        }
        linear("classes", x, w.wide, p128);
        skin_classes(w.wide, n, 128, w.answer, s);
    }
};

SkinFinder::SkinFinder(const std::filesystem::path& path, int device) : impl_(std::make_unique<Impl>()), device_(device) {
    const SafeTensors st(path);
    const auto meta = [&](const char* key) {
        const auto it = st.metadata().find(key);
        return it == st.metadata().end() ? std::string() : it->second;
    };
    if (meta("srup.kind") != "skin-finder") throw std::runtime_error("not a skin finder (metadata srup.kind is not \"skin-finder\")");
    if (meta("srup.format") != "1") throw std::runtime_error("unsupported skin finder format \"" + meta("srup.format") + "\"");
    id_ = meta("id");
    name_ = meta("name");
    // every layer with its size: a file that differs is refused here
    struct Shape {
        std::string name;
        int in, out;
    };
    std::vector<Shape> shapes = {{"stem", 27, 16}, {"skip128", 16, 64}, {"skip64", 128, 64}, {"skip32", 256, 64}, {"skip16", 384, 64}, {"classes", 32, 24}};
    const auto block = [&](const std::string& n, int in, int wide, int out) {
        shapes.insert(shapes.end(), {{n + ".expand", in, wide}, {n + ".depth", 9, wide}, {n + ".project", wide, out}});
    };
    block("b0", 16, 96, 64), block("b1", 64, 384, 128), block("b2", 128, 768, 128), block("b3", 128, 768, 256), block("b4", 256, 1536, 384);
    const auto attention = [&](const std::string& n, int outer, int C, int layers) {
        shapes.insert(shapes.end(), {{n + ".in3", 9 * outer, C}, {n + ".in1", C, C}, {n + ".back", C, outer}});
        for (int l = 0; l < layers; ++l) {
            const std::string p = n + "." + std::to_string(l) + ".";
            shapes.insert(shapes.end(), {{p + "ffn", C, C}, {p + "score", C, 1}, {p + "key", C, C}, {p + "value", C, C}, {p + "out", C, C}});
        }
    };
    attention("a0", 256, 128, 2), attention("a1", 384, 192, 4);
    for (const char* n : {"dec16", "dec32", "dec64", "dec128"}) shapes.insert(shapes.end(), {{std::string(n) + ".depth", 9, 64}, {std::string(n) + ".point", 64, 64}});
    for (int i = 0; i < 5; ++i) {
        const std::string p = "head" + std::to_string(i);
        shapes.insert(shapes.end(), {{p + ".depth", 9, i ? 32 : 64}, {p + ".point", i ? 32 : 64, 32}});
    }
    std::vector<float> all;
    std::map<std::string, std::pair<size_t, size_t>> at;
    const auto take = [&](const std::string& name, const std::vector<int64_t>& shape) {
        const TensorInfo* t = st.find(name);
        if (!t) throw std::runtime_error("skin finder: tensor " + name + " missing");
        if (t->shape != shape) throw std::runtime_error("skin finder: " + name + " has shape " + t->shape_str());
        const std::vector<float> v = st.read_f32(name);
        const size_t begin = (all.size() + 63) / 64 * 64;
        all.resize(begin);
        all.insert(all.end(), v.begin(), v.end());
        return begin;
    };
    for (const Shape& l : shapes) {
        const size_t w = take(l.name + ".w", {l.in, l.out}), b = take(l.name + ".b", {l.out});
        at[l.name] = {w, b};
    }
    GrowthGate gate(device_);  // no upscaler allocates meanwhile
    SpillGuard spill_guard;
    impl_->weights = upload_vec(all);
    const float* base = impl_->weights.as<float>();
    for (const Shape& l : shapes) impl_->parts[l.name] = Linear{base + at[l.name].first, base + at[l.name].second, l.in, l.out};
    SRUP_CUDA(cudaStreamCreateWithFlags(&impl_->s, cudaStreamNonBlocking));
    add_other_bytes(device_, static_cast<long long>(impl_->weights.bytes()));
}

SkinFinder::~SkinFinder() {
    if (impl_->s) {
        cudaStreamSynchronize(impl_->s);
        cudaStreamDestroy(impl_->s);
        add_other_bytes(device_, -static_cast<long long>(impl_->weights.bytes()));
    }
}

size_t SkinFinder::weight_bytes() const { return impl_->weights.bytes(); }

SkinMap SkinFinder::find(const float* rgb, int w, int h) {
    const auto start = std::chrono::steady_clock::now();
    last_ = LastRun{};
    int mw = 0, mh = 0;
    skin_copy_size(w, h, &mw, &mh);
    const size_t pixels = static_cast<size_t>(mw) * mh;
    if (std::min(mw, mh) < kLeastSide) {
        const std::vector<float> none(pixels, 0.0f);
        const float* const two[2] = {none.data(), none.data()};
        return skin_make_map(mw, mh, two, two);
    }
    const std::vector<float> copy = skin_copy(rgb, w, h, mw, mh);
    std::vector<float> maps[2];
    Impl& m = *impl_;
    // No upscaler on this card checks or grows its memory meanwhile (it waits, a few hundredths of a second); this
    // call's working memory is gone again when it returns.
    GrowthGate gate(device_);
    SpillGuard spill_guard;  // an allocation over the dedicated-memory budget fails instead of spilling
    for (int batch = kBatch;; batch = 1) {
        try {
            DeviceBuffer picture = upload_vec(copy), sum(pixels * 3 * sizeof(float)), out(pixels * 2 * sizeof(float));
            Impl::Work work(batch);
            last_.batch = batch;
            last_.windows = 0;
            last_.working = picture.bytes() + sum.bytes() + out.bytes() + work.buf.bytes();
            for (int size = 0; size < 2; ++size) {
                const int side = std::min({kSides[size], mw, mh});
                const Resize r(side);
                DeviceBuffer share = upload_vec(r.share), first = upload_vec(r.first), count = upload_vec(r.count);
                std::vector<std::pair<int, int>> at;
                for (const int y : skin_windows(mh, side))
                    for (const int x : skin_windows(mw, side)) at.emplace_back(y, x);
                SRUP_CUDA(cudaMemsetAsync(sum.get(), 0, sum.bytes(), m.s));
                for (size_t i = 0; i < at.size(); i += static_cast<size_t>(batch)) {
                    const int n = static_cast<int>(std::min(at.size() - i, static_cast<size_t>(batch)));
                    for (int k = 0; k < n; ++k)
                        skin_crop(picture.as<float>(), mw, at[i + k].first, at[i + k].second, share.as<float>(), first.as<int>(),
                                  count.as<int>(), r.most, kNet, work.net + static_cast<size_t>(k) * kNet * kNet * 3, m.s);
                    m.run(work, n);
                    for (int k = 0; k < n; ++k)
                        skin_gather(work.answer + static_cast<size_t>(k) * kNet * kNet * 2, kNet, side, at[i + k].first, at[i + k].second,
                                    mw, mh, sum.as<float>(), m.s);
                }
                last_.windows += static_cast<int>(at.size());
                skin_gathered(sum.as<float>(), pixels, out.as<float>(), m.s);
                maps[size].resize(pixels * 2);
                SRUP_CUDA(cudaMemcpyAsync(maps[size].data(), out.get(), out.bytes(), cudaMemcpyDeviceToHost, m.s));
                SRUP_CUDA(cudaStreamSynchronize(m.s));  // before `share` and the others go
            }
            break;
        } catch (const DeviceOutOfMemory&) {
            cudaStreamSynchronize(m.s);
            (void)cudaGetLastError();
            if (batch == 1) throw;
        }
    }
    gate.release();
    const float* const skin[2] = {maps[0].data(), maps[1].data()};
    const float* const face[2] = {maps[0].data() + pixels, maps[1].data() + pixels};
    SkinMap map = skin_make_map(mw, mh, skin, face);
    last_.milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return map;
}

}  // namespace srup
