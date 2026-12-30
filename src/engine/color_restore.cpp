// Colour restoration of faded prints (color_restore.h). The same arithmetic as tests/color_restore/reference.py, in
// float32 (sums of many terms in double).
#include "color_restore.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <thread>

#include "cut_pixel.h"
#include "device.h"
#include "parallel.h"
#include "safetensors.h"

namespace srup {

namespace {

constexpr int kFeatures = 256 + 9 + 15;      // conv mean and max, channel quantiles, means, spreads, lightness quantiles
constexpr int kOutputs = 3 * kColorKnots + 12;

float leaky(float v, float slope) { return v >= 0.0f ? v : v * slope; }

// PyTorch's softplus (beta 1, threshold 20).
float softplus(float v) { return v > 20.0f ? v : std::log1p(std::exp(v)); }

int worker_threads() {
    const unsigned n = std::thread::hardware_concurrency();
    return n == 0 ? 4 : static_cast<int>(std::min(n, 32u));
}

// ---- colour (as in the reference: sRGB, D65 white, CIE76)
constexpr float kM[9] = {0.4124f, 0.3576f, 0.1805f, 0.2126f, 0.7152f, 0.0722f, 0.0193f, 0.1192f, 0.9505f};
constexpr float kWhite[3] = {0.95047f, 1.0f, 1.08883f};

struct Inverse3 {
    float m[9];
    Inverse3() {
        double a[9];
        for (int i = 0; i < 9; ++i) a[i] = kM[i];
        const double det = a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) +
                           a[2] * (a[3] * a[7] - a[4] * a[6]);
        const double c[9] = {a[4] * a[8] - a[5] * a[7], a[2] * a[7] - a[1] * a[8], a[1] * a[5] - a[2] * a[4],
                             a[5] * a[6] - a[3] * a[8], a[0] * a[8] - a[2] * a[6], a[2] * a[3] - a[0] * a[5],
                             a[3] * a[7] - a[4] * a[6], a[1] * a[6] - a[0] * a[7], a[0] * a[4] - a[1] * a[3]};
        for (int i = 0; i < 9; ++i) m[i] = static_cast<float>(c[i] / det);
    }
};
const Inverse3 kMinv;

float srgb_to_linear(float c) {
    return c <= 0.04045f ? c / 12.92f : std::pow((std::max(c, 0.0f) + 0.055f) / 1.055f, 2.4f);
}
float linear_to_srgb_open(float l) { return l <= 0.0031308f ? l * 12.92f : 1.055f * std::pow(std::max(l, 1e-8f), 1.0f / 2.4f) - 0.055f; }
float linear_to_srgb(float l) { return linear_to_srgb_open(std::min(std::max(l, 0.0f), 1.0f)); }
float lab_f(float t) { return t > 0.008856f ? std::pow(std::max(t, 1e-8f), 1.0f / 3.0f) : 7.787f * t + 16.0f / 116.0f; }
float lab_finv(float f) {
    const float f3 = f * f * f;
    return f3 > 0.008856f ? f3 : (f - 16.0f / 116.0f) / 7.787f;
}

void srgb_to_lab(const float c[3], float lab[3]) {
    const float l[3] = {srgb_to_linear(c[0]), srgb_to_linear(c[1]), srgb_to_linear(c[2])};
    float f[3];
    for (int i = 0; i < 3; ++i) f[i] = lab_f((kM[i * 3] * l[0] + kM[i * 3 + 1] * l[1] + kM[i * 3 + 2] * l[2]) / kWhite[i]);
    lab[0] = 116.0f * f[1] - 16.0f;
    lab[1] = 500.0f * (f[0] - f[1]);
    lab[2] = 200.0f * (f[1] - f[2]);
}

// Below 0 and above 1 where the color lies outside.
void lab_to_srgb_open(const float lab[3], float c[3]) {
    const float fy = (lab[0] + 16.0f) / 116.0f;
    const float f[3] = {fy + lab[1] / 500.0f, fy, fy - lab[2] / 200.0f};
    float xyz[3];
    for (int i = 0; i < 3; ++i) xyz[i] = lab_finv(f[i]) * kWhite[i];
    for (int i = 0; i < 3; ++i)
        c[i] = linear_to_srgb_open(kMinv.m[i * 3] * xyz[0] + kMinv.m[i * 3 + 1] * xyz[1] + kMinv.m[i * 3 + 2] * xyz[2]);
}

std::string meta_value(const SafeTensors& st, const std::string& key) {
    const auto it = st.metadata().find(key);
    return it == st.metadata().end() ? std::string() : it->second;
}

float meta_float(const SafeTensors& st, const std::string& key, float fallback) {
    const std::string v = meta_value(st, key);
    if (v.empty()) return fallback;
    try {
        return std::stof(v);
    } catch (...) {
        throw std::runtime_error("colour model: metadata " + key + " is not a number: " + v);
    }
}

}  // namespace

// ---- the device copies

struct ColorModel::Gpu {
    std::array<DeviceBuffer, 5> w, b;
    DeviceBuffer input, scratch_a, scratch_b, avg_max;
    cudaStream_t stream = nullptr;
    ~Gpu() {
        if (stream) cudaStreamDestroy(stream);
    }
};

ColorModel::ColorModel(const std::filesystem::path& path, int device) : device_(device) {
    SafeTensors st(path);
    if (meta_value(st, "srup.kind") != "color-restore")
        throw std::runtime_error("not a colour-restoration model (metadata srup.kind is not \"color-restore\")");
    if (meta_value(st, "srup.format") != "1")
        throw std::runtime_error("unsupported colour-restoration model format \"" + meta_value(st, "srup.format") + "\"");
    if (meta_float(st, "knots", kColorKnots) != kColorKnots)
        throw std::runtime_error("unsupported colour-restoration model: knots must be 40");
    id_ = meta_value(st, "id");
    name_ = meta_value(st, "name");
    dmax_ = meta_float(st, "dmax", 4.0f);
    off_scale_ = meta_float(st, "off_scale", 0.6f);
    slope_ = meta_float(st, "leaky_slope", 0.2f);
    kept_tint_ = meta_float(st, "kept_tint", 0.0f);

    auto read = [&](const std::string& name, std::vector<int64_t> shape) {
        const TensorInfo& t = st.info(name);
        if (t.shape != shape) throw std::runtime_error("colour model: " + name + " has shape " + t.shape_str());
        return st.read_f32(name);
    };
    static constexpr int kCh[6] = {3, 16, 32, 64, 128, 128};
    for (int i = 0; i < 5; ++i) {
        conv_[i].cin = kCh[i];
        conv_[i].cout = kCh[i + 1];
        conv_[i].w = read("conv" + std::to_string(i) + ".weight", {kCh[i + 1], kCh[i], 3, 3});
        conv_[i].b = read("conv" + std::to_string(i) + ".bias", {kCh[i + 1]});
    }
    fc1w_ = read("fc1.weight", {128, kFeatures});
    fc1b_ = read("fc1.bias", {128});
    fc2w_ = read("fc2.weight", {kOutputs, 128});
    fc2b_ = read("fc2.bias", {kOutputs});
    raw0_ = read("raw0", {kColorKnots - 1});

    if (device_ >= 0) {
        gpu_ = std::make_unique<Gpu>();
        auto upload = [](DeviceBuffer& d, const std::vector<float>& h) {
            d.alloc(h.size() * sizeof(float));
            SRUP_CUDA(cudaMemcpy(d.get(), h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
        };
        for (int i = 0; i < 5; ++i) {
            upload(gpu_->w[i], conv_[i].w);
            upload(gpu_->b[i], conv_[i].b);
        }
        gpu_->input.alloc(sizeof(float) * 3 * kColorInput * kColorInput);
        gpu_->scratch_a.alloc(sizeof(float) * 16 * 128 * 128);  // the largest activation (conv0's)
        gpu_->scratch_b.alloc(sizeof(float) * 32 * 64 * 64);
        gpu_->avg_max.alloc(sizeof(float) * 256);
        SRUP_CUDA(cudaStreamCreateWithFlags(&gpu_->stream, cudaStreamNonBlocking));
    }
}

ColorModel::~ColorModel() {
    if (gpu_ && device_ >= 0) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(device_);  // the buffers are freed on their own device
        gpu_.reset();
        cudaSetDevice(prev);
        cudaGetLastError();
    }
}

// ---- input and features

std::vector<float> color_model_input(const uint8_t* rgb, int width, int height) {
    const int S = kColorInput;
    std::vector<float> out(static_cast<size_t>(3) * S * S);
    // PyTorch's adaptive average pooling: output cell i covers [floor(i * n / S), ceil((i + 1) * n / S)).
    auto lo = [](int i, int n, int s) { return static_cast<int>((static_cast<int64_t>(i) * n) / s); };
    auto hi = [](int i, int n, int s) { return static_cast<int>(((static_cast<int64_t>(i) + 1) * n + s - 1) / s); };
    parallel_strided(S, worker_threads(), [&](int oy) {
        const int y0 = lo(oy, height, S), y1 = hi(oy, height, S);
        std::vector<double> col(static_cast<size_t>(width) * 3, 0.0);  // the rows' sums per column
        for (int y = y0; y < y1; ++y) {
            const uint8_t* p = rgb + static_cast<size_t>(y) * width * 3;
            for (int i = 0; i < width * 3; ++i) col[i] += static_cast<double>(static_cast<float>(p[i]) / 255.0f);
        }
        for (int ox = 0; ox < S; ++ox) {
            const int x0 = lo(ox, width, S), x1 = hi(ox, width, S);
            const double n = static_cast<double>(y1 - y0) * (x1 - x0);
            for (int c = 0; c < 3; ++c) {
                double s = 0;
                for (int x = x0; x < x1; ++x) s += col[static_cast<size_t>(x) * 3 + c];
                out[(static_cast<size_t>(c) * S + oy) * S + ox] = static_cast<float>(s / n);
            }
        }
    });
    return out;
}

void ColorModel::conv_features_cpu(const std::vector<float>& small, float* avg_max) const {
    std::vector<float> in = small, out;
    int size = kColorInput;
    for (int l = 0; l < 5; ++l) {
        const Layer& L = conv_[l];
        const int os = size / 2;
        out.assign(static_cast<size_t>(L.cout) * os * os, 0.0f);
        parallel_strided(L.cout, worker_threads(), [&](int co) {
            for (int oy = 0; oy < os; ++oy)
                for (int ox = 0; ox < os; ++ox) {
                    float acc = L.b[co];
                    for (int ci = 0; ci < L.cin; ++ci) {
                        const float* ip = in.data() + static_cast<size_t>(ci) * size * size;
                        const float* wk = L.w.data() + (static_cast<size_t>(co) * L.cin + ci) * 9;
                        for (int ky = 0; ky < 3; ++ky) {
                            const int iy = oy * 2 - 1 + ky;
                            if (iy < 0 || iy >= size) continue;
                            for (int kx = 0; kx < 3; ++kx) {
                                const int ix = ox * 2 - 1 + kx;
                                if (ix < 0 || ix >= size) continue;
                                acc += wk[ky * 3 + kx] * ip[iy * size + ix];
                            }
                        }
                    }
                    out[(static_cast<size_t>(co) * os + oy) * os + ox] = leaky(acc, slope_);
                }
        });
        in.swap(out);
        size = os;
    }
    const int ch = conv_[4].cout, n = size * size;
    for (int c = 0; c < ch; ++c) {
        const float* p = in.data() + static_cast<size_t>(c) * n;
        double s = 0;
        float m = p[0];
        for (int i = 0; i < n; ++i) {
            s += p[i];
            m = std::max(m, p[i]);
        }
        avg_max[c] = static_cast<float>(s / n);
        avg_max[ch + c] = m;
    }
}

std::vector<float> ColorModel::features(const std::vector<float>& small) const {
    const int S = kColorInput, N = S * S;
    std::vector<float> f(kFeatures);
    if (gpu_) {
        int prev = 0;
        SRUP_CUDA(cudaGetDevice(&prev));
        SRUP_CUDA(cudaSetDevice(device_));
        try {
            cudaStream_t s = gpu_->stream;
            SRUP_CUDA(cudaMemcpyAsync(gpu_->input.get(), small.data(), small.size() * sizeof(float),
                                      cudaMemcpyHostToDevice, s));
            ColorGpuLayer layers[5];
            for (int i = 0; i < 5; ++i)
                layers[i] = {conv_[i].cin, conv_[i].cout, gpu_->w[i].as<float>(), gpu_->b[i].as<float>()};
            color_conv_features_gpu(layers, gpu_->input.as<float>(), gpu_->scratch_a.as<float>(),
                                    gpu_->scratch_b.as<float>(), slope_, gpu_->avg_max.as<float>(), s);
            SRUP_CUDA(cudaMemcpyAsync(f.data(), gpu_->avg_max.get(), 256 * sizeof(float), cudaMemcpyDeviceToHost, s));
            SRUP_CUDA(cudaStreamSynchronize(s));
        } catch (...) {
            cudaSetDevice(prev);
            throw;
        }
        SRUP_CUDA(cudaSetDevice(prev));
    } else {
        conv_features_cpu(small, f.data());
    }
    // Order statistics as the reference takes them: element floor((n - 1) * q) of the sorted values.
    auto pick = [&](std::vector<float>& v, float q) {
        const size_t k = static_cast<size_t>(static_cast<float>(N - 1) * q);
        std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k), v.end());
        return v[k];
    };
    static constexpr float kQ[3] = {0.01f, 0.5f, 0.99f};
    for (int c = 0; c < 3; ++c) {
        std::vector<float> v(small.begin() + static_cast<std::ptrdiff_t>(c) * N,
                             small.begin() + static_cast<std::ptrdiff_t>(c + 1) * N);
        for (int qi = 0; qi < 3; ++qi) f[256 + qi * 3 + c] = pick(v, kQ[qi]);
    }
    for (int c = 0; c < 3; ++c) {
        const float* p = small.data() + static_cast<size_t>(c) * N;
        double s = 0;
        for (int i = 0; i < N; ++i) s += p[i];
        const double mean = s / N;
        double ss = 0;
        for (int i = 0; i < N; ++i) ss += (p[i] - mean) * (p[i] - mean);
        f[265 + c] = static_cast<float>(mean);
        f[268 + c] = static_cast<float>(std::sqrt(ss / (N - 1)));
    }
    std::vector<float> lum(N);
    for (int i = 0; i < N; ++i) lum[i] = (small[i] + small[N + i] + small[2 * N + i]) / 3.0f;
    static constexpr float kLQ[3] = {0.05f, 0.25f, 0.75f};
    for (int qi = 0; qi < 3; ++qi) {
        const float v = pick(lum, kLQ[qi]);
        for (int c = 0; c < 3; ++c) f[271 + qi * 3 + c] = v;
    }
    return f;
}

ColorTransform ColorModel::predict(const uint8_t* rgb, int width, int height) const {
    if (!rgb || width <= 0 || height <= 0) throw std::invalid_argument("colour model: empty picture");
    const std::vector<float> small = color_model_input(rgb, width, height);
    const std::vector<float> f = features(small);
    float h[128];
    for (int o = 0; o < 128; ++o) {
        double s = fc1b_[o];
        const float* w = fc1w_.data() + static_cast<size_t>(o) * kFeatures;
        for (int i = 0; i < kFeatures; ++i) s += static_cast<double>(w[i]) * f[i];
        h[o] = leaky(static_cast<float>(s), slope_);
    }
    float p[kOutputs];
    for (int o = 0; o < kOutputs; ++o) {
        double s = fc2b_[o];
        const float* w = fc2w_.data() + static_cast<size_t>(o) * 128;
        for (int i = 0; i < 128; ++i) s += static_cast<double>(w[i]) * h[i];
        p[o] = static_cast<float>(s);
    }
    ColorTransform t;
    t.dmax = dmax_;
    for (int c = 0; c < 3; ++c) {
        const float* raw = p + c * kColorKnots;
        float y = raw[0] * 0.1f;  // knot 0: a small free start; then softplus increments (monotone rising)
        t.curves[c][0] = y;
        for (int k = 1; k < kColorKnots; ++k) {
            y += softplus(raw0_[k - 1] + raw[k]);
            t.curves[c][k] = y;
        }
    }
    for (int i = 0; i < 9; ++i) t.matrix[i] = (i % 4 == 0 ? 1.0f : 0.0f) + 0.3f * std::tanh(p[3 * kColorKnots + i]);
    for (int i = 0; i < 3; ++i) t.offset[i] = off_scale_ * std::tanh(p[3 * kColorKnots + 9 + i]);
    color_measure(t, small);
    return t;
}

// ---- the transform

void color_transform_pixel(const ColorTransform& t, const float in[3], float out[3]) {
    const float tmin = std::pow(10.0f, -t.dmax);
    const float scale = static_cast<float>(kColorKnots - 1) / t.dmax;
    float d1[3];
    for (int c = 0; c < 3; ++c) {
        const float d = -std::log10(std::min(std::max(srgb_to_linear(in[c]), tmin), 1.0f));
        const float u = std::min(std::max(d, 0.0f), t.dmax) * scale;
        const int i0 = std::min(std::max(static_cast<int>(std::floor(u)), 0), kColorKnots - 2);
        const float w = std::min(std::max(u - static_cast<float>(i0), 0.0f), 1.0f);
        const float y0 = t.curves[c][i0], y1 = t.curves[c][i0 + 1];
        d1[c] = y0 + w * (y1 - y0);
    }
    for (int c = 0; c < 3; ++c) {
        const float d2 = t.matrix[c * 3] * d1[0] + t.matrix[c * 3 + 1] * d1[1] + t.matrix[c * 3 + 2] * d1[2] + t.offset[c];
        out[c] = linear_to_srgb(std::pow(10.0f, -std::max(d2, 0.0f)));
    }
}

void color_measure(ColorTransform& t, const std::vector<float>& small) {
    const int N = kColorInput * kColorInput;
    std::vector<float> L(N), A(N), B(N);
    double change = 0, chroma_out = 0;
    for (int i = 0; i < N; ++i) {
        const float c[3] = {small[i], small[N + i], small[2 * N + i]};
        float o[3], la[3], lb[3];
        color_transform_pixel(t, c, o);
        srgb_to_lab(c, la);
        srgb_to_lab(o, lb);
        change += std::sqrt((la[0] - lb[0]) * (la[0] - lb[0]) + (la[1] - lb[1]) * (la[1] - lb[1]) +
                            (la[2] - lb[2]) * (la[2] - lb[2]));
        chroma_out += std::sqrt(lb[1] * lb[1] + lb[2] * lb[2]);
        L[i] = la[0];
        A[i] = la[1];
        B[i] = la[2];
    }
    // the chroma left once each tone's own mean tint (16 lightness bins) is taken away
    auto bin = [](float l) { return std::min(std::max(static_cast<int>(std::floor(l / 100.0f * 16.0f)), 0), 15); };
    double sa[16] = {}, sb[16] = {};
    int cnt[16] = {};
    for (int i = 0; i < N; ++i) {
        const int k = bin(L[i]);
        sa[k] += A[i];
        sb[k] += B[i];
        ++cnt[k];
    }
    double resid = 0;
    for (int i = 0; i < N; ++i) {
        const int k = bin(L[i]);
        const double ma = sa[k] / std::max(cnt[k], 1), mb = sb[k] / std::max(cnt[k], 1);
        resid += std::sqrt((A[i] - ma) * (A[i] - ma) + (B[i] - mb) * (B[i] - mb));
    }
    // pixels in order of lightness (ties by position, as a stable sort): the 99th percentile (linear between ranks)
    // and the mean tint of the darkest and the lightest third
    std::vector<int> order(N);
    for (int i = 0; i < N; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return L[a] < L[b] || (L[a] == L[b] && a < b); });
    const double pos = 0.99 * (N - 1);
    const int k0 = static_cast<int>(std::floor(pos));
    const double white = L[order[k0]] + (pos - k0) * (L[order[std::min(k0 + 1, N - 1)]] - L[order[k0]]);
    double da = 0, db = 0, wa = 0, wb = 0;
    const int third = N / 3, upper = 2 * N / 3;
    for (int r = 0; r < third; ++r) da += A[order[r]], db += B[order[r]];
    for (int r = upper; r < N; ++r) wa += A[order[r]], wb += B[order[r]];
    da /= third, db /= third, wa /= (N - upper), wb /= (N - upper);

    t.change = static_cast<float>(change / N);
    t.residual = static_cast<float>(resid / N);
    t.chroma_out = static_cast<float>(chroma_out / N);
    t.white = static_cast<float>(white);
    t.tone_shift = static_cast<float>(std::sqrt((da - wa) * (da - wa) + (db - wb) * (db - wb)));
    t.auto_score = kAutoBias + kAutoChange * t.change + kAutoChromaOut * t.chroma_out + kAutoWhite * t.white +
                   kAutoToneShift * t.tone_shift;
    if (!(t.residual >= kAutoMonochrome) || !(t.change >= kAutoMinChange) || !std::isfinite(t.auto_score)) {
        t.auto_weight = 0.0f;
    } else {
        const float p = 1.0f / (1.0f + std::exp(-t.auto_score));
        t.auto_weight = std::min(std::max((p - kAutoSureNot) / (kAutoSure - kAutoSureNot), 0.0f), 1.0f);
    }
}

void color_apply(const ColorTransform& t, float weight, float keep_tint, float* rgb, size_t pixels) {
    if (weight <= 0.0f || pixels == 0) return;
    weight = std::min(weight, 1.0f);
    keep_tint = std::min(std::max(keep_tint, 0.0f), 1.0f);
    const bool plain = weight >= 1.0f && keep_tint <= 0.0f;
    constexpr size_t kChunk = 16384;
    const int chunks = static_cast<int>((pixels + kChunk - 1) / kChunk);
    parallel_strided(chunks, worker_threads(), [&](int ci) {
        const size_t end = std::min(pixels, (static_cast<size_t>(ci) + 1) * kChunk);
        for (size_t i = static_cast<size_t>(ci) * kChunk; i < end; ++i) {
            float* p = rgb + i * 3;
            const CutPixel in(p);
            float r[3];
            color_transform_pixel(t, in.q, r);
            if (plain) {
                p[0] = r[0], p[1] = r[1], p[2] = r[2];
                in.add_rest(p);
                continue;
            }
            float li[3], lr[3];
            srgb_to_lab(in.q, li);
            srgb_to_lab(r, lr);
            const float tint = weight * (1.0f - keep_tint);
            const float lab[3] = {li[0] + weight * (lr[0] - li[0]), li[1] + tint * (lr[1] - li[1]),
                                  li[2] + tint * (lr[2] - li[2])};
            lab_to_srgb_open(lab, p);
            in.add_rest(p);
        }
    });
}

}  // namespace srup
