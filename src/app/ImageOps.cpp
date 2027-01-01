#include "ImageOps.h"
#include "Shares.h"
#include "TouchUp.h"

#include <emmintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>

// Strengths and radii below are first choices, to be judged by eye (UI design 3.3, "Open, on Sharpen": the amount
// scale was AGSoft's unsharp mask; what an amount means for each other method is still to be calibrated).

namespace srup_app
{
    namespace
    {
        constexpr double kPi = 3.14159265358979323846;

        FloatImage SameSize(FloatImage const& like)
        {
            FloatImage out;
            out.w = like.w;
            out.h = like.h;
            out.px.resize(like.px.size());
            return out;
        }

        // Separable convolution with a symmetric kernel (weights[0] is the centre), taps `dilation` pixels apart,
        // edges repeated. `out` can be `in`; `tmp` is a picture of the same size to work in.
        void Convolve(FloatImage const& in, FloatImage& out, FloatImage& tmp, std::vector<float> const& weights, int32_t dilation)
        {
            int32_t const r = int32_t(weights.size()) - 1, w = in.w, h = in.h, reach = r * dilation;
            ParallelFor(h, [&](int32_t y0, int32_t y1) {
                std::vector<float> line((size_t(w) + 2 * reach) * 3); // the row, its edges repeated
                float* const s = line.data() + size_t(reach) * 3;
                for (int32_t y = y0; y < y1; ++y)
                {
                    float const* from = in.Row(y);
                    std::copy(from, from + size_t(w) * 3, s);
                    for (int32_t i = 1; i <= reach; ++i)
                        for (int c = 0; c < 3; ++c) s[c - i * 3] = from[c], s[(w - 1 + i) * 3 + c] = from[(w - 1) * 3 + c];
                    float* d = tmp.Row(y);
                    for (int32_t i = 0; i < w * 3; ++i) d[i] = s[i] * weights[0];
                    for (int32_t k = 1; k <= r; ++k)
                    {
                        float const* a = s - size_t(k) * dilation * 3;
                        float const* b = s + size_t(k) * dilation * 3;
                        float const wk = weights[k];
                        for (int32_t i = 0; i < w * 3; ++i) d[i] += wk * (a[i] + b[i]);
                    }
                }
            });
            ParallelFor(h, [&](int32_t y0, int32_t y1) {
                for (int32_t y = y0; y < y1; ++y)
                {
                    float* d = out.Row(y);
                    float const* c0 = tmp.Row(y);
                    for (int32_t i = 0; i < w * 3; ++i) d[i] = c0[i] * weights[0];
                    for (int32_t k = 1; k <= r; ++k)
                    {
                        float const* a = tmp.Row(std::max(0, y - k * dilation));
                        float const* b = tmp.Row(std::min(h - 1, y + k * dilation));
                        float const wk = weights[k];
                        for (int32_t i = 0; i < w * 3; ++i) d[i] += wk * (a[i] + b[i]);
                    }
                }
            });
        }

        std::vector<float> GaussianWeights(double sigma, int32_t radius)
        {
            std::vector<float> w(size_t(radius) + 1);
            double sum = 0;
            for (int32_t k = 0; k <= radius; ++k)
            {
                w[k] = float(std::exp(-0.5 * k * k / (sigma * sigma)));
                sum += k == 0 ? w[k] : 2.0 * w[k];
            }
            for (auto& v : w) v = float(v / sum);
            return w;
        }

        int32_t GaussianRadius(double sigma) { return std::max(1, int32_t(std::ceil(3.0 * sigma))); }

        FloatImage Gaussian(FloatImage const& in, double sigma)
        {
            FloatImage out = SameSize(in), tmp = SameSize(in);
            Convolve(in, out, tmp, GaussianWeights(sigma, GaussianRadius(sigma)), 1);
            return out;
        }

        // One level of the a-trous wavelet: the 3 x 3 kernel [1 2 1]/4 x [1 2 1]/4 with taps `dilation` apart (the
        // StableSR colour fix, edges repeated).
        FloatImage AtrousBlur(FloatImage const& in, int32_t dilation)
        {
            FloatImage out = SameSize(in), tmp = SameSize(in);
            Convolve(in, out, tmp, {0.5f, 0.25f}, dilation);
            return out;
        }

        // Edge-preserving smoothing: spatial Gaussian times a range weight on the difference in luma.
        FloatImage Bilateral(FloatImage const& in, int32_t radius, double sigmaS, double sigmaR)
        {
            FloatImage out = SameSize(in);
            int32_t const w = in.w, h = in.h, side = 2 * radius + 1;
            std::vector<float> spatial(size_t(side) * side);
            for (int32_t dy = -radius; dy <= radius; ++dy)
                for (int32_t dx = -radius; dx <= radius; ++dx)
                    spatial[size_t(dy + radius) * side + (dx + radius)] = float(std::exp(-0.5 * (dx * dx + dy * dy) / (sigmaS * sigmaS)));
            constexpr int kLut = 4096; // range weight over the squared luma difference, 0..1 in kLut steps
            std::vector<float> range(kLut);
            for (int i = 0; i < kLut; ++i) range[i] = float(std::exp(-0.5 * (double(i) / kLut) / (sigmaR * sigmaR)));
            size_t const wide = size_t(w) + 2 * radius + 4; // a row, its edges repeated; 4 more, as the luma is read in fours
            ParallelFor(h, [&](int32_t y0, int32_t y1) {
                // The rows around y, each made once: red, green, blue and a 1 (its sum is the weights'), and apart the luma.
                std::vector<float> pixels(side * wide * 4), lumas(side * wide);
                auto const slot = [&](int32_t y) { return size_t((y + side) % side) * wide; };
                auto const load = [&](int32_t y) {
                    float const* row = in.Row(std::clamp(y, 0, h - 1));
                    float *p = pixels.data() + slot(y) * 4, *l = lumas.data() + slot(y);
                    for (int32_t x = -radius; x < w + radius; ++x, p += 4)
                    {
                        float const* c = row + std::clamp(x, 0, w - 1) * 3;
                        p[0] = c[0], p[1] = c[1], p[2] = c[2], p[3] = 1;
                        *l++ = 0.299f * c[0] + 0.587f * c[1] + 0.114f * c[2];
                    }
                };
                for (int32_t y = y0 - radius; y < y0 + radius; ++y) load(y);
                __m128 const steps = _mm_set1_ps(float(kLut)), last = _mm_set1_ps(float(kLut - 1));
                for (int32_t y = y0; y < y1; ++y)
                {
                    load(y + radius);
                    float* d = out.Row(y);
                    float const *rows[16], *luma[16]; // `side` of them (7)
                    for (int32_t i = 0; i < side; ++i) rows[i] = pixels.data() + slot(y - radius + i) * 4, luma[i] = lumas.data() + slot(y - radius + i);
                    for (int32_t x = 0; x < w; ++x)
                    {
                        __m128 const yc = _mm_set1_ps(luma[radius][x + radius]);
                        __m128 acc = _mm_setzero_ps();
                        for (int32_t dy = 0; dy < side; ++dy)
                        {
                            float const *p = rows[dy] + size_t(x) * 4, *l = luma[dy] + x, *sp = spatial.data() + size_t(dy) * side;
                            alignas(16) int32_t idx[16];
                            for (int32_t i = 0; i < side; i += 4)
                            {
                                __m128 const diff = _mm_sub_ps(_mm_loadu_ps(l + i), yc);
                                _mm_store_si128(reinterpret_cast<__m128i*>(idx + i), _mm_cvttps_epi32(_mm_min_ps(_mm_mul_ps(_mm_mul_ps(diff, diff), steps), last)));
                            }
                            for (int32_t i = 0; i < side; ++i)
                                acc = _mm_add_ps(acc, _mm_mul_ps(_mm_set1_ps(sp[i] * range[size_t(idx[i])]), _mm_loadu_ps(p + i * 4)));
                        }
                        alignas(16) float sum[4];
                        _mm_store_ps(sum, acc);
                        for (int c = 0; c < 3; ++c) d[x * 3 + c] = sum[c] / sum[3];
                    }
                }
            });
            return out;
        }

        // image += amount * (image - base)
        void AddDetail(FloatImage& image, FloatImage const& base, float amount)
        {
            ParallelFor(image.h, [&](int32_t y0, int32_t y1) {
                for (size_t i = size_t(y0) * image.w * 3, e = size_t(y1) * image.w * 3; i < e; ++i)
                    image.px[i] += amount * (image.px[i] - base.px[i]);
            });
        }

        // Sharpening methods (UI design 3.3).
        constexpr double kUnsharpSigma = 0.5; // the owner's "radius of about 0.5 px"
        constexpr double kHighPassSigma = 2.0;
        constexpr double kDeconvSigma = 0.7;
        constexpr int kDeconvIterations = 3;
        constexpr int32_t kBilateralRadius = 3;

        void Sharpen(FloatImage& image, SharpenMethod method, float amount)
        {
            switch (method)
            {
            case SharpenMethod::Unsharp: AddDetail(image, Gaussian(image, kUnsharpSigma), amount); break;
            case SharpenMethod::HighPass: AddDetail(image, Gaussian(image, kHighPassSigma), amount * 0.5f); break;
            case SharpenMethod::Deconvolution:
            {
                // Van Cittert: f <- f + beta * (g - blur(f)), starting from g; beta grows with the amount.
                FloatImage const g = image;
                float const beta = amount * 0.5f;
                for (int i = 0; i < kDeconvIterations; ++i)
                {
                    FloatImage const blurred = Gaussian(image, kDeconvSigma);
                    ParallelFor(image.h, [&](int32_t y0, int32_t y1) {
                        for (size_t k = size_t(y0) * image.w * 3, e = size_t(y1) * image.w * 3; k < e; ++k)
                            image.px[k] += beta * (g.px[k] - blurred.px[k]);
                    });
                }
                break;
            }
            case SharpenMethod::Wavelet:
            {
                // Detail layers of three a-trous levels, finest weighted most.
                FloatImage const l1 = AtrousBlur(image, 1);
                FloatImage const l2 = AtrousBlur(l1, 2);
                FloatImage const l3 = AtrousBlur(l2, 4);
                ParallelFor(image.h, [&](int32_t y0, int32_t y1) {
                    for (size_t k = size_t(y0) * image.w * 3, e = size_t(y1) * image.w * 3; k < e; ++k)
                    {
                        float const d1 = image.px[k] - l1.px[k], d2 = l1.px[k] - l2.px[k], d3 = l2.px[k] - l3.px[k];
                        image.px[k] += amount * (d1 + 0.5f * d2 + 0.25f * d3);
                    }
                });
                break;
            }
            case SharpenMethod::Bilateral:
            default:
                // Edge-aware: the detail the bilateral filter removes is texture, not strong edges, so the edges get
                // no halo.
                AddDetail(image, Bilateral(image, kBilateralRadius, 1.5, 0.08), amount);
                break;
            }
        }

        int32_t SharpenReach(SharpenMethod method)
        {
            switch (method)
            {
            case SharpenMethod::Unsharp: return GaussianRadius(kUnsharpSigma);
            case SharpenMethod::HighPass: return GaussianRadius(kHighPassSigma);
            case SharpenMethod::Deconvolution: return kDeconvIterations * GaussianRadius(kDeconvSigma);
            case SharpenMethod::Wavelet: return 1 + 2 + 4;
            default: return kBilateralRadius;
            }
        }

        // What Wavelet adds to a pixel, as a change of its lightness alone.
        void ToLightness(float* rgb, size_t pixels)
        {
            for (size_t i = 0; i < pixels * 3; i += 3) rgb[i] = rgb[i + 1] = rgb[i + 2] = 0.299f * rgb[i] + 0.587f * rgb[i + 1] + 0.114f * rgb[i + 2];
        }

        constexpr int kFineLevels = 5; // up to here the Wavelet color fix works on every pixel

        // The Wavelet color fix with a wider split (16x): image + low(bicubic - image). What is added is so smooth that it is
        // made of square cells of pixels, on which the split is the usual one. The cells lie on the whole picture's grid, so a
        // picture composed in parts has no seams.
        void AddLowOfDifference(FloatImage& image, FloatImage const& bicubic, int levels, ImagePlace const& place, bool lightness)
        {
            int32_t const by = 1 << (levels - kFineLevels), w = image.w, h = image.h;
            int32_t const cx = place.x / by, cy = place.y / by; // the first cell
            FloatImage low;
            low.w = (place.x + w - 1) / by - cx + 1;
            low.h = (place.y + h - 1) / by - cy + 1;
            low.px.assign(size_t(low.w) * low.h * 3, 0.0f);
            ParallelFor(low.h, [&](int32_t from, int32_t to) {
                for (int32_t j = from; j < to; ++j)
                {
                    int32_t const y0 = std::max(0, (cy + j) * by - place.y), y1 = std::min(h, (cy + j + 1) * by - place.y);
                    float* d = low.Row(j);
                    for (int32_t y = y0; y < y1; ++y)
                    {
                        float const* a = bicubic.Row(y);
                        float const* b = image.Row(y);
                        for (int32_t x = 0; x < w; ++x)
                        {
                            float* c = d + size_t((place.x + x) / by - cx) * 3;
                            for (int k = 0; k < 3; ++k) c[k] += a[x * 3 + k] - b[x * 3 + k];
                        }
                    }
                    for (int32_t i = 0; i < low.w; ++i)
                    {
                        int32_t const x0 = std::max(0, (cx + i) * by - place.x), x1 = std::min(w, (cx + i + 1) * by - place.x);
                        float const n = 1.0f / float((x1 - x0) * (y1 - y0));
                        for (int k = 0; k < 3; ++k) d[i * 3 + k] *= n;
                    }
                }
            });
            if (lightness) ToLightness(low.px.data(), size_t(low.w) * low.h);
            FloatImage tmp = SameSize(low);
            for (int i = 0; i < kFineLevels; ++i) Convolve(low, low, tmp, {0.5f, 0.25f}, 1 << i);
            // Between the cells' centres it goes on evenly.
            auto at = [by](int32_t position, int32_t first, int32_t count, int32_t& i0, int32_t& i1) {
                float const p = std::clamp((float(position % by) + 0.5f) / float(by) - 0.5f + float(position / by - first), 0.0f, float(count - 1));
                i0 = int32_t(p);
                i1 = std::min(i0 + 1, count - 1);
                return p - float(i0);
            };
            std::vector<int32_t> left(static_cast<size_t>(w)), right(static_cast<size_t>(w));
            std::vector<float> part(static_cast<size_t>(w));
            for (int32_t x = 0; x < w; ++x) part[size_t(x)] = at(place.x + x, cx, low.w, left[size_t(x)], right[size_t(x)]);
            ParallelFor(h, [&](int32_t y0, int32_t y1) {
                std::vector<float> row(size_t(low.w) * 3);
                for (int32_t y = y0; y < y1; ++y)
                {
                    int32_t j0 = 0, j1 = 0;
                    float const v = at(place.y + y, cy, low.h, j0, j1);
                    float const* a = low.Row(j0);
                    float const* b = low.Row(j1);
                    for (size_t i = 0; i < row.size(); ++i) row[i] = a[i] + (b[i] - a[i]) * v;
                    float* d = image.Row(y);
                    for (int32_t x = 0; x < w; ++x)
                        for (int k = 0; k < 3; ++k)
                        {
                            float const l = row[size_t(left[size_t(x)]) * 3 + k], r = row[size_t(right[size_t(x)]) * 3 + k];
                            d[x * 3 + k] += l + (r - l) * part[size_t(x)];
                        }
                }
            });
        }

        double Lanczos3(double x)
        {
            x = std::fabs(x);
            if (x < 1e-9) return 1.0;
            if (x >= 3.0) return 0.0;
            double const px = kPi * x;
            return 3.0 * std::sin(px) * std::sin(px / 3.0) / (px * px);
        }

        // Taps of a 1-D resampling from `region` (start, length) of `size` source pixels to `count` pixels.
        struct Taps
        {
            std::vector<int32_t> first;  // per destination pixel
            std::vector<int32_t> count;
            std::vector<float> weights;  // per destination pixel, `stride` entries
            int32_t stride = 0;
        };

        Taps MakeTaps(double start, double length, int32_t size, int32_t count)
        {
            Taps t;
            double const scale = length / count;
            double const widen = std::max(1.0, scale);
            double const support = 3.0 * widen;
            t.stride = int32_t(std::ceil(support)) * 2 + 2;
            t.first.resize(count);
            t.count.resize(count);
            t.weights.assign(size_t(count) * t.stride, 0.0f);
            for (int32_t i = 0; i < count; ++i)
            {
                double const centre = start + (i + 0.5) * scale;
                int32_t const lo = int32_t(std::floor(centre - support)), hi = int32_t(std::ceil(centre + support));
                double sum = 0;
                std::vector<double> w;
                for (int32_t s = lo; s <= hi && int32_t(w.size()) < t.stride; ++s)
                {
                    double const v = Lanczos3((s + 0.5 - centre) / widen);
                    w.push_back(v);
                    sum += v;
                }
                t.first[i] = lo;
                t.count[i] = int32_t(w.size());
                for (size_t k = 0; k < w.size(); ++k) t.weights[size_t(i) * t.stride + k] = float(sum != 0 ? w[k] / sum : 0);
                (void)size;
            }
            return t;
        }
    }

    PostOptions PostOptionsFrom(UpscaleOptions const& o)
    {
        PostOptions p;
        p.fidelity = o.fidelity;
        p.sharpen = o.resize.mode == ResizeMode::Auto ? 0.0 : o.sharpen; // Auto (training buckets): Sharpen is off
        p.sharpenMethod = o.sharpenMethod;
        p.colorFix = o.colorFix;
        return p;
    }

    void ParallelFor(int32_t n, std::function<void(int32_t, int32_t)> const& fn)
    {
        unsigned const threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        if (n < 64 || threads == 1)
        {
            fn(0, n);
            return;
        }
        int32_t const per = (n + int32_t(threads) - 1) / int32_t(threads);
        static Shares& all = *new Shares(std::max(1u, std::thread::hardware_concurrency())); // (it stays until the program has ended)
        all.Run(size_t((n + per - 1) / per), [&](size_t i) { fn(int32_t(i) * per, std::min(n, (int32_t(i) + 1) * per)); });
    }

    int32_t OperationsMargin(PostOptions const& post)
    {
        int32_t m = 0;
        if (post.colorFix == ColorFix::Wavelet)
            m += (1 << post.waveletLevels) - 1 + (post.waveletLevels > kFineLevels ? 2 << (post.waveletLevels - kFineLevels) : 0); // whole cells
        if (post.sharpen > 0) m += SharpenReach(post.sharpenMethod);
        return m;
    }

    void ColorStats::Shift(float (&scale)[3], float (&shift)[3]) const
    {
        for (int c = 0; c < 3; ++c)
        {
            double const s = sourceStd[c] > 1e-6 ? targetStd[c] / sourceStd[c] : 1.0;
            scale[c] = float(s);
            shift[c] = float(targetMean[c] - sourceMean[c] * s);
        }
    }

    static std::atomic<FinishCall> g_finish{nullptr};
    void FinishWith(FinishCall call) { g_finish = call; }
    FinishCall FinishNow() { return g_finish; }
    bool ColorsOnCard(ColorStep const& color) { return !color.tone.Active() && !color.lighter && (!color.Colors() || color.contrasted || color.restore); }

    // Color fix and Fidelity.
    static void BeforeColors(PostOptions const& post, FloatImage& image, FloatImage const& bicubic, bool haveBicubic, ImagePlace const& place);

    void ApplyOperations(PostOptions const& post, FloatImage& image, FloatImage const& bicubic, FloatImage* beforeColor, ImagePlace const& place)
    {
        if (post.IsIdentity() || image.w <= 0 || image.h <= 0)
        {
            if (beforeColor) *beforeColor = image;
            return;
        }
        bool const haveBicubic = bicubic.w == image.w && bicubic.h == image.h && !bicubic.px.empty();
        // On the graphics card where the pixels around one are looked at, and then all that lies next to it; the rest alone is as quick here.
        bool const blurs = post.colorFix == ColorFix::Wavelet && haveBicubic, onCard = !blurs || post.waveletLevels <= kFineLevels;
        bool const colors = post.color.Active(), sharpens = post.sharpen > 0, colorsToo = ColorsOnCard(post.color);
        FinishCall faster = g_finish;
        // All of it at once: the picture goes there and back once.
        if (faster && onCard && colorsToo && (blurs || sharpens || colors) && (haveBicubic || !post.NeedsBicubic()))
        {
            if (faster(post, kFinishBefore | kFinishColors | kFinishSharpen, image, bicubic, beforeColor, place)) return;
            faster = nullptr; // it would not do a part of it either
        }
        if (!(faster && blurs && onCard && faster(post, kFinishBefore, image, bicubic, nullptr, place))) BeforeColors(post, image, bicubic, haveBicubic, place);

        if (beforeColor) *beforeColor = image;
        if (faster && colorsToo && (colors || sharpens) && faster(post, kFinishColors | kFinishSharpen, image, bicubic, nullptr, place)) return;

        // Pixel by pixel (its reach is 0, so OperationsMargin is unchanged); the engine uses several threads.
        if (post.color.Active()) ApplyColorStep(post.color, image.px.data(), image.w, image.h, place);

        if (sharpens && !(faster && faster(post, kFinishSharpen, image, bicubic, nullptr, place))) Sharpen(image, post.sharpenMethod, float(post.sharpen));
        ApplyGrain(post.color, image.px.data(), image.w, image.h, place);
    }

    static void BeforeColors(PostOptions const& post, FloatImage& image, FloatImage const& bicubic, bool haveBicubic, ImagePlace const& place)
    {
        if (post.colorFix == ColorFix::Wavelet && haveBicubic && post.waveletLevels > kFineLevels) AddLowOfDifference(image, bicubic, post.waveletLevels, place, post.waveletLightness);
        else if (post.colorFix == ColorFix::Wavelet && haveBicubic)
        {
            // The model's detail over the original's low frequencies: high(model) + low(bicubic).
            FloatImage lowModel = image, lowRef = bicubic;
            if (post.waveletLightness)
            {
                ToLightness(lowModel.px.data(), size_t(image.w) * image.h);
                ToLightness(lowRef.px.data(), size_t(image.w) * image.h);
            }
            FloatImage tmp = SameSize(image); // one for all levels
            for (int i = 0; i < post.waveletLevels; ++i)
            {
                Convolve(lowModel, lowModel, tmp, {0.5f, 0.25f}, 1 << i);
                Convolve(lowRef, lowRef, tmp, {0.5f, 0.25f}, 1 << i);
            }
            ParallelFor(image.h, [&](int32_t y0, int32_t y1) {
                for (size_t k = size_t(y0) * image.w * 3, e = size_t(y1) * image.w * 3; k < e; ++k)
                    image.px[k] = image.px[k] - lowModel.px[k] + lowRef.px[k];
            });
        }
        else if (post.colorFix == ColorFix::AdaIN && post.stats.valid)
        {
            float scale[3], shift[3];
            post.stats.Shift(scale, shift);
            ParallelFor(image.h, [&](int32_t y0, int32_t y1) {
                for (int32_t y = y0; y < y1; ++y)
                {
                    float* r = image.Row(y);
                    for (int32_t x = 0; x < image.w; ++x)
                        for (int c = 0; c < 3; ++c) r[x * 3 + c] = r[x * 3 + c] * scale[c] + shift[c];
                }
            });
        }

        if (post.fidelity > 0 && haveBicubic)
        {
            float const f = float(std::clamp(post.fidelity, 0.0, 1.0));
            ParallelFor(image.h, [&](int32_t y0, int32_t y1) {
                for (size_t k = size_t(y0) * image.w * 3, e = size_t(y1) * image.w * 3; k < e; ++k)
                    image.px[k] = image.px[k] * (1.0f - f) + bicubic.px[k] * f;
            });
        }
    }

    void ApplyToneStep(ToneStep const& tone, float* rgb, int32_t width, int32_t height, ImagePlace const& place)
    {
        if (!tone.Active() || !rgb || width < 1 || height < 1) return;
        AdapterFields const& f = *tone.fields;
        srup_tone_apply_options to{};
        to.size = sizeof(to);
        to.highlights = float(tone.highlights);
        to.shadows = float(tone.shadows);
        to.tint = f.ownTint ? &f.tint : nullptr;
        to.x = place.x;
        to.y = place.y;
        to.full_width = place.fullWidth;
        to.full_height = place.fullHeight;
        to.color_from = f.info.numbers[4];
        to.color_to = f.info.numbers[5];
        tone.apply(f.planes.data(), f.width, f.height, &to, rgb, width, height);
    }

    std::wstring SkinStep::Key() const
    {
        return std::to_wstring(mapId) + L"," + std::to_wstring(correction.level) + L"," + std::to_wstring(correction.factor) + L"," + std::to_wstring(correction.hue);
    }

    static void ApplyColors(ColorStep const& color, float* rgb, int32_t width, int32_t height, ImagePlace const& place);

    void ApplyColorStep(ColorStep const& color, float* rgb, int32_t width, int32_t height, ImagePlace const& place)
    {
        if (!rgb || width < 1 || height < 1) return;
        ApplyToneStep(color.tone, rgb, width, height, place);
        if (color.lighter) color.lighter->Apply(rgb, width, height, place.x, place.y, place.fullWidth > 0 ? place.fullWidth : width, place.fullHeight > 0 ? place.fullHeight : height);
        if (color.Tones())
        {
            AdapterFields const& f = *color.tones;
            srup_paint_tones_options po{};
            po.size = sizeof(po);
            po.contrast = float(std::clamp(color.contrast, 0.0, 1.0));
            po.painted = color.drawn ? 1 : 0;
            po.x = place.x;
            po.y = place.y;
            po.full_width = place.fullWidth;
            po.full_height = place.fullHeight;
            color.toned(&f.info, f.planes.data(), f.width, f.height, &f.curve, &po, rgb, width, height);
        }
        if (color.Colors()) ApplyColors(color, rgb, width, height, place);
        if (!color.skin.Active()) return;
        size_t const n = size_t(width) * height;
        std::vector<float> weight(color.hints ? n : 0), before;
        if (color.hints && color.hints->Weights(place, width, height, weight.data())) before.assign(rgb, rgb + n * 3);
        color.skin.apply(color.skin.map.get(), &color.skin.correction, rgb, width, height, place.x, place.y, place.fullWidth, place.fullHeight);
        if (before.empty()) return;
        ParallelFor(height, [&](int32_t y0, int32_t y1) {
            for (size_t i = size_t(y0) * width; i < size_t(y1) * width; ++i)
                if (float const w = weight[i]; w > 0)
                    for (size_t c = 3 * i; c < 3 * i + 3; ++c) rgb[c] = w >= 1 ? before[c] : rgb[c] + (before[c] - rgb[c]) * w;
        });
    }

    void ApplyGrain(ColorStep const& color, float* rgb, int32_t width, int32_t height, ImagePlace const& place)
    {
        if (!color.Grain() || !rgb || width < 1 || height < 1) return;
        srup_grain_options go{};
        go.size = sizeof(go);
        go.amount = float(std::clamp(color.grainAmount, 0.0, 1.0));
        go.x = place.x;
        go.y = place.y;
        go.full_width = place.fullWidth;
        go.full_height = place.fullHeight;
        color.grained(color.grain->grain.data(), color.grain->grainWidth, color.grain->grainHeight, &go, rgb, width, height);
    }

    // Restore colors alone.
    static void ApplyColors(ColorStep const& color, float* rgb, int32_t width, int32_t height, ImagePlace const& place)
    {
        if (color.contrasted)
        {
            std::vector<float> kept(color.hints && color.strength != 1 ? size_t(width) * height : 0);
            if (!kept.empty() && !color.hints->Kept(place, width, height, kept.data())) kept.clear();
            color.contrasted(color.curve ? &color.curve->curve : nullptr, float(std::clamp(color.contrast, 0.0, 1.0)),
                             float(std::clamp(color.strength, 0.0, 1.0)), kept.empty() ? nullptr : kept.data(), rgb, width, height);
            return;
        }
        size_t const n = size_t(width) * height;
        if (color.restore)
        {
            AdapterFields const& f = *color.restored;
            srup_restore_apply_options ro{};
            ro.size = sizeof(ro);
            ro.weight = float(std::clamp(color.weight, 0.0, 1.0));
            ro.keep_tint = float(std::clamp(color.keepTint, 0.0, 1.0));
            ro.x = place.x;
            ro.y = place.y;
            ro.full_width = place.fullWidth;
            ro.full_height = place.fullHeight;
            color.restore(f.planes.data(), f.width, f.height, &f.curve, &ro, rgb, width, height);
            return;
        }
        if (!color.colorize)
        {
            srup_color_apply_options co{};
            co.size = sizeof(co);
            co.weight = float(std::clamp(color.weight, 0.0, 1.0));
            co.keep_tint = float(std::clamp(color.keepTint, 0.0, 1.0));
            color.apply(&color.transform, &co, rgb, n);
            return;
        }
        // Colorize: the predicted colours on the image's own lightness, then mixed with the original by the weight
        // and Keep tone (both scale the share of the new colours: a grey picture's tone is grey).
        float const share = float(std::clamp(color.weight, 0.0, 1.0) * (1.0 - std::clamp(color.keepTint, 0.0, 1.0)));
        if (share <= 0) return;
        if (color.grey)
            for (size_t i = 0; i < n * 3; i += 3) rgb[i] = rgb[i + 1] = rgb[i + 2] = (rgb[i] + rgb[i + 1] + rgb[i + 2]) / 3.0f;
        std::vector<float> original;
        if (share < 1) original.assign(rgb, rgb + n * 3);
        srup_colorize_apply_options co{};
        co.size = sizeof(co);
        co.strength = float(std::clamp(color.strength, 0.0, 1.0));
        co.curve = color.curve ? &color.curve->curve : nullptr;
        co.contrast = float(std::clamp(color.contrast, 0.0, 1.0));
        co.x = place.x;
        co.y = place.y;
        co.full_width = place.fullWidth;
        co.full_height = place.fullHeight;
        std::shared_lock<std::shared_mutex> reading;
        if (color.guard) reading = std::shared_lock(*color.guard);
        if (color.colorize(color.chroma->ab.data(), color.chroma->width, color.chroma->height, &co, rgb, width, height) != SRUP_OK)
        {
            if (!original.empty()) std::copy(original.begin(), original.end(), rgb);
            return;
        }
        if (original.empty()) return;
        ParallelFor(height, [&](int32_t y0, int32_t y1) {
            for (size_t k = size_t(y0) * width * 3, e = size_t(y1) * width * 3; k < e; ++k)
                rgb[k] = original[k] + (rgb[k] - original[k]) * share;
        });
    }

    void FillUncovered(FloatImage& image, std::vector<uint8_t> const& covered)
    {
        int32_t const w = image.w, h = image.h;
        std::vector<uint8_t> rowDone(size_t(h), 0);
        bool any = false;
        for (int32_t y = 0; y < h; ++y)
        {
            uint8_t const* cov = covered.data() + size_t(y) * w;
            int32_t last = -1;
            std::vector<int32_t> nearest(size_t(w), -1);
            for (int32_t x = 0; x < w; ++x)
            {
                if (cov[x]) last = x;
                nearest[x] = last;
            }
            if (last < 0) continue;
            rowDone[y] = 1;
            any = true;
            int32_t next = -1;
            float* r = image.Row(y);
            for (int32_t x = w - 1; x >= 0; --x)
            {
                if (cov[x])
                {
                    next = x;
                    continue;
                }
                int32_t const left = nearest[x];
                int32_t const from = left < 0 ? next : next < 0 ? left : (x - left <= next - x ? left : next);
                r[x * 3] = r[from * 3];
                r[x * 3 + 1] = r[from * 3 + 1];
                r[x * 3 + 2] = r[from * 3 + 2];
            }
        }
        if (!any) return;
        // Rows with nothing covered: the nearest row that has something.
        int32_t last = -1;
        std::vector<int32_t> above(size_t(h), -1);
        for (int32_t y = 0; y < h; ++y)
        {
            if (rowDone[y]) last = y;
            above[y] = last;
        }
        int32_t next = -1;
        for (int32_t y = h - 1; y >= 0; --y)
        {
            if (rowDone[y])
            {
                next = y;
                continue;
            }
            int32_t const up = above[y];
            int32_t const from = up < 0 ? next : next < 0 ? up : (y - up <= next - y ? up : next);
            std::copy(image.Row(from), image.Row(from) + size_t(w) * 3, image.Row(y));
        }
    }

    // row(y, values): each finished row, dw * 3 values of the source's range, from several threads. T: of 8 or 16 bits.
    template <class T, class Row>
    static void Resize(T const* src, int32_t sw, int32_t sh, SourceRect region, int32_t dw, int32_t dh, Row const& row)
    {
        if (dw <= 0 || dh <= 0 || sw <= 0 || sh <= 0) return;
        Taps const tx = MakeTaps(region.x, region.w, sw, dw);
        Taps const ty = MakeTaps(region.y, region.h, sh, dh);
        // The source rows the vertical pass reads.
        int32_t rowLo = sh, rowHi = -1;
        for (int32_t i = 0; i < dh; ++i)
        {
            rowLo = std::min(rowLo, std::clamp(ty.first[i], 0, sh - 1));
            rowHi = std::max(rowHi, std::clamp(ty.first[i] + ty.count[i] - 1, 0, sh - 1));
        }
        int32_t const rows = rowHi - rowLo + 1;
        std::vector<float> mid(size_t(rows) * dw * 3);
        ParallelFor(rows, [&](int32_t a, int32_t b) {
            for (int32_t r = a; r < b; ++r)
            {
                T const* s = src + size_t(rowLo + r) * sw * 3;
                float* d = mid.data() + size_t(r) * dw * 3;
                for (int32_t x = 0; x < dw; ++x)
                {
                    float acc[3] = {0, 0, 0};
                    float const* wt = tx.weights.data() + size_t(x) * tx.stride;
                    for (int32_t k = 0; k < tx.count[x]; ++k)
                    {
                        T const* p = s + size_t(std::clamp(tx.first[x] + k, 0, sw - 1)) * 3;
                        acc[0] += wt[k] * p[0];
                        acc[1] += wt[k] * p[1];
                        acc[2] += wt[k] * p[2];
                    }
                    d[x * 3] = acc[0];
                    d[x * 3 + 1] = acc[1];
                    d[x * 3 + 2] = acc[2];
                }
            }
        });
        ParallelFor(dh, [&](int32_t a, int32_t b) {
            std::vector<float> acc(size_t(dw) * 3);
            for (int32_t y = a; y < b; ++y)
            {
                std::fill(acc.begin(), acc.end(), 0.0f);
                float const* wt = ty.weights.data() + size_t(y) * ty.stride;
                for (int32_t k = 0; k < ty.count[y]; ++k)
                {
                    float const* m = mid.data() + size_t(std::clamp(ty.first[y] + k, 0, sh - 1) - rowLo) * dw * 3;
                    for (size_t i = 0; i < acc.size(); ++i) acc[i] += wt[k] * m[i];
                }
                row(y, acc.data());
            }
        });
    }

    std::vector<uint8_t> ResizeRgb8(uint8_t const* src, int32_t sw, int32_t sh, SourceRect region, int32_t dw, int32_t dh)
    {
        std::vector<uint8_t> out(size_t(dw) * dh * 3);
        Resize(src, sw, sh, region, dw, dh, [&](int32_t y, float const* values) {
            uint8_t* d = out.data() + size_t(y) * dw * 3;
            for (size_t i = 0; i < size_t(dw) * 3; ++i) d[i] = static_cast<uint8_t>(std::clamp(std::lround(values[i]), 0l, 255l));
        });
        return out;
    }

    template <class T>
    static FloatImage ResizeToFloat(T const* src, int32_t sw, int32_t sh, SourceRect region, int32_t dw, int32_t dh)
    {
        constexpr float white = std::numeric_limits<T>::max();
        FloatImage out;
        out.w = dw;
        out.h = dh;
        out.px.resize(size_t(dw) * dh * 3);
        Resize(src, sw, sh, region, dw, dh, [&](int32_t y, float const* values) {
            float* d = out.Row(y);
            for (size_t i = 0; i < size_t(dw) * 3; ++i) d[i] = values[i] / white;
        });
        return out;
    }

    FloatImage ResizeRgbF(uint8_t const* src, int32_t sw, int32_t sh, SourceRect region, int32_t dw, int32_t dh)
    {
        return ResizeToFloat(src, sw, sh, region, dw, dh);
    }
    FloatImage ResizeRgbF(uint16_t const* src, int32_t sw, int32_t sh, SourceRect region, int32_t dw, int32_t dh)
    {
        return ResizeToFloat(src, sw, sh, region, dw, dh);
    }
}
