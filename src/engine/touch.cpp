#include "touch.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>
#include <utility>

#include "cielab.h"
#include "parallel.h"
#include "touch_chroma.h"

namespace srup {

namespace {

int threads() { return static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u)); }

float lightness(float y) { return 116.0f * lab_f(y) - 16.0f; }
float light_of(float l) { return lab_finv((l + 16.0f) / 116.0f); }

// 0 up to x = 0, 1 from x = width on, smooth between.
float fade(float x, float width) {
    const float u = std::clamp(x / width, 0.0f, 1.0f);
    return u * u * (3.0f - 2.0f * u);
}

// The histogram of L*: bins of 1/16 from -56 to 200.
constexpr int kBins = 4096;
constexpr float kFirst = -56.0f, kLast = 200.0f, kPerUnit = 16.0f;

// The L* below which `share` of the pixels lie; straight within a bin.
float quantile(const std::vector<int64_t>& bins, int64_t total, double share) {
    const double want = share * static_cast<double>(total);
    double below = 0;
    for (int i = 0; i < kBins; ++i) {
        const double n = static_cast<double>(bins[i]);
        if (n > 0 && below + n >= want) return static_cast<float>(kFirst + (i + (want - below) / n) / kPerUnit);
        below += n;
    }
    return kLast;
}

// ---- the surroundings: a guided filter of the reduced plane with itself ----

// One plane of doubles, not set to anything: it is filled by several threads at once, each its own part.
struct Plane {
    std::unique_ptr<double[]> v;
    explicit Plane(size_t n) : v(std::make_unique_for_overwrite<double[]>(n)) {}
    double* row(int y, int w) const { return v.get() + static_cast<size_t>(y) * w; }
};

// The part of n that is thread k's of nt.
std::pair<int, int> share(int n, int k, int nt) {
    return {static_cast<int>(static_cast<int64_t>(n) * k / nt), static_cast<int>(static_cast<int64_t>(n) * (k + 1) / nt)};
}

// Mean over (2 r + 1)^2 cells, in place; at the edges only those that exist count. Called by every thread of a team; false: it has failed.
template <typename Sync>
bool box(const Plane& p, const Plane& mid, int w, int h, int r, int k, int nt, Sync&& sync) {
    if (!sync()) return false;
    const auto [y0, y1] = share(h, k, nt);
    for (int y = y0; y < y1; ++y) {
        const double* s = p.row(y, w);
        double* d = mid.row(y, w);
        double sum = 0;
        for (int x = 0; x < std::min(r, w); ++x) sum += s[x];
        for (int x = 0; x < w; ++x) {
            if (x + r < w) sum += s[x + r];
            if (x - r - 1 >= 0) sum -= s[x - r - 1];
            d[x] = sum / (std::min(w - 1, x + r) - std::max(0, x - r) + 1);
        }
    }
    if (!sync()) return false;
    constexpr int kStrip = 64;
    const auto [i0, i1] = share((w + kStrip - 1) / kStrip, k, nt);
    for (int i = i0; i < i1; ++i) {
        const int x0 = i * kStrip, n = std::min(kStrip, w - x0);
        const auto row = [&](int y) { return mid.row(y, w) + x0; };
        double sum[kStrip] = {};
        for (int y = 0; y < std::min(r, h); ++y)
            for (int x = 0; x < n; ++x) sum[x] += row(y)[x];
        for (int y = 0; y < h; ++y) {
            if (y + r < h)
                for (int x = 0; x < n; ++x) sum[x] += row(y + r)[x];
            if (y - r - 1 >= 0)
                for (int x = 0; x < n; ++x) sum[x] -= row(y - r - 1)[x];
            const double count = std::min(h - 1, y + r) - std::max(0, y - r) + 1;
            double* d = p.row(y, w) + x0;
            for (int x = 0; x < n; ++x) d[x] = sum[x] / count;
        }
    }
    return true;
}

// The two cells between which a pixel lies, centers aligned; beyond the outer centers the outer cell alone.
struct Between {
    int i0 = 0, i1 = 0;
    float f = 0;
    Between(int i, int full, int measured, int cell, int cells) {
        const double at = (i + 0.5) * measured / full / cell - 0.5;
        const double c = std::clamp(at, 0.0, static_cast<double>(cells - 1));
        i0 = static_cast<int>(c);
        i1 = std::min(i0 + 1, cells - 1);
        f = static_cast<float>(c - i0);
    }
};

}  // namespace

TouchMeasure touch_measure(const float* rgb, int width, int height) {
    TouchMeasure m;
    m.width = width, m.height = height;
    m.cell = std::max(1, (std::max(width, height) + 1023) / 1024);
    m.w = (width + m.cell - 1) / m.cell, m.h = (height + m.cell - 1) / m.cell;
    m.light.resize(static_cast<size_t>(m.w) * m.h);
    // 3 % on each side, which may be a frame, do not count for the darkest and lightest
    const int bx = static_cast<int>(static_cast<int64_t>(width) * 3 / 100), by = static_cast<int>(static_cast<int64_t>(height) * 3 / 100);
    const int nt = std::min(threads(), m.h);
    std::vector<std::vector<int64_t>> counts(nt);
    parallel_strided(nt, nt, [&](int k) {
        std::vector<int64_t> bins(kBins);
        std::vector<double> sums(m.w);
        for (int j = k; j < m.h; j += nt) {
            std::fill(sums.begin(), sums.end(), 0.0);
            const int y0 = j * m.cell, y1 = std::min(height, y0 + m.cell);
            for (int y = y0; y < y1; ++y) {
                const float* p = rgb + static_cast<size_t>(y) * width * 3;
                const bool in = y >= by && y < height - by;
                for (int x = 0; x < width; ++x, p += 3) {
                    const float l = lightness(0.212671f * srgb_lin(p[0]) + 0.715160f * srgb_lin(p[1]) + 0.072169f * srgb_lin(p[2]));
                    const float held = l > kFirst ? std::min(l, kLast) : kFirst;  // (also of a value that is no number)
                    sums[x / m.cell] += held;
                    if (in && x >= bx && x < width - bx) ++bins[std::min(static_cast<int>((held - kFirst) * kPerUnit), kBins - 1)];
                }
            }
            for (int i = 0; i < m.w; ++i)
                m.light[static_cast<size_t>(j) * m.w + i] =
                    static_cast<float>(sums[i] / (static_cast<double>(y1 - y0) * (std::min(width, (i + 1) * m.cell) - i * m.cell)));
        }
        counts[k] = std::move(bins);
    });
    for (int k = 1; k < nt; ++k)
        for (int i = 0; i < kBins; ++i) counts[0][i] += counts[k][i];
    const int64_t total = static_cast<int64_t>(width - 2 * bx) * (height - 2 * by);
    m.lo = quantile(counts[0], total, 0.005);
    m.hi = quantile(counts[0], total, 0.995);
    m.mid = quantile(counts[0], total, 0.5);
    return m;
}

TouchMeasure touch_rough(const TouchMeasure& m) {
    constexpr int kBy = 4;
    TouchMeasure r;
    r.width = m.width, r.height = m.height, r.lo = m.lo, r.hi = m.hi, r.mid = m.mid;
    r.cell = m.cell * kBy, r.w = (m.w + kBy - 1) / kBy, r.h = (m.h + kBy - 1) / kBy;
    r.light.resize(static_cast<size_t>(r.w) * r.h);
    for (int y = 0; y < r.h; ++y)
        for (int x = 0; x < r.w; ++x) {
            const int x1 = std::min(m.w, (x + 1) * kBy), y1 = std::min(m.h, (y + 1) * kBy);
            float sum = 0;
            for (int j = y * kBy; j < y1; ++j)
                for (int i = x * kBy; i < x1; ++i) sum += m.light[static_cast<size_t>(j) * m.w + i];
            r.light[static_cast<size_t>(y) * r.w + x] = sum / static_cast<float>((x1 - x * kBy) * (y1 - y * kBy));
        }
    return r;
}

TouchCurve::TouchCurve(const TouchMeasure& m, const TouchTones& t) {
    // Auto levels: the ends go a part of the way to 5 and 98, for old prints never had a black of 2, and neither half is stretched more than 3
    // times: a very flat photo is mostly grain. The middle tone does not get darker, unless it lies in the darkest quarter between the ends; where
    // the ends alone would make it lighter it goes half of that way. A picture with full tones stays, and so does one of a single tone.
    if (t.auto_levels && m.hi - m.lo >= 1.0f && (m.lo > 5.0f || m.hi < 98.0f)) {
        const float lo = m.lo, hi = m.hi, quarter = 0.25f * (hi - lo), mid = std::clamp(m.mid, lo + quarter, hi - quarter);
        const float to_lo = std::max(lo - 0.6f * std::max(0.0f, lo - 5.0f), mid - 3.0f * (mid - lo));
        const float to_hi = std::min(hi + 0.7f * std::max(0.0f, 98.0f - hi), mid + 3.0f * (hi - mid));
        const float to_mid = mid + 0.5f * std::max(0.0f, to_lo + (mid - lo) * (to_hi - to_lo) / (hi - lo) - mid);
        // The slopes of the two halves; at the middle their harmonic mean, at the ends what keeps each half without a bend back.
        const float dark = (to_mid - to_lo) / (mid - lo), light = (to_hi - to_mid) / (hi - mid), both = 2 * dark * light / (dark + light);
        lo_ = lo, mid_ = mid, hi_ = hi, to_lo_ = to_lo, to_mid_ = to_mid, to_hi_ = to_hi, at_mid_ = both;
        at_lo_ = std::clamp(0.5f * (3 * dark - both), 0.0f, 3 * dark);
        at_hi_ = std::clamp(0.5f * (3 * light - both), 0.0f, 3 * light);
        levels_ = true;
    }
    power_ = std::exp2(-t.brightness / 100.0f);
    contrast_ = t.contrast / 100.0f;
    same_ = !levels_ && power_ == 1.0f && contrast_ == 0.0f;
}

// Rising everywhere. Black and white stay, so nothing is newly cut off, and beyond them it goes on one to one.
float TouchCurve::levels(float l) const {
    if (l < lo_) return lo_ <= 0.0f || l <= 0.0f ? l + (lo_ <= 0.0f ? to_lo_ - lo_ : 0.0f) : l * (to_lo_ / lo_);
    if (l > hi_) return hi_ >= 100.0f || l >= 100.0f ? l + (hi_ >= 100.0f ? to_hi_ - hi_ : 0.0f) : 100.0f - (100.0f - l) * ((100.0f - to_hi_) / (100.0f - hi_));
    const bool dark = l <= mid_;
    const float a = dark ? lo_ : mid_, w = dark ? mid_ - lo_ : hi_ - mid_, u = (l - a) / w, v = 1 - u;
    return (1 + 2 * u) * v * v * (dark ? to_lo_ : to_mid_) + u * v * v * w * (dark ? at_lo_ : at_mid_) +
           u * u * (3 - 2 * u) * (dark ? to_mid_ : to_hi_) - u * u * v * w * (dark ? at_mid_ : at_hi_);
}

float TouchCurve::operator()(float l) const {
    if (same_) return l;
    if (levels_) l = levels(l);
    if (power_ != 1.0f && l > 0.0f) {
        const float x = l / 100.0f;
        l = 100.0f * (x <= 1.0f ? std::pow(x, power_) : 1.0f + power_ * (x - 1.0f));
    }
    if (contrast_ > 0.0f) {
        const float k = 2.0f * contrast_, u = (l - 50.0f) / 50.0f, v = std::fabs(u);
        l = 50.0f + 50.0f * std::copysign(v <= 1.0f ? v * (1.0f + k) / (1.0f + k * v) : 1.0f + (v - 1.0f) / (1.0f + k), u);
    } else if (contrast_ < 0.0f) {  // takes back what the same amount above 0 does
        const float k = -2.0f * contrast_, u = (l - 50.0f) / 50.0f, v = std::fabs(u);
        l = 50.0f + 50.0f * std::copysign(v <= 1.0f ? v / (1.0f + k - k * v) : 1.0f + (v - 1.0f) * (1.0f + k), u);
    }
    return l;
}

int touch_reach(const TouchMeasure& m) { return std::max(1, static_cast<int>(std::lround(0.01 * std::max(m.w, m.h)))); }

TouchSurroundings touch_surroundings(const TouchMeasure& m, const TouchCurve& curve) {
    constexpr double kEdge = 20;  // variance of L*: clearly less is smoothed, clearly more is an edge
    const int w = m.w, h = m.h, r = touch_reach(m);
    const size_t n = m.light.size();
    TouchSurroundings s{std::vector<float>(n), std::vector<float>(n)};
    // A viewer asks for them at each move of a slider: one team for all the passes, for starting threads would take as long as they do.
    const Plane q(n), qq(n), mid(n);
    const int nt = std::min({threads(), 8, h, 1 + static_cast<int>(n / 16384)});  // (a small plane is done before the last thread has begun)
    parallel_team(nt, [&](int k, auto& sync) {
        const auto [y0, y1] = share(h, k, nt);
        const size_t from = static_cast<size_t>(y0) * w, to = static_cast<size_t>(y1) * w;
        double *const a = q.v.get(), *const b = qq.v.get();
        for (size_t i = from; i < to; ++i) a[i] = curve(m.light[i]), b[i] = a[i] * a[i];
        if (!box(q, mid, w, h, r, k, nt, sync) || !box(qq, mid, w, h, r, k, nt, sync) || !sync()) return;
        for (size_t i = from; i < to; ++i) {
            const double mean = a[i], variance = std::max(0.0, b[i] - mean * mean);
            a[i] = variance / (variance + kEdge);
            b[i] = mean - a[i] * mean;
        }
        if (!box(q, mid, w, h, r, k, nt, sync) || !box(qq, mid, w, h, r, k, nt, sync) || !sync()) return;
        for (size_t i = from; i < to; ++i) s.a[i] = static_cast<float>(a[i]), s.b[i] = static_cast<float>(b[i]);
    });
    return s;
}

void touch_tones_apply(const TouchMeasure& m, const TouchTones& t, const TouchSurroundings* s, float* rgb, const TouchRect& r) {
    // Highlights with 1.5 stops would make a light area darker than one that was darker before it; with 1.3 every tone keeps its rank.
    constexpr float kHighlights = 1.3f, kShadows = 1.5f;
    const TouchCurve curve(m, t);
    if (!t.local()) s = nullptr;
    if ((curve.same() && !s) || r.w <= 0 || r.h <= 0) return;
    const float high = kHighlights * t.highlights / 100.0f, low = kShadows * t.shadows / 100.0f;
    std::vector<Between> across;
    if (s) {
        across.reserve(r.w);
        for (int x = 0; x < r.w; ++x) across.emplace_back(r.x + x, r.full_w, m.width, m.cell, m.w);
    }
    parallel_strided(r.h, threads(), [&](int y) {
        std::vector<float> line;  // the two planes in this row, beside each other
        if (s) {
            line.resize(static_cast<size_t>(m.w) * 2);
            const Between v(r.y + y, r.full_h, m.height, m.cell, m.h);
            const size_t up = static_cast<size_t>(v.i0) * m.w, down = static_cast<size_t>(v.i1) * m.w;
            for (int i = 0; i < m.w; ++i) {
                line[2 * static_cast<size_t>(i)] = s->a[up + i] + v.f * (s->a[down + i] - s->a[up + i]);
                line[2 * static_cast<size_t>(i) + 1] = s->b[up + i] + v.f * (s->b[down + i] - s->b[up + i]);
            }
        }
        float* p = rgb + static_cast<size_t>(y) * r.w * 3;
        for (int x = 0; x < r.w; ++x, p += 3) {
            const float lin[3] = {srgb_lin(p[0]), srgb_lin(p[1]), srgb_lin(p[2])};
            const float light = 0.212671f * lin[0] + 0.715160f * lin[1] + 0.072169f * lin[2];
            const float l = lightness(light), l2 = curve(l);
            float stops = 0.0f;
            if (s) {
                const Between& at = across[x];
                const float *f = &line[2 * static_cast<size_t>(at.i0)], *g = &line[2 * static_cast<size_t>(at.i1)];
                const float around = std::clamp((f[0] + at.f * (g[0] - f[0])) * l2 + f[1] + at.f * (g[1] - f[1]), 0.0f, 100.0f);
                stops = high * fade(around - 50.0f, 40.0f) + low * fade(60.0f - around, 50.0f);
            }
            if (l2 == l && stops == 0.0f) continue;
            float light2 = l2 == l ? light : light_of(l2);
            if (stops != 0.0f) light2 *= std::exp2(stops);
            if (p[0] == p[1] && p[1] == p[2]) {  // neutral to the last bit
                p[0] = p[1] = p[2] = lin_srgb(light2);
                continue;
            }
            // Colors follow the light, but in nearly black pixels at most 8 times: what those have of them is noise and compression, and
            // Auto levels, Brightness and Shadows together would show it as red, green and blue blotches. The limit grows with the strongest
            // channel, from byte 14 on and up to 32: underexposed photos would come up pale, and dark red folds gray. At black and below there
            // is no ratio.
            constexpr float kFloor = 0.0005f, kMost = 8.0f, kDark = 0.0044f;
            const float most = kMost * std::clamp(std::max({lin[0], lin[1], lin[2]}) / kDark, 1.0f, 4.0f);
            const float ratio = std::min((std::max(light2, 0.0f) + kFloor) / (std::max(light, 0.0f) + kFloor), most);
            for (int c = 0; c < 3; ++c) p[c] = lin_srgb(light2 + (lin[c] - light) * ratio);
        }
    });
}

const TouchGamut& TouchGamut::get() {
    static const TouchGamut one;
    return one;
}

TouchGamut::TouchGamut() : most_(static_cast<size_t>(kLights) * (kHues + 1)) {
    std::vector<float> a(kHues), b(kHues), apart(kHues);  // each hue, and how many degrees it lies from the one before
    for (int i = 0; i < kHues; ++i) {
        const float t = 4.0f * i / kHues, u = t < 1.0f ? t : t < 3.0f ? 2.0f - t : t - 4.0f;  // as turn() has it
        const float side = (t < 1.0f || t > 3.0f ? 1.0f : -1.0f) * (1.0f - std::fabs(u)), length = std::hypot(side, u);
        a[i] = side / length, b[i] = u / length;
    }
    for (int i = 0; i < kHues; ++i) {
        const int k = (i + kHues - 1) % kHues;
        apart[i] = std::acos(std::min(1.0f, a[i] * a[k] + b[i] * b[k])) * 57.29578f;
    }
    const auto row = [&](int j) { return &most_[static_cast<size_t>(j) * (kHues + 1)]; };
    parallel_strided(kLights, threads(), [&](int j) {
        const float fy = (100.0f * j / (kLights - 1) + 16.0f) / 116.0f;
        for (int i = 0; i < kHues; ++i) {
            const auto inside = [&](float c) {
                float rgb[3];
                srgb_from_lab_open(fy, c * a[i], c * b[i], rgb);
                return std::min({rgb[0], rgb[1], rgb[2]}) >= 0.0f && std::max({rgb[0], rgb[1], rgb[2]}) <= 1.0f;
            };
            float in = 0.0f, out = 2.0f;  // where it goes out first: a light yellow comes in again beyond that
            while (inside(out)) in = out, out += 2.0f;
            for (int k = 0; k < 12; ++k) (inside(0.5f * (in + out)) ? in : out) = 0.5f * (in + out);
            row(j)[i] = in;
        }
    });
    // no steeper than the limits: each at most its neighbor's and the step to it
    constexpr float kHue = 6.0f, kLight = 12.0f * 100.0f / (kLights - 1);
    for (int again = 0; again < 2; ++again) {
        for (int j = 0; j < kLights; ++j) {
            float* p = row(j);
            for (int i = 1; i < 2 * kHues; ++i) p[i % kHues] = std::min(p[i % kHues], p[(i - 1) % kHues] + kHue * apart[i % kHues]);
            for (int i = 2 * kHues - 1; i > 0; --i) p[(i - 1) % kHues] = std::min(p[(i - 1) % kHues], p[i % kHues] + kHue * apart[i % kHues]);
        }
        for (int j = 1; j < kLights; ++j)
            for (int i = 0; i < kHues; ++i) row(j)[i] = std::min(row(j)[i], row(j - 1)[i] + kLight);
        for (int j = kLights - 1; j > 0; --j)
            for (int i = 0; i < kHues; ++i) row(j - 1)[i] = std::min(row(j - 1)[i], row(j)[i] + kLight);
    }
    for (int j = 0; j < kLights; ++j) row(j)[kHues] = row(j)[0];
}

void touch_colors_apply(const TouchColors& c, float* rgb, int w, int h) {
    const bool warm = c.warmth != 0.0f || c.tint != 0.0f, scaled = c.saturation != 0.0f || c.vibrance != 0.0f;
    if ((!warm && !scaled && !c.color && !c.light) || w <= 0 || h <= 0) return;
    const TouchChroma sliders(c.saturation, c.vibrance);
    const TouchGamut* const gamut = scaled ? &TouchGamut::get() : nullptr;
    // What a* and b* are multiplied by. A gray stays one: the matrices give it up to 0.005 of a color, which is not to grow.
    const auto scale = [&](float fy, float a, float b) {
        const float chroma = std::sqrt(a * a + b * b), l = 116.0f * fy - 16.0f;
        if (!(chroma >= 0.01f)) return std::min(sliders.gain, 1.0f);
        const float asked = touch_chroma(sliders, chroma, touch_skin(a / chroma, b / chroma), l, gamut->most(l, a, b));
        return asked == chroma ? 1.0f : asked / chroma;
    };
    const float to_a = (3.0f * c.warmth + 20.0f * c.tint) / 100.0f, to_b = 20.0f * c.warmth / 100.0f;
    const size_t stride = c.stride ? c.stride : w, layer = c.layer_stride ? c.layer_stride : w;
    parallel_strided(h, static_cast<int64_t>(w) * h <= 65536 ? 1 : threads(), [&](int y) {
        float* p = rgb + y * stride * 3;
        const float *color = c.color ? c.color + y * layer * 3 : nullptr, *light = c.light ? c.light + y * layer : nullptr;
        for (int x = 0; x < w; ++x, p += 3) {
            const float weight = color ? color[3 * static_cast<size_t>(x) + 2] : 0.0f, stops = light ? light[x] : 0.0f;
            if (!warm && !scaled && weight == 0.0f && stops == 0.0f) continue;
            float fy, a, b;
            lab_from_srgb(p[0], p[1], p[2], fy, a, b);
            const float times = scaled ? scale(fy, a, b) : 1.0f;
            if (times == 1.0f && !warm && weight == 0.0f && stops == 0.0f) continue;
            if (times != 1.0f) a *= times, b *= times;
            if (warm) {
                const float l = 116.0f * fy - 16.0f, share = fade(l, 20.0f) * fade(100.0f - l, 20.0f);
                if (share == 0.0f && times == 1.0f && weight == 0.0f && stops == 0.0f) continue;
                a += share * to_a, b += share * to_b;
            }
            if (stops != 0.0f) fy = lab_f(lab_finv(fy) * std::exp2(stops));
            if (weight != 0.0f) {
                a = (1.0f - weight) * a + color[3 * static_cast<size_t>(x)];
                b = (1.0f - weight) * b + color[3 * static_cast<size_t>(x) + 1];
            }
            // neutral to the last bit; the matrices alone leave a* and b* up to 0.005
            if (std::fabs(a) < 0.01f && std::fabs(b) < 0.01f) p[0] = p[1] = p[2] = lin_srgb(lab_finv(fy));
            else srgb_from_lab_open(fy, a, b, p);
        }
    });
}

}  // namespace srup
