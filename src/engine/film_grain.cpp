#include "film_grain.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <thread>

#include "cielab.h"
#include "color_hold.h"
#include "cut_pixel.h"
#include "parallel.h"

namespace srup {

namespace {

using hold::Plane;
using hold::rows;

float light(const float* p) {
    float fy, a, b;
    lab_from_srgb(std::clamp(p[0], 0.0f, 1.0f), std::clamp(p[1], 0.0f, 1.0f), std::clamp(p[2], 0.0f, 1.0f), fy, a, b);
    return 116.0f * fy - 16.0f;
}

template <typename F>
void each(const Plane& p, F&& fn) {
    rows(p.h, [&](int y) {
        const size_t a = static_cast<size_t>(y) * p.w;
        for (size_t i = a; i < a + p.w; ++i) fn(i);
    });
}

// What is finer than a Gaussian of `sigma` pixels.
Plane finer(const Plane& in, double sigma) {
    Plane out = in;
    hold::blur_cells(out, sigma, 1);
    each(out, [&](size_t i) { out.v[i] = in.v[i] - out.v[i]; });
    return out;
}

// How strong the grain is at each lightness: from flat places, as the median tells it, straight between the points.
constexpr int kLights = 9;
using Strength = std::array<float, kLights>;
float at(const Strength& s, float l) {
    const float x = std::clamp(l / 100.0f, 0.0f, 1.0f) * (kLights - 1);
    const int i = std::min(kLights - 2, static_cast<int>(x));
    return s[i] + (x - i) * (s[i + 1] - s[i]);
}
Strength strength(const Plane& fine, const Plane& l, const Plane& busy) {
    constexpr size_t kLeast = 2000, kSeen = 1 << 20;
    constexpr float kFlat = 0.45f, kNear = 9.0f;  // the part of the picture that counts as flat; L* on either side of a point
    const size_t step = std::max<size_t>(1, l.v.size() / kSeen) | 1;
    std::vector<float> e;
    for (size_t i = 0; i < l.v.size(); i += step) e.push_back(busy.v[i]);
    const auto cut = e.begin() + static_cast<size_t>(kFlat * (e.size() - 1));
    std::nth_element(e.begin(), cut, e.end());
    const float flat = *cut;
    Strength s{};
    std::array<bool, kLights> known{};
    for (int k = 0; k < kLights; ++k) {
        const float c = 100.0f * k / (kLights - 1);
        std::vector<float> v;
        for (size_t i = 0; i < l.v.size(); i += step)
            if (busy.v[i] <= flat && std::abs(l.v[i] - c) < kNear) v.push_back(std::abs(fine.v[i]));
        if (v.size() * step < kLeast || v.empty()) continue;
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        s[k] = 1.4826f * v[v.size() / 2], known[k] = true;
    }
    for (int k = 0; k < kLights; ++k) {
        if (known[k]) continue;
        int a = k, b = k;
        while (a >= 0 && !known[a]) --a;
        while (b < kLights && !known[b]) ++b;
        s[k] = a < 0 && b == kLights ? 0.0f : a < 0 ? s[b] : b == kLights ? s[a] : s[a] + (s[b] - s[a]) * float(k - a) / float(b - a);
    }
    return s;
}

// One axis of the enlargement (bicubic, A = -0.5) or, for a picture smaller than the photo, of its reduction.
struct Taps {
    int first = 0;
    std::vector<float> k;
};
std::vector<Taps> taps(int from, int to, int first, int n) {
    const double step = double(from) / to, wide = std::max(1.0, step);
    std::vector<Taps> out(n);
    for (int i = 0; i < n; ++i) {
        const double c = (first + i + 0.5) * step - 0.5;
        const int a = static_cast<int>(std::ceil(c - 2 * wide)), b = static_cast<int>(std::floor(c + 2 * wide));
        const int lo = std::clamp(a, 0, from - 1), hi = std::clamp(b, 0, from - 1);
        out[i].first = lo;
        out[i].k.assign(hi - lo + 1, 0.0f);
        double sum = 0;
        std::vector<double> w(hi - lo + 1);
        for (int x = a; x <= b; ++x) {
            const double t = std::abs(x - c) / wide;
            const double v = t < 1 ? (1.5 * t - 2.5) * t * t + 1 : t < 2 ? ((-0.5 * t + 2.5) * t - 4) * t + 2 : 0;
            w[std::clamp(x, 0, from - 1) - lo] += v, sum += v;
        }
        for (size_t x = 0; x < w.size(); ++x) out[i].k[x] = static_cast<float>(w[x] / sum);
    }
    return out;
}

// The whole plane at another size.
Plane sized(const Plane& in, int w, int h) {
    if (in.w == w && in.h == h) return in;
    const std::vector<Taps> tx = taps(in.w, w, 0, w), ty = taps(in.h, h, 0, h);
    Plane mid(w, in.h), out(w, h);
    rows(in.h, [&](int y) {
        const float* p = in.v.data() + static_cast<size_t>(y) * in.w;
        for (int x = 0; x < w; ++x)
            for (size_t u = 0; u < tx[x].k.size(); ++u) mid.row(y)[x] += tx[x].k[u] * p[tx[x].first + u];
    });
    rows(h, [&](int y) {
        for (size_t v = 0; v < ty[y].k.size(); ++v) {
            const float* p = mid.v.data() + (static_cast<size_t>(ty[y].first) + v) * w;
            for (int x = 0; x < w; ++x) out.row(y)[x] += ty[y].k[v] * p[x];
        }
    });
    return out;
}

}  // namespace

void film_grain(const float* photo, int w, int h, const float* drawn, int dw, int dh, int8_t* grain) {
    constexpr float kLoud = 4.5f, kMost = 3.2f, kLeast = 0.15f;  // louder than this many times the grain: dust; the most that is kept
    Plane l(dw, dh), off(w, h);
    each(l, [&](size_t i) { l.v[i] = light(drawn + i * 3); });
    l = sized(l, w, h);
    each(off, [&](size_t i) { off.v[i] = light(photo + i * 3) - l.v[i]; });
    Plane busy = finer(l, 4.0);
    each(busy, [&](size_t i) { busy.v[i] *= busy.v[i]; });
    hold::blur_cells(busy, 2.6, 1);
    each(busy, [&](size_t i) { busy.v[i] = std::sqrt(std::max(0.0f, busy.v[i])); });
    const Plane fine = finer(off, 2.5);
    const Strength s = strength(fine, l, busy);
    Plane dust(w, h);
    {
        const Plane marks = finer(off, 6.0);
        rows(h, [&](int y) {
            for (int x = 0; x < w; ++x) {
                bool any = false;
                for (int v = std::max(0, y - 2); v <= std::min(h - 1, y + 2) && !any; ++v)
                    for (int u = std::max(0, x - 2); u <= std::min(w - 1, x + 2) && !any; ++u) {
                        const size_t i = static_cast<size_t>(v) * w + u;
                        any = std::abs(marks.v[i]) > kLoud * std::max(kLeast, at(s, l.v[i]));
                    }
                dust.row(y)[x] = any;
            }
        });
    }
    hold::blur_cells(dust, 0.8, 1);
    each(l, [&](size_t i) {
        const float a = std::max(kLeast, at(s, l.v[i])), e = busy.v[i] / (3 * a + 1.5f), e4 = e * e * e * e;
        const float g = at(s, l.v[i]) > 0 ? std::clamp(fine.v[i], -kMost * a, kMost * a) * (1 - dust.v[i]) / (1 + e4) : 0.0f;
        grain[i] = static_cast<int8_t>(std::clamp(std::lround(g * kGrainStep), -127L, 127L));
    });
}

GrainLines grain_lines(int from, int to, int first, int n) {
    const std::vector<Taps> t = taps(from, to, first, n);
    GrainLines g;
    for (const Taps& i : t) g.first.push_back(i.first), g.count.push_back(static_cast<int>(i.k.size())), g.wide = std::max(g.wide, g.count.back());
    g.share.assign(static_cast<size_t>(g.wide) * n, 0.0f);
    for (int i = 0; i < n; ++i) std::copy(t[i].k.begin(), t[i].k.end(), g.share.begin() + static_cast<size_t>(i) * g.wide);
    return g;
}

void lay_grain(const int8_t* grain, int gw, int gh, float amount, float* rgb, const FieldRect& r) {
    if (r.w < 1 || r.h < 1 || amount == 0.0f) return;
    const std::vector<Taps> tx = taps(gw, r.full_w, r.x, r.w), ty = taps(gh, r.full_h, r.y, r.h);
    const int x0 = tx.front().first, x1 = tx.back().first + static_cast<int>(tx.back().k.size());
    rows(r.h, [&](int y) {
        std::vector<float> line(x1 - x0, 0.0f);
        for (size_t v = 0; v < ty[y].k.size(); ++v) {
            const int8_t* g = grain + (static_cast<size_t>(ty[y].first) + v) * gw + x0;
            for (int x = 0; x < x1 - x0; ++x) line[x] += ty[y].k[v] * g[x];
        }
        float* p = rgb + static_cast<size_t>(y) * r.w * 3;
        for (int x = 0; x < r.w; ++x, p += 3) {
            const float* g = line.data() + (tx[x].first - x0);
            float d = 0;
            for (size_t u = 0; u < tx[x].k.size(); ++u) d += tx[x].k[u] * g[u];
            d *= amount / kGrainStep;
            const CutPixel in(p);
            float fy, a, b;
            lab_from_srgb(in.q[0], in.q[1], in.q[2], fy, a, b);
            fy = std::clamp(fy + d / 116.0f, 16.0f / 116.0f, 1.0f);
            if (in.neutral()) p[0] = p[1] = p[2] = lin_srgb(lab_finv(fy));  // neutral to the last bit
            else srgb_from_lab_open(fy, a, b, p);
            in.add_rest(p);
        }
    });
}

}  // namespace srup
