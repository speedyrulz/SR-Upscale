// The measurement and the correction of skin tones (skin_tones.h).
#include "skin_tones.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <thread>

#include "cielab.h"
#include "cut_pixel.h"
#include "parallel.h"

namespace srup {

namespace {

constexpr float kKnee = 27.0f, kTop = 39.0f;  // the chroma of skin at L* 50: from kKnee on it is bent, never past kTop
constexpr float kFloor = 19.0f;               // of calm natural skin: what Low, Medium and High leave alone
constexpr float kShare[3] = {0.70f, 0.45f, 0.20f};  // of the chroma above that, what they leave
constexpr float kHueHalf = 36.0f, kHueSoft = 8.0f;  // the colours around the skin's hue, in degrees
constexpr float kFeather = 3.0f;              // sigma of the mask's edge, in pixels of the map

int threads() { return static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u)); }
float unit(float v) { return v >= 0.0f ? std::min(v, 1.0f) : 0.0f; }  // a NaN is 0

float smooth(float x, float a, float b) {
    const float t = std::clamp((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// How the natural chroma of skin goes with its lightness (1 at L* 50).
float arch(float l) {
    constexpr float at[7] = {0, 20, 35, 50, 65, 80, 100}, v[7] = {.55f, .78f, .95f, 1.0f, .97f, .80f, .50f};
    if (l <= at[0]) return v[0];
    for (int i = 1; i < 7; ++i)
        if (l < at[i]) return v[i - 1] + (v[i] - v[i - 1]) * (l - at[i - 1]) / (at[i] - at[i - 1]);
    return v[6];
}

// c up to the knee; above it bent, with slope 1 at the knee, never past top
float soft(float c, float knee, float top) {
    if (c <= knee) return c;
    const float d = c - knee;
    return knee + d / (1.0f + d / std::max(top - knee, 1e-6f));
}

float hue_of(float a, float b) { return std::atan2(b, a) * 57.29577951308232f; }  // -180..180

float median(std::vector<float>& v) {
    const size_t k = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k), v.end());
    const float hi = v[k];
    return v.size() % 2 ? hi : 0.5f * (hi + *std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k)));
}

// Which source pixels make one of the copy, and their shares.
struct Taps {
    int first = 0;
    std::vector<float> share;
};

std::vector<Taps> taps(int from, int to) {
    std::vector<Taps> r(static_cast<size_t>(to));
    const double scale = static_cast<double>(from) / to;
    for (int i = 0; i < to; ++i) {
        Taps& t = r[static_cast<size_t>(i)];
        if (scale > 1.0) {  // the area
            const double a = i * scale, b = std::min<double>((i + 1) * scale, from);
            const int first = std::min(static_cast<int>(a), from - 1), last = std::max(first + 1, static_cast<int>(std::ceil(b - 1e-9)));
            t.first = first;
            for (int k = first; k < last; ++k)
                t.share.push_back(static_cast<float>((std::min<double>(b, k + 1) - std::max<double>(a, k)) / (b - a)));
        } else {  // bicubic, a = -0.5
            const double c = (i + 0.5) * scale - 0.5;
            const int base = static_cast<int>(std::floor(c)) - 1;
            t.first = std::max(base, 0);
            const int last = std::min(base + 3, from - 1);
            t.share.assign(static_cast<size_t>(last - t.first + 1), 0.0f);
            for (int k = base; k <= base + 3; ++k) {
                const double d = std::abs(c - k);
                const double w = d < 1.0 ? (1.5 * d - 2.5) * d * d + 1.0 : d < 2.0 ? ((-0.5 * d + 2.5) * d - 4.0) * d + 2.0 : 0.0;
                t.share[static_cast<size_t>(std::clamp(k, t.first, last) - t.first)] += static_cast<float>(w);
            }
        }
    }
    return r;
}

// The mask: from unsure (0.3) to sure (0.7), one pixel wider, then soft.
std::vector<uint8_t> make_reach(const std::vector<uint8_t>& skin, int w, int h) {
    const size_t n = static_cast<size_t>(w) * h;
    std::vector<float> m(n), t(n);
    for (size_t i = 0; i < n; ++i) m[i] = std::clamp((skin[i] / 255.0f - 0.3f) / 0.4f, 0.0f, 1.0f);
    const auto at = [&](std::vector<float>& p, int y) { return p.data() + static_cast<size_t>(y) * w; };
    const int nt = threads();
    parallel_strided(h, nt, [&](int y) {
        const float* s = at(m, y);
        float* d = at(t, y);
        for (int x = 0; x < w; ++x) d[x] = std::max({s[std::max(x - 1, 0)], s[x], s[std::min(x + 1, w - 1)]});
    });
    parallel_strided(h, nt, [&](int y) {
        const float *a = at(t, std::max(y - 1, 0)), *b = at(t, y), *c = at(t, std::min(y + 1, h - 1));
        float* d = at(m, y);
        for (int x = 0; x < w; ++x) d[x] = std::max({a[x], b[x], c[x]});
    });
    constexpr int kR = static_cast<int>(3 * kFeather);
    std::array<float, 2 * kR + 1> g{};
    float sum = 0.0f;
    for (int i = -kR; i <= kR; ++i) sum += g[static_cast<size_t>(i + kR)] = std::exp(-0.5f * i * i / (kFeather * kFeather));
    for (float& v : g) v /= sum;
    parallel_strided(h, nt, [&](int y) {
        const float* s = at(m, y);
        float* d = at(t, y);
        for (int x = 0; x < w; ++x) {
            float v = 0.0f;
            for (int i = -kR; i <= kR; ++i) v += g[static_cast<size_t>(i + kR)] * s[std::clamp(x + i, 0, w - 1)];
            d[x] = v;
        }
    });
    std::vector<uint8_t> r(n);
    parallel_strided(h, nt, [&](int y) {
        std::vector<float> row(static_cast<size_t>(w), 0.0f);
        for (int i = -kR; i <= kR; ++i) {
            const float* s = at(t, std::clamp(y + i, 0, h - 1));
            for (int x = 0; x < w; ++x) row[static_cast<size_t>(x)] += g[static_cast<size_t>(i + kR)] * s[x];
        }
        for (int x = 0; x < w; ++x)
            r[static_cast<size_t>(y) * w + x] = static_cast<uint8_t>(std::clamp(row[static_cast<size_t>(x)] * 255.0f + 0.5f, 0.0f, 255.0f));
    });
    return r;
}

}  // namespace

void skin_copy_size(int w, int h, int* mw, int* mh) {
    const double s = static_cast<double>(kSkinSide) / std::max(w, h);
    *mw = std::max(1, static_cast<int>(std::nearbyint(w * s)));
    *mh = std::max(1, static_cast<int>(std::nearbyint(h * s)));
}

std::vector<float> skin_copy(const float* rgb, int w, int h, int mw, int mh) {
    std::vector<float> out(static_cast<size_t>(mw) * mh * 3);
    const std::vector<Taps> tx = taps(w, mw), ty = taps(h, mh);
    parallel_strided(mh, threads(), [&](int y) {
        std::vector<float> row(static_cast<size_t>(w) * 3, 0.0f);
        const Taps& v = ty[static_cast<size_t>(y)];
        for (size_t k = 0; k < v.share.size(); ++k) {
            const float* s = rgb + (static_cast<size_t>(v.first) + k) * w * 3;
            const float f = v.share[k];
            for (size_t i = 0; i < row.size(); ++i) row[i] += f * unit(s[i]);
        }
        float* d = out.data() + static_cast<size_t>(y) * mw * 3;
        for (int x = 0; x < mw; ++x, d += 3) {
            const Taps& t = tx[static_cast<size_t>(x)];
            float c[3] = {0, 0, 0};
            const float* s = row.data() + static_cast<size_t>(t.first) * 3;
            for (const float f : t.share) c[0] += f * s[0], c[1] += f * s[1], c[2] += f * s[2], s += 3;
            d[0] = unit(c[0]), d[1] = unit(c[1]), d[2] = unit(c[2]);
        }
    });
    return out;
}

std::vector<int> skin_windows(int n, int side) {
    const int steps = std::max(0, static_cast<int>(std::ceil((n - side) / (side * 0.6))));
    std::vector<int> r(static_cast<size_t>(steps) + 1, 0);
    for (int i = 1; i <= steps; ++i) r[static_cast<size_t>(i)] = static_cast<int>(static_cast<double>(n - side) * i / steps);
    return r;
}

SkinMap skin_make_map(int w, int h, const float* const skin[2], const float* const face[2]) {
    SkinMap m;
    m.w = w, m.h = h;
    const size_t n = static_cast<size_t>(w) * h;
    m.skin.resize(n);
    double less = 0.0, more = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float a = skin[0][i], b = skin[1][i], s = 0.5f * (a + b);
        m.skin[i] = static_cast<uint8_t>(std::clamp(s * 255.0f + 0.5f, 0.0f, 255.0f));
        if (s > 0.5f) less += std::min(a, b), more += std::max(a, b);
        m.surest_face = std::max(m.surest_face, 0.5f * (face[0][i] + face[1][i]));
    }
    m.agreement = more > 0.0 ? static_cast<float>(less / more) : 0.0f;
    m.reach = make_reach(m.skin, w, h);
    return m;
}

SkinCorrection skin_measure(const SkinMap& map, const float* rgb, int w, int h, SkinLevel level) {
    SkinCorrection r;
    r.level = level;
    if (level == SkinLevel::Off || map.w < 1 || map.h < 1) return r;
    std::vector<float> copy;
    if (w != map.w || h != map.h) {
        copy = skin_copy(rgb, w, h, map.w, map.h);
        rgb = copy.data();
    }
    struct Row {
        std::vector<float> l, c, h;
    };
    std::vector<Row> rows(static_cast<size_t>(map.h));
    parallel_strided(map.h, threads(), [&](int y) {
        Row& o = rows[static_cast<size_t>(y)];
        const float* p = rgb + static_cast<size_t>(y) * map.w * 3;
        const uint8_t* s = map.skin.data() + static_cast<size_t>(y) * map.w;
        for (int x = 0; x < map.w; ++x, p += 3) {
            if (s[x] <= 158) continue;  // 0.62
            float fy, a, b;
            lab_from_srgb(unit(p[0]), unit(p[1]), unit(p[2]), fy, a, b);
            const float c = std::hypot(a, b), hue = hue_of(a, b);
            if (c > 6.0f && std::abs(hue - 45.0f) < 50.0f) o.l.push_back(116.0f * fy - 16.0f), o.c.push_back(c), o.h.push_back(hue);
        }
    });
    Row all;
    for (Row& o : rows) {
        all.l.insert(all.l.end(), o.l.begin(), o.l.end());
        all.c.insert(all.c.end(), o.c.begin(), o.c.end());
        all.h.insert(all.h.end(), o.h.begin(), o.h.end());
    }
    r.pixels = static_cast<int>(all.c.size());
    if (r.pixels < kSkinLeast) return r;
    size_t above = 0;  // of the floor
    for (size_t i = 0; i < all.c.size(); ++i) above += all.c[i] > kFloor * arch(all.l[i]);
    r.lightness = median(all.l), r.chroma = median(all.c), r.hue = median(all.h);
    if (level == SkinLevel::Auto) {
        const float t = arch(r.lightness);
        r.factor = soft(r.chroma, kKnee * t, kTop * t) / r.chroma;
        r.state = map.surest_face < kSkinFace || map.agreement < kSkinAgree ? SkinState::NoFace
                  : r.factor < 1.0f                                        ? SkinState::Corrected
                                                                           : SkinState::NotNeeded;
    } else {
        r.state = above * 100 >= all.c.size() ? SkinState::Corrected : SkinState::NotNeeded;
    }
    return r;
}

void skin_apply(const SkinMap& map, const SkinCorrection& c, float* rgb, int w, int h, int x0, int y0, int full_w, int full_h) {
    if (c.state != SkinState::Corrected || c.level == SkinLevel::Off || w < 1 || h < 1) return;
    if (map.reach.size() != static_cast<size_t>(map.w) * map.h || map.reach.empty()) throw std::invalid_argument("skin tones: no map");
    // Where a pixel of the picture lies in the map: between two columns, and how far.
    struct Between {
        int a, b;
        float t;
    };
    const auto between = [](int i, int full, int n) {
        const double u = std::clamp((i + 0.5) * n / full - 0.5, 0.0, static_cast<double>(n - 1));
        const int a = static_cast<int>(u);
        return Between{a, std::min(a + 1, n - 1), static_cast<float>(u - a)};
    };
    std::vector<Between> col(static_cast<size_t>(w));
    for (int x = 0; x < w; ++x) col[static_cast<size_t>(x)] = between(x0 + x, full_w, map.w);
    const bool automatic = c.level == SkinLevel::Auto;
    const float share = automatic ? 1.0f : kShare[static_cast<int>(c.level) - static_cast<int>(SkinLevel::Low)];
    const float lo = c.hue - kHueHalf, hi = c.hue + kHueHalf;
    parallel_strided(h, threads(), [&](int y) {
        const Between v = between(y0 + y, full_h, map.h);
        const uint8_t *r0 = map.reach.data() + static_cast<size_t>(v.a) * map.w, *r1 = map.reach.data() + static_cast<size_t>(v.b) * map.w;
        float* p = rgb + static_cast<size_t>(y) * w * 3;
        for (int x = 0; x < w; ++x, p += 3) {
            const Between& u = col[static_cast<size_t>(x)];
            if (!(r0[u.a] | r0[u.b] | r1[u.a] | r1[u.b])) continue;
            const float top = r0[u.a] + (r0[u.b] - r0[u.a]) * u.t, low = r1[u.a] + (r1[u.b] - r1[u.a]) * u.t;
            const float reach = (top + (low - top) * v.t) / 255.0f;
            if (reach <= 0.0f) continue;
            const CutPixel in(p);
            float fy, a, b;
            lab_from_srgb(in.q[0], in.q[1], in.q[2], fy, a, b);
            const float chroma = std::hypot(a, b);
            if (chroma < 1e-3f) continue;
            const float hue = hue_of(a, b);
            const float m = reach * smooth(hue, lo - kHueSoft, lo + kHueSoft) * (1.0f - smooth(hue, hi - kHueSoft, hi + kHueSoft));
            if (m <= 0.0f) continue;
            const float t = arch(116.0f * fy - 16.0f);
            float calm;
            if (automatic) {
                calm = soft(chroma * c.factor, 1.1f * kKnee * t, 1.35f * kTop * t);
            } else {
                const float floor = kFloor * t;
                if (chroma <= floor) continue;
                calm = floor + (chroma - floor) * share;
            }
            const float k = 1.0f + m * (calm / chroma - 1.0f);
            if (k >= 1.0f) continue;
            // Cut, unlike the results of the other steps: calmer colors lie further inside, and Sharpen, which looks at the pixels around
            // one, gives every photo with the usual settings what it always gave.
            srgb_from_lab(fy, a * k, b * k, p);
            in.add_rest(p, k);
        }
    });
}

}  // namespace srup
