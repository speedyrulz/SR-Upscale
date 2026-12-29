#include "adapter_fields.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <thread>

#include "cielab.h"
#include "color_hold.h"
#include "cut_pixel.h"
#include "parallel.h"

namespace srup {

namespace {

template <typename F>
void rows(int n, F&& fn) {
    parallel_strided(n, static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u)), fn);
}

// ---- resizing in 8 bits ----

// One output pixel's window: Pillow's coefficients in fixed point (Resample.c, precompute_coeffs and
// normalize_coeffs_8bpc). Its sums are integers, so the result does not depend on how a compiler treats floats.
constexpr int kBits = 32 - 8 - 2;
struct Window {
    int first = 0;
    std::vector<int> k;
};
double lanczos3(double x) {
    constexpr double pi = 3.14159265358979323846;
    auto sinc = [](double v) {
        if (v == 0.0) return 1.0;
        v *= pi;
        return std::sin(v) / v;
    };
    return -3.0 <= x && x < 3.0 ? sinc(x) * sinc(x / 3.0) : 0.0;
}
double bicubic(double x) {
    constexpr double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}
std::vector<Window> windows(int in, int out, bool enlarge) {
    const double scale = static_cast<double>(in) / out, wide = std::max(scale, 1.0), support = (enlarge ? 2.0 : 3.0) * wide;
    std::vector<Window> r(out);
    std::vector<double> w;
    for (int i = 0; i < out; ++i) {
        const double centre = (i + 0.5) * scale;
        const int a = std::max(0, static_cast<int>(centre - support + 0.5));
        const int b = std::min(in, static_cast<int>(centre + support + 0.5));
        w.assign(b - a, 0.0);
        double sum = 0.0;
        for (int x = 0; x < b - a; ++x) {
            const double at = (x + a - centre + 0.5) * (1.0 / wide);
            sum += w[x] = enlarge ? bicubic(at) : lanczos3(at);
        }
        r[i].first = a;
        for (double v : w) {
            if (sum != 0.0) v /= sum;
            r[i].k.push_back(static_cast<int>((v < 0 ? -0.5 : 0.5) + v * (1 << kBits)));
        }
    }
    return r;
}
uint8_t clip8(int v) { return static_cast<uint8_t>(std::clamp(v >> kBits, 0, 255)); }

// The width first, then the height, each rounded to 8 bits.
std::vector<uint8_t> resize8(const std::vector<uint8_t>& in, int iw, int ih, int w, int h, bool enlarge) {
    std::vector<uint8_t> mid;
    const std::vector<uint8_t>* from = &in;
    if (w != iw) {
        const std::vector<Window> wx = windows(iw, w, enlarge);
        mid.resize(static_cast<size_t>(w) * ih * 3);
        rows(ih, [&](int y) {
            const uint8_t* s = in.data() + static_cast<size_t>(y) * iw * 3;
            uint8_t* d = mid.data() + static_cast<size_t>(y) * w * 3;
            for (int x = 0; x < w; ++x) {
                int acc[3] = {1 << (kBits - 1), 1 << (kBits - 1), 1 << (kBits - 1)};
                const uint8_t* p = s + static_cast<size_t>(wx[x].first) * 3;
                for (int k : wx[x].k) {
                    acc[0] += p[0] * k, acc[1] += p[1] * k, acc[2] += p[2] * k;
                    p += 3;
                }
                for (int c = 0; c < 3; ++c) d[x * 3 + c] = clip8(acc[c]);
            }
        });
        from = &mid;
    }
    if (h == ih) return *from;
    const std::vector<Window> wy = windows(ih, h, enlarge);
    std::vector<uint8_t> out(static_cast<size_t>(w) * h * 3);
    rows(h, [&](int y) {
        std::vector<int> acc(static_cast<size_t>(w) * 3, 1 << (kBits - 1));
        for (size_t i = 0; i < wy[y].k.size(); ++i) {
            const uint8_t* s = from->data() + (wy[y].first + i) * w * 3;
            const int k = wy[y].k[i];
            for (int x = 0; x < w * 3; ++x) acc[x] += s[x] * k;
        }
        uint8_t* d = out.data() + static_cast<size_t>(y) * w * 3;
        for (int x = 0; x < w * 3; ++x) d[x] = clip8(acc[x]);
    });
    return out;
}

// ---- planes at the size of the pass ----

// In double precision: solve() takes differences of means that single precision would lose.
struct Plane {
    int w = 0, h = 0;
    std::vector<double> v;
    Plane() = default;
    Plane(int w_, int h_) : w(w_), h(h_), v(static_cast<size_t>(w_) * h_) {}
    double* row(int y) { return v.data() + static_cast<size_t>(y) * w; }
    const double* row(int y) const { return v.data() + static_cast<size_t>(y) * w; }
};

// fn(pixel index) for a plane's worth of pixels
template <typename F>
void each(int w, int h, F&& fn) {
    rows(h, [&](int y) {
        const size_t a = static_cast<size_t>(y) * w;
        for (size_t i = a; i < a + w; ++i) fn(i);
    });
}

// Mean over (2 r + 1)^2 pixels; at the edges only those that exist count.
Plane box(const Plane& in, int r) {
    const int w = in.w, h = in.h;
    Plane mid(w, h), out(w, h);
    rows(h, [&](int y) {
        const double* s = in.row(y);
        double* d = mid.row(y);
        double sum = 0;
        for (int x = 0; x < std::min(r, w); ++x) sum += s[x];
        for (int x = 0; x < w; ++x) {
            if (x + r < w) sum += s[x + r];
            if (x - r - 1 >= 0) sum -= s[x - r - 1];
            d[x] = sum / (std::min(w - 1, x + r) - std::max(0, x - r) + 1);
        }
    });
    constexpr int kStrip = 64;
    rows((w + kStrip - 1) / kStrip, [&](int i) {
        const int x0 = i * kStrip, n = std::min(kStrip, w - x0);
        double sum[kStrip] = {};
        for (int y = 0; y < std::min(r, h); ++y)
            for (int x = 0; x < n; ++x) sum[x] += mid.row(y)[x0 + x];
        for (int y = 0; y < h; ++y) {
            if (y + r < h) {
                const double* s = mid.row(y + r) + x0;
                for (int x = 0; x < n; ++x) sum[x] += s[x];
            }
            if (y - r - 1 >= 0) {
                const double* s = mid.row(y - r - 1) + x0;
                for (int x = 0; x < n; ++x) sum[x] -= s[x];
            }
            const double count = std::min(h - 1, y + r) - std::max(0, y - r) + 1;
            double* d = out.row(y) + x0;
            for (int x = 0; x < n; ++x) d[x] = sum[x] / count;
        }
    });
    return out;
}
Plane soft(const Plane& in, int r) { return box(box(box(in, r), r), r); }

// The highest value within r pixels, across and down.
Plane widest(const Plane& in, int r) {
    Plane mid(in.w, in.h), out(in.w, in.h);
    rows(in.h, [&](int y) {
        for (int x = 0; x < in.w; ++x) mid.row(y)[x] = *std::max_element(in.row(y) + std::max(0, x - r), in.row(y) + std::min(in.w, x + r + 1));
    });
    rows(in.h, [&](int y) {
        double* d = out.row(y);
        for (int k = std::max(0, y - r); k <= std::min(in.h - 1, y + r); ++k)
            for (int x = 0; x < in.w; ++x) d[x] = std::max(d[x], mid.row(k)[x]);
    });
    return out;
}

Plane product(const Plane& p, const Plane& q) {
    Plane o(p.w, p.h);
    each(p.w, p.h, [&](size_t i) { o.v[i] = p.v[i] * q.v[i]; });
    return o;
}

// The two coefficients of a guided filter: m is about A g + B in every neighbourhood.
struct Line {
    Plane a, b;
};
Line solve(const Plane& g, const Plane& m, int r, double e) {
    const Plane mg = box(g, r), mm = box(m, r), gm = box(product(g, m), r), gg = box(product(g, g), r);
    Plane a(g.w, g.h), b(g.w, g.h);
    each(g.w, g.h, [&](size_t i) {
        a.v[i] = (gm.v[i] - mg.v[i] * mm.v[i]) / (gg.v[i] - mg.v[i] * mg.v[i] + e);
        b.v[i] = mm.v[i] - a.v[i] * mg.v[i];
    });
    return {box(a, r), box(b, r)};
}
// A plane smoothed along its own clear edges.
Plane guided_by_itself(const Plane& q, int r, double e) {
    const Line l = solve(q, q, r, e);
    Plane o(q.w, q.h);
    each(q.w, q.h, [&](size_t i) { o.v[i] = std::clamp(l.a.v[i] * q.v[i] + l.b.v[i], 0.0, 1.0); });
    return o;
}

template <typename T>
T fade(T x, T lo, T hi) {
    const T u = std::clamp((x - lo) / (hi - lo), T(0), T(1));
    return u * u * (T(3) - T(2) * u);
}
template <typename T>
T linear(T l) {
    if (l <= T(8)) return l / T(903.3);
    const T f = (l + T(16)) / T(116);
    return f * f * f;
}
float lightness(float y) { return y > 0.008856f ? 116.0f * std::cbrt(y) - 16.0f : 903.3f * y; }

struct Lab {
    Plane l, a, b;
};
Lab lab_of(const float* rgb, int w, int h) {
    Lab o{Plane(w, h), Plane(w, h), Plane(w, h)};
    each(w, h, [&](size_t i) {
        float fy, ca, cb;
        lab_from_srgb(rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2], fy, ca, cb);
        o.l.v[i] = 116.0 * fy - 16.0, o.a.v[i] = ca, o.b.v[i] = cb;
    });
    return o;
}

// The steps of L* a curve or a tint is measured in: round(L* / 100 * (steps - 1)), halves to even.
int step_of(double l, int steps) { return std::clamp(static_cast<int>(std::nearbyint(l / 100.0 * (steps - 1))), 0, steps - 1); }
int64_t enough_pixels(int w, int h) { return std::max<int64_t>(8, static_cast<int64_t>(w) * h / 20000); }

// Straight between the points (x rising), constant beyond them: the place of v, as i - 1, i and the share of i.
void along(const float* x, int n, float v, int& i, float& t) {
    i = std::clamp(static_cast<int>(std::lower_bound(x, x + n, v) - x), 1, n - 1);
    t = std::clamp((v - x[i - 1]) / std::max(x[i] - x[i - 1], 1e-6f), 0.0f, 1.0f);
}

float on_curve(const RestoreCurve& c, float l) {
    int i;
    float t;
    along(c.x, c.points, l, i, t);
    return c.y[i - 1] + t * (c.y[i] - c.y[i - 1]);
}

// ---- laying fields on a picture ----

// The pixels i0 and i1 of the fields between which pixel i of the full picture lies, pixel centres aligned.
struct Between {
    int i0, i1;
    float f;
    Between(int i, int in, int out) {
        const float s = std::max(0.0f, static_cast<float>(in) / static_cast<float>(out) * (static_cast<float>(i) + 0.5f) - 0.5f);
        i0 = std::min(static_cast<int>(s), in - 1);
        i1 = std::min(i0 + 1, in - 1);
        f = s - static_cast<float>(i0);
    }
};

// fn(pixel rgb, the N fields there) for every pixel of the rectangle. What a pixel gets depends only on its place in the
// full picture, so any rectangle equals the same part of the whole.
template <int N, typename F>
void lay(const float* fields, int fw, int fh, float* rgb, const FieldRect& r, F&& fn) {
    std::vector<Between> at;
    at.reserve(r.w);
    for (int x = 0; x < r.w; ++x) at.emplace_back(r.x + x, fw, r.full_w);
    const size_t plane = static_cast<size_t>(fw) * fh;
    rows(r.h, [&](int y) {
        const Between v(r.y + y, fh, r.full_h);
        // the fields of this row, by pixel: N numbers beside each other
        std::vector<float> line(static_cast<size_t>(fw) * N);
        for (int c = 0; c < N; ++c) {
            const float *u = fields + plane * c + static_cast<size_t>(v.i0) * fw, *d = fields + plane * c + static_cast<size_t>(v.i1) * fw;
            for (int x = 0; x < fw; ++x) line[static_cast<size_t>(x) * N + c] = u[x] + v.f * (d[x] - u[x]);
        }
        float* p = rgb + static_cast<size_t>(y) * r.w * 3;
        for (int x = 0; x < r.w; ++x, p += 3) {
            const Between& h = at[x];
            const float *a = &line[static_cast<size_t>(h.i0) * N], *b = &line[static_cast<size_t>(h.i1) * N];
            float f[N];
            for (int c = 0; c < N; ++c) f[c] = a[c] + h.f * (b[c] - a[c]);
            fn(p, f);
        }
    });
}

float unit(float v) { return std::clamp(v, 0.0f, 1.0f); }

}  // namespace

void resize_photo(const float* rgb, int width, int height, int w, int h, std::vector<uint8_t>& px) {
    if (width < 1 || height < 1 || w < 1 || h < 1) throw std::invalid_argument("adapter pass: empty picture");
    px.resize(static_cast<size_t>(width) * height * 3);
    rows(height, [&](int y) {
        const size_t a = static_cast<size_t>(y) * width * 3;
        for (size_t i = a; i < a + static_cast<size_t>(width) * 3; ++i) px[i] = static_cast<uint8_t>(unit(rgb[i]) * 255.0f + 0.5f);
    });
    px = resize8(px, width, height, w, h, std::max(width, height) < std::max(w, h));
}

void adapter_pass_input(const float* rgb, int width, int height, int w, int h, SeenAs as, float* out) {
    std::vector<uint8_t> px;
    resize_photo(rgb, width, height, w, h, px);
    each(w, h, [&](size_t i) {
        const uint8_t* p = px.data() + i * 3;
        float* o = out + i * 3;
        for (int c = 0; c < 3; ++c) o[c] = static_cast<float>(p[c]) / 255.0f;
        if (as == SeenAs::Color || (p[0] == p[1] && p[1] == p[2])) return;
        if (as == SeenAs::Mean) {
            o[0] = o[1] = o[2] = (o[0] + o[1] + o[2]) / 3.0f;
            return;
        }
        float fy, a, b;
        lab_from_srgb(o[0], o[1], o[2], fy, a, b);
        // a neutral grey has Y = its linear value (the matrix's middle row adds up to 1)
        o[0] = o[1] = o[2] = unit(lin_srgb(lab_finv(fy)));
    });
}

void tone_fields(const ToneNumbers& n, const float* seen, const float* made, int w, int h, float* fields) {
    constexpr double kEps = 0.002, kLight = 0.001, kLeast = 0.02;
    Lab s = lab_of(seen, w, h), m = lab_of(made, w, h);
    const size_t count = static_cast<size_t>(w) * h;
    each(w, h, [&](size_t i) {
        s.l.v[i] = std::clamp(s.l.v[i], 0.0, 100.0), m.l.v[i] = std::clamp(m.l.v[i], 0.0, 100.0);
    });

    // the change of lightness in the broad, with its clear edges, darkening and lightening apart
    const Plane P = box(s.l, 2), Q = box(m.l, 2);
    Plane d(w, h), q(w, h), u(w, h), down(w, h);
    each(w, h, [&](size_t i) {
        d.v[i] = Q.v[i] - P.v[i];
        q.v[i] = std::clamp(linear(Q.v[i]) / (linear(P.v[i]) + kLight), 0.0, 1.0);
        u.v[i] = std::clamp(d.v[i] / 100.0, 0.0, 1.0);
    });
    const Plane S = soft(d, 4);
    q = guided_by_itself(q, n.radius, kEps), u = guided_by_itself(u, n.radius, kEps);
    each(w, h, [&](size_t i) { down.v[i] = S.v[i] < 0.0 ? 1.0 : 0.0; });
    down = soft(down, 2);
    Plane darker(w, h), lighter(w, h), guide(w, h);
    each(w, h, [&](size_t i) {
        const double sure = fade(std::fabs(S.v[i]), n.from, n.to);
        darker.v[i] = 1.0 - std::clamp(1.0 - sure * down.v[i] * (1.0 - q.v[i]), kLeast, 1.0);
        lighter.v[i] = sure * (1.0 - down.v[i]) * u.v[i];
        guide.v[i] = s.l.v[i] / 100.0;
    });

    // both tied to the photo's own lightness
    const Line a = solve(guide, darker, n.lay_radius, kEps), b = solve(guide, lighter, n.lay_radius, kEps);
    bool grey = true;
    for (size_t i = 0; i < count && grey; ++i) grey = std::fabs(s.a.v[i]) < 0.01 && std::fabs(s.b.v[i]) < 0.01;
    each(w, h, [&](size_t i) {
        fields[i] = static_cast<float>(a.a.v[i]), fields[count + i] = static_cast<float>(a.b.v[i]);
        fields[2 * count + i] = static_cast<float>(b.a.v[i]), fields[3 * count + i] = static_cast<float>(b.b.v[i]);
        fields[4 * count + i] = grey ? 0.0f : static_cast<float>(m.a.v[i] - s.a.v[i]);
        fields[5 * count + i] = grey ? 0.0f : static_cast<float>(m.b.v[i] - s.b.v[i]);
    });
}

ToneTint tone_tint(const float* rgb, int w, int h) {
    constexpr double kPaper = 95.0;
    const Lab lab = lab_of(rgb, w, h);
    double sum[kTintSteps][3] = {};
    int64_t count[kTintSteps] = {};
    for (size_t i = 0; i < lab.l.v.size(); ++i) {
        const double l = lab.l.v[i];
        if (l >= kPaper) continue;
        const int k = step_of(l, kTintSteps);
        sum[k][0] += l, sum[k][1] += lab.a.v[i], sum[k][2] += lab.b.v[i], ++count[k];
    }
    ToneTint t;
    for (int k = 0; k < kTintSteps; ++k) {
        if (count[k] < enough_pixels(w, h)) continue;
        t.x[t.points] = static_cast<float>(sum[k][0] / count[k]);
        t.a[t.points] = static_cast<float>(sum[k][1] / count[k]);
        t.b[t.points++] = static_cast<float>(sum[k][2] / count[k]);
    }
    return t;
}

void tone_apply(const float* fields, int fw, int fh, float highlights, float shadows, float color_from, float color_to,
                const ToneTint* tint, float* rgb, const FieldRect& r) {
    if (highlights == 0.0f && shadows == 0.0f) return;
    lay<kToneFields>(fields, fw, fh, rgb, r, [&](float* p, const float* f) {
        const CutPixel in(p);
        float fy, a, b;
        lab_from_srgb(in.q[0], in.q[1], in.q[2], fy, a, b);
        const float l = 116.0f * fy - 16.0f;
        const float dark = unit(f[0] * l / 100.0f + f[1]), light = unit(f[2] * l / 100.0f + f[3]);
        if ((dark == 0.0f || highlights == 0.0f) && (light == 0.0f || shadows == 0.0f)) return;  // nothing to change here
        float l2 = l;
        if (dark != 0.0f && highlights != 0.0f)
            l2 = lightness(linear(l) * (highlights == 1.0f ? 1.0f - dark : std::pow(1.0f - dark, highlights)));
        l2 = std::clamp(l2 + 100.0f * shadows * light, 0.0f, 100.0f);
        const float much = fade(std::fabs(l2 - l), color_from, color_to);
        if (!tint)
            a += much * f[4], b += much * f[5];
        else {
            float ta = 0.0f, tb = 0.0f;
            if (tint->points == 1) ta = tint->a[0], tb = tint->b[0];
            else if (tint->points > 1) {
                int i;
                float t;
                along(tint->x, tint->points, l2, i, t);
                ta = tint->a[i - 1] + t * (tint->a[i] - tint->a[i - 1]), tb = tint->b[i - 1] + t * (tint->b[i] - tint->b[i - 1]);
            }
            a += much * (ta - a), b += much * (tb - b);
        }
        // a neutral pixel that gets no colour stays neutral to the last bit; the matrices alone leave a* and b* up to 0.005
        const float fy2 = (l2 + 16.0f) / 116.0f;
        if (in.neutral() && std::fabs(a) < 0.01f && std::fabs(b) < 0.01f)
            p[0] = p[1] = p[2] = lin_srgb(lab_finv(fy2));
        else
            srgb_from_lab_open(fy2, a, b, p);
        in.add_rest(p);
    });
}

namespace {

// The mean of p over each cell of a grid of w x h that covers it, pixels on a cell's border by their share.
Plane by_area(const Plane& p, int w, int h) {
    auto along_one = [](int in, int out, auto&& add) {  // add(cell, pixel, share)
        const double s = static_cast<double>(in) / out;
        for (int i = 0; i < out; ++i)
            for (int k = static_cast<int>(i * s); k < in && k < (i + 1) * s - 1e-9; ++k)
                if (const double part = std::min(k + 1.0, (i + 1) * s) - std::max<double>(k, i * s); part > 1e-9) add(i, k, part / s);
    };
    Plane across(w, p.h), out(w, h);
    for (int y = 0; y < p.h; ++y) along_one(p.w, w, [&](int i, int k, double part) { across.row(y)[i] += part * p.row(y)[k]; });
    along_one(p.h, h, [&](int i, int k, double part) {
        for (int x = 0; x < w; ++x) out.row(i)[x] += part * across.row(k)[x];
    });
    return out;
}

// One rising curve through the median of what became of each step of L*.
RestoreCurve rising_curve(const Plane& in, const Plane& out, int steps) {
    std::vector<std::vector<float>> made(steps);
    std::vector<double> sum(steps);
    for (size_t i = 0; i < in.v.size(); ++i) {
        const int k = step_of(in.v[i], steps);
        sum[k] += in.v[i];
        made[k].push_back(static_cast<float>(out.v[i]));
    }
    struct Block {  // values that share one mean (pool adjacent violators)
        double value, weight;
        int count;
    };
    std::vector<double> x;
    std::vector<Block> blocks;
    for (int k = 0; k < steps; ++k) {
        std::vector<float>& m = made[k];
        if (static_cast<int64_t>(m.size()) < enough_pixels(in.w, in.h)) continue;
        const auto mid = m.begin() + static_cast<std::ptrdiff_t>((m.size() - 1) / 2);  // the lower of two middle ones
        std::nth_element(m.begin(), mid, m.end());
        x.push_back(sum[k] / static_cast<double>(m.size()));
        blocks.push_back({*mid, std::sqrt(static_cast<double>(m.size())), 1});
        while (blocks.size() > 1 && blocks[blocks.size() - 2].value > blocks.back().value) {
            const Block b = blocks.back();
            blocks.pop_back();
            Block& a = blocks.back();
            a.value = (a.value * a.weight + b.value * b.weight) / (a.weight + b.weight);
            a.weight += b.weight, a.count += b.count;
        }
    }
    RestoreCurve c;
    auto add = [&c](double px, double py) { c.x[c.points] = static_cast<float>(px), c.y[c.points++] = static_cast<float>(py); };
    if (x.size() < 2) {
        add(0, 0), add(100, 100);
        return c;
    }
    std::vector<double> y;
    for (const Block& b : blocks) y.insert(y.end(), b.count, b.value);
    add(0, std::max(0.0, y.front() - x.front()));
    for (size_t i = 0; i < x.size(); ++i) add(x[i], y[i]);
    add(100, std::min(100.0, y.back() + 100.0 - x.back()));
    return c;
}

}  // namespace

float curve_fy(const RestoreCurve& curve, float fy) { return (on_curve(curve, 116.0f * fy - 16.0f) + 16.0f) / 116.0f; }

void guided_fields(int curve_steps, const float* seen, const float* made, int w, int h, float* fields, RestoreCurve& curve) {
    std::vector<float> grey(static_cast<size_t>(3) * w * h);
    each(w, h, [&](size_t i) { grey[i * 3] = grey[i * 3 + 1] = grey[i * 3 + 2] = (seen[i * 3] + seen[i * 3 + 1] + seen[i * 3 + 2]) / 3.0f; });
    const Lab s = lab_of(grey.data(), w, h), m = lab_of(made, w, h);
    curve = rising_curve(s.l, m.l, curve_steps);
    const size_t n = m.a.v.size();
    for (size_t i = 0; i < n; ++i) fields[i] = static_cast<float>(m.a.v[i]), fields[n + i] = static_cast<float>(m.b.v[i]);
}

void broad_light(const float* seen, const float* made, int w, int h, const RestoreCurve& curve, double sigma, float* light) {
    hold::Plane p(w, h);
    each(w, h, [&](size_t i) {
        const float m = (seen[i * 3] + seen[i * 3 + 1] + seen[i * 3 + 2]) / 3.0f;
        float fy, a, b;
        lab_from_srgb(made[i * 3], made[i * 3 + 1], made[i * 3 + 2], fy, a, b);
        p.v[i] = 116.0f * (fy - curve_fy(curve, lab_f(srgb_lin(m))));
    });
    hold::blur_cells(p, sigma, 1);
    std::copy(p.v.begin(), p.v.end(), light);
}

void paint_tones(const float* light, int fw, int fh, const RestoreCurve& curve, float from, float to, float* rgb, const FieldRect& r) {
    if (from == to) return;
    // back to the photo's own lightness: the share's curve with its points' two numbers exchanged
    RestoreCurve back = curve.share(from);
    std::swap(back.x, back.y);
    lay<1>(light, fw, fh, rgb, r, [&](float* p, const float* f) {
        const CutPixel in(p);
        float fy, a, b;
        lab_from_srgb(in.q[0], in.q[1], in.q[2], fy, a, b);
        float l = 116.0f * fy - 16.0f;
        if (from > 0.0f) l = on_curve(back, l - from * f[0]);
        l = std::clamp(l + to * (on_curve(curve, l) - l + f[0]), 0.0f, 100.0f);
        fy = (l + 16.0f) / 116.0f;
        if (in.neutral()) p[0] = p[1] = p[2] = lin_srgb(lab_finv(fy));  // neutral to the last bit
        else srgb_from_lab_open(fy, a, b, p);
        in.add_rest(p);
    });
}

void hold_light(const float* before, double sigma, float* drawn, int w, int h) {
    const int k = hold::cell_side(sigma), cw = (w + k - 1) / k, ch = (h + k - 1) / k;
    auto light = [](const float* p) {
        float fy, a, b;
        lab_from_srgb(unit(p[0]), unit(p[1]), unit(p[2]), fy, a, b);
        return 116.0f * fy;
    };
    hold::Plane off(cw, ch);
    rows(ch, [&](int cy) {
        for (int cx = 0; cx < cw; ++cx) {
            double sum = 0;
            int n = 0;
            for (int y = cy * k; y < std::min(h, (cy + 1) * k); ++y)
                for (int x = cx * k; x < std::min(w, (cx + 1) * k); ++x, ++n) {
                    const size_t i = (static_cast<size_t>(y) * w + x) * 3;
                    sum += light(before + i) - light(drawn + i);
                }
            off.row(cy)[cx] = static_cast<float>(sum / n);
        }
    });
    hold::blur_cells(off, sigma, k);
    lay<1>(off.v.data(), cw, ch, drawn, {0, 0, w, h, w, h}, [&](float* p, const float* f) {
        float fy, a, b;
        lab_from_srgb(unit(p[0]), unit(p[1]), unit(p[2]), fy, a, b);
        srgb_from_lab(std::clamp(fy + f[0] / 116.0f, 16.0f / 116.0f, 1.0f), a, b, p);
    });
}

void calm_detail(const float* before, double texture, float* drawn, int w, int h) {
    constexpr int kBands = 6;  // finer than a Gaussian of 1, 2, 4 .. 32 pixels
    constexpr float kLeast = 0.05f;  // L* that is no contrast yet
    constexpr float kEdge[kBands] = {0.79f, 0.835f, 0.887f, 0.93f, 0.96f, 0.0f};  // an edge's band against the next broader one
    constexpr float kFine[kBands] = {1.0f, 1.0f, 1.0f, 0.5f, 0.0f, 0.0f};  // how far `texture` counts: a veil would lie over broader ones
    constexpr float kApart = 0.45f, kTogether = 0.8f;  // how alike the two are where there is texture, and at an edge
    struct Bands {
        hold::Plane of[kBands], rest;
    };
    auto split = [&](const float* rgb, Bands& b) {
        b.rest = hold::Plane(w, h);
        rows(h, [&](int y) {
            for (int x = 0; x < w; ++x) {
                const float* p = rgb + (static_cast<size_t>(y) * w + x) * 3;
                float fy, ca, cb;
                lab_from_srgb(unit(p[0]), unit(p[1]), unit(p[2]), fy, ca, cb);
                b.rest.row(y)[x] = 116.0f * fy;
            }
        });
        const hold::Plane whole = b.rest;
        for (int i = 0; i < kBands; ++i) {
            hold::Plane broader = whole;
            hold::blur_cells(broader, 1 << i, 1);
            each(w, h, [&](size_t k) { b.rest.v[k] -= broader.v[k]; });
            b.of[i] = std::move(b.rest);
            b.rest = std::move(broader);
        }
    };
    // the mean of two bands' product around each cell of k x k pixels
    auto product = [&](const hold::Plane& a, const hold::Plane& b, double sigma, int k) {
        hold::Plane cells((w + k - 1) / k, (h + k - 1) / k);
        rows(cells.h, [&](int cy) {
            for (int cx = 0; cx < cells.w; ++cx) {
                double sum = 0;
                int n = 0;
                for (int y = cy * k; y < std::min(h, (cy + 1) * k); ++y)
                    for (int x = cx * k; x < std::min(w, (cx + 1) * k); ++x, ++n) sum += double(a.row(y)[x]) * b.row(y)[x];
                cells.row(cy)[cx] = static_cast<float>(sum / n);
            }
        });
        hold::blur_cells(cells, sigma, k);
        return cells;
    };
    Bands was, is;
    split(before, was), split(drawn, is);
    hold::Plane out = is.rest, most(w, h);
    for (int i = kBands; i-- > 0;) {
        const double sigma = (2 << i) + 6;
        const int k = hold::cell_side(sigma);
        const bool broadest = i + 1 == kBands;
        hold::Plane a = product(was.of[i], was.of[i], sigma, k), b = product(is.of[i], is.of[i], sigma, k), ratio(a.w, a.h);
        if (!broadest) {
            const hold::Plane both = product(is.of[i], is.of[i + 1], sigma, k), next = product(is.of[i + 1], is.of[i + 1], sigma, k);
            for (size_t c = 0; c < ratio.v.size(); ++c) {
                const float alike = both.v[c] / (std::sqrt(b.v[c] * next.v[c]) + 0.02f), edge = std::clamp((alike - kApart) / (kTogether - kApart), 0.0f, 1.0f);
                ratio.v[c] = kEdge[i] * (1.0f - kFine[i] * (1.0f - static_cast<float>(texture)) * (1.0f - edge));
            }
        }
        for (hold::Plane* p : {&a, &b})
            for (float& v : p->v) v = std::sqrt(v);
        rows(h, [&](int y) {
            int i0, i1, j0, j1;
            float fy, fx;
            hold::bilinear_at(y, a.h, h, i0, i1, fy);
            for (int x = 0; x < w; ++x) {
                hold::bilinear_at(x, a.w, w, j0, j1, fx);
                auto at = [&](const hold::Plane& p) {
                    return (1 - fy) * ((1 - fx) * p.row(i0)[j0] + fx * p.row(i0)[j1]) + fy * ((1 - fx) * p.row(i1)[j0] + fx * p.row(i1)[j1]);
                };
                float& m = most.row(y)[x];
                m = std::max(at(a), at(ratio) * m);
                const float part = std::min(1.0f, (m + kLeast) / (at(b) + kLeast));
                out.row(y)[x] += is.of[i].row(y)[x] * part;
            }
        });
    }
    // the new lightness as a factor of the light, so that the colours stay
    rows(h, [&](int y) {
        for (int x = 0; x < w; ++x) {
            const size_t k = static_cast<size_t>(y) * w + x;
            float* p = drawn + k * 3;
            float fy, ca, cb;
            lab_from_srgb(unit(p[0]), unit(p[1]), unit(p[2]), fy, ca, cb);
            const float f = std::clamp(out.v[k] / 116.0f, 16.0f / 116.0f, 1.0f) / fy;
            for (int c = 0; c < 3; ++c) p[c] = unit(lin_srgb(srgb_lin(unit(p[c])) * f * f * f));
        }
    });
}

double edge_blur(const float* rgb, int width, int height, int side) {
    constexpr double kLess = 1.5, kMore = 3.0;  // sigmas of the two blurs, pixels
    constexpr int kCell = 32, kBorder = 12;
    const double scale = double(side) / std::max(width, height);
    const int w = std::max(1, static_cast<int>(std::lround(width * scale))), h = std::max(1, static_cast<int>(std::lround(height * scale)));
    const int cols = (w - 2 * kBorder) / kCell, lines = (h - 2 * kBorder) / kCell;
    if (cols < 1 || lines < 1) return 0.0;
    std::vector<uint8_t> px;
    resize_photo(rgb, width, height, w, h, px);
    hold::Plane blurred[2] = {{w, h}, {w, h}};
    for (int k = 0; k < 2; ++k) {
        rows(h, [&](int y) {
            for (int x = 0; x < w; ++x) {
                const uint8_t* p = px.data() + (static_cast<size_t>(y) * w + x) * 3;
                blurred[k].row(y)[x] = (p[0] + p[1] + p[2]) / 3.0f;
            }
        });
        hold::blur_cells(blurred[k], k ? kMore : kLess, 1);
    }
    auto steep = [&](int k, int x, int y) {
        return std::hypot(blurred[k].row(y)[x + 1] - blurred[k].row(y)[x - 1], blurred[k].row(y + 1)[x] - blurred[k].row(y - 1)[x]) / 2;
    };
    struct Edge {
        float less, more;
    };
    std::vector<Edge> edges(static_cast<size_t>(cols) * lines);  // the steepest place of every cell
    rows(lines, [&](int cy) {
        for (int cx = 0; cx < cols; ++cx) {
            Edge& e = edges[static_cast<size_t>(cy) * cols + cx] = {-1, 0};
            for (int y = kBorder + cy * kCell; y < kBorder + (cy + 1) * kCell; ++y)
                for (int x = kBorder + cx * kCell; x < kBorder + (cx + 1) * kCell; ++x)
                    if (const float s = steep(0, x, y); s > e.less) e = {s, steep(1, x, y)};
        }
    });
    std::sort(edges.begin(), edges.end(), [](const Edge& a, const Edge& b) { return a.less > b.less; });
    edges.resize(std::max<size_t>(1, edges.size() * 2 / 5));
    while (!edges.empty() && edges.back().less < 1.5f) edges.pop_back();
    if (edges.empty()) return 0.0;
    std::vector<double> width_of;
    for (const Edge& e : edges) {  // an edge of the width s has the steepness 1 / sqrt(s^2 + blur^2)
        const double r = double(e.less) / std::max(e.more, 1e-6f), r2 = r * r;
        width_of.push_back(std::sqrt(std::clamp((kMore * kMore - r2 * kLess * kLess) / std::max(r2 - 1.0, 1e-3), 0.0, 400.0)));
    }
    std::nth_element(width_of.begin(), width_of.begin() + width_of.size() / 2, width_of.end());
    return width_of[width_of.size() / 2];
}

namespace {

// The median of the (2 r + 1) x (2 r + 1) pixels around each, those outside as the nearest one inside.
std::vector<uint8_t> median(const std::vector<uint8_t>& in, int w, int h, int r) {
    std::vector<uint8_t> out(in.size());
    const int half = (2 * r + 1) * (2 * r + 1) / 2;
    rows(h, [&](int y) {
        int count[256] = {}, below = 0, m = 0;  // below: how many are less than m
        auto column = [&](int x, int by) {
            x = std::clamp(x, 0, w - 1);
            for (int k = y - r; k <= y + r; ++k) {
                const int v = in[static_cast<size_t>(std::clamp(k, 0, h - 1)) * w + x];
                count[v] += by;
                if (v < m) below += by;
            }
        };
        for (int x = -r; x <= r; ++x) column(x, 1);
        for (int x = 0; x < w; ++x) {
            if (x) column(x + r, 1), column(x - r - 1, -1);
            while (below > half) below -= count[--m];
            while (below + count[m] <= half) below += count[m++];
            out[static_cast<size_t>(y) * w + x] = static_cast<uint8_t>(m);
        }
    });
    return out;
}

}  // namespace

void take_specks(float* rgb, int width, int height, double sigma, double share) {
    constexpr int kSide = 1280, kAround = 30;
    constexpr double kClear = 3.5, kEdge = 1.2, kMost = 12.0;  // against the noise around, against the edge it lies on; levels
    const double scale = std::min(1.0, double(kSide) / std::max(width, height)), s = sigma * scale;
    const int w = std::max(1, static_cast<int>(std::lround(width * scale))), h = std::max(1, static_cast<int>(std::lround(height * scale)));
    const int r = static_cast<int>(std::lround(2 * s)) | 1;
    const size_t n = static_cast<size_t>(w) * h;
    std::vector<uint8_t> px;
    resize_photo(rgb, width, height, w, h, px);
    std::vector<float> fields(n * 4);  // how much of a pixel is a speck, then the colour around it
    hold::Plane fine(w, h), around(w, h), broad(w, h);
    for (int c = 0; c < 4; ++c) {
        std::vector<uint8_t> one(n);
        for (size_t i = 0; i < n; ++i) {
            const int sum = px[i * 3] + px[i * 3 + 1] + px[i * 3 + 2];
            one[i] = c ? px[i * 3 + c - 1] : static_cast<uint8_t>((sum + 1) / 3);
            if (!c) fine.v[i] = broad.v[i] = sum / 3.0f;
        }
        const std::vector<uint8_t> m = median(one, w, h, r);
        for (size_t i = 0; i < n; ++i) (c ? fields[n * c + i] : around.v[i]) = c ? m[i] / 255.0f : m[i];
    }
    hold::blur_cells(fine, 0.6, 1);
    hold::blur_cells(around, 1.0, 1);
    hold::blur_cells(broad, s, 1);
    Plane off(w, h);
    each(w, h, [&](size_t i) { off.v[i] = std::min(double(std::abs(fine.v[i] - around.v[i])), kMost); });
    const Plane noise = box(off, kAround);
    std::vector<uint8_t> speck(n);
    rows(h, [&](int y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = static_cast<size_t>(y) * w + x;
            const double dx = broad.row(y)[std::min(w - 1, x + 1)] - broad.row(y)[std::max(0, x - 1)];
            const double dy = broad.row(std::min(h - 1, y + 1))[x] - broad.row(std::max(0, y - 1))[x];
            const double d = std::abs(fine.v[i] - around.v[i]);
            speck[i] = d > kClear * std::max(1.0, 1.25 * noise.v[i]) && d > kEdge * s * std::hypot(dx, dy) / 2;
        }
    });
    hold::Plane part(w, h);
    rows(h, [&](int y) {
        for (int x = 0; x < w; ++x) {
            bool any = false;
            for (int v = std::max(0, y - 1); v <= std::min(h - 1, y + 1); ++v)
                for (int u = std::max(0, x - 1); u <= std::min(w - 1, x + 1); ++u) any |= speck[static_cast<size_t>(v) * w + u] != 0;
            part.row(y)[x] = any;
        }
    });
    hold::blur_cells(part, 1.0, 1);
    for (size_t i = 0; i < n; ++i) fields[i] = static_cast<float>(share) * std::min(1.0f, 1.6f * part.v[i]);
    lay<4>(fields.data(), w, h, rgb, {0, 0, width, height, width, height}, [](float* p, const float* f) {
        for (int c = 0; c < 3; ++c) p[c] += f[0] * (f[1 + c] - p[c]);
    });
}

void restore_fields(const RestoreNumbers& n, const float* seen, const float* made, int w, int h, float* fields,
                    RestoreCurve& curve, std::vector<float>* full) {
    const Lab s = lab_of(seen, w, h), m = lab_of(made, w, h);
    curve = rising_curve(s.l, m.l, n.steps);

    const Plane* x[3] = {&s.l, &s.a, &s.b};
    const Plane* y[2] = {&m.a, &m.b};
    const int r = n.radius;
    // every neighbourhood's means, then the photo's own covariances and the output's with it
    Plane mx[3], cov[6], my[2], cxy[2][3];
    constexpr int kPair[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
    for (int i = 0; i < 3; ++i) mx[i] = box(*x[i], r);
    for (int k = 0; k < 6; ++k) cov[k] = box(product(*x[kPair[k][0]], *x[kPair[k][1]]), r);
    for (int o = 0; o < 2; ++o) {
        my[o] = box(*y[o], r);
        for (int i = 0; i < 3; ++i) cxy[o][i] = box(product(*y[o], *x[i]), r);
    }
    Plane c[kRestoreFields];
    for (Plane& p : c) p = Plane(w, h);
    const double e2 = n.eps * n.eps;
    each(w, h, [&](size_t i) {
        const double u[3] = {mx[0].v[i], mx[1].v[i], mx[2].v[i]};
        double C[6];
        for (int k = 0; k < 6; ++k) C[k] = cov[k].v[i] - u[kPair[k][0]] * u[kPair[k][1]];
        C[0] += e2, C[3] += e2, C[5] += e2;
        // the inverse of a symmetric 3 x 3 matrix, positive definite because of eps
        const double i00 = C[3] * C[5] - C[4] * C[4], i01 = C[2] * C[4] - C[1] * C[5], i02 = C[1] * C[4] - C[2] * C[3];
        const double i11 = C[0] * C[5] - C[2] * C[2], i12 = C[1] * C[2] - C[0] * C[4], i22 = C[0] * C[3] - C[1] * C[1];
        const double det = C[0] * i00 + C[1] * i01 + C[2] * i02;
        for (int o = 0; o < 2; ++o) {
            double v[3];
            for (int k = 0; k < 3; ++k) v[k] = cxy[o][k].v[i] - my[o].v[i] * u[k];
            v[1 + o] += e2;  // without evidence the photo keeps its own colour
            const double A[3] = {(i00 * v[0] + i01 * v[1] + i02 * v[2]) / det, (i01 * v[0] + i11 * v[1] + i12 * v[2]) / det,
                                 (i02 * v[0] + i12 * v[1] + i22 * v[2]) / det};
            for (int k = 0; k < 3; ++k) c[o * 4 + k].v[i] = A[k];
            c[o * 4 + 3].v[i] = my[o].v[i] - (A[0] * u[0] + A[1] * u[1] + A[2] * u[2]);
        }
    });
    for (Plane& p : c) p = box(p, r);
    if (n.remainder > 0)
        for (int o = 0; o < 2; ++o) {
            Plane left(w, h);
            const Plane* f = c + o * 4;
            each(w, h, [&](size_t i) {
                left.v[i] = y[o]->v[i] - (f[0].v[i] * s.l.v[i] + f[1].v[i] * s.a.v[i] + f[2].v[i] * s.b.v[i] + f[3].v[i]);
            });
            left = soft(left, n.remainder);
            each(w, h, [&](size_t i) { c[o * 4 + 3].v[i] += left.v[i]; });
        }

    if (full) full->resize(static_cast<size_t>(w) * h * kRestoreFields);
    const int fw = restore_field_side(w), fh = restore_field_side(h);
    for (int k = 0; k < kRestoreFields; ++k) {
        const Plane& p = c[k];
        if (full)
            for (size_t i = 0; i < p.v.size(); ++i) (*full)[p.v.size() * k + i] = static_cast<float>(p.v[i] * n.saturation);
        const Plane small = by_area(p, fw, fh);
        for (size_t i = 0; i < small.v.size(); ++i) fields[small.v.size() * k + i] = static_cast<float>(small.v[i] * n.saturation);
    }
}

void restore_apply(const float* fields, int fw, int fh, const RestoreCurve& curve, float weight, float keep_tint, float* rgb,
                   const FieldRect& r) {
    if (weight == 0.0f) return;
    const float tint = weight * (1.0f - keep_tint);
    lay<kRestoreFields>(fields, fw, fh, rgb, r, [&](float* p, const float* f) {
        const CutPixel in(p);
        float fy, a, b;
        lab_from_srgb(in.q[0], in.q[1], in.q[2], fy, a, b);
        const float l = 116.0f * fy - 16.0f, l2 = on_curve(curve, l);
        const float a2 = f[0] * l + f[1] * a + f[2] * b + f[3], b2 = f[4] * l + f[5] * a + f[6] * b + f[7];
        srgb_from_lab_open((l + weight * (l2 - l) + 16.0f) / 116.0f, a + tint * (a2 - a), b + tint * (b2 - b), p);
        in.add_rest(p);
    });
}

void take_grain(std::vector<uint8_t>& px, int w, int h, double level) {
    constexpr int kReach = 7, kPatch = 2;
    const size_t n = static_cast<size_t>(w) * h;
    std::vector<uint8_t> grey(n);
    for (size_t i = 0; i < n; ++i) grey[i] = static_cast<uint8_t>((px[i * 3] + px[i * 3 + 1] + px[i * 3 + 2] + 1) / 3);
    const std::vector<uint8_t> around = median(grey, w, h, 1);
    for (size_t i = 0; i < n; ++i)  // a single pixel that stands out has no surroundings to be found by
        if (const int off = around[i] - grey[i]; std::abs(off) > 3 * level) {
            grey[i] = around[i];
            for (int c = 0; c < 3; ++c) px[i * 3 + c] = static_cast<uint8_t>(std::clamp(px[i * 3 + c] + off, 0, 255));
        }
    // with a border, so that no neighbour has to be looked for
    constexpr int kBorder = kReach + kPatch;
    const int gw = w + 2 * kBorder;
    std::vector<int16_t> g(static_cast<size_t>(gw) * (h + 2 * kBorder));
    for (int y = 0; y < h + 2 * kBorder; ++y)
        for (int x = 0; x < gw; ++x) g[static_cast<size_t>(y) * gw + x] = grey[static_cast<size_t>(std::clamp(y - kBorder, 0, h - 1)) * w + std::clamp(x - kBorder, 0, w - 1)];
    const std::vector<uint8_t> in = px;
    const float all = static_cast<float>(level * level);
    rows(h, [&](int y) {
        for (int x = 0; x < w; ++x) {
            const int16_t* const here = g.data() + static_cast<size_t>(y + kBorder) * gw + x + kBorder;
            float sum[3] = {}, weights = 0;
            for (int dy = std::max(-kReach, -y); dy <= std::min(kReach, h - 1 - y); ++dy)
                for (int dx = std::max(-kReach, -x); dx <= std::min(kReach, w - 1 - x); ++dx) {
                    const int16_t* const there = here + static_cast<ptrdiff_t>(dy) * gw + dx;
                    int d = 0;
                    for (int v = -kPatch; v <= kPatch; ++v)
                        for (int u = -kPatch; u <= kPatch; ++u) {
                            const int e = here[v * gw + u] - there[v * gw + u];
                            d += e * e;
                        }
                    const float m = d / static_cast<float>((2 * kPatch + 1) * (2 * kPatch + 1)), f = std::exp(-std::max(m - all, 0.0f) / all);
                    const uint8_t* p = in.data() + (static_cast<size_t>(y + dy) * w + x + dx) * 3;
                    for (int c = 0; c < 3; ++c) sum[c] += f * p[c];
                    weights += f;
                }
            for (int c = 0; c < 3; ++c) px[(static_cast<size_t>(y) * w + x) * 3 + c] = static_cast<uint8_t>(sum[c] / weights + 0.5f);
        }
    });
}

void hold_mean_light(const float* before, float* drawn, int w, int h) {
    auto mean = [&](const float* rgb) {
        std::vector<double> line(h);
        rows(h, [&](int y) {
            for (int x = 0; x < w; ++x) {
                const float* p = rgb + (static_cast<size_t>(y) * w + x) * 3;
                float fy, a, b;
                lab_from_srgb(unit(p[0]), unit(p[1]), unit(p[2]), fy, a, b);
                line[y] += fy;
            }
        });
        double sum = 0;
        for (const double v : line) sum += v;
        return sum / (static_cast<double>(w) * h);
    };
    const float off = static_cast<float>(mean(before) - mean(drawn));
    rows(h, [&](int y) {
        float* p = drawn + static_cast<size_t>(y) * w * 3;
        for (int x = 0; x < w; ++x, p += 3) {
            float fy, a, b;
            lab_from_srgb(unit(p[0]), unit(p[1]), unit(p[2]), fy, a, b);
            srgb_from_lab(std::clamp(fy + off, 16.0f / 116.0f, 1.0f), a, b, p);
        }
    });
}

void without_colours(std::vector<uint8_t>& px, int w, int h) {
    rows(h, [&](int y) {
        uint8_t* p = px.data() + static_cast<size_t>(y) * w * 3;
        for (int x = 0; x < w; ++x, p += 3) {
            float fy, a, b, grey[3];
            lab_from_srgb(p[0] / 255.0f, p[1] / 255.0f, p[2] / 255.0f, fy, a, b);
            srgb_from_lab(fy, 0.0f, 0.0f, grey);
            for (int c = 0; c < 3; ++c) p[c] = static_cast<uint8_t>(unit(grey[c]) * 255.0f + 0.5f);
        }
    });
}

void take_lines(float* light, float* drawn, int w, int h) {
    constexpr double kTones = 24;                    // what is broader than this stays as `drawn` has it
    constexpr int kNear = 16, kReach = 28;           // where they disagree is told in this neighbourhood, and taken with this much around it
    constexpr double kAgree = 5.5, kDisagree = 7.5;  // L*, the mean difference there: skin stays below, letters are above
    constexpr int kColour = 12, kBorder = 6;
    constexpr double kSoft = 30, kFrom = 2, kTo = 7;  // L*
    hold_light(drawn, kTones, light, w, h);
    Lab own = lab_of(drawn, w, h);
    Plane to(w, h), off(w, h);
    each(w, h, [&](size_t i) {
        float fy, a, b;
        lab_from_srgb(unit(light[i * 3]), unit(light[i * 3 + 1]), unit(light[i * 3 + 2]), fy, a, b);
        to.v[i] = 116.0 * fy - 16.0, off.v[i] = std::abs(to.v[i] - own.l.v[i]);
    });
    Plane share = box(off, kNear);
    each(w, h, [&](size_t i) { share.v[i] = fade(share.v[i], kAgree, kDisagree); });
    if (*std::max_element(share.v.begin(), share.v.end()) <= 0) return;  // they agree
    share = box(widest(share, kReach), kReach / 2);
    // Two drawings of one blur do not put every border at the same place. Where their lightness differs, a colour goes with the
    // lightness it had: in every neighbourhood a line through both (solve), read at the new lightness.
    off = box(off, kBorder);
    for (Plane* c : {&own.a, &own.b}) {
        const Line l = solve(own.l, *c, kColour, kSoft);
        each(w, h, [&](size_t i) { c->v[i] += share.v[i] * fade(off.v[i], kFrom, kTo) * (l.a.v[i] * to.v[i] + l.b.v[i] - c->v[i]); });
    }
    each(w, h, [&](size_t i) {
        if (!(share.v[i] > 0)) return;  // stays as it is, bit for bit
        const double l = own.l.v[i] + share.v[i] * (to.v[i] - own.l.v[i]);
        srgb_from_lab(static_cast<float>((l + 16.0) / 116.0), static_cast<float>(own.a.v[i]), static_cast<float>(own.b.v[i]), drawn + i * 3);
    });
}

void hold_strength(const float* before, float* drawn, int w, int h) {
    const int k = std::max(1, std::max(w, h) / 128), cw = (w + k - 1) / k, ch = (h + k - 1) / k;
    auto strength = [&](const float* rgb) {  // of cells, so that coloured grain does not count
        std::vector<double> line(ch);
        rows(ch, [&](int cy) {
            for (int cx = 0; cx < cw; ++cx) {
                double a = 0, b = 0;
                int n = 0;
                for (int y = cy * k; y < std::min(h, (cy + 1) * k); ++y)
                    for (int x = cx * k; x < std::min(w, (cx + 1) * k); ++x, ++n) {
                        const float* p = rgb + (static_cast<size_t>(y) * w + x) * 3;
                        float fy, pa, pb;
                        lab_from_srgb(unit(p[0]), unit(p[1]), unit(p[2]), fy, pa, pb);
                        a += pa, b += pb;
                    }
                line[cy] += std::hypot(a, b) / n;
            }
        });
        double sum = 0;
        for (const double v : line) sum += v;
        return sum;
    };
    const double had = strength(before), has = strength(drawn);
    if (!(has > had)) return;
    const float share = static_cast<float>(had / has);
    rows(h, [&](int y) {
        float* p = drawn + static_cast<size_t>(y) * w * 3;
        for (int x = 0; x < w; ++x, p += 3) {
            float fy, a, b;
            lab_from_srgb(unit(p[0]), unit(p[1]), unit(p[2]), fy, a, b);
            srgb_from_lab(fy, a * share, b * share, p);
        }
    });
}

}  // namespace srup
