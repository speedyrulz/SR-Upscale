#include "adapter_fields.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <thread>

#include "cielab.h"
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

void adapter_pass_input(const float* rgb, int width, int height, int w, int h, SeenAs as, float* out) {
    if (width < 1 || height < 1 || w < 1 || h < 1) throw std::invalid_argument("adapter pass: empty picture");
    std::vector<uint8_t> px(static_cast<size_t>(width) * height * 3);
    rows(height, [&](int y) {
        const size_t a = static_cast<size_t>(y) * width * 3;
        for (size_t i = a; i < a + static_cast<size_t>(width) * 3; ++i) px[i] = static_cast<uint8_t>(unit(rgb[i]) * 255.0f + 0.5f);
    });
    px = resize8(px, width, height, w, h, std::max(width, height) < std::max(w, h));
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
        float fy, a, b;
        lab_from_srgb(unit(p[0]), unit(p[1]), unit(p[2]), fy, a, b);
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
        if (p[0] == p[1] && p[1] == p[2] && std::fabs(a) < 0.01f && std::fabs(b) < 0.01f)
            p[0] = p[1] = p[2] = unit(lin_srgb(lab_finv(fy2)));
        else
            srgb_from_lab(fy2, a, b, p);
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
        float fy, a, b;
        lab_from_srgb(unit(p[0]), unit(p[1]), unit(p[2]), fy, a, b);
        const float l = 116.0f * fy - 16.0f, l2 = on_curve(curve, l);
        const float a2 = f[0] * l + f[1] * a + f[2] * b + f[3], b2 = f[4] * l + f[5] * a + f[6] * b + f[7];
        srgb_from_lab((l + weight * (l2 - l) + 16.0f) / 116.0f, a + tint * (a2 - a), b + tint * (b2 - b), p);
    });
}

}  // namespace srup
