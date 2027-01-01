// The steps of the masks of strokes (src/app/TouchMerge.cpp) on a card. What they give is the same as there to the last bit, but for the outline along the edges
// of the photo (Solve, Outline), whose sums run in another order. Steps as in finish_math.h.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "soft_math.h"

namespace srup::finish {

SOFT_BOTH double times(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}
SOFT_BOTH double plus(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dadd_rn(a, b);
#else
    return a + b;
#endif
}
SOFT_BOTH float length(float a, float b) { return sqrtf(soft::add(soft::mul(a, a), soft::mul(b, b))); }

struct Votes {  // 1 where a map of the network, stretched over the picture, says more than `least`
    const float* map;
    uint8_t* out;
    int side, w, h;
    float least;
    SOFT_BOTH static void at(int i, int n, int side, int& a, int& b, float& t) {
        double v = (i + 0.5) * side / n - 0.5;
        v = v < 0.0 ? 0.0 : v > side - 1.0 ? side - 1.0 : v;
        a = static_cast<int>(v) < side - 2 ? static_cast<int>(v) : side - 2, b = a + 1;
        t = static_cast<float>(v - a);
    }
    SOFT_BOTH static float mix(float p, float q, float t) { return soft::add(soft::mul(p, 1.0f - t), soft::mul(q, t)); }
    SOFT_BOTH void operator()(int x, int y) const {
        int x0, x1, y0, y1;
        float fx, fy;
        at(x, w, side, x0, x1, fx), at(y, h, side, y0, y1, fy);
        const float *const p = map + static_cast<size_t>(y0) * side, *const q = map + static_cast<size_t>(y1) * side;
        out[static_cast<size_t>(y) * w + x] = mix(mix(p[x0], p[x1], fx), mix(q[x0], q[x1], fx), fy) > least;
    }
};
struct Around {  // one pixel more, or less, to each of the four sides; what is outside the picture neither adds nor takes away
    const uint8_t* on;
    uint8_t* out;
    int w, h;
    bool less;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        const uint8_t v = on[i], l = x > 0 ? on[i - 1] : v, r = x + 1 < w ? on[i + 1] : v, u = y > 0 ? on[i - w] : v, d = y + 1 < h ? on[i + w] : v;
        out[i] = less ? v & l & r & u & d : v | l | r | u | d;
    }
};
struct Beyond {  // where the square of the way is more than this
    const float* way;
    uint8_t* out;
    int w;
    float r2;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        out[i] = way[i] > r2;
    }
};
struct Fade {
    const float* way;
    float* out;
    int w;
    float feather;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        const float v = soft::within(1.0f - sqrtf(way[i]) / feather, 0.0f, 1.0f);
        out[i] = v * v * (3.0f - 2.0f * v);
    }
};
constexpr int kSmoothTaps = 32;
struct SmoothTo {  // d c b a | a b c d | d c b a
    const float* v;
    float* out;
    int w, h, reach;
    bool down;
    float k[kSmoothTaps + 1];
    SOFT_BOTH static int mirror(int i, int n) {
        const int m = ((i % (2 * n)) + 2 * n) % (2 * n);
        return m < n ? m : 2 * n - 1 - m;
    }
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t at = static_cast<size_t>(y) * w;
        float sum = v[at + x] * k[0];
        for (int i = 1; i <= reach; ++i) {
            const float a = down ? v[static_cast<size_t>(mirror(y - i, h)) * w + x] : v[at + mirror(x - i, w)];
            const float b = down ? v[static_cast<size_t>(mirror(y + i, h)) * w + x] : v[at + mirror(x + i, w)];
            sum = soft::add(sum, soft::mul(k[i], soft::add(a, b)));
        }
        out[at + x] = sum;
    }
};
struct Moved {  // five planes one after the other: da, db, oa, ob, d
    float* v;
    size_t n;
    int w;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        v[4 * n + i] = length(v[i], v[n + i]);
    }
};
struct Counts {  // TakenFor: what went the same way, and what of that is of the thing
    const float* v;  // of Moved
    size_t n;
    const uint8_t *own, *thing;
    uint8_t *same, *counts;
    int w;
    bool known;
    double ma, mb;
    float M, a0, b0, a1, b1, way, far, other, alike;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        const float da = v[i], db = v[n + i], oa = v[2 * n + i], ob = v[3 * n + i], d = v[4 * n + i];
        bool s = plus(times(da, ma), times(db, mb)) > static_cast<double>(way * d * M);
        bool c = s && d > far && length(oa - a0, ob - b0) < other;
        if (known && thing[i] && d > far && length(soft::add(oa, da) - a1, soft::add(ob, db) - b1) < alike) s = c = true;
        same[i] = s, counts[i] = c || own[i];
    }
};
struct SquareTo {  // the mean, or the largest, of 2 r + 1 pixels one way, as far as they are in the picture
    const float* v;
    float* out;
    int w, h, r;
    bool down, most;
    SOFT_BOTH void operator()(int x, int y) const {
        const int at = down ? y : x, size = down ? h : w, from = at - r > 0 ? at - r : 0, to = at + r < size - 1 ? at + r : size - 1;
        const auto value = [&](int i) { return down ? v[static_cast<size_t>(i) * w + x] : v[static_cast<size_t>(y) * w + i]; };
        float s = most ? value(from) : 0.0f;
        for (int i = from; i <= to; ++i) {
            const float q = value(i);
            s = most ? (q > s ? q : s) : soft::add(s, q);
        }
        out[static_cast<size_t>(y) * w + x] = most ? s : s / static_cast<float>(to - from + 1);
    }
};

// The outline along the edges of the photo: a guided filter with its colors (LayAlongEdges).
struct Products {  // 0..2: the photo; 3: the mask; 4..9: rr rg rb gg gb bb; 10..12: each color times the mask
    const float* rgb;  // interleaved
    const uint8_t* on;
    float* v;
    size_t n;
    int w;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        const float *const c = rgb + 3 * i, m = on[i] ? 1.0f : 0.0f;
        const float all[13] = {c[0], c[1], c[2], m, c[0] * c[0], c[0] * c[1], c[0] * c[2], c[1] * c[1], c[1] * c[2], c[2] * c[2], c[0] * m, c[1] * m, c[2] * m};
        for (int k = 0; k < 13; ++k) v[k * n + i] = all[k];
    }
};
struct BoxTo {  // the mean of 2 r + 1 pixels one way
    const float* v;
    float* out;
    int w, h, r;
    bool down;
    SOFT_BOTH void operator()(int x, int y) const {
        const int at = down ? y : x, size = down ? h : w, from = at - r > 0 ? at - r : 0, to = at + r < size - 1 ? at + r : size - 1;
        double sum = 0.0;
        for (int i = from; i <= to; ++i) sum += down ? v[static_cast<size_t>(i) * w + x] : v[static_cast<size_t>(y) * w + i];
        out[static_cast<size_t>(y) * w + x] = static_cast<float>(sum / (to - from + 1));
    }
};
struct Solve {  // the first four planes become what the photo's colors are multiplied with, and what is added
    float* v;
    size_t n;
    int w;
    SOFT_BOTH void operator()(int x, int y) const {
        float* const q = v + static_cast<size_t>(y) * w + x;
        constexpr double kEven = 1e-4;
        const double R = q[0], G = q[n], B = q[2 * n], m = q[3 * n];
        const double rr = q[4 * n] - R * R + kEven, rg = q[5 * n] - R * G, rb = q[6 * n] - R * B, gg = q[7 * n] - G * G + kEven, gb = q[8 * n] - G * B, bb = q[9 * n] - B * B + kEven;
        const double p = q[10 * n] - R * m, s = q[11 * n] - G * m, t = q[12 * n] - B * m;
        const double a = gg * bb - gb * gb, b = rb * gb - rg * bb, c = rg * gb - rb * gg, d = rr * bb - rb * rb, e = rg * rb - rr * gb, f = rr * gg - rg * rg;
        const double det = rr * a + rg * b + rb * c, by = 1 / (det > 1e-18 ? det : 1e-18);
        const double ar = (a * p + b * s + c * t) * by, ag = (b * p + d * s + e * t) * by, ab = (c * p + e * s + f * t) * by;
        q[0] = static_cast<float>(ar), q[n] = static_cast<float>(ag), q[2 * n] = static_cast<float>(ab), q[3 * n] = static_cast<float>(m - ar * R - ag * G - ab * B);
    }
};
struct Outline {
    const float *v, *rgb, *outside, *inside;
    float* out;
    size_t n;
    int w;
    float far2;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        const float said = v[i] * rgb[3 * i] + v[n + i] * rgb[3 * i + 1] + v[2 * n + i] * rgb[3 * i + 2] + v[3 * n + i];
        out[i] = outside[i] > far2 ? 0.0f : inside[i] > far2 ? 1.0f : soft::within((said - 0.3f) / 0.4f, 0.0f, 1.0f);
    }
};

}  // namespace srup::finish
