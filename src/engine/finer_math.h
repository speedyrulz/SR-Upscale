// What becomes of a tile that a picture was drawn in once more (finer.h, match_tile.h, regular_lines.h): the arithmetic, once for the card (finer_kernels.cu)
// and for the processor. As in soft_math.h: a step is a struct whose operator()(x, y) works out one value or a few, and both give the same bits. The filter
// with a second derivative and the sums of squares are those of between_math.h. Planes are w x h floats, one color each; `places` are every 8th pixel.
#pragma once

#include <cstring>

#include "between_math.h"
#include "waves.h"
#include "common.h"
#ifdef __CUDACC__
#include <cuda_fp16.h>
#endif

namespace srup::finer_steps {

using between_passes::mirrored;
using soft::add;
using soft::between;
using soft::least;
using soft::most;
using soft::mul;
using soft::over;
using soft::root;
using soft::sub;
using soft::within;

constexpr int kPlace = 8;
constexpr int kBlurs = 9;           // 0 to 1.6
constexpr int kReach = 40;          // of the widest filter
constexpr int kBands = 3;           // of the grain
constexpr int kNoise = 512;         // the noise repeats
constexpr int kCalm = 13, kCalmAt = 33;  // places each way, and which of them, by strength: the 0.2 quantile
constexpr float kDetailKept = 0.92f, kFade = 30.0f / 255.0f;
constexpr int kSide = 128, kStep = kSide / 2, kHalf = kSide / 2 + 1, kRings = 10;  // the squares of regular_lines.h
constexpr size_t kSquare = static_cast<size_t>(kSide) * kSide;
constexpr float kOver = 2.2f, kNear = 1.3f, kLeast = 0.7f, kNothing = 1e-9f;

SOFT_BOTH uint32_t bits_of(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    return u;
}
SOFT_BOTH float from_bits(uint32_t u) {
    float v;
    memcpy(&v, &u, 4);
    return v;
}

// ---- numbers of the model -----------------------------------------------------------------------------------------------------------------------

SOFT_BOTH float decoded(uint16_t h, bool f16) {
    if (!f16) return from_bits(static_cast<uint32_t>(h) << 16);
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16, rest = h & 0x7fffu;
    if (rest >= 0x7c00u) return from_bits(sign | 0x7f800000u | ((rest & 0x3ffu) << 13));
    if (rest < 0x0400u) return mul(static_cast<float>(rest), sign ? -5.9604644775390625e-8f : 5.9604644775390625e-8f);
    return from_bits(sign | ((rest << 13) + 0x38000000u));
}
SOFT_BOTH uint16_t encoded(float v, bool f16) {
    if (f16) {
#ifdef __CUDA_ARCH__
        const __half h = __float2half_rn(v);
        uint16_t b;
        memcpy(&b, &h, 2);
        return b;
#else
        return f64_to_f16(v);
#endif
    }
    uint32_t u = bits_of(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// ---- made smaller ------------------------------------------------------------------------------------------------------------------------------

// For each pixel of a side: the first one it is made of, how many, and their weights, `width` places apart.
struct Taps {
    const int *first, *count;
    const float* weight;
    int width;
};
struct Made {  // -1..1 in 16 bits, as 0..1
    const uint16_t* p;
    bool f16;
    SOFT_BOTH float operator[](size_t i) const { return mul(add(decoded(p[i], f16), 1.0f), 0.5f); }
};
struct Plain {
    const float* p;
    SOFT_BOTH float operator[](size_t i) const { return p[i]; }
};
template <typename From>
struct LessAcross {
    From from;
    Taps taps;
    float* out;
    int from_w, w;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t at = static_cast<size_t>(y) * from_w + taps.first[x];
        const float* k = taps.weight + static_cast<size_t>(x) * taps.width;
        float s = 0.0f;
        for (int i = 0; i < taps.count[x]; ++i) s = add(s, mul(from[at + i], k[i]));
        out[static_cast<size_t>(y) * w + x] = s;
    }
};
struct LessDown {
    const float* in;
    Taps taps;
    float* out;
    int w;
    SOFT_BOTH void operator()(int x, int y) const {
        const float *p = in + static_cast<size_t>(taps.first[y]) * w + x, *k = taps.weight + static_cast<size_t>(y) * taps.width;
        float s = 0.0f;
        for (int i = 0; i < taps.count[y]; ++i) s = add(s, mul(p[static_cast<size_t>(i) * w], k[i]));
        out[static_cast<size_t>(y) * w + x] = s;
    }
};

// ---- single pixels -----------------------------------------------------------------------------------------------------------------------------

struct Clip {
    float* v;
    int w;
    SOFT_BOTH void operator()(int x, int y) const {
        float& p = v[static_cast<size_t>(y) * w + x];
        p = within(p, 0.0f, 1.0f);
    }
};
struct Bytes3 {  // the picture
    const uint8_t* rgb;
    float *r, *g, *b;
    int w;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        r[i] = over(static_cast<float>(rgb[3 * i]), 255.0f), g[i] = over(static_cast<float>(rgb[3 * i + 1]), 255.0f), b[i] = over(static_cast<float>(rgb[3 * i + 2]), 255.0f);
    }
};
struct Less {
    const float *a, *b;
    float* out;
    int w;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        out[i] = sub(a[i], b[i]);
    }
};
struct More {
    const float *a, *b;
    float* out;
    int w;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        out[i] = add(a[i], b[i]);
    }
};
struct Light {
    const float *r, *g, *b;
    float* out;
    int w;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        out[i] = add(add(mul(0.299f, r[i]), mul(0.587f, g[i])), mul(0.114f, b[i]));
    }
};

// ---- a Gauss filter ----------------------------------------------------------------------------------------------------------------------------

struct Filter {
    int reach;
    float k[kReach + 1];  // the one half
};
struct FilterAcross {
    Filter f;
    const float* in;
    float* out;
    int w;
    SOFT_BOTH void operator()(int x, int y) const {
        const float* row = in + static_cast<size_t>(y) * w;
        float s = mul(f.k[0], row[x]);
        for (int i = 1; i <= f.reach; ++i) s = add(s, mul(f.k[i], add(row[mirrored(x - i, w)], row[mirrored(x + i, w)])));
        out[static_cast<size_t>(y) * w + x] = s;
    }
};
struct FilterDown {
    Filter f;
    const float* in;
    float* out;
    int w, h;
    SOFT_BOTH const float* row(int y) const { return in + static_cast<size_t>(mirrored(y, h)) * w; }
    SOFT_BOTH void operator()(int x, int y) const {
        float s = mul(f.k[0], row(y)[x]);
        for (int i = 1; i <= f.reach; ++i) s = add(s, mul(f.k[i], add(row(y - i)[x], row(y + i)[x])));
        out[static_cast<size_t>(y) * w + x] = s;
    }
};

// ---- how soft ----------------------------------------------------------------------------------------------------------------------------------

// From the sums of the rows: the spread in the squares around the places, or without `sum` the mean square.
struct Around {
    const float *sum, *squares;
    float* out;
    int places, reach, h;
    float share;  // 1 / the pixels of a square
    SOFT_BOTH void operator()(int x, int y) const {
        float a = 0.0f, b = 0.0f;
        for (int i = y * kPlace - reach; i <= y * kPlace + reach; ++i) {
            const size_t k = static_cast<size_t>(mirrored(i, h)) * places + x;
            if (sum) a = add(a, sum[k]);
            b = add(b, squares[k]);
        }
        const float mean = mul(a, share), square = mul(b, share);
        out[static_cast<size_t>(y) * places + x] = sum ? root(most(sub(square, mul(mean, mean)), 0.0f)) : square;
    }
};
// The least blur, in steps, at which the tile has no more detail than it is to have. has: kBlurs times `cells` values.
struct LeastBlur {
    const float *want, *has;
    float* out;
    int places;
    size_t cells;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * places + x;
        const float limit = mul(kDetailKept, want[i]);
        float before = has[i], blur = 0.0f;
        if (before > limit) {
            blur = static_cast<float>(kBlurs - 1);
            for (int k = 1; k < kBlurs; ++k) {
                const float here = least(before, has[k * cells + i]);
                if (!(here > limit)) {
                    blur = add(static_cast<float>(k - 1), within(over(sub(before, limit), most(sub(before, here), 1e-9f)), 0.0f, 1.0f));
                    break;
                }
                before = here;
            }
        }
        out[i] = blur;
    }
};
// The value for a pixel, evenly between the places.
struct Even {
    const float* v;
    int w, h;  // places
    SOFT_BOTH float operator()(int x, int y) const {
        const int x0 = x / kPlace, y0 = y / kPlace, x1 = x0 + 1 < w ? x0 + 1 : x0, y1 = y0 + 1 < h ? y0 + 1 : y0;
        const float *a = v + static_cast<size_t>(y0) * w, *b = v + static_cast<size_t>(y1) * w, fx = mul(static_cast<float>(x % kPlace), 0.125f);
        return between(between(a[x0], a[x1], fx), between(b[x0], b[x1], fx), mul(static_cast<float>(y % kPlace), 0.125f));
    }
};
// The pixels whose blur lies between those of two pictures, `step` and one more.
struct Soften {
    Even blur;
    const float *a, *b;
    float* out;
    int w, step, last;
    SOFT_BOTH void operator()(int x, int y) const {
        const float at = blur(x, y);
        int k = static_cast<int>(at);
        if (k > last) k = last;
        if (k != step) return;
        const size_t i = static_cast<size_t>(y) * w + x;
        out[i] = between(a[i], b[i], least(sub(at, static_cast<float>(k)), 1.0f));
    }
};

// ---- grain -------------------------------------------------------------------------------------------------------------------------------------

// How strong a band is where it is calm: from its mean squares. The value by its bits, three at a time: seven or fewer in each of eight counts.
struct Calm {
    const float* square;
    float* out;
    int w, h;
    SOFT_BOTH void operator()(int x, int y) const {
        uint32_t found = 0, left = kCalmAt;
        for (int shift = 30; shift >= 0; shift -= 3) {
            uint64_t many = 0;  // 8 bits for each: there are 169 values
            for (int j = -(kCalm / 2); j <= kCalm / 2; ++j) {
                const float* row = square + static_cast<size_t>(mirrored(y + j, h)) * w;
                for (int i = -(kCalm / 2); i <= kCalm / 2; ++i) {
                    const uint32_t v = bits_of(row[mirrored(x + i, w)]) >> shift;
                    if ((v >> 3) == found) many += uint64_t{1} << (8 * (v & 7));
                }
            }
            uint32_t digit = 0;
            for (; digit < 7; ++digit) {
                const uint32_t n = static_cast<uint32_t>(many >> (8 * digit)) & 0xff;
                if (left < n) break;
                left -= n;
            }
            found = (found << 3) | digit;
        }
        out[static_cast<size_t>(y) * w + x] = root(most(from_bits(found), 0.0f));
    }
};
// What is missing, in strengths of the plain noise.
struct Missing {
    const float *theirs, *mine;
    float* out;
    int w;
    float plain;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        out[i] = over(root(most(sub(mul(theirs[i], theirs[i]), mul(mine[i], mine[i])), 0.0f)), plain);
    }
};
struct Grain {
    Even strength[kBands];
    const float* noise;  // kNoise x kNoise for each band
    const float* light;
    float* out;
    int w, left, top;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x, n = static_cast<size_t>((top + y) & (kNoise - 1)) * kNoise + static_cast<size_t>((left + x) & (kNoise - 1));
        float s = 0.0f;
        for (int b = 0; b < kBands; ++b) s = add(s, mul(strength[b](x, y), noise[static_cast<size_t>(b) * kNoise * kNoise + n]));
        out[i] = mul(s, within(over(least(light[i], sub(1.0f, light[i])), kFade), 0.0f, 1.0f));
    }
};

// ---- regular lines: squares, one below the other -----------------------------------------------------------------------------------------------

struct Squares {
    int across;  // of them beside each other
    SOFT_BOTH int left(int i) const { return (i % across - 1) * kStep; }
    SOFT_BOTH int top(int i) const { return (i / across - 1) * kStep; }
};
// Both pictures at once, as the real and the imaginary part; at the places from which Turn begins.
struct Gather {
    const float *P, *V, *window;
    const int* from;
    Wave* out;
    Squares at;
    int w, h;
    SOFT_BOTH void operator()(int x, int row) const {
        const int i = row / kSide, y = row % kSide;
        const size_t p = static_cast<size_t>(mirrored(at.top(i) + y, h)) * w + mirrored(at.left(i) + x, w);
        const float k = mul(window[y], window[x]);
        Wave& z = out[i * kSquare + static_cast<size_t>(from[y]) * kSide + from[x]];
        z.re = mul(P[p], k), z.im = mul(V[p], k);
    }
};
// One pair of a row's or a column's kSide values, as Waves has them.
struct Turn {
    Wave* z;
    const Wave* turn;
    int half;
    bool down, back;
    SOFT_BOTH void operator()(int pair, int row) const {
        const int i = pair % half, first = pair / half * 2 * half + i, line = row % kSide;
        Wave* const s = z + (row / kSide) * kSquare;
        Wave &p = down ? s[static_cast<size_t>(first) * kSide + line] : s[static_cast<size_t>(line) * kSide + first];
        Wave &q = down ? s[static_cast<size_t>(first + half) * kSide + line] : s[static_cast<size_t>(line) * kSide + first + half];
        const Wave t = turn[i * (kSide / 2 / half)];
        const float im = back ? -t.im : t.im;
        const float re_ = sub(mul(q.re, t.re), mul(q.im, im)), im_ = add(mul(q.re, im), mul(q.im, t.re));
        q.re = sub(p.re, re_), q.im = sub(p.im, im_), p.re = add(p.re, re_), p.im = add(p.im, im_);
    }
};
// What the two pictures have at one frequency.
SOFT_BOTH void apart(const Wave* square, int x, int y, Wave& u, Wave& v) {
    const Wave p = square[static_cast<size_t>(y) * kSide + x], q = square[static_cast<size_t>((kSide - y) % kSide) * kSide + (kSide - x) % kSide];
    u.re = mul(0.5f, add(p.re, q.re)), u.im = mul(0.5f, sub(p.im, q.im));
    v.re = mul(0.5f, add(p.im, q.im)), v.im = mul(0.5f, sub(q.re, p.re));
}
struct Amplitudes {  // kHalf for each row
    const Wave* z;
    float *a, *b;
    SOFT_BOTH void operator()(int x, int row) const {
        Wave u, v;
        apart(z + (row / kSide) * kSquare, x, row % kSide, u, v);
        const size_t i = static_cast<size_t>(row) * kHalf + x;
        a[i] = root(add(mul(u.re, u.re), mul(u.im, u.im))), b[i] = root(add(mul(v.re, v.re), mul(v.im, v.im)));
    }
};
// What is to be added at each frequency; the picture is real, so the other half follows. `out` is zero before.
struct Hold {
    const Wave* z;
    const float *a, *b, *qa, *qb;  // quantiles: kRings for each square
    const int *ring, *from;        // ring: -1 where there is none
    Wave* out;
    SOFT_BOTH void operator()(int x, int row) const {
        const int r = ring[static_cast<size_t>(row % kSide) * kHalf + x];
        if (r < 0) return;
        const int i = row / kSide, y = row % kSide;
        const float *as = a + static_cast<size_t>(i) * kSide * kHalf, now = b[static_cast<size_t>(row) * kHalf + x], ha = qa[i * kRings + r], hb = qb[i * kRings + r];
        const float all = mul(kOver, hb);
        if (!(now > all)) return;
        float s = 0.0f;
        for (int j = -1; j <= 1; ++j)
            for (int k = -1; k <= 1; ++k) {
                const int n = x + k, m = y + j;  // (beyond the half, the same amplitude lies opposite)
                const bool there = n >= 0 && n < kHalf;
                s = most(s, as[static_cast<size_t>(((there ? m : -m) + 2 * kSide) % kSide) * kHalf + (there ? n : n < 0 ? -n : kSide - n)]);
            }
        const float limit = most(all, mul(mul(kNear, most(over(hb, most(ha, kNothing)), kLeast)), s));
        if (!(now > limit)) return;
        Wave u, v;
        const float g = sub(over(limit, now), 1.0f);
        apart(z + i * kSquare, x, y, u, v);
        v.re = mul(v.re, g), v.im = mul(v.im, g);
        Wave* const to = out + i * kSquare;
        to[static_cast<size_t>(from[y]) * kSide + from[x]] = v;
        if (x > 0 && x < kHalf - 1) {
            v.im = -v.im;
            to[static_cast<size_t>(from[(kSide - y) % kSide]) * kSide + from[kSide - x]] = v;
        }
    }
};
// The four squares over a pixel together.
struct Join {
    const Wave* z;
    const float* window;
    float* out;
    int w, across;
    SOFT_BOTH void operator()(int x, int y) const {
        float s = 0.0f;
        for (int j = y / kStep; j <= y / kStep + 1; ++j)
            for (int k = x / kStep; k <= x / kStep + 1; ++k) {
                const int sy = y - (j - 1) * kStep, sx = x - (k - 1) * kStep;
                s = add(s, mul(z[(static_cast<size_t>(j) * across + k) * kSquare + static_cast<size_t>(sy) * kSide + sx].re, over(mul(window[sy], window[sx]), static_cast<float>(kSide * kSide))));
            }
        out[static_cast<size_t>(y) * w + x] = s;
    }
};

// ---- as it is kept -----------------------------------------------------------------------------------------------------------------------------

struct Keep {
    const float *r, *g, *b, *grain;
    uint16_t* out;  // the three colors, then the grain, a byte for each pixel
    int w;
    size_t n;
    float step;  // of the grain
    bool f16;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        const float v[3] = {r[i], g[i], b[i]};
        for (int c = 0; c < 3; ++c) out[c * n + i] = encoded(sub(mul(within(v[c], 0.0f, 1.0f), 2.0f), 1.0f), f16);
        const float s = within(over(grain[i], step), -127.0f, 127.0f);
        reinterpret_cast<int8_t*>(out + 3 * n)[i] = static_cast<int8_t>(nearbyintf(s));
    }
};

}  // namespace srup::finer_steps
