// Soft parts of a 4x result (srup.h, srup_soft_blur, srup_soft_compare, srup_soft_apply): the arithmetic, once for the card (soft_kernels.cu) and
// for the processor (soft_mix.cpp). Every step is a struct with its pictures and an operator()(x, y) that works out one value of its result, so
// both only have to go over all of them, in any order. The same bits on both: each product, sum, quotient and root is rounded by itself, in the
// order written here. No CUDA headers: the processor's unit tests include it.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define SOFT_BOTH __host__ __device__ __forceinline__
#else
#define SOFT_BOTH inline
#pragma fp_contract(off)
#endif

namespace srup::soft {

#ifdef __CUDA_ARCH__  // nvcc would make one step of a product and a sum
SOFT_BOTH float mul(float a, float b) { return __fmul_rn(a, b); }
SOFT_BOTH float add(float a, float b) { return __fadd_rn(a, b); }
SOFT_BOTH float sub(float a, float b) { return __fsub_rn(a, b); }
SOFT_BOTH float over(float a, float b) { return __fdiv_rn(a, b); }
SOFT_BOTH float root(float a) { return __fsqrt_rn(a); }
#else
SOFT_BOTH float mul(float a, float b) { return a * b; }
SOFT_BOTH float add(float a, float b) { return a + b; }
SOFT_BOTH float sub(float a, float b) { return a - b; }
SOFT_BOTH float over(float a, float b) { return a / b; }
SOFT_BOTH float root(float a) { return std::sqrt(a); }
#endif
SOFT_BOTH float least(float a, float b) { return a < b ? a : b; }
SOFT_BOTH float most(float a, float b) { return a > b ? a : b; }
SOFT_BOTH float size_of(float a) { return a < 0.0f ? -a : a; }
SOFT_BOTH float within(float a, float lo, float hi) { return a > lo ? (a < hi ? a : hi) : lo; }  // not a number: lo
SOFT_BOTH float hypotenuse(float a, float b) { return root(add(mul(a, a), mul(b, b))); }
SOFT_BOTH float smooth(float a) {
    const float t = within(a, 0.0f, 1.0f);
    return mul(mul(t, t), sub(3.0f, mul(2.0f, t)));
}
SOFT_BOTH int clamped(int i, int n) { return i < 0 ? 0 : i >= n ? n - 1 : i; }
// The third root of a number above 0, by Newton's steps: pow and cbrt are other numbers on the card.
SOFT_BOTH float third_root(float a) {
    float y = most(a, 1.0f);  // from above it falls to the root: by a third each time until it is near
    for (int i = 0; i < 40; ++i) {
        const float next = over(add(mul(2.0f, y), over(a, mul(y, y))), 3.0f);
        if (!(next < y)) break;
        y = next;
    }
    return y;
}

// ---- the enlarging by 2 -----------------------------------------------------------------------------------------------------------------------

// Bicubic (a = -0.75), half-pixel centers: a pixel lies a quarter to the left or to the right of one of the small picture. The sum is 1 exactly.
SOFT_BOTH float cubic_weight(bool odd, int k) {
    const float w = odd ? (k == 0 ? -0.10546875f : k == 1 ? 0.87890625f : k == 2 ? 0.26171875f : -0.03515625f)
                        : (k == 0 ? -0.03515625f : k == 1 ? 0.26171875f : k == 2 ? 0.87890625f : -0.10546875f);
    return w;
}
SOFT_BOTH int cubic_first(int x) { return x / 2 - ((x & 1) ? 1 : 2); }  // the first of the four small pixels for the large pixel x

// ---- laying the soft pixels over the 4x result ------------------------------------------------------------------------------------------------

constexpr int kSoftCell = 8;               // pixels of the 4x result
constexpr float kLeastWeight = 0.004f;     // below it nothing changes
constexpr int kWhiteMean = 60;
// The grain: white noise, a sum of eight numbers of 4 bits, through [1 4 1] both ways, which is a Gaussian of 0.6 pixels. Times this its fine part (what a
// Gaussian of 1.5 pixels takes out of it) has a spread of one level: 1 / (255 * 194.42326).
constexpr float kGrainStep = 2.01702647773e-05f;

SOFT_BOTH uint32_t stir(uint32_t h) {
    h ^= h >> 16, h *= 0x85ebca6bu;
    h ^= h >> 13, h *= 0xc2b2ae35u;
    return h ^ (h >> 16);
}
SOFT_BOTH uint32_t grain_row(uint32_t seed, int y) { return stir(stir(seed + 0x9e3779b9u) + static_cast<uint32_t>(y) * 0x9e3779b1u); }
SOFT_BOTH int white(uint32_t row, int x) {
    const uint32_t h = stir(row + static_cast<uint32_t>(x) * 0x9e3779b9u), two = (h & 0x0f0f0f0fu) + ((h >> 4) & 0x0f0f0f0fu);
    return static_cast<int>((two * 0x01010101u) >> 24) - kWhiteMean;
}
SOFT_BOTH int grain_at(uint32_t seed, int x, int y) {
    int sum = 0;
    for (int j = -1; j <= 1; ++j) {
        const uint32_t row = grain_row(seed, y + j);
        const int line = white(row, x - 1) + 4 * white(row, x) + white(row, x + 1);
        sum += j ? line : 4 * line;
    }
    return sum;
}

// The two cells of n around the middle of pixel x, and how far it lies between them, in sixteenths (they are odd: no rounding).
struct Cells {
    int a, b;
    float t;
};
SOFT_BOTH Cells cells_at(int x, int n) {
    const int u = 2 * x + 9;  // 16 more than it is, so that it is above 0
    Cells c;
    c.a = clamped(u / 16 - 1, n), c.b = clamped(u / 16, n);
    c.t = static_cast<float>(u % 16) * 0.0625f;
    return c;
}
SOFT_BOTH float between(float a, float b, float t) { return add(a, mul(sub(b, a), t)); }

// How much grain a lightness of 0..1 has, 1 in the middle tones: both upscales make little of it near black and almost none in white (the median of 14
// photos), where an even grain would show as dirt. Straight lines between nine points, 32 levels apart.
SOFT_BOTH float grain_by(float light) {
    static constexpr float by[9] = {0.1f, 0.62f, 0.92f, 1.0f, 1.0f, 0.82f, 0.56f, 0.3f, 0.04f};
    const float p = mul(within(light, 0.0f, 1.0f), 7.96875f);  // 255 / 32
    const int i = static_cast<int>(p);
    return add(by[i], mul(sub(by[i + 1], by[i]), sub(p, static_cast<float>(i))));
}
SOFT_BOTH float light_of(const float* rgb) { return add(add(mul(0.299f, rgb[0]), mul(0.587f, rgb[1])), mul(0.114f, rgb[2])); }

// The new value: the enlarged one, which has its tone already, with its grain, laid over `was` with the weight m. What is not a number stays as it
// was: a card and a processor would make other bits of it.
SOFT_BOTH float laid(float was, float large, float grain, float m) {
    const float sum = add(large, grain);
    const float now = add(was, mul(sub(within(sum, 0.0f, 1.0f), was), m));
    return sum == sum && now == now ? now : was;
}

// One pixel of a piece, in place. The pictures hold at least what the piece needs.
struct Lay {
    float* rgb;  // the piece
    size_t stride;
    int left, top;  // of it in the 4x result
    const float* twice;
    size_t twice_stride;
    int twice_x, twice_y, full_w, full_h;  // where `twice` begins in the 2x result, and the size of that
    const float *mask, *grain, *tone;      // cells; tone: 3 for each
    size_t cell_stride;                    // in cells
    int cell_x, cell_y, grid_w, grid_h;    // where they begin in the grid, and the size of that
    uint32_t seed;
    SOFT_BOTH void operator()(int px, int py) const {
        const int x = left + px, y = top + py;
        const Cells h = cells_at(x, grid_w), v = cells_at(y, grid_h);
        const size_t ra = static_cast<size_t>(v.a - cell_y) * cell_stride, rb = static_cast<size_t>(v.b - cell_y) * cell_stride;
        const size_t aa = ra + (h.a - cell_x), ab = ra + (h.b - cell_x), ba = rb + (h.a - cell_x), bb = rb + (h.b - cell_x);
        const float m = between(between(mask[aa], mask[ab], h.t), between(mask[ba], mask[bb], h.t), v.t);
        if (!(m >= kLeastWeight)) return;
        const float g = between(between(grain[aa], grain[ab], h.t), between(grain[ba], grain[bb], h.t), v.t);
        const float noise = mul(static_cast<float>(grain_at(seed, x, y)), mul(g, kGrainStep));
        const int fx = cubic_first(x), fy = cubic_first(y);
        float* const p = rgb + static_cast<size_t>(py) * stride + static_cast<size_t>(px) * 3;
        float now[3];
        for (int c = 0; c < 3; ++c) {
            float large = 0.0f;
            for (int j = 0; j < 4; ++j) {
                const float* row = twice + static_cast<size_t>(clamped(fy + j, full_h) - twice_y) * twice_stride + c;
                float line = 0.0f;
                for (int i = 0; i < 4; ++i) line = add(line, mul(cubic_weight(x & 1, i), row[static_cast<size_t>(clamped(fx + i, full_w) - twice_x) * 3]));
                large = add(large, mul(cubic_weight(y & 1, j), line));
            }
            const float t = between(between(tone[3 * aa + c], tone[3 * ab + c], h.t), between(tone[3 * ba + c], tone[3 * bb + c], h.t), v.t);
            now[c] = add(large, t);
        }
        const float fine = mul(noise, grain_by(light_of(now)));
        for (int c = 0; c < 3; ++c) p[c] = laid(p[c], now[c], fine, m);
    }
};

// ---- blur and compare: planes of float, rows without gaps, lightness in levels of 0..255 ------------------------------------------------------

constexpr int kMostTaps = 247;  // the widest Gaussian: 35 cells, 123 to each side
struct Taps {
    int reach = 0;
    float k[kMostTaps] = {};
};

SOFT_BOTH float pixel(float v) { return within(v, 0.0f, 1.0f); }  // one that is not a number would go on into all cells around it
struct Luma {  // of a picture 0..1
    const float* rgb;
    float* out;
    int w;
    SOFT_BOTH void operator()(int x, int y) const {
        const float* p = rgb + (static_cast<size_t>(y) * w + x) * 3;
        out[static_cast<size_t>(y) * w + x] = mul(add(add(mul(0.299f, pixel(p[0])), mul(0.587f, pixel(p[1]))), mul(0.114f, pixel(p[2]))), 255.0f);
    }
};
struct Means {  // of each cell of 8 x 8 pixels, for each channel; w: of the picture
    const float* rgb;
    float* out;
    int w;
    SOFT_BOTH void operator()(int cx, int cy) const {
        const float* p = rgb + (static_cast<size_t>(cy) * w + cx) * (3 * kSoftCell);
        float s[3] = {0.0f, 0.0f, 0.0f};
        for (int y = 0; y < kSoftCell; ++y, p += static_cast<size_t>(w) * 3)
            for (int x = 0; x < kSoftCell; ++x)
                for (int c = 0; c < 3; ++c) s[c] = add(s[c], pixel(p[3 * x + c]));
        float* const o = out + (static_cast<size_t>(cy) * (w / kSoftCell) + cx) * 3;
        for (int c = 0; c < 3; ++c) o[c] = mul(s[c], 1.0f / (kSoftCell * kSoftCell));
    }
};
struct Halve {  // w: of the result
    const float* in;
    float* out;
    int w;
    SOFT_BOTH void operator()(int x, int y) const {
        const float *a = in + (static_cast<size_t>(y) * 2 * w + x) * 2, *b = a + static_cast<size_t>(2) * w;
        out[static_cast<size_t>(y) * w + x] = mul(add(add(add(a[0], a[1]), b[0]), b[1]), 0.25f);
    }
};
struct Double {  // w, h: of the picture that is enlarged
    const float* in;
    float* out;
    int w, h;
    SOFT_BOTH void operator()(int x, int y) const {
        const int fx = cubic_first(x), fy = cubic_first(y);
        float v = 0.0f;
        for (int j = 0; j < 4; ++j) {
            const float* row = in + static_cast<size_t>(clamped(fy + j, h)) * w;
            float line = 0.0f;
            for (int i = 0; i < 4; ++i) line = add(line, mul(cubic_weight(x & 1, i), row[clamped(fx + i, w)]));
            v = add(v, mul(cubic_weight(y & 1, j), line));
        }
        out[static_cast<size_t>(y) * 2 * w + x] = v;
    }
};
struct Filter {  // along the rows, or down the columns; past the edge the edge's value goes on, or there is nothing
    Taps t;
    const float* in;
    float* out;
    int w, h;
    bool down, nothing;
    SOFT_BOTH void operator()(int x, int y) const {
        const int n = down ? h : w, at = down ? y : x;
        const size_t step = down ? static_cast<size_t>(w) : 1;
        const float* const line = down ? in + x : in + static_cast<size_t>(y) * w;
        float s = 0.0f;
        for (int i = -t.reach; i <= t.reach; ++i) {
            const int q = at + i;
            if (nothing && (q < 0 || q >= n)) continue;
            s = add(s, mul(t.k[i + t.reach], line[static_cast<size_t>(clamped(q, n)) * step]));
        }
        out[static_cast<size_t>(y) * w + x] = s;
    }
};
struct Slope {  // how steep, from the slopes across and down; `out` may be one of them
    const float *across, *down;
    float* out;
    int w;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        out[i] = hypotenuse(across[i], down[i]);
    }
};
struct Mean {  // of each block of side x side pixels, a power of two; w: of the picture; blocks: of them in a row
    const float* in;
    float* out;
    int w, side, blocks;
    SOFT_BOTH void operator()(int bx, int by) const {
        const float* p = in + (static_cast<size_t>(by) * w + bx) * side;
        float s = 0.0f;
        for (int y = 0; y < side; ++y, p += w)
            for (int x = 0; x < side; ++x) s = add(s, p[x]);
        out[static_cast<size_t>(by) * blocks + bx] = over(s, static_cast<float>(side * side));
    }
};
struct Fine {  // of each block the spread of picture - soft
    const float *in, *soft;
    float* out;
    int w, side, blocks;
    SOFT_BOTH void operator()(int bx, int by) const {
        const size_t at = (static_cast<size_t>(by) * w + bx) * side;
        const float *p = in + at, *q = soft + at;
        float s = 0.0f, ss = 0.0f;
        for (int y = 0; y < side; ++y, p += w, q += w)
            for (int x = 0; x < side; ++x) {
                const float d = sub(p[x], q[x]);
                s = add(s, d), ss = add(ss, mul(d, d));
            }
        const float n = static_cast<float>(side * side), m = over(s, n);
        out[static_cast<size_t>(by) * blocks + bx] = root(most(sub(over(ss, n), mul(m, m)), 0.0f));
    }
};
// The edges in a cell: the points where the picture is steeper than beside them across the edge. A step blurred by s, seen through a Gaussian
// a, has the steepness A / sqrt(2 pi (s^2 + a^2)); from two of them, a and b, comes s. Sums of s^-3 with its weight, and of the weights.
struct Edges {
    const float *once, *second, *across, *down;  // steepness through a and through b, and the slopes through b
    float *value, *weight;
    int w, h, side;
    float aa, bb, from;  // a^2, b^2; the least steepness
    SOFT_BOTH void operator()(int cx, int cy) const {
        float sv = 0.0f, sw = 0.0f;
        for (int y = cy * side; y < (cy + 1) * side; ++y)
            for (int x = cx * side; x < (cx + 1) * side; ++x) {
                if (x < 3 || y < 3 || x >= w - 3 || y >= h - 3) continue;
                const ptrdiff_t i = static_cast<ptrdiff_t>(y) * w + x;
                const float g = second[i];
                if (!(g > from)) continue;
                const float sx = size_of(across[i]), sy = size_of(down[i]);
                const ptrdiff_t next = sy <= mul(0.41421356f, sx) ? 1 : sx <= mul(0.41421356f, sy) ? w : mul(across[i], down[i]) > 0.0f ? w + 1 : w - 1;
                if (!(g >= second[i + next] && g >= second[i - next])) continue;
                const float r = over(once[i], most(g, 1e-6f)), rr = most(mul(r, r), 1.0001f);
                const float s = within(root(within(over(sub(bb, mul(rr, aa)), sub(rr, 1.0f)), 0.16f, 64.0f)), 0.4f, 8.0f), k = least(g, 25.0f);
                sv = add(sv, mul(k, over(1.0f, mul(mul(s, s), s)))), sw = add(sw, k);
            }
        const size_t c = static_cast<size_t>(cy) * (w / side) + cx;
        value[c] = sv, weight[c] = sw;
    }
};
struct Gather {  // sum += in * k
    const float* in;
    float* sum;
    int w;
    float k;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        sum[i] = add(sum[i], mul(k, in[i]));
    }
};
struct Sigma {  // of the blur, from the sums; little: the weight of 0.5 pixels, which counts where there is no edge far and wide
    const float *value, *weight;
    float* out;
    int w;
    float little, unit;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        out[i] = over(over(1.0f, third_root(over(add(value[i], mul(little, 8.0f)), add(weight[i], little)))), unit);
    }
};
SOFT_BOTH float still_soft(float twice) { return smooth(over(sub(twice, 0.36f), 0.16f)); }
struct Softer {  // where the 2x result is softer than the 4x one, and soft enough
    const float *twice, *large;
    float* out;
    int w;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        out[i] = mul(smooth(over(sub(over(twice[i], large[i]), 1.35f), 0.5f)), smooth(over(sub(twice[i], 0.42f), 0.2f)));
    }
};
struct Grown {  // the most of 11 x 11 cells, as far as the 2x result is soft there
    const float *in, *twice;
    float* out;
    int w, h;
    SOFT_BOTH void operator()(int x, int y) const {
        float v = 0.0f;
        for (int j = y - 5; j <= y + 5; ++j)
            for (int i = x - 5; i <= x + 5; ++i)
                if (i >= 0 && j >= 0 && i < w && j < h) v = most(v, in[static_cast<size_t>(j) * w + i]);
        const size_t i = static_cast<size_t>(y) * w + x;
        out[i] = least(v, still_soft(twice[i]));
    }
};
struct Share {  // cut to 0..1, in place
    float* v;
    int w;
    SOFT_BOTH void operator()(int x, int y) const { v[static_cast<size_t>(y) * w + x] = within(v[static_cast<size_t>(y) * w + x], 0.0f, 1.0f); }
};
struct Minus {
    const float *a, *b;
    float* out;
    int w;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        out[i] = sub(a[i], b[i]);
    }
};
struct Detail {  // of each cell of 4 x 4 pixels the mean size of in - soft
    const float *in, *soft;
    float* out;
    int w;
    SOFT_BOTH void operator()(int cx, int cy) const {
        const size_t at = (static_cast<size_t>(cy) * w + cx) * 4;
        const float *p = in + at, *q = soft + at;
        float s = 0.0f;
        for (int y = 0; y < 4; ++y, p += w, q += w)
            for (int x = 0; x < 4; ++x) s = add(s, size_of(sub(p[x], q[x])));
        out[static_cast<size_t>(cy) * (w / 4) + cx] = mul(s, 0.0625f);
    }
};

}  // namespace srup::soft
