// The joining of tiles (srup_job_blend with a card): the arithmetic, once for the card (blend_kernels.cu) and for the processor (job_card.cpp). Each step
// is a struct with an operator()(x, y) that works out one pixel, in any order. The values are those of job.cpp, seam_texture.cpp and wavelet.cpp, to the
// last bit: every product, sum, quotient and root is rounded by itself, in the order that is written there. Everything lies over one piece of the
// result: planes of w x h, one float a pixel; a step begins at x0, y0 in it.
#pragma once

#include <cstddef>
#include <cstdint>

#include "merge_tile.h"
#include "soft_math.h"

namespace srup::join {

using soft::add, soft::mul, soft::over, soft::root, soft::sub;

SOFT_BOTH float cut(float v, float most = 1.0f) {  // std::min(std::max(v, 0), most)
    const float low = v < 0.0f ? 0.0f : v;
    return most < low ? most : low;
}
SOFT_BOTH int between(int i, int lo, int hi) { return i < lo ? lo : i > hi ? hi : i; }

union Bits {
    uint32_t u;
    float f;
};
SOFT_BOTH float value_of(uint16_t h, bool f16) {  // of a stored tile: (v + 1) / 2
    Bits b;
    b.u = static_cast<uint32_t>(h) << 16;
    if (f16) {
        const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16, exp = (h >> 10) & 0x1fu, man = h & 0x3ffu;
        if (exp == 0) b.f = mul(static_cast<float>(man), sign ? -5.9604644775390625e-8f : 5.9604644775390625e-8f);
        else b.u = sign | (exp == 31 ? 0x7f800000u : (exp + 112u) << 23) | (man << 13);
    }
    return mul(add(b.f, 1.0f), 0.5f);
}

struct Taps4 {  // CubicTaps, its places from the first pixel that was sent on
    int idx[4];
    float w[4];
};
SOFT_BOTH float enlarged(const float* plane, int row, const Taps4& tx, const Taps4& ty) {
    float all = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const float* r = plane + static_cast<size_t>(ty.idx[i]) * row;
        float s = mul(r[tx.idx[0]], tx.w[0]);
        for (int k = 1; k < 4; ++k) s = add(s, mul(r[tx.idx[k]], tx.w[k]));
        all = i == 0 ? mul(s, ty.w[0]) : add(all, mul(s, ty.w[i]));
    }
    return cut(all);
}

// tile_tones.cpp: hold::bilinear_at and field_row, TileTones::row, mask_weight
constexpr int kCell = 8;
struct Place {
    int a, b;
    float f;
};
SOFT_BOTH Place place(int i, int in, int out) {
    const float s = sub(mul(over(static_cast<float>(in), static_cast<float>(out)), add(static_cast<float>(i), 0.5f)), 0.5f), from = 0.0f < s ? s : 0.0f;
    Place p;
    p.a = static_cast<int>(from) < in - 1 ? static_cast<int>(from) : in - 1, p.b = p.a + 1 < in - 1 ? p.a + 1 : in - 1;
    p.f = sub(from, static_cast<float>(p.a));
    return p;
}
SOFT_BOTH float mix(float a, float b, float t) { return add(a, mul(sub(b, a), t)); }
SOFT_BOTH float field_at(const float* v, int w, int h, int x, int y) {
    const Place py = place(y, h, h * kCell), px = place(x, w, w * kCell);
    const float *a = v + static_cast<size_t>(py.a) * w, *b = v + static_cast<size_t>(py.b) * w;
    return mix(mix(a[px.a], a[px.b], px.f), mix(b[px.a], b[px.b], px.f), py.f);
}
SOFT_BOTH float mask_of(const MaskPart& p, const float* values, int px, int py) {
    const float u = sub(mul(add(static_cast<float>(p.tile_x + px), 0.5f), over(static_cast<float>(p.mask_w), static_cast<float>(p.out_w))), 0.5f);
    const float v = sub(mul(add(static_cast<float>(p.tile_y + py), 0.5f), over(static_cast<float>(p.mask_h), static_cast<float>(p.out_h))), 0.5f);
    const int x0 = mask_at(u, p.mask_w), y0 = mask_at(v, p.mask_h);
    const int x1 = x0 + 1 < p.mask_w ? x0 + 1 : x0, y1 = y0 + 1 < p.mask_h ? y0 + 1 : y0;
    const float fx = u <= 0 ? 0.0f : sub(u, static_cast<float>(x0)), fy = v <= 0 ? 0.0f : sub(v, static_cast<float>(y0));
    const float *a = values + static_cast<long long>(y0 - p.y) * p.w - p.x, *b = values + static_cast<long long>(y1 - p.y) * p.w - p.x;
    return mix(mix(a[x0], a[x1], fx), mix(b[x0], b[x1], fx), fy);
}

struct Field {  // what is added to a tile; now null: nothing
    const float *now, *was, *mask;  // was null: it has no mask
    int w, h, left, top;            // of the fields; where in the tile the step begins
    MaskPart part;
    SOFT_BOTH float at(int x, int y) const {
        const float n = field_at(now, w, h, left + x, top + y);
        if (!was) return n;
        const float o = field_at(was, w, h, left + x, top + y), m = mask_of(part, mask, left + x, top + y);
        return m <= 0.0f ? o : m >= 1.0f ? n : add(o, mul(sub(n, o), m));
    }
};

// ---- the values of one tile, as floats ----
struct Stored {  // of the tile's own pixels, or of its grain
    const uint16_t* px;    // [3, .., row], what was sent
    const int8_t* grain;   // or this, [.., row]
    int row;
    size_t sent;  // of a plane
    bool f16;
    float grain_step;
    Field field;
    float* out;
    int w, x0, y0;
    size_t n;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t e = static_cast<size_t>(y) * row + x, i = static_cast<size_t>(y0 + y) * w + x0 + x;
        if (grain) {
            out[i] = out[n + i] = out[2 * n + i] = mul(static_cast<float>(grain[e]), grain_step);
            return;
        }
        const float light = field.now ? field.at(x, y) : 0.0f;
        for (int c = 0; c < 3; ++c) {
            const float v = value_of(px[c * sent + e], f16);
            out[c * n + i] = field.now ? cut(add(v, light)) : v;
        }
    }
};
struct Bicubic {  // of the photo, enlarged
    const float* photo;  // [3, .., row]
    int row;
    size_t sent;
    const Taps4 *across, *down;  // for each column and row of the step
    float* out;
    int w, x0, y0;
    size_t n;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y0 + y) * w + x0 + x;
        for (int c = 0; c < 3; ++c) out[c * n + i] = enlarged(photo + c * sent, row, across[x], down[y]);
    }
};

// ---- their weighted sum ----
struct Put {
    const float *value, *across, *down;  // the weights, for each column and row of the step
    float *sum, *weight, *first;
    uint8_t* any;
    int w, x0, y0;
    size_t n;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y0 + y) * w + x0 + x;
        const float by = mul(down[y], across[x]);
        for (int c = 0; c < 3; ++c) {
            const float v = value[c * n + i];
            if (!any[i]) first[c * n + i] = v;
            sum[c * n + i] = add(sum[c * n + i], mul(v, by));
        }
        any[i] = 1;
        weight[i] = add(weight[i], by);
    }
};
struct Missing {
    uint8_t* missing;
    int w, x0, y0;
    SOFT_BOTH void operator()(int x, int y) const { missing[static_cast<size_t>(y0 + y) * w + x0 + x] = 1; }
};
struct Finish {
    float* sum;
    const float *weight, *first;
    const uint8_t *any, *missing;
    bool area, partial;
    int w;
    size_t n;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        if (!any[i]) return;
        if (partial && weight[i] == 0.0f && missing[i]) {
            for (int c = 0; c < 3; ++c) sum[c * n + i] = first[c * n + i];
        } else if (!area || missing[i]) {
            const float d = weight[i] > 0.0f ? weight[i] : 1e-6f;
            for (int c = 0; c < 3; ++c) sum[c * n + i] = over(sum[c * n + i], d);
        }
    }
};

// ---- the seams' fine detail (seam_texture.cpp) ----
constexpr int kMostTaps = 15;
struct Luma {
    const float* rgb;
    float* out;
    int w, x0, y0;
    size_t n;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y0 + y) * w + x0 + x;
        out[i] = add(add(mul(rgb[i], 0.299f), mul(rgb[n + i], 0.587f)), mul(rgb[2 * n + i], 0.114f));
    }
};
struct Blur {  // one way; beyond lo and hi the last pixel goes on
    const float* in;
    float* out;
    int w, x0, y0, reach;
    bool down;
    int lo, hi;  // the first and the last row, or column
    float k[kMostTaps + 1];
    SOFT_BOTH void operator()(int x, int y) const {
        const int px = x0 + x, py = y0 + y;
        float a = mul(in[static_cast<size_t>(py) * w + px], k[0]);
        for (int i = 1; i <= reach; ++i) {
            const float *p, *q;
            if (down) p = in + static_cast<size_t>(between(py - i, lo, hi)) * w + px, q = in + static_cast<size_t>(between(py + i, lo, hi)) * w + px;
            else p = in + static_cast<size_t>(py) * w + between(px - i, lo, hi), q = in + static_cast<size_t>(py) * w + between(px + i, lo, hi);
            a = add(a, mul(add(*p, *q), k[i]));
        }
        out[static_cast<size_t>(py) * w + px] = a;
    }
};
struct Fine {  // the square of what a blur took
    const float* of;
    float* low;
    int w, x0, y0;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y0 + y) * w + x0 + x;
        const float d = sub(of[i], low[i]);
        low[i] = mul(d, d);
    }
};
struct Want {
    const float *energy, *across, *down;
    float* sum;
    int w, x0, y0;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y0 + y) * w + x0 + x;
        sum[i] = add(sum[i], mul(energy[i], mul(down[y], across[x])));
    }
};
struct Gain {
    const float* wanted;
    float* gain;
    int w, x0, y0;
    SOFT_BOTH void operator()(int x, int y) const {
        constexpr float small = 2e-5f, most = 1.6f;
        const size_t i = static_cast<size_t>(y0 + y) * w + x0 + x;
        const float r = root(over(add(wanted[i], small), add(gain[i], small))), up = r < 1.0f ? 1.0f : r;
        gain[i] = most < up ? most : up;
    }
};
struct Raise {
    const float *of, *low, *gain;
    float* out;
    int w, x0, y0;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y0 + y) * w + x0 + x;
        out[i] = cut(add(low[i], mul(sub(of[i], low[i]), gain[i])));
    }
};
struct Box {
    int x, y, w, h;
    SOFT_BOTH bool has(int px, int py) const { return px >= x && px < x + w && py >= y && py < y + h; }
};
struct Take {  // in a seam, and not near a tile that is not there
    const Box* boxes;
    int seams, unknown;  // so many of the ones, then of the others
    const float* from;
    float* to;
    int w, x0, y0;
    size_t n;
    SOFT_BOTH void operator()(int x, int y) const {
        const int px = x0 + x, py = y0 + y;
        bool in = false;
        for (int k = 0; k < seams && !in; ++k) in = boxes[k].has(px, py);
        for (int k = seams; k < seams + unknown && in; ++k) in = !boxes[k].has(px, py);
        if (!in) return;
        const size_t i = static_cast<size_t>(py) * w + px;
        for (int c = 0; c < 3; ++c) to[c * n + i] = from[c * n + i];
    }
};

// ---- Flash's color step (wavelet.cpp), over the rectangle x0, y0, rw x rh ----
struct Less {
    const float *a, *b;
    float* out;  // a - b, three planes
    int w, x0, y0;
    size_t n;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y0 + y) * w + x0 + x;
        for (int c = 0; c < 3; ++c) out[c * n + i] = sub(a[c * n + i], b[c * n + i]);
    }
};
struct Three {  // a quarter, a half, a quarter, r apart
    const float* in;
    float* out;
    int w, x0, y0, rw, rh, r;
    bool down, last;  // last: added to out, and cut
    size_t n;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y0 + y) * w + x0 + x;
        const size_t a = down ? static_cast<size_t>(y0 + between(y - r, 0, rh - 1)) * w + x0 + x : static_cast<size_t>(y0 + y) * w + x0 + between(x - r, 0, rw - 1);
        const size_t b = down ? static_cast<size_t>(y0 + between(y + r, 0, rh - 1)) * w + x0 + x : static_cast<size_t>(y0 + y) * w + x0 + between(x + r, 0, rw - 1);
        for (int c = 0; c < 3; ++c) {
            const float* p = in + c * n;
            const float v = add(add(mul(0.25f, p[a]), mul(0.5f, p[i])), mul(0.25f, p[b]));
            out[c * n + i] = last ? cut(add(out[c * n + i], v)) : v;
        }
    }
};

// ---- in the format that is asked for ----
struct Pack {
    const float* rgb;
    int w, x0, y0;
    size_t n;
    int bytes, row;  // of a pixel: 3, 4 (BGRA) or 12; pixels in a row of `out`
    uint8_t* out;
    SOFT_BOTH uint8_t byte(float v) const { return static_cast<uint8_t>(cut(mul(v, 255.0f), 255.0f)); }
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y0 + y) * w + x0 + x, o = static_cast<size_t>(y) * row + x;
        const float r = rgb[i], g = rgb[n + i], b = rgb[2 * n + i];
        if (bytes == 12) {
            float* f = reinterpret_cast<float*>(out) + 3 * o;
            f[0] = r, f[1] = g, f[2] = b;
        } else if (bytes == 4) {
            uint8_t* q = out + 4 * o;
            q[0] = byte(b), q[1] = byte(g), q[2] = byte(r), q[3] = 255;
        } else {
            uint8_t* q = out + 3 * o;
            q[0] = byte(r), q[1] = byte(g), q[2] = byte(b);
        }
    }
};

}  // namespace srup::join
