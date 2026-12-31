// A painted color closer to the picked one (srup.h, "color match"): the arithmetic, once for the card (match_kernels.cu) and for the processor
// (color_match.cpp). As soft_math.h: every step is a struct with its planes and an operator()(x, y) that works out one value, so both only have to go
// over all of them, in any order. The two agree to within rounding, not bit for bit. No CUDA headers: the processor's unit tests include it.
//   Lightness is L*, 0..100; colors are a* and b*. A plane has w x h values, row by row.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#ifndef __CUDACC__
#include <atomic>
#endif

#ifdef __CUDACC__
#define MATCH_BOTH __host__ __device__ __forceinline__
#else
#define MATCH_BOTH inline
#endif

namespace srup::match {

MATCH_BOTH float within(float v, float lo, float hi) { return v > lo ? (v < hi ? v : hi) : lo; }  // not a number: lo
MATCH_BOTH int held(int i, int n) { return i < 0 ? 0 : i >= n ? n - 1 : i; }
MATCH_BOTH float smooth(float t) { return t * t * (3.0f - 2.0f * t); }
MATCH_BOTH void bump(int* p) {
#if defined(__CUDA_ARCH__)
    atomicAdd(p, 1);
#elif defined(__CUDACC__)
    ++*p;  // (never runs: the processor's steps are compiled in color_match.cpp)
#else
    std::atomic_ref<int>(*p).fetch_add(1, std::memory_order_relaxed);
#endif
}

// ---- sRGB, 0..1, and the lightness (cielab.h has the same numbers) ----------------------------------------------------------------------------

MATCH_BOTH float to_linear(float c) { return c > 0.04045f ? powf((c + 0.055f) / 1.055f, 2.4f) : c / 12.92f; }
MATCH_BOTH float to_srgb(float l) { return l > 0.0031308f ? 1.055f * powf(l, 1.0f / 2.4f) - 0.055f : 12.92f * l; }
MATCH_BOTH float light_of(float y) { return 116.0f * (y > 0.008856f ? cbrtf(y) : 7.787f * y + 16.0f / 116.0f) - 16.0f; }
MATCH_BOTH float y_of(float light) {
    const float f = (light + 16.0f) / 116.0f;
    return f > 0.206893f ? f * f * f : (f - 16.0f / 116.0f) / 7.787f;
}
// How light a pixel gets: a gamma curve on L*, so that black and white stay.
MATCH_BOTH float curved(float light, float gamma) { return 100.0f * powf(within(light, 0.01f, 100.0f) / 100.0f, gamma); }
// The mask for the lightness made steeper.
MATCH_BOTH float steeper(float m) { return within((m - 0.15f) / 0.7f, 0.0f, 1.0f); }

// ---- planes -----------------------------------------------------------------------------------------------------------------------------------

// What the colors will be laid on: srup_paint_apply takes the mean of the three first, so the tint of a print is no lightness.
MATCH_BOTH float mean_of(const float* p) { return within((p[0] + p[1] + p[2]) / 3.0f, 0.0f, 1.0f); }

struct Light {  // of an sRGB picture
    const float* rgb;
    float* out;
    int w;
    MATCH_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        out[i] = light_of(to_linear(mean_of(rgb + 3 * i)));
    }
};

// The sums over a row of what a thing changed by: a*, b* and the number of its pixels. Over 1 x h.
struct Change {
    const float *before, *after;
    const uint8_t* on;
    float* out;  // 3 for a row
    int w, h;
    MATCH_BOTH void operator()(int, int y) const {
        const size_t n = static_cast<size_t>(w) * h, row = static_cast<size_t>(y) * w;
        float a = 0.0f, b = 0.0f, count = 0.0f;
        for (size_t i = row; i < row + w; ++i)
            if (on[i]) a += after[i] - before[i], b += after[n + i] - before[n + i], count += 1.0f;
        out[3 * y] = a, out[3 * y + 1] = b, out[3 * y + 2] = count;
    }
};

struct Along {  // the part of the change in the direction (ua, ub)
    const float *before, *after;
    float* out;
    int w, h;
    float ua, ub;
    MATCH_BOTH void operator()(int x, int y) const {
        const size_t n = static_cast<size_t>(w) * h, i = static_cast<size_t>(y) * w + x;
        out[i] = (after[i] - before[i]) * ua + (after[n + i] - before[n + i]) * ub;
    }
};

constexpr int kBins = 8192;
struct Count {  // for a median: how often each value is there, of the pixels of a thing
    const float* v;
    const uint8_t* on;
    int* bins;
    float lo, hi;
    int w;
    MATCH_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        if (on[i]) bump(bins + static_cast<int>(within((v[i] - lo) / (hi - lo) * kBins, 0.0f, kBins - 1.0f)));
    }
};

struct Share {  // 0..1
    const float* v;
    float* out;
    int w;
    float by;
    MATCH_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        out[i] = within(v[i] * by, 0.0f, 1.0f);
    }
};

constexpr int kReach = 48;  // of a filter to one side
struct Filter {             // one way; beyond the edge its last pixel goes on
    const float* v;
    float* out;
    int w, h, reach;
    bool down;
    float k[kReach + 1];  // the middle one first
    MATCH_BOTH void operator()(int x, int y) const {
        float sum = 0.0f;
        for (int i = -reach; i <= reach; ++i) {
            const int at = down ? held(y + i, h) * w + x : y * w + held(x + i, w);
            sum += v[at] * k[i < 0 ? -i : i];
        }
        out[static_cast<size_t>(y) * w + x] = sum;
    }
};

struct Product {
    const float *p, *q;
    float* out;
    int w;
    MATCH_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        out[i] = p[i] * q[i];
    }
};
struct AsFloat {
    const uint8_t* on;
    float* out;
    int w;
    MATCH_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        out[i] = on[i] ? 1.0f : 0.0f;
    }
};

constexpr float kFar = 1e9f;
struct AcrossTo {  // the square of the way to the nearest pixel of a thing in the row, up to `reach`
    const uint8_t* on;
    float* out;
    int w, reach;
    MATCH_BOTH void operator()(int x, int y) const {
        const uint8_t* const row = on + static_cast<size_t>(y) * w;
        float d = kFar;
        for (int i = 0; i <= reach && d == kFar; ++i)
            if ((x - i >= 0 && row[x - i]) || (x + i < w && row[x + i])) d = static_cast<float>(i) * i;
        out[static_cast<size_t>(y) * w + x] = d;
    }
};
struct DownTo {  // and to the nearest one at all
    const float* across;
    float* out;
    int w, h, reach;
    MATCH_BOTH void operator()(int x, int y) const {
        float d = kFar;
        for (int i = y - reach < 0 ? 0 : y - reach; i <= y + reach && i < h; ++i) {
            const float v = across[static_cast<size_t>(i) * w + x] + static_cast<float>(i - y) * (i - y);
            if (v < d) d = v;
        }
        out[static_cast<size_t>(y) * w + x] = d;
    }
};

struct Near {  // the pixels of a thing that followed, no farther from the stroke than the root of `far2`
    const uint8_t* on;
    const float *follow, *way;  // way: nullptr for all of the thing
    uint8_t* out;
    int w;
    float far2;
    MATCH_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        out[i] = on[i] && follow[i] > 0.7f && (!way || way[i] <= far2);
    }
};

struct Straight {  // the guided filter: the mask as a straight function of the lightness, window by window
    const float *light, *light2, *mask, *both;  // means over the window: L*, its square, the mask, the mask times L*
    float *slope, *base;
    int w;
    float even;
    MATCH_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        const float k = (both[i] - light[i] * mask[i]) / (light2[i] - light[i] * light[i] + even);
        slope[i] = k, base[i] = mask[i] - k * light[i];
    }
};

struct Within {  // 1 where a thing is no farther than the root of `far2`
    const float* way;
    float* out;
    int w;
    float far2;
    MATCH_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        out[i] = way[i] <= far2 ? 1.0f : 0.0f;
    }
};

struct Limit {  // how much of the lightness mask counts: little beyond the thing, and where the color did not follow
    const float *edge, *follow, *way;
    float* out;
    int w;
    float far2;  // of the way to the thing: from there on there is no color of it
    MATCH_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        const float v = within(edge[i], 0.0f, 1.0f) * within(follow[i] * 1.5f, 0.0f, 1.0f);
        out[i] = v < 0.02f || !(way[i] < far2 || way[i] <= 0.0f) ? 0.0f : v;  // (so little is not seen)
    }
};

struct Move {  // a piece's shift, taken together with those of its layer before it: a later one wins
    const float *light, *slope, *base, *limit, *follow;  // slope: nullptr for a piece that is not corrected
    const float* way;                                    // to the thing
    float *shift, *there;                                // two planes; how far any piece is there
    int w, h;
    float a, b, gamma, mid, feather;
    MATCH_BOTH void operator()(int x, int y) const {
        const size_t n = static_cast<size_t>(w) * h, i = static_cast<size_t>(y) * w + x;
        const float s = smooth(within(1.0f - sqrtf(way[i]) / feather, 0.0f, 1.0f));
        if (!(s > 0.0f)) return;
        float share = 0.0f;
        if (slope) {
            const float m = steeper(within(slope[i] * light[i] + base[i], 0.0f, 1.0f)) * limit[i];
            const float now = light[i] + (curved(light[i], gamma) - light[i]) * m;
            share = follow[i] * within(now / (mid > 5.0f ? mid : 5.0f), 0.4f, 1.25f);
        }
        shift[i] = shift[i] * (1.0f - s) + a * share * s;
        shift[n + i] = shift[n + i] * (1.0f - s) + b * share * s;
        there[i] = there[i] * (1.0f - s) + s;
    }
};

struct Below {  // of an earlier piece's lightness as much as a later one leaves; `mask`, or by the way to the thing
    const float *mask, *way;
    float* limit;
    int w;
    float feather;
    MATCH_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        limit[i] *= 1.0f - (mask ? within(mask[i], 0.0f, 1.0f) : smooth(within(1.0f - sqrtf(way[i]) / feather, 0.0f, 1.0f)));
    }
};

struct Lay {  // one layer over the planes; where its mask is 0, not one bit changes
    const float *after, *mask, *shift, *there;  // after: nullptr for a gray one, which takes the color out
    float *planes, *covered, *gray;
    int w, h;
    MATCH_BOTH void operator()(int x, int y) const {
        const size_t n = static_cast<size_t>(w) * h, i = static_cast<size_t>(y) * w + x;
        const float m = mask[i];
        if (m > covered[i]) covered[i] = m;
        if (!after) {
            if (!(m > 0.0f)) return;
            planes[i] *= 1.0f - m, planes[n + i] *= 1.0f - m;
            if (m > gray[i]) gray[i] = m;
            return;
        }
        gray[i] *= 1.0f - m;
        if (!(m > 0.0f)) return;
        for (int c = 0; c < 2; ++c) {
            const size_t k = c * n + i;
            const float to = after[k] + (there[i] > 0.0f ? shift[k] / there[i] : 0.0f);
            planes[k] = m >= 1.0f ? to : planes[k] + (to - planes[k]) * m;
        }
    }
};

struct Extent {  // of a row: the first and the last pixel above 0; w, -1 without one. Over 1 x h
    const float* v;
    float* out;  // 2 for a row
    int w;
    MATCH_BOTH void operator()(int, int y) const {
        const float* const row = v + static_cast<size_t>(y) * w;
        int first = 0, last = w - 1;
        while (first < w && !(row[first] > 0.0f)) ++first;
        while (last >= 0 && !(row[last] > 0.0f)) --last;
        out[2 * y] = static_cast<float>(first), out[2 * y + 1] = static_cast<float>(last);
    }
};
struct Pack {  // a part of three planes, one behind the other, as cells of three numbers
    const float* v;
    float* out;
    int w, h, left, top, part_w;
    MATCH_BOTH void operator()(int x, int y) const {
        const size_t n = static_cast<size_t>(w) * h, from = static_cast<size_t>(top + y) * w + left + x, to = 3 * (static_cast<size_t>(y) * part_w + x);
        for (int c = 0; c < 3; ++c) out[to + c] = v[c * n + from];
    }
};

// ---- the lightness on the photo itself --------------------------------------------------------------------------------------------------------

struct LightPiece {
    int32_t x, y, w, h;  // the part of the plane that it has
    uint32_t at;         // its first cell in `cells`
    float gamma;
};
struct Lighten {
    float* rgb;            // a part of a picture, sRGB
    size_t stride;         // floats
    int left, top;         // where it lies in the picture
    int plane_w, plane_h;  // of which the pieces have parts
    float fx, fy;          // plane pixels for one of the picture
    const LightPiece* pieces;
    int count;
    const float* cells;  // slope, base and limit of each
    MATCH_BOTH void operator()(int x, int y) const {
        const float u = (left + x + 0.5f) * fx - 0.5f, v = (top + y + 0.5f) * fy - 0.5f;
        float* const p = rgb + static_cast<size_t>(y) * stride + 3 * static_cast<size_t>(x);
        float was = -1.0f, now = 0.0f, mean = 0.0f;
        const int x0 = static_cast<int>(floorf(u)), y0 = static_cast<int>(floorf(v));
        const float tx = u - x0, ty = v - y0;
        for (int k = 0; k < count; ++k) {
            const LightPiece& q = pieces[k];
            if (x0 + 1 < q.x || x0 >= q.x + q.w || y0 + 1 < q.y || y0 >= q.y + q.h) continue;
            float s[3] = {0.0f, 0.0f, 0.0f};
            for (int j = 0; j < 4; ++j) {
                const int cx = held(x0 + (j & 1) - q.x, q.w), cy = held(y0 + (j >> 1) - q.y, q.h);
                const float weight = (j & 1 ? tx : 1.0f - tx) * (j >> 1 ? ty : 1.0f - ty);
                const float* const c = cells + 3 * (static_cast<size_t>(q.at) + static_cast<size_t>(cy) * q.w + cx);
                for (int i = 0; i < 3; ++i) s[i] += c[i] * weight;
            }
            if (!(s[2] > 0.0f)) continue;
            if (was < 0.0f) {
                mean = mean_of(p);
                now = was = within(light_of(to_linear(mean)), 0.0f, 100.0f);
            }
            // The mask by how light the photo is, not by what an earlier piece made of it.
            const float m = steeper(within(s[0] * was + s[1], 0.0f, 1.0f)) * s[2];
            if (m > 0.0f) now += (curved(now, q.gamma) - now) * m;
        }
        if (was < 0.0f || now == was) return;
        const float to = within(to_srgb(y_of(now)), 0.0f, 1.0f);
        for (int i = 0; i < 3; ++i) p[i] = mean > 1e-4f ? p[i] * (to / mean) : to;  // the tint stays, and the mean is what was wanted
    }
};

}  // namespace srup::match
