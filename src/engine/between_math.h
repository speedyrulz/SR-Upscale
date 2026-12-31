// The blur between two passes that follows the photo (srup.h, srup_between_blur): the arithmetic, once for the card (between_kernels.cu) and for the
// processor (between_blur.cpp). As in soft_math.h: a step is a struct whose operator()(x, y) works out one value, and both give the same bits.
// The places of a value along the picture are those of the whole one: a picture is mirrored at its edges, the edge pixel twice, never at those of a strip.
// Two steps have a second form, a row at a time, which the processor's compiler makes short work of: the same sums in the same order.
#pragma once

#include "soft_math.h"

namespace srup::between_passes {

using soft::add;
using soft::between;
using soft::least;
using soft::most;
using soft::mul;
using soft::over;
using soft::root;
using soft::size_of;
using soft::sub;
using soft::within;

constexpr int kPlace = 8;         // pixels of the first result from one value of the map to the next: 2 of the photo
constexpr int kBlurs = 6;         // that the first result is looked at with: 1.0 to 2.0
constexpr int kPictures = 4;      // blurred ones that the result lies between: 1.0 to 1.6
constexpr int kMostReach = 11;    // of a filter: 4 sigma of the widest
constexpr float kLeastSpread = 1e-6f;

SOFT_BOTH int mirrored(int i, int n) {
    if (i < 0) i = -1 - i;
    if (i < n) return i;
    i %= 2 * n;
    return i < n ? i : 2 * n - 1 - i;
}

// The one half of a filter that is the same on both sides: a Gaussian, and its second derivative.
struct Half {
    int reach;
    float g[kMostReach + 1], d[kMostReach + 1];
};

// The lightness in levels.
struct Light8 {
    const uint8_t* rgb;
    float* out;
    int w;
    SOFT_BOTH void operator()(int x, int y) const {
        const uint8_t* p = rgb + (static_cast<size_t>(y) * w + x) * 3;
        const float v[3] = {static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2])};
        out[static_cast<size_t>(y) * w + x] = soft::light_of(v);
    }
};
SOFT_BOTH float level(float v) { return mul(within(v, 0.0f, 1.0f), 255.0f); }
struct LightF {
    const float* rgb;
    float* out;
    int w;
    SOFT_BOTH void operator()(int x, int y) const {
        const float* p = rgb + (static_cast<size_t>(y) * w + x) * 3;
        const float v[3] = {level(p[0]), level(p[1]), level(p[2])};
        out[static_cast<size_t>(y) * w + x] = soft::light_of(v);
    }
};

// Both filters along the rows.
struct Across {
    Half k;
    const float* in;
    float *g, *d;
    int w;
    SOFT_BOTH void operator()(int x, int y) const {
        const float* row = in + static_cast<size_t>(y) * w;
        float a = mul(k.g[0], row[x]), b = mul(k.d[0], row[x]);
        for (int i = 1; i <= k.reach; ++i) {
            const float two = add(row[mirrored(x - i, w)], row[mirrored(x + i, w)]);
            a = add(a, mul(k.g[i], two)), b = add(b, mul(k.d[i], two));
        }
        const size_t at = static_cast<size_t>(y) * w + x;
        g[at] = a, d[at] = b;
    }
};
// Down the columns, each filter over the other's: the Laplacian of the Gaussian. `top`: the first row that g and d hold; the step's own begin at `from`.
struct Down {
    Half k;
    const float *g, *d;
    float* out;
    int w, h, top, from;
    SOFT_BOTH const float* row(const float* p, int y) const { return p + static_cast<size_t>(mirrored(y, h) - top) * w; }
    SOFT_BOTH void operator()(int x, int y) const {
        const int at = from + y;
        float s = add(mul(k.d[0], row(g, at)[x]), mul(k.g[0], row(d, at)[x]));
        for (int i = 1; i <= k.reach; ++i)
            s = add(s, add(mul(k.d[i], add(row(g, at - i)[x], row(g, at + i)[x])), mul(k.g[i], add(row(d, at - i)[x], row(d, at + i)[x]))));
        out[static_cast<size_t>(y) * w + x] = s;
    }
};
// The sum of a row of a square and that of the squares of its values, around every `step`th pixel.
struct Sums {
    const float* in;
    float *sum, *squares;
    int w, places, step, reach;
    SOFT_BOTH void operator()(int x, int y) const {
        const float* row = in + static_cast<size_t>(y) * w;
        float a = 0.0f, b = 0.0f;
        for (int i = x * step - reach; i <= x * step + reach; ++i) {
            const float v = row[mirrored(i, w)];
            a = add(a, v), b = add(b, mul(v, v));
        }
        const size_t at = static_cast<size_t>(y) * places + x;
        sum[at] = a, squares[at] = b;
    }
};
// The spread in the whole square. `top`: the first row of the sums; `from`: the first place.
struct Spread {
    const float *sum, *squares;
    float* out;
    int places, step, reach, h, top, from;
    float share;  // 1 / the pixels of a square
    SOFT_BOTH void operator()(int x, int y) const {
        const int at = (from + y) * step;
        float a = 0.0f, b = 0.0f;
        for (int i = at - reach; i <= at + reach; ++i) {
            const size_t k = static_cast<size_t>(mirrored(i, h) - top) * places + x;
            a = add(a, sum[k]), b = add(b, squares[k]);
        }
        const float mean = mul(a, share);
        out[static_cast<size_t>(y) * places + x] = root(most(sub(mul(b, share), mul(mean, mean)), kLeastSpread));
    }
};
struct Ratio {
    const float *a, *b;
    float* out;
    int w;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        out[i] = over(a[i], b[i]);
    }
};
// The least blur at which the first result is no sharper than the photo. has: kBlurs planes of `cells` values.
struct Needed {
    const float *has, *wanted;
    float* out;
    int w;
    size_t cells;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        const float want = wanted[i];
        float now = has[i], blur = 1.0f;
        if (now > want) {
            blur = 2.0f;
            for (int b = 1; b < kBlurs; ++b) {
                const float next = least(now, has[b * cells + i]);
                if (!(next > want)) {
                    const float t = over(sub(now, want), most(sub(now, next), 1e-6f));
                    blur = within(add(1.0f, mul(0.2f, add(static_cast<float>(b - 1), t))), 1.0f, 2.0f);
                    break;
                }
                now = next;
            }
        }
        out[i] = blur;
    }
};
// The map made smooth: along the rows, then down the columns, which also halves what it is above 1.
struct SmoothAcross {
    Half k;
    const float* in;
    float* out;
    int w;
    SOFT_BOTH void operator()(int x, int y) const {
        const float* row = in + static_cast<size_t>(y) * w;
        float a = mul(k.g[0], row[x]);
        for (int i = 1; i <= k.reach; ++i) a = add(a, mul(k.g[i], add(row[mirrored(x - i, w)], row[mirrored(x + i, w)])));
        out[static_cast<size_t>(y) * w + x] = a;
    }
};
struct SmoothDown {
    Half k;
    const float* in;
    float* out;
    int w, h, top, from;
    SOFT_BOTH void operator()(int x, int y) const {
        const auto at = [&](int r) { return in[static_cast<size_t>(mirrored(r, h) - top) * w + x]; };
        float a = mul(k.g[0], at(from + y));
        for (int i = 1; i <= k.reach; ++i) a = add(a, mul(k.g[i], add(at(from + y - i), at(from + y + i))));
        out[static_cast<size_t>(y) * w + x] = within(add(1.0f, mul(0.5f, sub(a, 1.0f))), 1.0f, 1.5f);
    }
};

// The picture in levels, blurred along the rows; x counts values, three for a pixel.
SOFT_BOTH float value_of(uint8_t v) { return static_cast<float>(v); }
SOFT_BOTH float value_of(float v) { return level(v); }
template <typename T>
struct BlurAcross {
    Half k;
    const T* in;
    float* out;
    int w;  // pixels
    SOFT_BOTH void operator()(int x, int y) const {
        const T* row = in + static_cast<size_t>(y) * w * 3;
        const int p = x / 3, c = x % 3;
        float a = mul(k.g[0], value_of(row[x]));
        for (int i = 1; i <= k.reach; ++i) a = add(a, mul(k.g[i], add(value_of(row[mirrored(p - i, w) * 3 + c]), value_of(row[mirrored(p + i, w) * 3 + c]))));
        out[static_cast<size_t>(y) * w * 3 + x] = a;
    }
};
// How much of the picture number `which` a pixel takes: by the map, evenly between its places.
struct Take {
    const float* map;
    int places, rows, top;  // of the map: its size, and the first row that is here
    int which;
    SOFT_BOTH float operator()(int x, int y) const {
        const int a = x / kPlace, b = y / kPlace, a1 = a + 1 < places ? a + 1 : a, b1 = y % kPlace && b + 1 < rows ? b + 1 : b;  // the next one may not be here when nothing is taken of it
        const float *r0 = map + static_cast<size_t>(b - top) * places, *r1 = map + static_cast<size_t>(b1 - top) * places;
        const float tx = mul(static_cast<float>(x % kPlace), 0.125f), ty = mul(static_cast<float>(y % kPlace), 0.125f);
        const float blur = between(between(r0[a], r0[a1], tx), between(r1[a], r1[a1], tx), ty);
        return most(sub(1.0f, size_of(sub(mul(sub(blur, 1.0f), 5.0f), static_cast<float>(which)))), 0.0f);
    }
};
// Down the columns, added to what the other pictures gave.
struct BlurDown {
    Half k;
    Take take;
    const float* in;
    float* sum;
    int w, h, top, from;
    SOFT_BOTH const float* row(int y) const { return in + static_cast<size_t>(mirrored(y, h) - top) * w * 3; }
    SOFT_BOTH void operator()(int x, int y) const {
        const int at = from + y;
        const float much = take(x / 3, at);
        if (!(much > 0.0f)) return;
        float a = mul(k.g[0], row(at)[x]);
        for (int i = 1; i <= k.reach; ++i) a = add(a, mul(k.g[i], add(row(at - i)[x], row(at + i)[x])));
        float& s = sum[static_cast<size_t>(y) * w * 3 + x];
        s = add(s, mul(a, much));
    }
};
struct Bytes {
    const float* in;
    uint8_t* out;
    int w;  // values
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        out[i] = static_cast<uint8_t>(within(add(in[i], 0.5f), 0.0f, 255.0f));
    }
};

}  // namespace srup::between_passes
