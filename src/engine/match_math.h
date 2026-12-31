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

// What the colors are laid on: srup_paint_apply takes the mean of the three first, so the tint of a print is no lightness.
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

struct Not {
    const uint8_t* on;
    uint8_t* out;
    int w;
    MATCH_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        out[i] = !on[i];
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

// From what the model gave to the picked color, of which a part of its own shades stays: a quarter of how far each is off, at most 4 Lab units.
constexpr float kOwnShare = 0.25f, kOwnMost = 4.0f;
// A pixel this near to the picked color counts in full, however little it followed, one twice as far no more for that: so small a shift gives no stroke
// away, and the stripes of a pattern that the model left as they were come along.
constexpr float kAtIt = 10.0f;
MATCH_BOTH void toward(float a, float b, float to_a, float to_b, float weight, float like, float& go_a, float& go_b) {
    const float da = a - to_a, db = b - to_b, off = sqrtf(da * da + db * db);
    const float own = off * kOwnShare < kOwnMost ? kOwnShare : kOwnMost / off;
    const float at_it = 1.0f - smooth(within(off / kAtIt - 1.0f, 0.0f, 1.0f)), by = (own - 1.0f) * (weight > at_it ? weight : at_it) * like;
    go_a = da * by, go_b = db * by;
}
// The same for a piece whose model was asked for the picked color `raise` times as strong, as it answers a pale one often not at all. How near a pixel came is
// judged by what was asked for, and its own shades, made for that, are taken back as many times. What did not follow in full stays as the model drew it; only an
// edge that is not moved (`like`) is made anew, or a rim of the strong color would stay around the pale thing. Such a pixel is partly the thing and partly the
// ground: as far as it went from the thing's color before to what the model gave the thing around there, it goes from that color to the picked one, but
// no further than it had of that color: cream beside a red wall would turn green. In the shadow at a thing's foot little is left of a color, and the model hardly
// changes it: there all that has the hue goes. (Only to take back what the model changed leaves a rim of the color before.)
struct Around {  // the thing's color around a pixel, before and as the model gave it, and its L*
    float before_a, before_b, after_a, after_b, light;
};
constexpr int kInner = 3, kInnerColors = 7;  // planes of Inner, without the colors and with them
MATCH_BOTH Around around_of(const float* means, size_t n, size_t i) {
    const float by = means[i] > 1e-6f ? 1.0f / means[i] : 0.0f;
    return {means[3 * n + i] * by, means[4 * n + i] * by, means[5 * n + i] * by, means[6 * n + i] * by, means[n + i] * by};
}
// How much of the thing's color before a pixel has: `had` of 0..1, `seen` for how light it is (a shadow has little of any color), only of that hue. `sure`:
// whether the thing had a color at all. `force`: at an edge so much of it is taken out even where the model changed nothing; a warm white has too little.
struct Had {
    float had, more, seen, sure, force;  // more: 1..2, for a color that is stronger than the thing's
};
MATCH_BOTH Had had_of(float before_a, float before_b, float light, const Around& thing) {
    const float own2 = thing.before_a * thing.before_a + thing.before_b * thing.before_b, dot = before_a * thing.before_a + before_b * thing.before_b;
    const float c = sqrtf(before_a * before_a + before_b * before_b), long_ = c * sqrtf(own2), third = 0.7f * thing.light;
    Had h;
    h.sure = within(sqrtf(own2) / 10.0f - 0.5f, 0.0f, 1.0f);
    h.had = within(dot / (own2 > 25.0f ? own2 : 25.0f), 0.0f, 1.0f);
    h.more = within(dot / (own2 > 25.0f ? own2 : 25.0f), 1.0f, 2.0f);
    const float hue = smooth(within((dot / (long_ > 1e-3f ? long_ : 1e-3f) - 0.8f) / 0.12f, 0.0f, 1.0f)) * within(c / 3.0f - 1.0f, 0.0f, 1.0f) * h.sure;
    h.seen = within(h.had / within(light / (third > 1.0f ? third : 1.0f), 0.15f, 1.0f), 0.0f, 1.0f) * hue;
    h.force = h.had * hue * smooth(within((h.seen - 0.35f) / 0.25f, 0.0f, 1.0f));
    return h;
}
// The color of an edge pixel, made anew from what it was. Returns how far that is to be taken: where the model did it, its own answer is the better one.
MATCH_BOTH float anew(float a, float b, float before_a, float before_b, float light, const Around& thing, float to_a, float to_b, float raise, const Had& h, float force, float& base_a, float& base_b) {
    const float way_a = thing.after_a - thing.before_a, way_b = thing.after_b - thing.before_b, long2 = way_a * way_a + way_b * way_b;
    const float go = ((a - before_a) * way_a + (b - before_b) * way_b) / (long2 > 1.0f ? long2 : 1.0f);
    const float most = 1.0f + (h.had * smooth(within(h.had / 0.3f, 0.0f, 1.0f)) - 1.0f) * h.sure;
    const float third = 0.35f * thing.light, dark = within((2.0f * third - light) / (third > 1.0f ? third : 1.0f), 0.0f, 1.0f) * h.sure * h.had;
    const float did = within(go, 0.0f, most);  // by the model; what it did is taken back `raise` times, and no more
    float part = did > dark ? did : dark;
    const float gone = force > part ? force * h.more : part;  // of the color before
    if (force > part) part = force;
    base_a = before_a + part * to_a - gone * thing.before_a + (a - before_a - did * way_a) / raise;
    base_b = before_b + part * to_b - gone * thing.before_b + (b - before_b - did * way_b) / raise;
    return within(1.5f * (force - did), 0.0f, 1.0f);
}
MATCH_BOTH void toward_raised(float a, float b, float before_a, float before_b, float light, const Around& thing, float to_a, float to_b, float raise, float weight, float like, bool edge, float& go_a, float& go_b) {
    const float da = a - to_a * raise, db = b - to_b * raise, off = sqrtf(da * da + db * db), left = off / raise;
    const float own = (left * kOwnShare < kOwnMost ? kOwnShare : kOwnMost / left) / raise;
    const float at_it = 1.0f - smooth(within(off / kAtIt - 1.0f, 0.0f, 1.0f)), w = weight > at_it ? weight : at_it;
    const Had h = had_of(before_a, before_b, light, thing);
    const float force = edge ? h.force : 0.0f;
    float base_a, base_b;
    like *= 1.0f - anew(a, b, before_a, before_b, light, thing, to_a, to_b, raise, h, force, base_a, base_b);
    go_a = base_a + (a + (to_a + da * own - a) * w - base_a) * like - a, go_b = base_b + (b + (to_b + db * own - b) * w - base_b) * like - b;
}
// What did not follow the stroke stays as it is; from two thirds on a pixel counts in full.
MATCH_BOTH float counts(float follow) { return within(follow * 1.5f, 0.0f, 1.0f); }

// The outermost pixels of a thing and those beside it are partly the ground, and the color of a dark coat is glaring on snow: only what is about as light as
// the thing is around there, further in, gets the picked color. The others stay as the model gave them.
struct Inner {  // the thing further in, its L* and the square of that, and, for toward_raised, its a* and b* before and after; elsewhere 0
    const float *light, *way;      // way: to what is not the thing
    const float *before, *after;   // nullptr: without the colors
    float* out;                    // kInner planes, or kInnerColors
    int w, h;
    float far2;
    MATCH_BOTH void operator()(int x, int y) const {
        const size_t n = static_cast<size_t>(w) * h, i = static_cast<size_t>(y) * w + x;
        const float in = way[i] > far2 ? 1.0f : 0.0f;
        out[i] = in, out[n + i] = in * light[i], out[2 * n + i] = in * light[i] * light[i];
        if (before)
            for (int c = 0; c < 2; ++c) out[(3 + c) * n + i] = in * before[c * n + i], out[(5 + c) * n + i] = in * after[c * n + i];
    }
};
struct Like {  // 0..1
    const float *light, *way, *means;  // means: those three over a window
    float* out;
    int w, h;
    float far2;
    MATCH_BOTH void operator()(int x, int y) const {
        const size_t n = static_cast<size_t>(w) * h, i = static_cast<size_t>(y) * w + x;
        const float share = means[i];
        if (way[i] > far2 || !(share > 0.03f)) {
            out[i] = 1.0f;
            return;
        }
        const float middle = means[n + i] / share, wide = means[2 * n + i] / share - middle * middle;
        out[i] = 1.0f - within((fabsf(light[i] - middle) - sqrtf(wide > 0.0f ? wide : 0.0f) - 3.0f) / 7.0f, 0.0f, 1.0f);
    }
};

struct Went {  // the sums over a row of how far a thing's pixels are moved, and their number. Over 1 x h
    const float *before, *after, *follow, *like, *light, *means;  // means: those of Inner over a window; the colors only where raise is not 1
    const uint8_t* on;
    float* out;  // 2 for a row
    int w, h;
    float a, b, trust, raise;  // raise: 1 for a color that the model was asked for as it is
    MATCH_BOTH void operator()(int, int y) const {
        const size_t n = static_cast<size_t>(w) * h, row = static_cast<size_t>(y) * w;
        float sum = 0.0f, count = 0.0f, ga, gb;
        for (size_t i = row; i < row + w; ++i)
            if (on[i]) {
                if (raise == 1.0f) toward(after[i], after[n + i], a, b, counts(follow[i]) * trust, like[i], ga, gb);
                else toward_raised(after[i], after[n + i], before[i], before[n + i], light[i], around_of(means, n, i), a, b, raise, counts(follow[i]) * trust, like[i], false, ga, gb);
                sum += sqrtf(ga * ga + gb * gb), count += 1.0f;
            }
        out[2 * y] = sum, out[2 * y + 1] = count;
    }
};

struct Move {  // a piece's shift, taken together with those of its layer before it: a later one wins
    const float *before, *after, *follow, *like, *light, *means;  // as in Went
    const float *way, *in_way;                             // to the thing, and in it to what is not
    float *shift, *there;  // two planes; how far any piece is there
    int w, h;
    float a, b, trust, feather, furthest, edge2, raise;  // trust: 0 for a piece that is not corrected. furthest: so far its color is known, for a wider mask, but there any other wins
    bool correct;
    MATCH_BOTH void operator()(int x, int y) const {
        const size_t n = static_cast<size_t>(w) * h, i = static_cast<size_t>(y) * w + x;
        const float d = sqrtf(way[i]), beside = smooth(within(1.0f - d / feather, 0.0f, 1.0f)), tail = 1e-4f * within(1.0f - d / furthest, 0.0f, 1.0f), s = beside > tail ? beside : tail;
        if (!(s > 0.0f)) return;
        const bool edge = correct && in_way[i] <= edge2;
        float ga = 0.0f, gb = 0.0f;
        if (raise != 1.0f) toward_raised(after[i], after[n + i], before[i], before[n + i], light[i], around_of(means, n, i), a, b, raise, counts(follow[i]) * trust, like[i], edge, ga, gb);
        else if (trust > 0.0f) {
            toward(after[i], after[n + i], a, b, counts(follow[i]) * trust, like[i], ga, gb);
            const Around thing = around_of(means, n, i);
            const Had h = had_of(before[i], before[n + i], light[i], thing);
            if (edge && h.force > 0.0f) {
                float base_a, base_b;
                const float by = anew(after[i], after[n + i], before[i], before[n + i], light[i], thing, a, b, 1.0f, h, h.force, base_a, base_b);
                ga += (base_a - after[i] - ga) * by, gb += (base_b - after[n + i] - gb) * by;
            }
        }
        shift[i] = shift[i] * (1.0f - s) + ga * s;
        shift[n + i] = shift[n + i] * (1.0f - s) + gb * s;
        there[i] = there[i] * (1.0f - s) + s;
    }
};

// ---- a mask that reaches further ----------------------------------------------------------------------------------------------------------------
// A mask often ends some pixels before the thing does, at a bumper, a molding, a shadow, and what is left there of the color before is a line around it. By
// itself it grows from pixel to pixel over that color, to where it ends. Where it goes on beyond kGrow it is another thing of the same color: nothing is
// taken of that, not even its beginning. Never over what an earlier layer took.
constexpr int kGrow = 8;         // at a long side of 1024; the color of a thing is known for ten pixels around it (Inner)
constexpr int kBeyond = 100;     // the steps back from another thing are counted from here
constexpr float kOfIt = 0.5f;    // so much of the color before is of the thing
struct Full {
    const float* mask;
    uint8_t* on;
    int w;
    MATCH_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        on[i] = mask[i] >= 1.0f;
    }
};
struct Further {  // the means where the thing is not in the window any more: from those next to there
    const float *share, *from;
    float* to;
    int w;
    MATCH_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        if (!(share[i] > 1e-3f)) to[i] = from[i];
    }
};
struct Old {  // how much of its color before each pixel has, the most of all pieces
    const float *before, *light, *means;
    float* old;
    int w, h;
    MATCH_BOTH void operator()(int x, int y) const {
        const size_t n = static_cast<size_t>(w) * h, i = static_cast<size_t>(y) * w + x;
        if (!(means[i] > 1e-3f)) return;
        const float seen = had_of(before[i], before[n + i], light[i], around_of(means, n, i)).seen;
        if (seen > old[i]) old[i] = seen;
    }
};
struct Grow {  // steps: 1 in the mask, then the number of the step + 1. A pixel beside one of `from` gets `to`; in any order, as no `to` is a `from`
    const float *old, *covered;  // nullptr: back, over what was grown, 2..last
    uint8_t* steps;
    int w, h;
    uint8_t from, to, last;
    MATCH_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        if (old ? steps[i] != 0 || !(old[i] > kOfIt) || covered[i] >= 0.5f : steps[i] < 2 || steps[i] > last) return;
        for (int v = y > 0 ? y - 1 : 0; v <= y + 1 && v < h; ++v)
            for (int u = x > 0 ? x - 1 : 0; u <= x + 1 && u < w; ++u)
                if (steps[static_cast<size_t>(v) * w + u] == from) {
                    steps[i] = to;
                    return;
                }
    }
};
struct Between {
    const uint8_t* steps;
    uint8_t* on;
    int w;
    uint8_t first, last;
    MATCH_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        on[i] = steps[i] >= first && steps[i] <= last;
    }
};
// The sums over a row of the pixels beside the mask that have the color before in part, and of those next to it: how wide the photo's own edge is. Over 1 x h.
struct Soft {
    const float *old, *way;
    float* out;  // 2 for a row
    int w;
    float far2;
    MATCH_BOTH void operator()(int, int y) const {
        const size_t row = static_cast<size_t>(y) * w;
        float part = 0.0f, count = 0.0f;
        for (size_t i = row; i < row + w; ++i)
            if (way[i] > 0.0f && way[i] <= far2) part += 4.0f * old[i] * (1.0f - old[i]), count += way[i] <= 2.0f ? 1.0f : 0.0f;
        out[2 * y] = part, out[2 * y + 1] = count;
    }
};
struct Widen {
    const float *way, *there, *covered;  // way: to where the mask is 1. there: nullptr for a gray layer
    float* mask;
    const float* old;                    // nullptr: whatever is there
    const uint8_t* on;                   // what it has grown to: of another thing of that color it takes no more than `least_by`, so that its end is soft
    int w;
    float by, least_by, fade;
    bool instead;  // of the fade that the mask has
    MATCH_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        const float d = sqrtf(way[i]), out = old && old[i] > kOfIt && !on[i] ? least_by : by;
        const float m = there && !(there[i] > 0.0f) ? 0.0f : smooth(within((out + fade - d) / fade, 0.0f, 1.0f)) * (1.0f - covered[i]);
        const float least = instead && mask[i] < 1.0f ? smooth(within(1.0f - d / fade, 0.0f, 1.0f)) : mask[i];
        mask[i] = m > least ? m : least;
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
