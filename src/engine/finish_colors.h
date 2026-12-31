// The color steps among the final adjustments on a card: the arithmetic of paint_tones and restore_apply (adapter_fields.cpp), srup_contrast_apply_kept
// (api_adapter.cpp), skin_apply (skin_tones.cpp) and lay_grain (film_grain.cpp), whose numbers these are. Their powers and roots are other ones on a card, so
// the results agree to within rounding, far less than a level of 8 bits. Steps as in finish_math.h.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "match_math.h"
#include "soft_math.h"

namespace srup::finish {

struct Lab {  // cielab.h
    float minv[9];
};
SOFT_BOTH float linear(float c) { return c > 0.04045f ? powf((c + 0.055f) / 1.055f, 2.4f) : c / 12.92f; }
SOFT_BOTH float curved(float l) { return l > 0.0031308f ? 1.055f * powf(l > 1e-12f ? l : 1e-12f, 1.0f / 2.4f) - 0.055f : 12.92f * l; }
SOFT_BOTH float lab_back(float f) { return f > 0.206893f ? f * f * f : (f - 16.0f / 116.0f) / 7.787f; }
SOFT_BOTH float lab_there(float v) { return v > 0.008856f ? cbrtf(v) : 7.787f * v + 16.0f / 116.0f; }
SOFT_BOTH void to_lab(const float* q, float& fy, float& a, float& b) {
    const float R = linear(q[0]), G = linear(q[1]), B = linear(q[2]);
    const float fx = lab_there((0.412453f * R + 0.357580f * G + 0.180423f * B) / 0.95047f);
    fy = lab_there(0.212671f * R + 0.715160f * G + 0.072169f * B);
    const float fz = lab_there((0.019334f * R + 0.119193f * G + 0.950227f * B) / 1.08883f);
    a = 500.0f * (fx - fy), b = 200.0f * (fy - fz);
}
SOFT_BOTH void from_lab(const Lab& m, float fy, float a, float b, float* p) {
    const float X = lab_back(fy + a / 500.0f) * 0.95047f, Y = lab_back(fy), Z = lab_back(fy - b / 200.0f) * 1.08883f;
    for (int c = 0; c < 3; ++c) p[c] = curved(m.minv[3 * c] * X + m.minv[3 * c + 1] * Y + m.minv[3 * c + 2] * Z);
}

struct Cut {  // cut_pixel.h
    float q[3], rest[3];
    SOFT_BOTH explicit Cut(const float* p) {
        for (int c = 0; c < 3; ++c) {
            q[c] = p[c] >= 0.0f ? (p[c] < 1.0f ? p[c] : 1.0f) : 0.0f;
            rest[c] = p[c] > 1.0f ? p[c] - 1.0f : p[c] < 0.0f ? p[c] : 0.0f;
        }
    }
    SOFT_BOTH bool neutral() const { return q[0] == q[1] && q[1] == q[2]; }
    SOFT_BOTH float mean_rest() const { return (rest[0] + rest[1] + rest[2]) / 3.0f; }
    SOFT_BOTH void add_rest(float* p, float strength = 1.0f) const {
        const float m = strength == 1.0f ? 0.0f : mean_rest();
        for (int c = 0; c < 3; ++c) p[c] += strength == 1.0f ? rest[c] : m + (rest[c] - m) * strength;
    }
};

struct Curve {
    int points;
    float x[131], y[131];
    SOFT_BOTH float operator()(float v) const {
        int lo = 0, hi = points;  // the first point that is not below v
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (x[mid] < v) lo = mid + 1;
            else hi = mid;
        }
        const int i = lo < 1 ? 1 : lo > points - 1 ? points - 1 : lo;
        const float wide = x[i] - x[i - 1];
        return y[i - 1] + soft::within((v - x[i - 1]) / (wide > 1e-6f ? wide : 1e-6f), 0.0f, 1.0f) * (y[i] - y[i - 1]);
    }
    SOFT_BOTH float light(float fy) const { return ((*this)(116.0f * fy - 16.0f) + 16.0f) / 116.0f; }
};

// Where a value of the picture lies between two of a smaller plane.
struct Side {
    int in, full, at;  // the plane's size, the whole picture's, and where the piece begins in that
    int from;          // the first of the plane that is here
    SOFT_BOTH void operator()(int i, int& a, int& b, float& f) const {
        const float s = static_cast<float>(in) / static_cast<float>(full) * (static_cast<float>(at + i) + 0.5f) - 0.5f, v = s > 0.0f ? s : 0.0f;
        a = static_cast<int>(v) < in - 1 ? static_cast<int>(v) : in - 1, b = a + 1 < in - 1 ? a + 1 : in - 1;
        f = v - static_cast<float>(a);
        a -= from, b -= from;
    }
};
struct Fields {
    const float* v;
    int w;         // of a row that is here
    size_t plane;  // from one to the next
    Side across, down;
    SOFT_BOTH void operator()(int x, int y, float* out, int n) const {
        int x0, x1, y0, y1;
        float fx, fy;
        across(x, x0, x1, fx), down(y, y0, y1, fy);
        for (int c = 0; c < n; ++c) {
            const float *u = v + c * plane + static_cast<size_t>(y0) * w, *d = v + c * plane + static_cast<size_t>(y1) * w;
            const float a = u[x0] + fy * (d[x0] - u[x0]), b = u[x1] + fy * (d[x1] - u[x1]);
            out[c] = a + fx * (b - a);
        }
    }
};

struct Tones {
    float* a;
    int w;
    float from, to;
    Fields light;
    Lab lab;
    Curve curve, back;
    SOFT_BOTH void operator()(int x, int y) const { pixel(a + (static_cast<size_t>(y) * w + x) * 3, x, y); }
    SOFT_BOTH void pixel(float* p, int x, int y) const {
        float f, fy, ca, cb;
        light(x, y, &f, 1);
        const Cut in(p);
        to_lab(in.q, fy, ca, cb);
        float l = 116.0f * fy - 16.0f;
        if (from > 0.0f) l = back(l - from * f);
        l = soft::within(l + to * (curve(l) - l + f), 0.0f, 100.0f);
        fy = (l + 16.0f) / 116.0f;
        if (in.neutral()) p[0] = p[1] = p[2] = curved(lab_back(fy));
        else from_lab(lab, fy, ca, cb, p);
        in.add_rest(p);
    }
};
// A photo with its colors on it, as bytes (finish_paint.cpp): the photo as floats, in gray; the lightness of what was painted; the tones; the colors.
struct PaintPhoto {
    const uint8_t* bytes;  // one of these three
    const uint16_t* deep;
    const float* values;
    int w;
    bool grey, lighter, toned;
    match::Lighten light;
    Tones tones;
    Fields ab;
    float strength;
    uint8_t *out, *unsure;  // unsure: 1 where the last bit of a power may decide between two bytes
    SOFT_BOTH static void mean(float* p) { p[0] = p[1] = p[2] = (p[0] + p[1] + p[2]) / 3.0f; }
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        float p[3];
        for (int c = 0; c < 3; ++c) p[c] = bytes ? bytes[3 * i + c] / 255.0f : deep ? deep[3 * i + c] / 65535.0f : values[3 * i + c];
        if (grey) mean(p);
        if (lighter) {
            match::Lighten l = light;
            l.rgb = p, l.stride = 0, l.left += x, l.top += y;
            l(0, 0);
        }
        mean(p);
        if (toned) tones.pixel(p, x, y);
        const Cut in(p);
        const float Y = 0.212671f * linear(in.q[0]) + 0.715160f * linear(in.q[1]) + 0.072169f * linear(in.q[2]), fy = lab_there(Y);
        int x0, x1, y0, y1;
        float lx, ly, c[2];
        ab.across(x, x0, x1, lx), ab.down(y, y0, y1, ly);
        for (int k = 0; k < 2; ++k) {
            const float *u = ab.v + k * ab.plane + static_cast<size_t>(y0) * ab.w, *d = ab.v + k * ab.plane + static_cast<size_t>(y1) * ab.w;
            c[k] = (1 - ly) * ((1 - lx) * u[x0] + lx * u[x1]) + ly * ((1 - lx) * d[x0] + lx * d[x1]);
        }
        from_lab(tones.lab, fy, strength * c[0], strength * c[1], p);
        const float past = in.mean_rest();
        bool near = false;
        for (int k = 0; k < 3; ++k) {
            const float t = soft::within((p[k] + past) * 255.0f + 0.5f, 0.0f, 255.0f);
            near |= fabsf(t - floorf(t + 0.5f)) < 0.004f;  // (the two ways are less than 0.001 apart)
            out[3 * i + k] = static_cast<uint8_t>(t);
        }
        unsure[i] = near;
    }
};
struct Restored {
    float* a;
    int w;
    float weight, tint;
    Fields fields;
    Lab lab;
    Curve curve;
    SOFT_BOTH void operator()(int x, int y) const {
        float* const p = a + (static_cast<size_t>(y) * w + x) * 3;
        float f[8], fy, ca, cb;
        fields(x, y, f, 8);
        const Cut in(p);
        to_lab(in.q, fy, ca, cb);
        const float l = 116.0f * fy - 16.0f, l2 = curve(l);
        const float a2 = f[0] * l + f[1] * ca + f[2] * cb + f[3], b2 = f[4] * l + f[5] * ca + f[6] * cb + f[7];
        from_lab(lab, (l + weight * (l2 - l) + 16.0f) / 116.0f, ca + tint * (a2 - ca), cb + tint * (b2 - cb), p);
        in.add_rest(p);
    }
};
struct Contrast {
    float* a;
    const float* kept;  // or nullptr; a value for each pixel
    int w;
    bool curved_too;
    float strength_all;
    Lab lab;
    Curve curve;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        float* const p = a + i * 3;
        float strength = strength_all;
        if (kept && kept[i] != 0.0f) {
            const float k = kept[i] >= -1.0f ? (kept[i] < 2.0f ? kept[i] : 2.0f) : kept[i] < -1.0f ? -1.0f : 0.0f;
            strength = k == 1.0f ? 1.0f : strength_all + (1.0f - strength_all) * k;
            if (!curved_too && strength == 1.0f) return;
        }
        const Cut in(p);
        float fy, ca, cb;
        to_lab(in.q, fy, ca, cb);
        from_lab(lab, curved_too ? curve.light(fy) : fy, ca * strength, cb * strength, p);
        if (strength == 0.0f) p[0] = p[1] = p[2] = p[1] + in.mean_rest();
        else in.add_rest(p, strength);
    }
};
struct Skin {
    float* a;
    const uint8_t* reach;  // the part of the map that is here
    const float* kept;     // or nullptr: 1 keeps the pixel as it is
    int w, map_w, map_h, from_x, from_y, row, full_w, full_h, at_x, at_y;
    bool automatic;
    float factor, share, hue;
    Lab lab;
    SOFT_BOTH static float arch(float l) {
        const float at[7] = {0, 20, 35, 50, 65, 80, 100}, v[7] = {.55f, .78f, .95f, 1.0f, .97f, .80f, .50f};
        if (l <= at[0]) return v[0];
        for (int i = 1; i < 7; ++i)
            if (l < at[i]) return v[i - 1] + (v[i] - v[i - 1]) * (l - at[i - 1]) / (at[i] - at[i - 1]);
        return v[6];
    }
    SOFT_BOTH static float soft_top(float c, float knee, float top) {
        if (c <= knee) return c;
        const float d = c - knee, room = top - knee > 1e-6f ? top - knee : 1e-6f;
        return knee + d / (1.0f + d / room);
    }
    SOFT_BOTH static float rise(float x, float lo, float hi) {
        const float t = soft::within((x - lo) / (hi - lo), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    }
    SOFT_BOTH static void between(int i, int full, int n, int& a, int& b, float& t) {
        double u = (i + 0.5) * n / full - 0.5;
        u = u < 0.0 ? 0.0 : u > n - 1.0 ? n - 1.0 : u;
        a = static_cast<int>(u), b = a + 1 < n - 1 ? a + 1 : n - 1, t = static_cast<float>(u - a);
    }
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = static_cast<size_t>(y) * w + x;
        float* const p = a + i * 3;
        const float own = kept ? kept[i] : 0.0f;
        if (own >= 1.0f) return;
        int xa, xb, ya, yb;
        float tx, ty;
        between(at_x + x, full_w, map_w, xa, xb, tx), between(at_y + y, full_h, map_h, ya, yb, ty);
        const uint8_t *const r0 = reach + static_cast<size_t>(ya - from_y) * row - from_x, *const r1 = reach + static_cast<size_t>(yb - from_y) * row - from_x;
        if (!(r0[xa] | r0[xb] | r1[xa] | r1[xb])) return;
        const float top = r0[xa] + (r0[xb] - r0[xa]) * tx, low = r1[xa] + (r1[xb] - r1[xa]) * tx, sure = (top + (low - top) * ty) / 255.0f;
        if (sure <= 0.0f) return;
        const Cut in(p);
        float fy, ca, cb;
        to_lab(in.q, fy, ca, cb);
        const float chroma = hypotf(ca, cb);
        if (chroma < 1e-3f) return;
        const float h = atan2f(cb, ca) * 57.29577951308232f, lo = hue - 36.0f, hi = hue + 36.0f;
        const float m = sure * rise(h, lo - 8.0f, lo + 8.0f) * (1.0f - rise(h, hi - 8.0f, hi + 8.0f));
        if (m <= 0.0f) return;
        const float t = arch(116.0f * fy - 16.0f);
        float calm;
        if (automatic) calm = soft_top(chroma * factor, 1.1f * 27.0f * t, 1.35f * 39.0f * t);
        else {
            const float floor = 19.0f * t;
            if (chroma <= floor) return;
            calm = floor + (chroma - floor) * share;
        }
        const float k = 1.0f + m * (calm / chroma - 1.0f);
        if (k >= 1.0f) return;
        const float was[3] = {p[0], p[1], p[2]};
        from_lab(lab, fy, ca * k, cb * k, p);
        for (int c = 0; c < 3; ++c) p[c] = p[c] > 0.0f ? (p[c] < 1.0f ? p[c] : 1.0f) : 0.0f;
        in.add_rest(p, k);
        if (own > 0.0f)
            for (int c = 0; c < 3; ++c) p[c] += (was[c] - p[c]) * own;
    }
};

struct GrainTaps {  // of each row or column that is made: the first it is made of, how many, and their shares, `wide` places for each
    const int *first, *count;
    const float* share;
    int wide;
};
struct GrainDown {
    const int8_t* grain;  // rows of w
    float* line;
    int w;
    GrainTaps taps;
    SOFT_BOTH void operator()(int x, int y) const {
        const int8_t* g = grain + static_cast<size_t>(taps.first[y]) * w + x;
        const float* const k = taps.share + static_cast<size_t>(y) * taps.wide;
        float v = 0.0f;
        for (int i = 0; i < taps.count[y]; ++i, g += w) v = soft::add(v, soft::mul(k[i], static_cast<float>(*g)));
        line[static_cast<size_t>(y) * w + x] = v;
    }
};
struct GrainAcross {
    float* a;
    const float* line;  // rows of `wide`
    int w, wide;
    float by;
    GrainTaps taps;
    Lab lab;
    SOFT_BOTH void operator()(int x, int y) const {
        float* const p = a + (static_cast<size_t>(y) * w + x) * 3;
        const float *const g = line + static_cast<size_t>(y) * wide + taps.first[x], *const k = taps.share + static_cast<size_t>(x) * taps.wide;
        float d = 0.0f;
        for (int i = 0; i < taps.count[x]; ++i) d = soft::add(d, soft::mul(k[i], g[i]));
        d *= by;
        const Cut in(p);
        float fy, ca, cb;
        to_lab(in.q, fy, ca, cb);
        fy = soft::within(fy + d / 116.0f, 16.0f / 116.0f, 1.0f);
        if (in.neutral()) p[0] = p[1] = p[2] = curved(lab_back(fy));
        else from_lab(lab, fy, ca, cb, p);
        in.add_rest(p);
    }
};

}  // namespace srup::finish
