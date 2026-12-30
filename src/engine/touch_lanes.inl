// The pixels of touch_move.h, SRUP_LANES at a time: see touch_lanes.h for who includes this, and what may be used here. The arithmetic is that of touch.h
// and touch_chroma.h, by tables.

namespace srup {
namespace {

#if SRUP_LANES == 8
#define SRUP_V(name) _mm256_##name##_ps
using Register = __m256;
using Whole = __m256i;
inline Whole whole_of(Register v) { return _mm256_cvttps_epi32(v); }
inline Register float_of(Whole v) { return _mm256_cvtepi32_ps(v); }
inline Register larger(Register a, Register b) { return _mm256_cmp_ps(a, b, _CMP_GT_OS); }
inline Register smaller(Register a, Register b) { return _mm256_cmp_ps(a, b, _CMP_LT_OS); }
inline Register equal(Register a, Register b) { return _mm256_cmp_ps(a, b, _CMP_EQ_OQ); }
inline Register both(__m128 low, __m128 high) { return _mm256_insertf128_ps(_mm256_castps128_ps256(low), high, 1); }
#else
#define SRUP_V(name) _mm_##name##_ps
using Register = __m128;
using Whole = __m128i;
inline Whole whole_of(Register v) { return _mm_cvttps_epi32(v); }
inline Register float_of(Whole v) { return _mm_cvtepi32_ps(v); }
inline Register larger(Register a, Register b) { return _mm_cmpgt_ps(a, b); }
inline Register smaller(Register a, Register b) { return _mm_cmplt_ps(a, b); }
inline Register equal(Register a, Register b) { return _mm_cmpeq_ps(a, b); }
#endif

struct V {
    Register v;
    V() = default;
    V(Register x) : v(x) {}
    V(float x) : v(SRUP_V(set1)(x)) {}
    static V from(const float* p) { return SRUP_V(loadu)(p); }
};
inline V operator+(V a, V b) { return SRUP_V(add)(a.v, b.v); }
inline V operator-(V a, V b) { return SRUP_V(sub)(a.v, b.v); }
inline V operator*(V a, V b) { return SRUP_V(mul)(a.v, b.v); }
inline V operator/(V a, V b) { return SRUP_V(div)(a.v, b.v); }
inline V operator&(V a, V b) { return SRUP_V(and)(a.v, b.v); }  // of what the comparisons give: all bits of a pixel or none
inline V operator>(V a, V b) { return larger(a.v, b.v); }
inline V operator<(V a, V b) { return smaller(a.v, b.v); }
inline V operator==(V a, V b) { return equal(a.v, b.v); }
inline V least(V a, V b) { return SRUP_V(min)(a.v, b.v); }
inline V most(V a, V b) { return SRUP_V(max)(a.v, b.v); }
inline V root(V a) { return SRUP_V(sqrt)(a.v); }
inline V size(V a) { return SRUP_V(andnot)(V(-0.0f).v, a.v); }
inline V pick(V where, V a, V b) { return SRUP_V(or)(SRUP_V(and)(where.v, a.v), SRUP_V(andnot)(where.v, b.v)); }
inline bool any(V where) { return SRUP_V(movemask)(where.v) != 0; }

struct Lanes {  // the numbers of a register one by one
    alignas(32) int k[SRUP_LANES];
    explicit Lanes(Whole v) {
#if SRUP_LANES == 8
        _mm256_store_si256(reinterpret_cast<__m256i*>(k), v);
#else
        _mm_store_si128(reinterpret_cast<__m128i*>(k), v);
#endif
    }
};
struct Four {
    V a, b, c, d;
};
// Four floats for each pixel, at(k): the first ones of all pixels, the second ones, ...
template <typename F>
inline Four four_of(F&& at) {
#if SRUP_LANES == 8
    const Register a = both(at(0), at(4)), b = both(at(1), at(5)), c = both(at(2), at(6)), d = both(at(3), at(7));
    const Register p = _mm256_unpacklo_ps(a, b), q = _mm256_unpackhi_ps(a, b), r = _mm256_unpacklo_ps(c, d), s = _mm256_unpackhi_ps(c, d);
    return {_mm256_shuffle_ps(p, r, _MM_SHUFFLE(1, 0, 1, 0)), _mm256_shuffle_ps(p, r, _MM_SHUFFLE(3, 2, 3, 2)), _mm256_shuffle_ps(q, s, _MM_SHUFFLE(1, 0, 1, 0)),
            _mm256_shuffle_ps(q, s, _MM_SHUFFLE(3, 2, 3, 2))};
#else
    Register a = at(0), b = at(1), c = at(2), d = at(3);
    _MM_TRANSPOSE4_PS(a, b, c, d);
    return {a, b, c, d};
#endif
}

struct Rgb {
    V r, g, b;
    V light() const { return 0.212671f * r + 0.715160f * g + 0.072169f * b; }
    V top() const { return most(most(r, g), b); }
    V gray() const { return (r == g) & (g == b); }
};
inline V operator*(float a, V b) { return V(a) * b; }
inline Rgb mix(Rgb const& a, Rgb const& b, V share) { return {a.r + (b.r - a.r) * share, a.g + (b.g - a.g) * share, a.b + (b.b - a.b) * share}; }
// All channels as far from `to` as they were from `from`, times `by`.
inline Rgb spread(Rgb const& c, V from, V by, V to) { return {to + (c.r - from) * by, to + (c.g - from) * by, to + (c.b - from) * by}; }

// Three floats for a pixel, four pixels, as r, g and b, and back.
inline void apart(const float* p, __m128& r, __m128& g, __m128& b) {
    const __m128 s = _mm_loadu_ps(p), t = _mm_loadu_ps(p + 4), u = _mm_loadu_ps(p + 8);  // r g b r, g b r g, b r g b
    const __m128 x = _mm_shuffle_ps(t, u, _MM_SHUFFLE(2, 1, 3, 2)), y = _mm_shuffle_ps(s, t, _MM_SHUFFLE(1, 0, 2, 1));  // r g r g, g b g b
    r = _mm_shuffle_ps(s, x, _MM_SHUFFLE(2, 0, 3, 0)), g = _mm_shuffle_ps(y, x, _MM_SHUFFLE(3, 1, 2, 0)), b = _mm_shuffle_ps(y, u, _MM_SHUFFLE(3, 0, 3, 1));
}
inline void together(__m128 r, __m128 g, __m128 b, float* p) {
    const __m128 x = _mm_unpacklo_ps(r, g), y = _mm_unpackhi_ps(r, g);  // r0 g0 r1 g1, r2 g2 r3 g3
    const __m128 z = _mm_shuffle_ps(b, x, _MM_SHUFFLE(3, 2, 1, 0));                 // b0 b1 r1 g1
    _mm_storeu_ps(p, _mm_shuffle_ps(x, z, _MM_SHUFFLE(2, 0, 1, 0)));                    // r0 g0 b0 r1
    _mm_storeu_ps(p + 4, _mm_shuffle_ps(_mm_shuffle_ps(z, z, _MM_SHUFFLE(1, 1, 3, 3)), y, _MM_SHUFFLE(1, 0, 2, 0)));  // g1 b1 r2 g2
    const __m128 w = _mm_shuffle_ps(b, y, _MM_SHUFFLE(3, 2, 3, 2));                 // b2 b3 r3 g3
    _mm_storeu_ps(p + 8, _mm_shuffle_ps(w, w, _MM_SHUFFLE(1, 3, 2, 0)));                // b2 r3 g3 b3
}

inline Rgb load(const float* p) {
    __m128 r, g, b;
    apart(p, r, g, b);
#if SRUP_LANES == 8
    __m128 r1, g1, b1;
    apart(p + 12, r1, g1, b1);
    return {both(r, r1), both(g, g1), both(b, b1)};
#else
    return {r, g, b};
#endif
}
inline void store(const Rgb& c, float* p) {
#if SRUP_LANES == 8
    together(_mm256_castps256_ps128(c.r.v), _mm256_castps256_ps128(c.g.v), _mm256_castps256_ps128(c.b.v), p);
    together(_mm256_extractf128_ps(c.r.v, 1), _mm256_extractf128_ps(c.g.v, 1), _mm256_extractf128_ps(c.b.v, 1), p + 12);
#else
    together(c.r.v, c.g.v, c.b.v, p);
#endif
}

// 0 up to x = 0, 1 from x = 1 on, smooth between.
inline V fade(V x) {
    const V u = least(most(x, 0.0f), 1.0f);
    return u * u * (3.0f - (u + u));
}

struct Two {
    V v, w;
};
// The two values of a table at `at` steps, not below 0; past its end the last ones.
inline Two look(const TouchEnd::Table& t, V at) {
    at = least(at, t.last);
    const Whole i = whole_of(at.v);
    const V part = at - V(float_of(i));
    const Lanes n(i);
    const Four s = four_of([&](int k) { return _mm_loadu_ps(&t.t[n.k[k]].v); });
    return {s.a + s.b * part, s.c + s.d * part};
}
inline V steps_of(V light) { return root(most(light, 0.0f)) * static_cast<float>(kTouchSteps); }

// The photo's light after the curve, and its L*.
inline Two there(const TouchEnd& of, V light) {
    const V at = steps_of(light);
    Two t = look(of.there, at);
    const V steep = (at > of.steep_from) & (at < of.steep_to);
    if (any(steep)) {
        alignas(32) float in[SRUP_LANES], v[SRUP_LANES], w[SRUP_LANES], which[SRUP_LANES];
        SRUP_V(store)(in, light.v), SRUP_V(store)(v, t.v.v), SRUP_V(store)(w, t.w.v), SRUP_V(store)(which, (steep & 1.0f).v);
        for (int k = 0; k < SRUP_LANES; ++k)
            if (which[k] != 0.0f) v[k] = touch_steep(*of.curve, in[k], w[k]);
        t.v = SRUP_V(load)(v), t.w = SRUP_V(load)(w);
    }
    return t;
}

// The cube root of a number that is not very small: its bits by three, then Halley's step: right to 1 in 10000, far less than a byte.
inline V cube_root(V x) {
#if SRUP_LANES == 8
    const V bits = float_of(_mm256_castps_si256(x.v));
    const V g = _mm256_castsi256_ps(_mm256_add_epi32(whole_of((bits * (1.0f / 3.0f)).v), _mm256_set1_epi32(709921077)));
#else
    const V bits = float_of(_mm_castps_si128(x.v));
    const V g = _mm_castsi128_ps(_mm_add_epi32(whole_of((bits * (1.0f / 3.0f)).v), _mm_set1_epi32(709921077)));
#endif
    const V cube = g * g * g;
    return g * (cube + x + x) / (cube + cube + x);
}
// CIELAB's f (cielab.h).
inline V f_of(V v) { return pick(v > 0.008856f, cube_root(most(v, 0.008f)), 7.787f * v + 16.0f / 116.0f); }
inline V light_of_f(V f) { return pick(f > 0.206893f, f * f * f, (f - 16.0f / 116.0f) * (1.0f / 7.787f)); }
inline V lightness(V light) { return 116.0f * f_of(light) - 16.0f; }

// A pixel as CIELAB has it.
struct Lab {
    V f, a, b;  // f of its light
    Lab() = default;
    Lab(const Rgb& c, V light) : f(f_of(light)) {
        a = 500.0f * (f_of((0.412453f / 0.95047f) * c.r + (0.357580f / 0.95047f) * c.g + (0.180423f / 0.95047f) * c.b) - f);
        b = 200.0f * (f - f_of((0.019334f / 1.08883f) * c.r + (0.119193f / 1.08883f) * c.g + (0.950227f / 1.08883f) * c.b));
    }
    Rgb rgb(V light, const float* m) const {
        const V x = 0.95047f * light_of_f(f + a * (1.0f / 500.0f)), z = 1.08883f * light_of_f(f - b * (1.0f / 200.0f));
        const V neutral = (size(a) < 0.01f) & (size(b) < 0.01f);  // as touch_colors_apply: gray to the last bit
        return {pick(neutral, light, m[0] * x + m[1] * light + m[2] * z), pick(neutral, light, m[3] * x + m[4] * light + m[5] * z),
                pick(neutral, light, m[6] * x + m[7] * light + m[8] * z)};
    }
    // How far Warmth and Tint go at this lightness.
    V share() const {
        const V l = 116.0f * f - 16.0f;
        return fade(l * (1.0f / 20.0f)) * fade((100.0f - l) * (1.0f / 20.0f));
    }
};

// Saturation and Vibrance (touch_chroma.h).
struct Chroma {
    const TouchEnd& s;
    const float* gamut;
    V l, chroma, more, dark;  // dark: the share that nearly black colors get of what makes them stronger
    V ca, cb;                 // the hue
    V gray;                   // too little of a color to have one
    Chroma(const TouchEnd& sliders, const float* table, const Lab& p) : s(sliders), gamut(table), l(116.0f * p.f - 16.0f), chroma(root(p.a * p.a + p.b * p.b)) {
        const V one = 1.0f / most(chroma, 1e-6f);
        ca = p.a * one, cb = p.b * one, gray = chroma < 0.01f;
        constexpr float kNone = 0.70710678f;
        more = s.more > 0.0f ? s.more * (1.0f - 0.5f * fade((ca * 0.57357644f + cb * 0.81915204f - kNone) * (1.0f / (1.0f - kNone)))) : V(0.0f);
        dark = fade(l * (1.0f / 12.0f));
    }
    // How many times stronger the sliders ask a color of this chroma to be, and by how much that falls as it gets stronger, both as logarithms.
    V asked(V c, V& falls) const {
        V k = s.more_of_all, to = c * k;
        falls = 0.0f;
        if (s.more > 0.0f) {
            const V v = to * to * (1.0f / 900.0f) + 1.0f;
            k = k * (1.0f + more / v), falls = 2.0f * (v - 1.0f) * more / (v * (v + more));
        }
        if (s.less > 0.0f) {
            const V v = to * to * (1.0f / 1600.0f), left = 1.0f + (1.0f - s.less) * v;
            k = k * left / (1.0f + v), falls = 2.0f * s.less * v / ((1.0f + v) * left);
        }
        return k;
    }
    // The strongest that sRGB shows (TouchGamut::most).
    V end() const {
        const V j = least(most(l, 0.0f), 100.0f) * ((kTouchLights - 1) / 100.0f), u = cb / most(size(ca) + size(cb), 1e-6f);
        const V turn = pick(ca < 0.0f, 2.0f - u, pick(cb < 0.0f, 4.0f + u, u)) * static_cast<float>(kTouchHues / 4);
        const Whole j0 = whole_of(least(j, kTouchLights - 2.0f).v), i0 = whole_of(least(turn, kTouchHues - 1.0f).v);
        const V v = j - V(float_of(j0)), w = turn - V(float_of(i0));
        const Lanes row(j0), column(i0);
        const Four at = four_of([&](int k) {
            const float* p = gamut + static_cast<ptrdiff_t>(row.k[k]) * (kTouchHues + 1) + column.k[k];
            return _mm_loadh_pi(_mm_loadl_pi(_mm_setzero_ps(), reinterpret_cast<const __m64*>(p)), reinterpret_cast<const __m64*>(p + kTouchHues + 1));
        });
        const V up = at.a + w * (at.b - at.a), down = at.c + w * (at.d - at.c);
        return pick((l > 0.0f) & (l < 100.0f), up + v * (down - up), 0.0f);
    }
    // What a* and b* are to be multiplied by.
    V lay() const {
        V falls, k = asked(chroma, falls);
        const V up = k > 1.0f;
        if (any(up)) {
            const V held = 1.0f + dark * (k - 1.0f), x = least(chroma / most(end(), 1e-3f), 1.0f), cube = x * x * x;
            k = pick(up, 1.0f / cube_root(cube + (1.0f - cube) / (held * held * held)), k);
        }
        return pick(gray, s.more_of_all < 1.0f ? s.more_of_all : 1.0f, k);
    }
    // The same to take them away again; `apart`: how many times farther from each other two colors are then.
    V take(V& apart) const {
        constexpr float kLeast = 0.05f;  // of what is left at less than this nothing can be told
        V c = chroma, by = 1.0f;
        V cube = 1.0f;
        if (s.more_of_all * (1.0f + s.more) > 1.0f) {
            const V x = least(chroma / most(end(), 1e-3f), 1.0f);
            cube = x * x * x;
        }
        for (int step = 0; step < 2; ++step) {  // Newton's, on the logarithms
            V falls;
            const V k = most(asked(c, falls), kLeast), up = k > 1.0f;
            const V held = 1.0f + dark * (k - 1.0f), own = held * held * held * (1.0f - cube), all = own + cube;
            const V to = chroma * pick(up, 1.0f / cube_root(all), 1.0f / k);
            const V rest = 1.0f - falls * pick(up, own / all * dark * k / held, 1.0f);
            apart = pick(up, 1.0f + (held * held * held - 1.0f) * cube / all, 1.0f) / rest;
            c = most(c + (to - c) / rest, 0.25f * c);
        }
        by = pick(gray, 1.0f / (s.more_of_all < kLeast ? kLeast : s.more_of_all < 1.0f ? s.more_of_all : 1.0f), c / most(chroma, 1e-6f));
        apart = apart * by;
        return by;
    }
};

// `around`: at these pixels, for the position before and for the one now, the two numbers that make a pixel's surroundings; nullptr: no Highlights
// and Shadows there.
inline void pixels(const TouchWork& t, float* px, const float* plain, const float* const around[4]) {
    Rgb c = load(px);
    V y = c.light();

    // Saturation and Vibrance come before Warmth and Tint: they are taken away after these, and laid on before them.
    const bool off = t.undo || t.pale, on = t.strong || t.lay;
    V faint = 0.0f;  // where they have left too little of a color to tell what it was
    const auto uncolor = [&](Lab& p) {
        if (t.undo) {
            const V share = p.share();
            p.a = p.a - share * t.was.to_a, p.b = p.b - share * t.was.to_b;
        }
        if (!t.pale) return;
        V apart, by = Chroma(t.was, t.gamut, p).take(apart);
        if (plain) faint = fade((apart - 2.0f) * (1.0f / 3.0f));
        else by = least(by, 4.0f);
        p.a = p.a * by, p.b = p.b * by;
    };
    const auto color = [&](Lab& p) {
        if (t.strong) {
            const V by = Chroma(t.now, t.gamut, p).lay();
            p.a = p.a * by, p.b = p.b * by;
        }
        if (!t.lay) return;
        const V share = p.share();
        p.a = p.a + share * t.now.to_a, p.b = p.b + share * t.now.to_b;
    };

    const bool curved = t.was.curved, local = around[0] != nullptr;
    // What of a pixel cannot be told any more: at white, in one channel or in all, how far past it the position before has gone; and at 0 how far
    // colors that were laid on have pushed a channel below that.
    V lost = 0.0f;
    if (plain && (curved || local || t.undo)) {
        lost = fade((c.top() - 0.93f) * (1.0f / 0.07f));
        if (t.undo || t.laid) lost = most(lost, fade(1.0f - least(least(c.r, c.g), c.b) * (1.0f / 0.0009f)));
    }

    Lab lab{};
    if (t.laid || off || !t.tones) {
        lab = Lab(c, y);
        if (off) uncolor(lab);
        if (!t.tones && !any(most(lost, faint) > 0.0f)) {
            if (on) color(lab);
            store(lab.rgb(y, t.from_xyz), px);
            return;
        }
        if (!t.laid && off) c = lab.rgb(y, t.from_xyz);
    }
    Rgb seen{0.0f, 0.0f, 0.0f};  // the picture without any sliders
    V seen_y = 0.0f;
    if (plain) seen = load(plain), seen_y = seen.light();

    // Back to the photo's light.
    V before = y, apart = 1.0f;
    if (local) {
        const V a = V::from(around[0]), b = V::from(around[1]);
        const auto gain = [&](V l) { return look(t.was.gain, least(most(a * l + b, 0.0f), 100.0f) * (kTouchAroundSteps / 100.0f)).v; };
        V by;
        if (plain) by = gain(there(t.was, seen_y).w);
        else {
            by = 1.0f;
            for (int k = 0; k < 4; ++k) by = 0.5f * (by + gain(lightness(y / by)));
        }
        before = before / by, apart = root(1.0f / by);
    }
    if (curved) {
        const Two back = look(t.was.back, steps_of(before));
        before = back.v, apart = apart * back.w;
    }
    if (plain) lost = most(lost, fade((apart - 2.0f) * (1.0f / 3.0f)));  // where one step of a byte was several
    // And forward from there.
    const bool some = plain && any(lost > 0.0f), paler = plain && any(faint > 0.0f);
    if (some && t.laid) before = before + lost * (seen_y - before);
    const auto forward = [&](V light) {
        if (!t.now.curved && !around[2]) return light;
        const Two to = there(t.now, light);
        if (!around[2]) return to.v;
        const V l = plain ? there(t.now, seen_y).w : to.w;
        const V place = least(most(V::from(around[2]) * l + V::from(around[3]), 0.0f), 100.0f);
        return to.v * look(t.now.gain, place * (kTouchAroundSteps / 100.0f)).v;
    };

    if (t.laid) {
        const V after = forward(before);
        if (some || paler) {
            const Lab s(seen, seen_y);
            const V share = most(lost, faint);
            lab.a = lab.a + share * (s.a - lab.a), lab.b = lab.b + share * (s.b - lab.b);
        }
        lab.f = f_of(after);
        if (on) color(lab);
        store(lab.rgb(after, t.from_xyz), px);
        return;
    }

    // Colors follow the light, but not without a limit where it is nearly black: see touch_tones_apply.
    const auto limit = [](V top) { return kTouchMost * least(most(top * (1.0f / kTouchDark), 1.0f), 4.0f); };
    V back = (most(y, 0.0f) + kTouchFloor) / (most(before, 0.0f) + kTouchFloor);  // how much stronger the position before had made the colors
    if (any(back > kTouchMost)) {
        // The limit goes by the strongest channel of the photo, which has the light `before` and (top - y) / back more.
        const V k = kTouchMost / kTouchDark, half = 0.5f * k * before;
        back = least(back, least(most(half + root(half * half + k * most(c.top() - y, 0.0f)), kTouchMost), 4.0f * kTouchMost));
    }
    V flat = c.gray();
    if (some || paler) {
        c = spread(c, y, 1.0f / back, before);
        if (paler) c = mix(c, spread(seen, seen_y, least((most(before, 0.0f) + kTouchFloor) / (most(seen_y, 0.0f) + kTouchFloor), 4.0f), before), faint);
        if (some) c = mix(c, seen, lost);
        y = before = c.light();
        back = 1.0f;
        flat = c.gray();
    }
    const V after = forward(before);
    V by = (most(after, 0.0f) + kTouchFloor) / (most(before, 0.0f) + kTouchFloor);
    if (any(by > kTouchMost)) by = least(by, limit(before + (c.top() - y) / back));
    c = spread(c, y, by / back, after);
    c = {pick(flat, after, c.r), pick(flat, after, c.g), pick(flat, after, c.b)};
    if (on) {
        Lab p(c, after);
        color(p);
        c = p.rgb(after, t.from_xyz);
    }
    store(c, px);
}

inline int row(const TouchWork& t, float* rgb, const float* plain, const float* const around[4], int w) {
    int x = 0;
    for (; x + SRUP_LANES <= w; x += SRUP_LANES) {
        const float* beside[4];
        for (int k = 0; k < 4; ++k) beside[k] = around[k] ? around[k] + x : nullptr;
        pixels(t, rgb + 3 * static_cast<ptrdiff_t>(x), plain ? plain + 3 * static_cast<ptrdiff_t>(x) : nullptr, beside);
    }
    return x;
}

#undef SRUP_V

}  // namespace
}  // namespace srup
