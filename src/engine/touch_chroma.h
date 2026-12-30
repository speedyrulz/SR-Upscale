// Saturation and Vibrance of the Touch-up editor (touch.h): the chroma of CIELAB that a color gets instead of its own. Its hue and its
// lightness stay, so all of it is a map from chroma to chroma at one hue and one lightness: it rises, without a jump, and leaves 0 at 0. Nothing
// but arithmetic, for whatever has to do the same in another place.
//
// The way back, from a picture that has the sliders in it to the colors before them: hue and lightness are still there, and with them
// touch_skin, touch_dark and the end that TouchGamut gives. What is left is one rising function of the chroma, touch_chroma: bisection, or a table
// of it, gives the chroma it was made from (between 0 and that of the picture where the sliders make colors stronger). Below 0 it can be solved
// too, but near Saturation -100 the rounding to 8 bits grows with 1 / gain, and at -100 every color is 0: there the photo has to be asked.
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace srup {

// The two sliders, -100..100, as the map takes them.
struct TouchChroma {
    float gain = 1;  // of Saturation, 0..2
    float more = 0;  // of Vibrance above 0: how much a very pale color gains
    float less = 0;  // of Vibrance below 0: how much a very strong one loses
    TouchChroma() = default;
    TouchChroma(float saturation, float vibrance)
        : gain(1.0f + saturation / 100.0f), more(1.5f * std::max(vibrance, 0.0f) / 100.0f), less(0.75f * std::max(-vibrance, 0.0f) / 100.0f) {}
    bool same() const { return gain == 1.0f && more == 0.0f && less == 0.0f; }
};

// How far a hue is that of skin, light or dark: 1 at 55 degrees, a half 31 degrees away from it, 0 from 45 on. (ca, cb): a* and b* / chroma.
inline float touch_skin(float ca, float cb) {
    constexpr float kNone = 0.70710678f;
    const float u = std::clamp((ca * 0.57357644f + cb * 0.81915204f - kNone) / (1.0f - kNone), 0.0f, 1.0f);
    return u * u * (3.0f - 2.0f * u);
}

// The share of what they gain that nearly black colors get, by L*: they are noise and compression, and would show as blotches.
inline float touch_dark(float l) {
    const float u = std::clamp(l / 12.0f, 0.0f, 1.0f);
    return u * u * (3.0f - 2.0f * u);
}

// What the sliders ask for, whether a screen can show it or not. Rising: Vibrance leaves a slope of at least 1 - more / 8 above 0, and of
// 1 - 1.125 less below.
inline float touch_asked(const TouchChroma& s, float c, float skin) {
    constexpr float kPale = 30.0f, kStrong = 40.0f;
    c *= s.gain;
    if (s.more > 0.0f) c *= 1.0f + s.more * (1.0f - 0.5f * skin) / (1.0f + c * c / (kPale * kPale));
    if (s.less > 0.0f) c *= 1.0f - s.less * c * c / (kStrong * kStrong + c * c);
    return c;
}

// The strongest chroma of each hue and lightness that is still inside sRGB. Where that end is as steep as a wall (light yellow: 40 at one hue, 96
// one degree on) it is lower, 6 a degree and 12 for 1 of L* at the most: neighbors in a picture must not part there. It does not depend on
// the sliders: worth keeping for each pixel while one moves.
class TouchGamut {
public:
    static const TouchGamut& get();  // made at the first call: some 50 ms, once
    // a and b: a* and b* of any chroma but 0, or its direction.
    float most(float l, float a, float b) const {
        if (!(l > 0.0f && l < 100.0f)) return 0.0f;
        const float j = l * ((kLights - 1) / 100.0f), i = turn(a, b) * (kHues / 4);
        const int j0 = std::min(static_cast<int>(j), kLights - 2), i0 = std::min(static_cast<int>(i), kHues - 1);
        const float v = j - static_cast<float>(j0), u = i - static_cast<float>(i0);
        const float* p = &most_[static_cast<size_t>(j0) * (kHues + 1) + i0];
        const float *q = p + kHues + 1, up = p[0] + u * (p[1] - p[0]), down = q[0] + u * (q[1] - q[0]);
        return up + v * (down - up);
    }
    // For several at a time: the table, kLights rows of kHues + 1.
    static constexpr int kLights = 401, kHues = 512;
    const float* table() const { return most_.data(); }

private:
    // The hue without an angle: 0..4 once around, from +a* over +b*.
    static float turn(float a, float b) {
        const float u = b / (std::fabs(a) + std::fabs(b));
        return a < 0.0f ? 2.0f - u : b < 0.0f ? 4.0f + u : u;
    }
    TouchGamut();
    std::vector<float> most_;  // row by row from L* 0 to 100, the first hue again at the end
};

// A gain held inside that: from `c` to `asked`, where `most` is the end. As asked far from the end, less and less toward it, and the end itself
// stays: 1 / y^3 = 1 / most^3 + (1 - (c / most)^3) / asked^3, which lies between c and both of the others, and rises with c. A color beyond the
// end stays too. For asked = k c there is a way back: c^3 = y^3 most^3 / (k^3 most^3 - (k^3 - 1) y^3).
inline float touch_held(float c, float asked, float most) {
    if (c >= most) return c;
    const float x = c / most, k = c / asked;
    return c / std::cbrt(x * x * x + (1.0f - x * x * x) * k * k * k);
}

// All of it, for one color. `most` counts only where it gets stronger: when touch_asked gives no more than c, it may be anything.
inline float touch_chroma(const TouchChroma& s, float c, float skin, float l, float most) {
    const float asked = touch_asked(s, c, skin);
    return asked > c ? touch_held(c, c + touch_dark(l) * (asked - c), most) : asked;
}

}  // namespace srup
