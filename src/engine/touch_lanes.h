// What touch_move.cpp and touch_lanes8.cpp share: the pixels of a move of the sliders, four at a time or, on a processor with AVX2, eight. Both are
// compiled from touch_lanes.inl and give the same but for the rounding of a float. Neither this file nor that one may bring functions of other headers along: of
// two copies of one, the one made for AVX2 might be linked for every processor.
#pragma once

namespace srup {

class TouchCurve;

struct TouchStep {  // of a table: two values, and how much more each has at the next step
    float v, dv, w, dw;
};

// The tables of the curve are even in the root of the light: there every curve is smooth down to black.
constexpr int kTouchSteps = 1024;
constexpr int kTouchAroundSteps = 256;  // from L* 0 to 100
constexpr float kTouchFloor = 0.0005f, kTouchMost = 8.0f, kTouchDark = 0.0044f;  // how far colors follow the light: as touch_tones_apply has them
constexpr int kTouchLights = 401, kTouchHues = 512;                              // of TouchGamut's table

// One position of the sliders as the pixels need it (TouchPosition).
struct TouchEnd {
    struct Table {
        const TouchStep* t = nullptr;
        float last = 0;  // the number of its last step
    };
    bool curved = false;
    Table there, back, gain;
    float steep_from = 0, steep_to = 0;
    const TouchCurve* curve = nullptr;
    float to_a = 0, to_b = 0;
    float more_of_all = 1, more = 0, less = 0;  // Saturation and Vibrance (TouchChroma)
};

struct TouchWork {
    TouchEnd was, now;
    bool laid = false, tones = false, undo = false, lay = false, pale = false, strong = false;  // as in TouchMove
    const float* gamut = nullptr;  // TouchGamut's table
    float from_xyz[9] = {};        // to linear sRGB
};

// Of a row of `w` pixels as many as go into whole fours or eights; how many that were. `plain` and `around`: as TouchMove::apply has them, for the
// first pixel; nullptr: there is none.
int touch_four(const TouchWork& t, float* rgb, const float* plain, const float* const around[4], int w);
int touch_eight(const TouchWork& t, float* rgb, const float* plain, const float* const around[4], int w);

float touch_steep(const TouchCurve& curve, float light, float& l);  // the light after the curve and its L*, where no table follows it

}  // namespace srup
