// What every step on a finished color does with values below 0 and above 1.
#pragma once

#include <algorithm>

namespace srup {

// A pixel for a step that is only made for colors inside 0..1: `q` is the pixel cut to that, for the step to calculate with; the rest,
// what a step before has pushed past an end, is added to its result, which is not cut either. So it is not lost when a later step
// brings it back, and the caller cuts once, at the end. Of a pixel inside 0..1 nothing is left over: rest is 0.
struct CutPixel {
    float q[3], rest[3];
    explicit CutPixel(const float* p) {
        for (int c = 0; c < 3; ++c) {
            q[c] = p[c] >= 0.0f ? std::min(p[c], 1.0f) : 0.0f;  // a NaN is 0
            rest[c] = p[c] > 1.0f ? p[c] - 1.0f : p[c] < 0.0f ? p[c] : 0.0f;
        }
    }
    bool neutral() const { return q[0] == q[1] && q[1] == q[2]; }
    float mean_rest() const { return (rest[0] + rest[1] + rest[2]) / 3.0f; }
    // `strength`: how much of its color a step has left the pixel; the rest keeps as much of its own.
    void add_rest(float* p, float strength = 1.0f) const {
        if (strength == 1.0f) {
            for (int c = 0; c < 3; ++c) p[c] += rest[c];
            return;
        }
        const float m = mean_rest();
        for (int c = 0; c < 3; ++c) p[c] += m + (rest[c] - m) * strength;
    }
};

}  // namespace srup
