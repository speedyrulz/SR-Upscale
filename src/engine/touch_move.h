// The sliders of Touch-up in a viewer: a picture that was made with one position of them, or without any, as it is with another. The arithmetic is
// that of touch.h, by tables and several pixels at a time: fast enough for every frame while a slider moves. No CUDA headers: the CPU unit tests
// compile it.
#pragma once

#include <memory>
#include <vector>

#include "touch.h"
#include "touch_chroma.h"
#include "touch_lanes.h"

namespace srup {

struct TouchSliders {
    TouchTones tones;
    float warmth = 0, tint = 0;          // all -100..100
    float saturation = 0, vibrance = 0;
};

// Where a picture lies on the one that was measured: that one goes from 0 to 1 in both directions. It may reach beyond.
struct TouchArea {
    double x = 0, y = 0, w = 1, h = 1;
};

// What a shader needs that moves the sliders as TouchMove does (srup_touch_numbers has the same, and says what they are).
struct TouchNumbers {
    float was[24] = {}, now[24] = {};
    float steps[8] = {};
    const TouchStep* back = nullptr;  // of the position before; good for as long as that is there
    int back_count = 0;
};

// One position of the sliders, ready for any number of moves from it and to it. It never changes.
class TouchPosition {
public:
    // `around`: the surroundings of m with the curve of these tones; only for Highlights and Shadows, else it may be null. Nothing of m is needed
    // afterwards.
    TouchPosition(const TouchMeasure& m, const TouchSliders& s, std::shared_ptr<const TouchSurroundings> around);

private:
    friend class TouchMove;
    TouchTones tones_;
    TouchCurve curve_;
    bool curved_ = false, tinted_ = false, scaled_ = false;
    std::vector<TouchStep> there_, back_, gain_;
    float steep_from_ = 0, steep_to_ = 0;  // the steps of there_ between which only the curve itself is right
    float to_a_ = 0, to_b_ = 0;  // Warmth and Tint
    TouchChroma chroma_;         // Saturation and Vibrance
    std::shared_ptr<const TouchSurroundings> around_;
    int w_ = 0, h_ = 0;              // the reduced plane
    double across_ = 1, down_ = 1;  // how many of its cells the picture measured has: the last ones may be parts of one
};

class TouchMove {
public:
    // nullptr: none. `laid`: the colors of the picture were laid on its light, whatever that is (srup_paint_apply), after the tones: a* and b* stay
    // while the light changes. Else they are the photo's own and follow the light.
    TouchMove(const TouchPosition* was, const TouchPosition* now, bool laid);
    bool nothing() const { return !tones_ && !undo_ && !lay_ && !scales_; }

    // `rgb`: interleaved linear light, 1 = white, `stride` pixels from one row to the next, 0: w. `at`: where it lies. `plain`: the same picture without
    // any sliders at the same pixels, packed, or nullptr: it says what the pixels do not say any more, that is what the position before has pushed
    // past black and white, and how light it was around a pixel. Without it that is guessed. On the calling thread alone. `eight`: at a time, else four; for tests, the
    // result is the same but for its last bits.
    void apply(float* rgb, int stride, int w, int h, const TouchArea& at, const float* plain, bool eight = TouchMove::eight()) const;
    static bool eight();  // whether this processor can
    TouchNumbers numbers() const;  // also of positions without their surroundings

private:
    struct Around;
    static TouchEnd end(const TouchPosition* p);
    const TouchPosition *was_, *now_;
    bool laid_, tones_;           // the tones are others
    bool undo_, lay_;             // Warmth and Tint are to be taken away, and laid on,
    bool scales_, pale_, strong_;  // and Saturation and Vibrance: they are others; the position before has some; the one now
};

}  // namespace srup
