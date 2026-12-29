// The arithmetic of the Touch-up editor on a photo before its upscale (srup.h, srup_touch_*): tones of the whole photo, saturation and
// vibrance (touch_chroma.h), warmth and tint, light and color laid on by hand. Interleaved float RGB, sRGB values, in place. Nothing is
// cut to 0..1: what one step pushes past black or white the next can bring back. A pixel that no step changes keeps its bits. No CUDA
// headers: the CPU unit tests compile it.
#pragma once

#include <vector>

namespace srup {

struct TouchTones {
    bool auto_levels = false;
    float brightness = 0, contrast = 0, highlights = 0, shadows = 0;  // -100..100
    bool any() const { return auto_levels || brightness != 0 || contrast != 0 || local(); }
    bool local() const { return highlights != 0 || shadows != 0; }  // the two that look at a pixel's surroundings
};

// What the tones need to know of the whole photo, once for all positions of the sliders.
struct TouchMeasure {
    int width = 0, height = 0;   // of the photo measured
    float lo = 0, hi = 100;      // L* below which its darkest 0.5 % lie, and above which its lightest; without a border of 3 %
    float mid = 50;              // the L* of its middle pixel, without that border
    int cell = 1, w = 0, h = 0;  // the reduced plane: means of L* over cell x cell pixels, at most 1024 on the long side
    std::vector<float> light;
};
TouchMeasure touch_measure(const float* rgb, int width, int height);
// The same with a reduced plane of a quarter as wide and high: for surroundings in a tenth of the time that are nearly right.
TouchMeasure touch_rough(const TouchMeasure& m);

// Auto levels, Brightness and Contrast as one function of L*, also below 0 and above 100: rising, without a jump.
class TouchCurve {
public:
    TouchCurve(const TouchMeasure& m, const TouchTones& t);
    float operator()(float l) const;
    bool same() const { return same_; }  // changes nothing

private:
    friend class TouchMove;  // gives its numbers to a shader
    float levels(float l) const;

    float power_ = 1, contrast_ = 0;
    // Auto levels: three tones, where they go, and how steep the curve is there
    float lo_ = 0, mid_ = 0, hi_ = 0, to_lo_ = 0, to_mid_ = 0, to_hi_ = 0, at_lo_ = 1, at_mid_ = 1, at_hi_ = 1;
    bool levels_ = false, same_ = true;
};

// How light it is around each place, for Highlights and Shadows: the reduced plane after the curve, smoothed over 2 % of its long
// side but not across clear edges. Two planes: the surroundings of a pixel of lightness L are a L + b.
struct TouchSurroundings {
    std::vector<float> a, b;  // each of the reduced plane's size
};
TouchSurroundings touch_surroundings(const TouchMeasure& m, const TouchCurve& curve);
int touch_reach(const TouchMeasure& m);  // so many cells to each side go into a mean of it

// The place of a buffer in its picture. full_w x full_h may be another size than that measured (a reduced copy for the screen, the
// file's own size): the tones are the same.
struct TouchRect {
    int x = 0, y = 0, w = 0, h = 0, full_w = 0, full_h = 0;
};
// Any rectangle gets the same as that part of the whole. `s`: of this measure and this curve; only for Highlights and Shadows, else
// it may be null.
void touch_tones_apply(const TouchMeasure& m, const TouchTones& t, const TouchSurroundings* s, float* rgb, const TouchRect& r);

struct TouchColors {
    float warmth = 0, tint = 0;    // -100..100
    const float* color = nullptr;  // w x h x 3: a* and b*, each times the weight, and the weight 0..1; or none
    const float* light = nullptr;  // w x h: stops; or none
    int stride = 0;                // pixels from one row of rgb to the next; 0: w
    int layer_stride = 0;          // the same for color and light; 0: w
    float saturation = 0, vibrance = 0;  // -100..100
};
// Saturation and Vibrance, Warmth and Tint, then the light, then the color. Up to 65536 pixels on the calling thread alone.
void touch_colors_apply(const TouchColors& c, float* rgb, int w, int h);

}  // namespace srup
