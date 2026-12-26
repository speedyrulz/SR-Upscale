// What stands before and after the one pass of a tone or a restoration adapter (recipes "tone-fields" and
// "restore-guided", adapter.h), and the first of "colorize-guided": the picture the model is shown, the smooth fields that say what it changed, and laying
// these on a picture of any size, pixel by pixel. The model's own picture is never used itself: it is small, and its
// detail is not the photo's. Everything here runs on the CPU; no CUDA headers.
//
// Tone: darkening is a filter laid over the photo, lightening is added to it; each is a straight function of the photo's
// own lightness in every neighbourhood (a guided filter, He et al., solved at the size of the pass).
// Restoration: the lightness goes through one rising curve; a* and b* are in every neighbourhood a straight function of
// the photo's own L*, a* and b*. So nothing runs over the borders of things, however small the pass was.
// "colorize-guided": the colours as they were painted, which tiles then fit to the borders, and the same rising curve.
#pragma once

#include <vector>

#include "adapter.h"

namespace srup {

// The picture the model is shown: reduced (Lanczos) or enlarged (bicubic, A = -0.5) to w x h in 8 bits, as Pillow does
// it to the last bit; the adapters are trained on such pictures. rgb, out: interleaved, 0..1 (rgb is rounded to 8 bits
// first).
enum class SeenAs {
    Color,
    Lightness,  // its colours taken away, the lightness kept
    Mean        // the mean of red, green and blue, as what is upscaled
};
void adapter_pass_input(const float* rgb, int width, int height, int w, int h, SeenAs as, float* out);

// ---- tone ----

constexpr int kToneFields = 6;  // Ah, Bh (darkening), As, Bs (lightening), the change of a* and of b*

// seen, made: what the model was shown and what it painted, interleaved RGB 0..1, w x h. fields: kToneFields planes of
// w x h. Where `seen` is grey all over, the two colour planes are 0.
void tone_fields(const ToneNumbers& n, const float* seen, const float* made, int w, int h, float* fields);

// The tint of a black-and-white or toned photo at each lightness: points with rising L*.
constexpr int kTintSteps = 33;
struct ToneTint {
    int points = 0;
    float x[kTintSteps] = {}, a[kTintSteps] = {}, b[kTintSteps] = {};
};
// From the photo in its own colours at the size of the pass (interleaved RGB). White paper is left out: there the tint
// is lost, and it is what is to be filled in.
ToneTint tone_tint(const float* rgb, int w, int h);

// A rectangle of a picture of full_w x full_h.
struct FieldRect {
    int x = 0, y = 0, w = 0, h = 0, full_w = 0, full_h = 0;
};

// Lays the fields (planes of fw x fh) on the rectangle `rgb` (interleaved) in place. highlights, shadows: 0 leaves the
// photo as it is, 1 is what the adapter wants. tint: for a photo that keeps its own instead of the adapter's colours.
void tone_apply(const float* fields, int fw, int fh, float highlights, float shadows, float color_from, float color_to,
                const ToneTint* tint, float* rgb, const FieldRect& r);

// ---- restoration ----

constexpr int kRestoreFields = 8;  // for a*, then for b*: the factors of L*, a* and b*, and a constant
constexpr int kRestoreStep = 4;    // the fields are kept at a quarter of the pass's size
constexpr int kMaxCurve = 131;     // the most steps a recipe may have, and the two ends

struct RestoreCurve {
    int points = 0;
    float x[kMaxCurve] = {}, y[kMaxCurve] = {};
    // The curve that goes only this part (0..1) of the way: between the points both are straight, so it is the same part
    // everywhere.
    RestoreCurve share(float part) const {
        RestoreCurve c = *this;
        for (int i = 0; part < 1.0f && i < points; ++i) c.y[i] = x[i] + part * (y[i] - x[i]);
        return c;
    }
};

// The lightness fy = (L* + 16) / 116 (cielab.h) through the curve.
float curve_fy(const RestoreCurve& curve, float fy);

inline int restore_field_side(int n) { return (n + kRestoreStep - 1) / kRestoreStep; }
// fields: kRestoreFields planes of restore_field_side(w) x restore_field_side(h). full: when given, receives them at the
// size of the pass, before they are reduced (tests).
void restore_fields(const RestoreNumbers& n, const float* seen, const float* made, int w, int h, float* fields,
                    RestoreCurve& curve, std::vector<float>* full = nullptr);

// weight, keep_tint: as srup_color_apply's.
void restore_apply(const float* fields, int fw, int fh, const RestoreCurve& curve, float weight, float keep_tint, float* rgb,
                   const FieldRect& r);

// ---- guided colouring ----

constexpr int kGuidedFields = 2;  // a* and b* of what the model painted

// fields: kGuidedFields planes of w x h. curve: from the lightness of the photo's mean of red, green and blue, which is what
// gets the colours, to that of `made`.
void guided_fields(int curve_steps, const float* seen, const float* made, int w, int h, float* fields, RestoreCurve& curve);

}  // namespace srup
