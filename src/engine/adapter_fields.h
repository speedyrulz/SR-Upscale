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

#include <cstdint>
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
// The picture (interleaved, 0..1) at another size, in 8 bits as Pillow does it: bicubic to a larger one, Lanczos to a smaller.
void resize_photo(const float* rgb, int width, int height, int w, int h, std::vector<uint8_t>& out);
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

// ---- the tones of a photo that is drawn anew ("paint-photo", version 2) ----

constexpr int kDrawnFields = 3;  // a* and b* as above, then what the pass did to the broad lightness beside the curve
// The last plane; the first two and the curve are guided_fields'. sigma: of a Gaussian, pixels of the pass.
void broad_light(const float* seen, const float* made, int w, int h, const RestoreCurve& curve, double sigma, float* light);
// The lightness L* of `rgb` goes from the share `from` of the pass's to the share `to`: at a share s it is
//   L + s * (curve(L) - L + broad)
// with L the photo's own. The way back is exact, but for what was clipped at black or white. a* and b* stay.
void paint_tones(const float* light, int fw, int fh, const RestoreCurve& curve, float from, float to, float* rgb, const FieldRect& r);
// One pixel of a picture of full_w x full_h, from the lightness of the photo (from = 0): the same bits.
void paint_tones_at(const float* light, int fw, int fh, const RestoreCurve& curve, float to, float* p, int x, int y, int full_w, int full_h);
// `drawn` (interleaved, w x h) keeps the broad lightness of `before`: sigma as above, but in pixels of this picture.
void hold_light(const float* before, double sigma, float* drawn, int w, int h);
// `drawn` keeps the local contrast of `before` too: in no neighbourhood is there more of it than the photo has there, band by
// band of the lightness, but for what is finer than the photo's blur: there each band may be as strong beside the next broader one
// as a clean edge has it, and where it does not go with that one, as skin, cloth and grass do not, only `texture` times that (the fine ones).
void calm_detail(const float* before, double texture, float* drawn, int w, int h);
// How blurred a photo is: the width of its strongest edges, as the sigma of a Gaussian in pixels of the photo at the long side
// `side`; 0 where they are sharp. Told by how much they lose when they are blurred a little more, so neither the photo's size
// nor its contrast matter, and grain matters little.
double edge_blur(const float* rgb, int width, int height, int side);
// Grain and the paper's mottle off a photo reduced to what it can show: every pixel becomes the mean of those around it whose
// surroundings look the same (non-local means); `level`: how strong what goes may be, levels of 8 bits. In place, w x h, RGB.
void take_grain(std::vector<uint8_t>& px, int w, int h, double level);
// `drawn` is over all as light as `before`: every place as much lighter or darker (L*). Interleaved RGB 0..1, both w x h.
void hold_mean_light(const float* before, float* drawn, int w, int h);
// The model paints what it draws in stronger colours each time: `drawn` gets no stronger ones, over all, than `before` has.
// Interleaved RGB 0..1, both w x h.
void hold_strength(const float* before, float* drawn, int w, int h);
// The picture (8 bits, RGB) in grey, as light as it was.
void without_colours(std::vector<uint8_t>& px, int w, int h);
// `light` is another drawing of the same picture, from a grey copy of it. Where the two clearly disagree (at letters and badges:
// colour that is blurred makes the model invent there), `drawn` gets the lightness of `light`, with its own broad tones, and its
// colours follow the borders of that; everywhere else it stays as it is. Interleaved RGB 0..1, both w x h; light is changed.
void take_lines(float* light, float* drawn, int w, int h);
// In a photo blurred by `sigma` (pixels) nothing of what was photographed is finer than that. What is, single specks and
// scratches that stand out of the grain, gets the colour around it: the median. Grain and paper stay. share: 0..1, how much
// of it is done. In place.
void take_specks(float* rgb, int width, int height, double sigma, double share);

}  // namespace srup
