// A picture's colours put on it: any a*b* chroma, smaller than the picture or not. For whatever makes colours: a pass over
// the whole photo (adapter_pass.h), its tiles (adapter_colorize.h) and the colourisers (colorize.h).
#pragma once

namespace srup {

struct RestoreCurve;

// Puts the chroma (planar a*b*, ab_width x ab_height) on interleaved float RGB (sRGB, 0..1) in place: each pixel
// keeps its own CIELAB lightness and takes the chroma resized bilinearly (half-pixel centres, edges clamped, as
// PyTorch's bilinear interpolation without corner alignment) times `strength`. curve (adapter_fields.h), when given: the
// lightness goes through it first. The buffer holds the rectangle at
// (x0, y0) of a picture full_width x full_height, so patches give the same pixels as the whole. Several CPU threads.
void colorize_apply(const float* ab, int ab_width, int ab_height, float strength, float* rgb, int width, int height,
                    int x0, int y0, int full_width, int full_height, const RestoreCurve* curve = nullptr);
// One pixel of a picture, without a curve: the same bits.
void colorize_at(const float* ab, int aw, int ah, float strength, float* p, int x, int y, int full_width, int full_height);

}  // namespace srup
