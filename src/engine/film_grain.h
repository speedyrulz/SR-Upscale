// The grain of a photo that is drawn anew: what the drawing took away of its finest structure, without the dust and what lies on
// the borders of things. It is laid on the finished upscale: before that the upscaler would draw it into something else.
#pragma once

#include <cstdint>
#include <vector>

#include "adapter_fields.h"

namespace srup {

constexpr float kGrainStep = 8.0f;  // a photo's grain is kept in eighths of L*

// photo, drawn: interleaved RGB 0..1, w x h and dw x dh, the whole of the same picture with the same broad tones. grain: w x h, L* in
// steps of 1 / kGrainStep.
void film_grain(const float* photo, int w, int h, const float* drawn, int dw, int dh, int8_t* grain);
// Lays it (gw x gh, stretched over the whole picture) on the lightness of the rectangle `rgb`. amount: 1 as strong as it was.
void lay_grain(const int8_t* grain, int gw, int gh, float amount, float* rgb, const FieldRect& r);
// What each of the n rows (or columns) from `first` on, of a side `to` long, is made of there: the grain's first one, how many, and their shares, `wide` places
// for each.
struct GrainLines {
    std::vector<int> first, count;
    std::vector<float> share;
    int wide = 0;
};
GrainLines grain_lines(int from, int to, int first, int n);

}  // namespace srup
