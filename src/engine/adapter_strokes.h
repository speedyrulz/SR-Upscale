// The steps of the model for color strokes (recipe "paint-strokes"; stroke_colors.h has what is shown and what is made of the answers).
#pragma once

#include <functional>
#include <vector>

#include "adapter.h"
#include "srup.h"

namespace srup {

class Transformer;
class Vae;

std::vector<StrokeWish> stroke_wishes(const srup_stroke_wish* wishes, int count);  // checked

// As srup_engine_color_strokes. The transformer holds the adapter; runs on the calling thread's device. stepped: after each step. Returns whether
// there was one.
bool adapter_strokes(Transformer& tr, Vae& vae, const AdapterRecipe& recipe, const float* rgb, int width, int height,
                     std::vector<StrokeWish> wishes, float* plain, int32_t* plain_known, float* layer, const std::function<void()>& stepped);

// What the model is shown of a photo with colors laid on it by hand, w x h, interleaved RGB 0..1: the photo without its colors, its own lightness, and
// `share` of a* and b* (`colors`: the two planes). Where they are 0 it is the photo without its colors to the last bit.
void strokes_on_photo(const float* rgb, int width, int height, const float* colors, double share, int w, int h, float* seen);

// As srup_engine_paint_strokes: one step.
void adapter_paint_strokes(Transformer& tr, Vae& vae, const AdapterRecipe& recipe, const float* rgb, int width, int height, const float* colors,
                           float* seen, float* made);

}  // namespace srup
