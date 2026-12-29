// The broad brightness of the tiles of an upscale. The 4B model gives every tile one of its own: a tile of sky alone comes out some
// levels lighter than the photo, its neighbor with a dark figure in it a little darker, and in an even sky the join of the two shows.
// So each tile gets that of the picture it was made of, before the tiles are joined:
//
//   tile + blur(luma(picture) - luma(tile))
//
// the blur (a Gaussian of kToneSigma pixels of the result) over the tile alone, and the same added to red, green and blue. A tile's part
// depends on nothing but that tile, so one that comes later changes no other, and a part of a result is the same as in the whole.
// Flash's results have theirs from the picture already (wavelet.h).
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "merge_tile.h"
#include "tiling.h"

namespace srup {

constexpr double kToneSigma = 64;
constexpr int kToneCell = 8;  // it is worked out on the means of so many pixels squared; the sides of Tiling::Area's tiles are multiples of 16

// What is added to a tile, one value for a cell (0..1 is black to white).
struct ToneField {
    int w = 0, h = 0;
    std::vector<float> v;
    explicit ToneField(const Rect& out) : w(out.w / kToneCell), h(out.h / kToneCell), v(static_cast<size_t>(w) * h) {}
};

// The two steps: a row of cells of the difference (any order, any thread), and then the blur. tile: planar [3, out.h, out.w], -1..1, FP16 or
// BF16. picture: planar [3, .., row], 0..1, of which the tile was made of `in`; out is `scale` times that.
void tone_difference(const uint16_t* tile, bool f16, const Rect& out, const float* picture, size_t plane, int row, const Rect& in, int scale, int cell_row,
                     ToneField& f);
void tone_blur(ToneField& f);

// What a job adds to a tile. was: with a mask (Job::keep_outside), what its other job adds to the same tile: outside the mask it is that,
// to the last bit, as the pixels are.
struct TileTones {
    std::shared_ptr<const ToneField> now, was;
    MaskPart part;
    std::vector<float> mask;
    void row(int y, int x0, int n, float* out) const;  // for the tile's pixels x0 .. x0 + n of row y
};

}  // namespace srup
