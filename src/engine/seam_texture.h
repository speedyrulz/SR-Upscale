// The texture of blended tiles gets its strength back (Tiling::Area). Two tiles have the same picture but different
// invented grain, and the mean of the two is softer than either: at x4 it kept 0.83 of the texture. So the blend also
// takes the mean of how strong the fine detail is in each tile, and the detail of the blended picture is raised to that:
//
//   fine(p)   = p - blur(p, 1.5)
//   energy(p) = blur(luma(fine(p))^2, 5)
//   result    = blur(sum, 1.5) + fine(sum) * sqrt((mean of energy(tile) + c) / (energy(sum) + c)), the root from 1 to 1.6
//
// with values from 0 to 1. A pixel depends on what lies up to kTextureReach away; where only one tile weighs something
// in there, the root is 1 and nothing changes, so only the seams and that much around them are computed (job.cpp).
// Plain IEEE float32 in a fixed order, as the blend: the same bytes on every machine, and a part of a picture has the
// same as the whole. (Formula and tests: the "strength kept" blend of 2026-12-25.)
#pragma once

#include <vector>

#include "tiling.h"

namespace srup {

constexpr int kTextureReach = 20;  // the radius of the fine filter (5) and of the wide one (15)

// Three planes of float over a rectangle of the result.
struct Planes {
    Rect at;
    std::vector<float> v;  // [3, h, w]
    explicit Planes(const Rect& r) : at(r), v(static_cast<size_t>(3) * r.w * r.h) {}
    size_t plane() const { return static_cast<size_t>(at.w) * at.h; }
    float* row(int c, int y) { return v.data() + c * plane() + static_cast<size_t>(y - at.y) * at.w; }
    const float* row(int c, int y) const { return v.data() + c * plane() + static_cast<size_t>(y - at.y) * at.w; }
};

Rect grown(const Rect& r, int by);
Rect common(const Rect& a, const Rect& b);  // w or h 0: nothing

// energy() over `to` ([h, w], row by row) of the picture `whole`, of which p holds at least what lies within
// kTextureReach of `to`. Beyond the edge of `whole` its last row or column goes on.
void texture_energy(const Planes& p, const Rect& whole, const Rect& to, std::vector<float>& out);

// result over `to`, interleaved RGB, clamped to 0..1. sum and whole: as p and whole above. wanted: the mean of the tiles'
// energies over `to`.
void raise_texture(const Planes& sum, const Rect& whole, const Rect& to, const std::vector<float>& wanted, float* rgb);

}  // namespace srup
