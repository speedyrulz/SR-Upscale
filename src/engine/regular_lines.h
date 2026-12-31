// Faint regular lines that a picture drawn once more has and the one it was drawn from has not (match_tile.h). In flat parts the model sometimes weaves
// them, 1 to 2 levels strong and about 6 pixels apart. Hair and edges are broad in frequency; such lines are peaks.
//
// Squares of 128, every 64 pixels each way, with the root of a Hann window before and after, the picture mirrored at its edges. a, b: the amplitudes of the
// square in P and in V. In each ring of frequencies, 0.039 cycles for a pixel wide, from 0.09 to 0.48:
//   qa, qb = the 0.8 quantile of a and of b in it;  s = the largest a among a frequency and its 8 neighbors
//   b is held to max(2.2 qb, 1.3 s max(qb / qa, 0.7)), with its phase
#pragma once

#include <vector>

namespace srup {

// What is to be added to V, of the lightness of both, [h, w].
std::vector<float> without_lines(const std::vector<float>& P, const std::vector<float>& V, int w, int h);

}  // namespace srup
