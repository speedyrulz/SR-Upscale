// What the last pass of a picture has drawn (finer.h), matched to the picture that it was drawn from, so that it keeps that one's look: its broad
// tones, how soft it is and its grain, and no faint lines that only the drawing has. P: the picture, U: what was drawn, at the same size; all lengths in pixels of it, brightness 0..1.
//
//   tones     U + blur(P - U, 10), each channel
//   softness  detail = the standard deviation of the Laplacian of Gaussian (sigma 1) of the lightness in a square of 81, at every 8th pixel. There the
//             least blur, 0 to 1.6, at which U has at most 0.92 of P's; these smoothed over 2 places, and evenly from one to the next. Never sharper.
//   grain     lightness only, in the bands of grain_noise.h: how strong one is, is the root of its mean square in 7 x 7, of which the 0.2 quantile over a
//             square of 99. What is missing of P's is added as noise, less over the last 30 of 255 levels toward black and white. It is kept
//             apart from the picture: sharpened with it, it would get coarse.
//   lines     lightness only: faint regular ones that U with its grain has and P has not are held back in the picture, not in the grain (regular_lines.h).
//
// All of it is worked out inside the tile, mirrored at its edges; what two neighbors differ by, the blend hides.
#pragma once

#include <cstdint>
#include <vector>

namespace srup {

constexpr float kKeptGrainStep = 1.0f / (4 * 255);  // of the grain as it is kept, one signed byte for a pixel: up to 32 levels either way

// picture, made: planar [3, h, w]; `made` is changed. (left, top): where the tile lies in the whole picture, by which the noise goes. grain: [h, w].
void match_tile(const std::vector<float>& picture, std::vector<float>& made, int w, int h, int left, int top, std::vector<float>& grain);

}  // namespace srup
