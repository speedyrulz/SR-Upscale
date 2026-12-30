// Flash's wavelet step (fast.wavelet of the 1.2.0 reference) on the CPU: the low frequencies of the result are
// replaced by those of the whole-picture bicubic enlargement. Five passes of the 3 x 3 binomial filter
// [1 2 1]^T [1 2 1] / 16 at dilations 1, 2, 4, 8 and 16, each with replicate padding, over (bicubic - result),
// added to the result and clamped to [0, 1].
#pragma once

namespace srup {

// How far the five passes reach: 1 + 2 + 4 + 8 + 16 pixels.
constexpr int kWaveletReach = 31;

// sr and ref: planar float [3, h, w], one rectangle of the picture (the blended result and the bicubic
// enlargement). On return sr = clamp(sr + filtered(ref - sr), 0, 1). The rectangle's edges are padded by
// replication, which is the reference's padding where they are the picture's edges; elsewhere the values within
// kWaveletReach of an edge are not the picture's and the caller discards them. Threaded over upright strips; each 3 x 3
// pass is computed as a horizontal then a vertical 3-tap pass (the same filter, float32 throughout). ref is working
// memory: it is not what it was afterwards.
void wavelet_correct(float* sr, float* ref, int w, int h);

}  // namespace srup
