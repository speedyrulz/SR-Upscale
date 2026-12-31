// The steps of finish_math.h on the card: one thread for each pixel.
#pragma once

#include <cuda_runtime.h>

#include "finish_colors.h"
#include "finish_math.h"
#include "mask_math.h"

#define FINISH_STEPS(X) X(Filter) X(Grey) X(Without) X(With) X(Shift) X(Mix) X(Detail) X(Layer) X(Lay) X(Bilateral) \
    X(Tones) X(Restored) X(Contrast) X(Skin) X(GrainDown) X(GrainAcross) X(PaintPhoto) \
    X(Votes) X(Around) X(Beyond) X(Fade) X(SmoothTo) X(Moved) X(Counts) X(SquareTo) X(Products) X(BoxTo) X(Solve) X(Outline)

namespace srup::finish {

#define FINISH_DECLARE(Step) void run(const Step& step, int w, int h, cudaStream_t stream);
FINISH_STEPS(FINISH_DECLARE)
#undef FINISH_DECLARE

}  // namespace srup::finish
