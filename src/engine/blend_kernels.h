// The steps of blend_math.h on the card, over w x h pixels.
#pragma once

#include <cuda_runtime.h>

#include "blend_math.h"

#define JOIN_STEPS(X) \
    X(Stored) X(Bicubic) X(Put) X(Missing) X(Finish) X(Luma) X(Blur) X(Fine) X(Want) X(Gain) X(Raise) X(Take) X(Less) X(Three) X(Pack)

namespace srup::join {

#define JOIN_DECLARE(Step) void run(const Step& step, int w, int h, cudaStream_t stream);
JOIN_STEPS(JOIN_DECLARE)
#undef JOIN_DECLARE

}  // namespace srup::join
