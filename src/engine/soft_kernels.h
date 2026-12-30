// The steps of soft_math.h on the card: one thread for each value, over w x h of them.
#pragma once

#include <cuda_runtime.h>

#include "soft_math.h"

#define SOFT_STEPS(X)                                                                                                                   \
    X(Lay) X(Luma) X(Means) X(Halve) X(Double) X(Filter) X(Slope) X(Mean) X(Fine) X(Edges) X(Gather) X(Sigma) X(Softer) X(Grown) X(Share) \
    X(Minus) X(Detail)

namespace srup::soft {

#define SOFT_DECLARE(Step) void run(const Step& step, int w, int h, cudaStream_t stream);
SOFT_STEPS(SOFT_DECLARE)
#undef SOFT_DECLARE

}  // namespace srup::soft
