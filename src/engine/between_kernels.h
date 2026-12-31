// The steps of between_math.h on the card: one thread for each value, over w x h of them.
#pragma once

#include <cuda_runtime.h>

#include "between_math.h"

#define BETWEEN_STEPS(X) \
    X(Light8) X(LightF) X(Across) X(Down) X(Sums) X(Spread) X(Ratio) X(Needed) X(SmoothAcross) X(SmoothDown) X(BlurAcross<uint8_t>) X(BlurAcross<float>) X(BlurDown) X(Bytes)

namespace srup::between_passes {

#define BETWEEN_DECLARE(...) void run(const __VA_ARGS__& step, int w, int h, cudaStream_t stream);
BETWEEN_STEPS(BETWEEN_DECLARE)
#undef BETWEEN_DECLARE

}  // namespace srup::between_passes
