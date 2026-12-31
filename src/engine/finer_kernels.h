// The steps of finer_math.h on the card: one thread for each value, over w x h of them.
#pragma once

#include <cuda_runtime.h>

#include "finer_math.h"

#define FINER_STEPS(X)                                                                                                                                       \
    X(LessAcross<Made>) X(LessAcross<Plain>) X(LessDown) X(Clip) X(Bytes3) X(Less) X(More) X(Light) X(FilterAcross) X(FilterDown) X(Around) X(LeastBlur)     \
    X(Soften) X(Calm) X(Missing) X(Grain) X(Gather) X(Turn) X(Amplitudes) X(Hold) X(Join) X(Keep)

namespace srup::finer_steps {

#define FINER_DECLARE(...) void run(const __VA_ARGS__& step, int w, int h, cudaStream_t stream);
FINER_STEPS(FINER_DECLARE)
#undef FINER_DECLARE

constexpr int kMostInRing = 1024;
// The quantile of each ring in each of the squares, between the value number rank[r] and the next one by part[r]; list, starts: the rings' places.
void ring_quantiles(const float* values, const int* list, const int* starts, const int* rank, const float* part, float* out, int squares, cudaStream_t stream);

}  // namespace srup::finer_steps
