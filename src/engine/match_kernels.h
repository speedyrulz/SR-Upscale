// The steps of match_math.h on the card: one thread for each value, over w x h of them.
#pragma once

#include <cuda_runtime.h>

#include "match_math.h"

#define MATCH_STEPS(X)                                                                                                          \
    X(Light) X(Change) X(Along) X(Count) X(Share) X(Filter) X(Product) X(AsFloat) X(AcrossTo) X(DownTo) X(Near) X(Straight) X(Within) \
    X(Limit) X(Move) X(Below) X(Lay) X(Extent) X(Pack) X(Lighten)

namespace srup::match {

#define MATCH_DECLARE(Step) void run(const Step& step, int w, int h, cudaStream_t stream);
MATCH_STEPS(MATCH_DECLARE)
#undef MATCH_DECLARE

}  // namespace srup::match
