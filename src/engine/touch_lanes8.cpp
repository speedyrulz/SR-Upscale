// Compiled for processors with AVX2 (CMakeLists.txt), and called only on those.
#include <immintrin.h>
#include <stddef.h>

#include "touch_lanes.h"

#define SRUP_LANES 8
#include "touch_lanes.inl"

int srup::touch_eight(const TouchWork& t, float* rgb, const float* plain, const float* const around[4], int w) { return row(t, rgb, plain, around, w); }
