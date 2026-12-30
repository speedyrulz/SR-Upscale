// Compiled for processors with AVX2 (SRUpscale.vcxproj), and called only on those.
#include <immintrin.h>

#include "FaceLanes.h"

#define SRUP_LANES 8
#include "FaceLanes.inl"

srup_app::FaceLanes const srup_app::kFaceLanes8{Point, Depth, Pool, AddDoubled, Mix};
