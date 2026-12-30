#include <xmmintrin.h>

#include "FaceLanes.h"

#define SRUP_LANES 4
#include "FaceLanes.inl"

srup_app::FaceLanes const srup_app::kFaceLanes4{Point, Depth, Pool, AddDoubled, Mix};
