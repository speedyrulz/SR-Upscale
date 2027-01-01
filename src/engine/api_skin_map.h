// The handle of a skin map (srup.h).
#pragma once

#include <srup.h>

#include "skin_tones.h"

struct srup_skin_map {
    srup::SkinMap map;
    srup_skin_map_info info{};
};
