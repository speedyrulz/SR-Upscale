// The blur between two passes of the upscaler (TwoPasses.h, TrueSize.h). Plain C++, on several threads.
#pragma once

#include "ImageOps.h"

#include <cstdint>
#include <vector>

namespace srup_app
{
    // A Gaussian blur of an 8-bit RGB picture, mirrored at its edges.
    std::vector<uint8_t> BlurRgb8(std::vector<uint8_t> const& rgb, int32_t width, int32_t height, double sigma);
    // The same of a float picture `height` rows high, rounded only here: its rows y0..y1, for which `image`, whose first row is `top`,
    // has BlurReach more above and below where there are any. `out`: the whole blurred picture's.
    int32_t BlurReach(double sigma);
    void BlurRows(FloatImage const& image, int32_t top, int32_t height, int32_t y0, int32_t y1, double sigma, std::vector<uint8_t>& out);
}
