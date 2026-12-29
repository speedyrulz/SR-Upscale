// Fill in Touch-up, on the sky: the white, yellowed or black border of a scanned print. The sky model takes it for sky and then finds little
// inside of it, so it is given the picture alone. Plain C++ without WinRT.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace srup_app
{
    struct PhotoBorder
    {
        int32_t x = 0, y = 0, w = 0, h = 0; // the picture inside, without what lies aslant at its edge; the whole photo when there is no border
        std::vector<uint8_t> cells;         // of a fill's map, 1 on the border; empty: there is none
    };

    // `light`: how light each pixel is, row by row. A border is even, ends in a straight and clear edge, and lies on two opposite sides at the
    // least, with the same lightness. When in doubt there is none: a sky that reaches the edge of the photo is no border.
    PhotoBorder FindBorder(std::vector<uint8_t> const& light, int32_t w, int32_t h);

    // `map`: what a model found in the picture inside. For the whole photo, with `none` on the border.
    std::vector<float> InsideBorder(std::vector<float> const& map, PhotoBorder const& border, int32_t w, int32_t h, float none);
}
