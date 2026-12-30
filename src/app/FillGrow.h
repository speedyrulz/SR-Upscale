// Fill in Touch-up, on the sky: the network leaves out a whole tree with all of the sky between its branches, and what lies among wires.
// Here such an area grows into those gaps, by the photo itself. Plain C++ without WinRT.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "FillBorder.h"
#include "TouchUp.h" // FillMap

namespace srup_app
{
    // How light a photo is: made once, for all clicks on it (one byte for each pixel).
    class GrowPhoto
    {
    public:
        GrowPhoto() = default;
        // Interleaved RGB, packed.
        GrowPhoto(uint8_t const* rgb, int32_t w, int32_t h);
        bool Empty() const { return m_light.empty(); }
        int32_t Width() const { return m_w; }
        std::vector<uint8_t> const& Light() const { return m_light; }     // of each pixel, row by row
        float CellLight(size_t cell) const { return m_cells[cell].mean; } // of a cell of a fill's map
        float Range() const { return m_range; } // from the darkest to the lightest fiftieth of the photo without its border
        float Dark() const { return m_dark; }   // where that begins
        PhotoBorder const& Border() const { return m_border; }
        bool OnBorder(size_t cell) const { return !m_border.cells.empty() && m_border.cells[cell]; }

    private:
        friend class Growing;
        struct Cell // of a fill's map
        {
            float mean = 0, deviation = 0;
        };
        int32_t m_w = 0;
        float m_range = 0, m_dark = 0;
        std::vector<uint8_t> m_light;
        PhotoBorder m_border;
        std::vector<Cell> m_cells;
        std::vector<int32_t> m_x, m_y; // where each cell begins, and the end
    };

    // `map` with the gaps in it: no cell gets less than it had. The very same map when it is no sky (light, smooth, at the top of the photo),
    // or when there is nothing to add. It depends on nothing but the two, and a fill keeps the result: a saved picture stays as it is.
    std::shared_ptr<FillMap const> GrownFill(std::shared_ptr<FillMap const> const& map, GrowPhoto const& photo);

    // The areas of one click, from small to large. The small one stays as the network found it: something to go back to where the others took
    // too much. A larger one gets also what has grown in the one before it, when that lies within it.
    void GrowAreas(std::shared_ptr<FillMap const>* areas, size_t count, GrowPhoto const& photo);
}
