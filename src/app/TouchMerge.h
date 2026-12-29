// Only the painted thing takes the colors that a stroke asks for. A photo colored from black and white is colored once without its strokes and
// once with them (StrokeWishes.h), and the model changes a little everywhere. Here is what of the second coloring is taken over: the thing that is
// painted on, as far as its color went the way of the stroke. All other pixels stay as they were without strokes, bit for bit.
//   The selection network's largest area at the stroke is as far as it may reach: the whole kiosk, not the one beside it. Inside it all counts that
//   went the same way and had no other color before. Without the network (an optional file): what hangs together with the stroke, more strictly.
// Everything is at the size of the colorings' planes. Plain C++. Memory that is not there: std::bad_alloc.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "ForEach.h" // StopAsked

namespace srup_app
{
    // A stroke or a fill, or several of one color that touch: which pixels it covers, row by row, 0 or 1.
    using PaintedPiece = std::vector<uint8_t>;
    struct PlaneColor
    {
        float a = 0, b = 0; // CIELAB
        bool operator==(PlaneColor const&) const = default;
    };
    // `painted`: a*, then b*, planes of w x h, each the color times how far it covers (PaintedColors); `colors`: those that were painted with.
    // One that is thinner than the pixels here is there as well, with all that it touches. Never more than 32: then the smallest go with the nearest one
    // of their color.
    std::vector<PaintedPiece> PiecesOf(std::vector<float> const& painted, int32_t w, int32_t h, std::vector<PlaneColor> const& colors);

    // Where the network is asked about a piece: 0..1 from the left and the top edge, all of them on it.
    using PiecePoints = std::array<std::array<float, 2>, 9>;
    PiecePoints PointsOn(PaintedPiece const& piece, int32_t w, int32_t h);

    // What the network said about a piece: for each cell of kFillSide x kFillSide over the whole picture a bit for each of its points whose largest area
    // has it. Empty: it was not asked.
    using PieceArea = std::vector<uint16_t>;

    // How much of each pixel is taken from `after`, 0..1, w x h. `before`, `after`: a*, then b*, without and with the strokes. `areas`: one for each
    // piece, or none at all. Told to stop: empty.
    std::vector<float> MergeMask(float const* before, float const* after, int32_t w, int32_t h, std::vector<PaintedPiece> const& pieces,
                                 std::vector<PieceArea> const& areas, StopAsked const& stop = {});

    // The mask for what is drawn with the merged planes: 1 wherever that mask is above 0, and fading outside of it.
    std::vector<float> AroundMask(std::vector<float> const& mask, int32_t w, int32_t h);

    // `after` becomes `before` where the mask is 0, and goes over to it where it is less than 1: planes as above.
    void MergePlanes(float const* before, float* after, std::vector<float> const& mask);
    // The same for pictures of w x h, interleaved RGB of 8 bits, on which the mask of mw x mh is stretched.
    void MergePictures(uint8_t const* before, uint8_t* after, int32_t w, int32_t h, std::vector<float> const& mask, int32_t mw, int32_t mh);
}
