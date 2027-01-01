// Only the painted thing takes the colors that a stroke asks for. A photo colored from black and white is colored once without its strokes and
// once with them (StrokeWishes.h), and the model changes a little everywhere. Here is what of the second coloring is taken over: the thing that is
// painted on, as far as its color went the way of the stroke. All other pixels stay as they were without strokes, bit for bit.
//   The selection network's largest area at the stroke is as far as it may reach: the whole kiosk, not the one beside it. Inside it all counts that
//   went the same way and had no other color before. Without the network (an optional file): what hangs together with the stroke, more strictly.
// Everything is at the size of the colorings' planes. Plain C++. Memory that is not there: std::bad_alloc.
#pragma once

#include <srup.h>

#include <array>
#include <cstdint>
#include <vector>

#include "ForEach.h" // StopAsked
#include "MaskEdge.h"

namespace srup_app
{
    // The steps of the masks that a graphics card does faster (srup_mask_do; TileJoin.h has the one of the application). False: the processor does that step. The
    // masks are the same either way.
    class MaskSteps
    {
    public:
        virtual ~MaskSteps() = default;
        virtual bool Do(srup_mask_step& step) = 0;
    };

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
    // `colorOf`: for each piece the number of its color in `colors`.
    std::vector<PaintedPiece> PiecesOf(std::vector<float> const& painted, int32_t w, int32_t h, std::vector<PlaneColor> const& colors, std::vector<size_t>* colorOf = nullptr);

    // Where the network is asked about a piece: 0..1 from the left and the top edge, all of them on it.
    using PiecePoints = std::array<std::array<float, 2>, 9>;
    PiecePoints PointsOn(PaintedPiece const& piece, int32_t w, int32_t h);

    // What the network said about a piece: for each cell of kFillSide x kFillSide over the whole picture a bit for each of its points whose largest area
    // has it. Empty: it was not asked.
    using PieceArea = std::vector<uint16_t>;

    // How much of each pixel is taken from `after`, 0..1, w x h. `before`, `after`: a*, then b*, without and with the strokes. `areas`: one for each
    // piece, or none at all. Told to stop: empty.
    std::vector<float> MergeMask(float const* before, float const* after, int32_t w, int32_t h, std::vector<PaintedPiece> const& pieces,
                                 std::vector<PieceArea> const& areas, StopAsked const& stop = {}, MaskSteps* card = nullptr);

    // The same with gray strokes among them (GrayStrokes.h). `plain`, `colored`: without strokes and with those of a color, as above; null: there is none of a
    // color. `without`, `with`: what the model gave for the photo in a tone, without strokes and with the gray ones; `with` null: there is no gray one;
    // `without` null: from a signal that leaves all in the tone that is not painted (FindsGray), so that the tone itself is there instead. They only show
    // which pixels a gray one means, and these lose the color they have. A later stroke wins wherever it takes anything; but between a gray one and one of a
    // color only if it lies on what the earlier one took: painting one thing must not undo its neighbor, onto which the model lets a color spill.
    //   What is meant with a gray one: there not all goes one way, a red part of the thing loses its red, a blue one its blue. How far a pixel changed,
    // measured by what is under the stroke, says how much of it is taken; only inside the network's area, or without one if it changed much, and only what
    // hangs together with the stroke.
    struct LaidPiece
    {
        PaintedPiece covers;
        bool gray = false;
        int32_t turn = 0; // the later, the higher
    };
    struct LaidInOrder
    {
        std::vector<float> planes; // a*, then b*. Told to stop: empty
        std::vector<float> mask;   // where they are not `plain`, 0..1
        std::vector<float> gray;   // where a gray stroke has the last word, 0..1
        // With `apart`: planes are `plain`, mask and gray are 0, and here is what would have been laid on them, the lowest first, for MatchColors to do it. For
        // each piece what it takes, 0 or 1, and the number of its layer, -1 without one.
        struct Layer
        {
            std::vector<float> mask;
            bool gray = false;
        };
        std::vector<Layer> layers;
        std::vector<PaintedPiece> things;
        std::vector<int32_t> layer;
    };
    LaidInOrder LayInOrder(float const* plain, float const* colored, float const* without, float const* with, int32_t w, int32_t h,
                           std::vector<LaidPiece> const& pieces, std::vector<PieceArea> const& areas, StopAsked const& stop = {}, bool apart = false, MaskSteps* card = nullptr);

    // A color photo, where a signal answers with a layer over the photo's own colors (StrokesOnWorker): the layer ends where the thing does that each piece
    // is on. `layer`: a* and b*, each times the weight, and the weight, planes of w x h. `areas`: for each piece all three of the network's, from the
    // smallest to the largest, one behind the other; or empty, then what hangs together with the piece in the layer. A color photo has things on things
    // that are to keep their colors, a bag before a coat: so it is the middle area, unless only the smallest one is clear, and the largest only where the middle
    // one misses much of the piece and it does not. `filled`: the piece is the whole thing already, a Fill's. Told to stop: false.
    struct LayerPiece
    {
        PaintedPiece covers;
        bool filled = false;
    };
    // The pieces of one that is in several places, each of which is about a thing of its own; those past `most` stay one.
    std::vector<PaintedPiece> ApartPieces(PaintedPiece const& piece, int32_t w, int32_t h, size_t most);
    // `photo`: its red, green and blue, 0..1, pixel by pixel, w x h: the outlines follow its edges; without it they are the network's, a little wider.
    bool LimitLayer(std::vector<float>& layer, int32_t w, int32_t h, std::vector<LayerPiece> const& pieces, std::vector<PieceArea> const& areas, StopAsked const& stop = {},
                    std::vector<float> const& photo = {}, MaskSteps* card = nullptr, MaskEdge const& edge = {});

    // The mask for what is drawn with the merged planes: 1 wherever that mask is above 0, and fading outside of it.
    std::vector<float> AroundMask(std::vector<float> const& mask, int32_t w, int32_t h, MaskSteps* card = nullptr);

    // `after` becomes `before` where the mask is 0, and goes over to it where it is less than 1: planes as above.
    void MergePlanes(float const* before, float* after, std::vector<float> const& mask);
    // The same for pictures of w x h, interleaved RGB of 8 bits, on which the mask of mw x mh is stretched.
    void MergePictures(uint8_t const* before, uint8_t* after, int32_t w, int32_t h, std::vector<float> const& mask, int32_t mw, int32_t mh);
    // Such a picture loses its color as far as the mask says; how light it is stays. A look that draws the photo anew gives a gray thing colors again.
    void TakeColorOut(uint8_t* picture, int32_t w, int32_t h, std::vector<float> const& mask, int32_t mw, int32_t mh);
}
