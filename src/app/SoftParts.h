// Soft parts: where a photo is out of focus around a face, and the 4x upscale made that much sharper than the 2x upscale does, the lightness of the
// 2x upscale takes the place of the 4x one. Here is what the processor decides: which tiles of the 2x upscale are made and compared, which heads
// are such ones, how far the soft area goes, and how the tiles become one map. What is measured comes from the engine (srup_soft_blur,
// srup_soft_compare); SoftSteps.h asks for it, SoftLayer.h lays the outcome on. Plain C++ without WinRT and without the engine.
//
// All of it is a function of what is known so far: whatever the order in which things become known, the end is the same, in the app and on the
// command line. A cell is 2 x 2 pixels of the photo; the maps have one value for each. A photo of an odd size has a last cell that is half outside.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

#include "FaceRules.h" // HeadBox
#include "Sizes.h"
#include "TouchUp.h"   // PixelRect

namespace srup_app
{
    using SoftHead = HeadBox; // in pixels of the photo, on quarters

    // Which heads are looked at: smaller ones are a matter of "Small face fix" alone, and larger ones come out well.
    inline constexpr double kSoftLeast = 14, kSoftMost = 110;
    bool CanBeSoft(SoftHead const& head, PixelSize photo); // and something of it is in the photo

    struct SoftTile
    {
        PixelRect at;       // the `visible` of a tile of the 2x upscale, in pixels of the photo: its real edges, odd ones too
        bool ready = false; // all 4x tiles under it are there, with the reach of the blend
    };
    struct SoftStroke // of the Restore brush, with "Soft"
    {
        PixelRect cells;
        std::vector<float> weight; // cells.w * cells.h, 0..1
        uint64_t hash = 0;         // of what it is made of
    };
    struct SoftWish
    {
        PixelSize input; // the photo: what the job is made of
        std::vector<SoftHead> heads;
        bool judged = false; // the heads are the flagged ones already: from a record
        std::vector<SoftStroke> strokes;
    };

    // ---- the cells of a tile ----

    PixelRect SoftGrid(PixelSize input);                         // all cells of the photo
    PixelRect SoftCells(PixelRect const& tile, PixelSize input); // those of a tile: the start rounded up, the end down, but at the photo's end up
    PixelRect SoftWhole(PixelRect const& tile, PixelSize input); // of these the ones with all of their pixels: what the engine is asked for (times 2: pixels of the photo)

    // What was measured of one tile. The engine gives the whole cells; the two functions fill up the others with copies of their neighbors.
    struct SoftBlur // the photo there
    {
        PixelRect cells; // SoftCells
        std::vector<float> sigma;
    };
    struct SoftSeen // the 2x upscale there against the 4x one: srup_soft_seen
    {
        PixelRect cells; // SoftCells
        std::vector<float> mask, blurTwice, blurLarge, detail;
        std::vector<float> means; // 3 for each cell, of the 4x upscale, 0..1
        std::vector<float> paint; // 3 for each cell: what is painted there more than that, when the 4x upscale is that of the photo without the paint; empty: nothing
        float grain = 0;
    };
    SoftBlur SoftBlurOf(PixelRect const& tile, PixelSize input, std::vector<float> sigma);
    SoftSeen SoftSeenOf(PixelRect const& tile, PixelSize input, SoftSeen measured); // (its `cells` are not read)

    // ---- which tiles ----

    struct SoftKnown // by the number of the tile
    {
        std::map<int32_t, std::shared_ptr<SoftBlur const>> photo;
        std::map<int32_t, std::shared_ptr<SoftSeen const>> tiles;
    };
    struct SoftState
    {
        // To find out next, in order; both empty: nothing more can be done now. The blur of the photo is asked for whether the tile is ready or not:
        // nothing but the photo is needed for it, and it tells whether the 2x tile is wanted at all.
        std::vector<int32_t> wantPhoto, wantTiles;
        std::vector<int32_t> waitsFor;  // tiles that are wanted but not ready; they count as not laid, ...
        std::vector<int32_t> waitsGrow; // ... and of these the ones that no head and no stroke needs, only the soft area that reaches them
        std::vector<SoftHead> flagged;
        std::vector<int32_t> laid;     // in order; only known ones. Of these ...
        std::vector<int32_t> forHeads; // ... those around the flagged heads, and those that the soft area goes on into. A stroke is no reason for more of it
        std::vector<uint64_t> strokes; // the hashes of those that have all of their tiles in `laid`
        bool settled = false;          // this is the end, whatever becomes ready
    };
    SoftState SoftNext(SoftWish const& wish, std::vector<SoftTile> const& tiles, SoftKnown const& known);

    // ---- the map ----

    struct SoftMeans // of the finished 2x upscale: the mean of each cell
    {
        PixelRect cells;        // all whole cells of the laid tiles, or more
        std::vector<float> rgb; // 3 for each cell, 0..1
    };
    struct SoftMap
    {
        PixelRect cells;          // those with a mask above 0, and one more on each side where the photo has one; w = 0: nothing is soft
        std::vector<float> mask;  // 0..1; 0 or at least 0.004
        std::vector<float> grain; // to add, levels of 0..255 in the middle tones: the engine lays less on light and dark pixels
        std::vector<float> tone;  // 3 for each cell, to add to the 2x upscale, 0..1
    };
    // Tiles that are blended with each other. A tile more changes the pixels and the area of those beside it: what lies around the heads must not depend on where
    // a stroke is. So a stroke that needs more tiles than the heads has a sheet of its own, which lies on that of the heads.
    struct SoftSheet
    {
        std::vector<int32_t> tiles;
        bool heads = false, strokes = false; // whom it is for
    };
    std::vector<SoftSheet> SoftSheetsOf(SoftState const& state); // in the order in which they are laid on; at most two
    // `state`: what SoftNext has made of the same three. While tiles are wanted or waited for it is the map of those that are laid. `under`: the map of the sheet
    // that lies there already: with both of them a cell has the larger one of the two weights.
    SoftMap SoftMapOf(SoftWish const& wish, std::vector<SoftTile> const& tiles, SoftKnown const& known, SoftState const& state, SoftSheet const& sheet, SoftMeans const& twice,
                      SoftMap const* under = nullptr);
}
