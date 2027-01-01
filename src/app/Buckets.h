// "Auto (training buckets)", a mode of Resize before: every picture is cropped to the training bucket of its aspect
// ratio (the rules of the owner's k2prep tool, for AI Toolkit and Musubi Tuner), reduced to the input its recipe asks
// for (never enlarged), upscaled at x2 (x4 only for a source too small, when allowed) and resampled to the bucket
// exactly. Plain C++ with no WinRT dependency, so it can be tested on its own and used by a later command-line mode.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "Settings.h"
#include "Sizes.h"
#include "TrueSize.h"

namespace srup_app
{
    // ---- buckets -------------------------------------------------------------------------------------------------

    // The resolutions (tiers), largest first: the ladder a source too small goes down.
    inline constexpr int32_t kTiers[] = {2048, 1536, 1280, 1024, 768, 512};
    inline constexpr int32_t kTierCount = 6;
    bool IsTier(int32_t t);

    // Seven families with fixed nominal ratios (width / height), in k2prep's order.
    struct BucketFamily
    {
        char const* name; // "9:16" .. "16:9"
        double ratio;
    };
    inline constexpr BucketFamily kFamilies[] = {{"9:16", 0.5647}, {"2:3", 0.6667}, {"4:5", 0.8028}, {"1:1", 1.0},
                                                 {"5:4", 1.2456}, {"3:2", 1.5},     {"16:9", 1.7708}};
    inline constexpr int32_t kFamilyCount = 7;

    // The family whose nominal ratio is nearest to w / h (plain difference; the first wins a tie). Never fails: a
    // panorama goes to 16:9.
    int32_t FamilyOf(int32_t w, int32_t h);

    // The bucket of a family at a tier. AI Toolkit: of the sizes in steps of 64 with 0.8 T^2 <= w h <= T^2, the ratio
    // nearest in logarithm (to 6 decimals), then the larger area, then the smaller width. Musubi Tuner: its own list of
    // sizes in steps of 16 at area T^2, the first nearest in plain ratio.
    PixelSize BucketOf(Trainer trainer, int32_t tier, int32_t family);

    // ---- crop and placement --------------------------------------------------------------------------------------

    struct CropBox
    {
        int32_t left = 0, top = 0, width = 0, height = 0;
        bool operator==(CropBox const&) const = default;
    };

    // The largest part of the source with the bucket's ratio (k2prep's crop_dims and crop_box): centred across;
    // vertically a third from the top for a portrait bucket (heads sit high), else centred.
    CropBox CropFor(PixelSize source, PixelSize bucket);

    // Tolerance: a crop reaches a bucket at scale s when its area times s^2, with 3 % a side to spare, covers the bucket.
    inline constexpr double kReachTolerance = 1.03;
    bool Reaches(CropBox const& crop, PixelSize bucket, int32_t scale);

    struct Placement
    {
        bool skipped = true;   // too small for the minimum tier, even at x4 when allowed
        int32_t family = 0;
        int32_t tier = 0;      // the tier it reached (the minimum tier when skipped)
        int32_t scale = 2;     // 2, or 4 for a source too small for x2
        PixelSize bucket;      // of that tier
        CropBox crop;          // in source pixels
    };

    // Down the ladder from the resolution to the minimum tier: at each tier x2, then x4 when allowed; the first that
    // reaches wins.
    Placement Place(PixelSize source, BucketSettings const& settings);

    // ---- recipes -------------------------------------------------------------------------------------------------

    enum class Recipe
    {
        Cheap,   // the model makes the bucket from half of it; removes print-screen dots
        Reduced, // faithful, slightly reduced: the largest whole-tile output not above 1.75 x tier
        Full,    // faithful, full size: twice the bucket
        X4,      // a source too small for x2: the crop as it is, at x4
    };
    char const* RecipeKey(Recipe r); // "cheap", "reduced", "full", "x4"

    // Tiles along a side of the model's output with the 1024 grid at the default overlap: 1 up to 1024 px, then one
    // more per 768 px. The bucket reference's counts (RecipeGeometry::tiles, tests/buckets); the recipes' sizes do not
    // depend on it. The tile counts the window shows come from the engine's plan with the Tiles setting (fitted or the
    // 1024 grid, MainWindow::PlannedTiles), so they follow that setting.
    int32_t TilesAlong(int32_t outputSide);
    // The largest whole-tile output size (1024, 1792, 2560, ...) not above 1.75 x tier.
    int32_t ReducedCap(int32_t tier);

    struct RecipeGeometry
    {
        PixelSize input;  // what goes into the model
        PixelSize output; // what comes out (input times the scale), resampled to the bucket afterwards
        int32_t tiles = 0; // with the 1024 grid (TilesAlong)
        bool limited = false; // the crop was smaller than the recipe's input: used as it is (never enlarged)
    };

    // The input and output of a recipe for a placement. The crop is never enlarged before the model: when it is
    // smaller than the recipe's input on either side, it goes in as it is. x4 always takes the crop as it is.
    RecipeGeometry GeometryOf(Recipe recipe, Placement const& placement);
    // The same for a crop large enough (the table of the specification).
    RecipeGeometry NominalGeometry(Recipe recipe, PixelSize bucket, int32_t tier);

    // What the measurements of task 5 say about a picture; absent in task 4.
    struct PictureMeasures
    {
        bool screenMeasured = false;
        double screenScore = 0, screenPeriod = 0;
        bool screened = false;
        bool detailMeasured = false; // only for a source at least as large as its bucket
        double top = 0, grain = 0;
    };

    struct RecipeChoice
    {
        Recipe recipe = Recipe::Reduced;
        std::string reasons; // short, for the record and the report
    };

    // Which recipe a picture gets. Task 4: the faithful recipe at the size chosen in Settings (x4 when placed at x4).
    RecipeChoice ChooseRecipe(Placement const& placement, BucketSettings const& settings, PictureMeasures const& measures);

    // ---- the plan of one picture -----------------------------------------------------------------------------------

    // What the engine gets and what comes out, for any mode of Resize before.
    struct InputPlan
    {
        bool automatic = false;  // Auto (training buckets)
        bool skipped = false;    // Auto: too small for the minimum tier
        SourceRect region;       // the part of the source used
        PixelSize input;         // what goes into the model
        int32_t scale = 2;
        bool twice = false;      // 16x: `scale` (4) twice
        int32_t second = 0;      // the scale of a second pass: 4 for 16x, 2 or 4 with True size; 0: there is none
        PixelSize modelOutput;   // input times scale, or times 16
        PixelSize result;        // the saved size: the bucket in Auto, what was asked for with True size, else the model's output
        TrueSizePlan sized;      // True size, once the photo is measured
        int32_t shrink = 0;      // Ultra upscale: a last pass, so many times finer than `result` (UltraPlan); `scale` and `second` are of those before it
        // Auto only.
        Placement placement;
        RecipeChoice choice;
        RecipeGeometry geometry;
    };

    // `sized`: what the measure of the photo says with True size; without it the photo is taken as it is.
    InputPlan PlanInput(PixelSize source, UpscaleOptions const& options, PictureMeasures const& measures = {}, TrueSizePlan const* sized = nullptr);

    // "1152 x 768, faithful" or "832 x 1024 at tier 768, cheap" (English; the window has its own texts).
    std::string RecipeLabel(Recipe r);

    // The fields of options.resize in the record of a picture made in Auto: the mode, its settings, and in "picture"
    // what it did with this one (family, tier, bucket, crop [left, top, width, height], scale, recipe, input size).
    // Without the braces, as the record's other resize fields are written.
    std::string AutoRecordFields(BucketSettings const& b, InputPlan const& p);

    // ---- filters -------------------------------------------------------------------------------------------------

    // Pillow's resize (Resample.c) of an 8-bit image (1 to 4 channels, interleaved, `stride` bytes a row): two passes,
    // horizontal first, 8 bits between them, 22-bit fixed-point weights; the box is in source pixels (left, top,
    // right, bottom). Its BOX filter gives equal weight to each source pixel whose centre falls in the output pixel's
    // window: not an area average (at ratios near 1 it mostly takes single pixels, so grain survives).
    enum class PillowFilter { Box, Bicubic };
    struct SourceBox
    {
        double left, top, right, bottom;
    };
    std::vector<uint8_t> PillowResize(uint8_t const* src, int32_t width, int32_t height, size_t stride, int32_t channels, SourceBox box,
                                      int32_t outWidth, int32_t outHeight, PillowFilter filter);

    // The mode's filter: resamples `box` of an 8-bit image to dw x dh in one step. Per axis: a reduction is Pillow's
    // BOX (as the recipes were tested with), the same size a copy, an enlargement (at most 3 % in this mode)
    // Mitchell-Netravali (B = C = 1/3); the passes as PillowResize.
    std::vector<uint8_t> ResampleBox8(uint8_t const* src, int32_t sw, int32_t sh, size_t stride, int32_t channels, CropBox box, int32_t dw,
                                      int32_t dh);
    // The weights of that along one side, as srup_resize_side has them.
    struct ResizeSide
    {
        std::vector<int32_t> first, taps, weights;
    };
    ResizeSide BoxSide(int32_t size, int32_t start, int32_t n, int32_t d);
    // Its filter along one side: of `n` of the `size` source pixels from `start` on, those that make each of d pixels, and their shares.
    struct SideTaps
    {
        int32_t first = 0;
        std::vector<float> weights;
    };
    std::vector<SideTaps> BoxTaps(int32_t size, int32_t start, int32_t n, int32_t d);
    void ClampBox(CropBox& box, int32_t sw, int32_t sh); // to the picture, as ResampleBox8 does

    // Lays a picture with transparency over white, in place: interleaved RGB (straight, not premultiplied) and its
    // alpha, one byte a pixel (in this mode only).
    void OverWhite(uint8_t* rgb, uint8_t const* alpha, size_t pixels);
}
