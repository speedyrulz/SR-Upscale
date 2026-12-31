// "True size": a soft scan holds less detail than its file has pixels. The photo is measured, reduced to the size its detail needs, and
// upscaled from there with one or two passes, so that the result still has the size asked for; the model alone enlarges, never a filter.
// Plain C++, no threads kept, nothing remembered: the application and the command line share it.
#pragma once

#include "Sizes.h"

#include "srup.h"

#include <cstdint>
#include <string>
#include <vector>

namespace srup_app
{
    // What may still be tuned, all in one place. 16x has values of its own (TwoPasses.h), on purpose: a change here is none there.
    struct TrueSizeTuning
    {
        double blur2 = 1.0;          // before a second pass at 2x: sigma in pixels of the first result
        float timestep2 = 0.17f;     // of that pass (one that is in the INT8 file): the fine detail comes out as strong as in a sharp photo
        double blur4 = 1.0;          // before a second pass at 4x
        float timestep4 = 0.134f;    // of that pass
        double limit = 0.6;          // a measured share of this or more: the photo is sharp enough and stays as it is
        int32_t leastEdges = 60;     // with fewer edges than this nothing is known
        double closeEnough = 0.9;    // of the size asked for; a result this near it is not worth another pass
        int32_t second = -1;         // for tests: the scale of the second pass (0: none), whatever the rule says
    };

    struct TrueSizeEdge
    {
        double y = 0, x = 0;   // in pixels of the photo
        double width = 0;      // sigma of the blur that makes such an edge, the same
    };
    struct TrueSizeMeasure
    {
        int32_t edges = 0;      // clear ones that were found
        double fifth = 0;       // the width that a fifth of them stay under; 0: too few
        double area = 0;        // the same of the sharpest area of the photo, about; 0: no area has enough
        double share = 1;       // of the side length, 0..1, that holds the detail
        double byFifth = 1, byArea = 1; // what each of the two says
    };
    // Interleaved 8-bit RGB, `stride` in bytes. All of the photo is looked at, on several threads.
    TrueSizeMeasure MeasureTrueSize(uint8_t const* rgb, int32_t width, int32_t height, size_t stride);
    // The second half of it, for tests: what the edges found in a photo of this size say.
    TrueSizeMeasure JudgeEdges(std::vector<TrueSizeEdge> const& edges, int32_t width, int32_t height);

    enum class TrueSizeWhy
    {
        Active,
        Sharp,       // the photo holds what it shows
        Unknown,     // too few edges to say
    };
    struct TrueSizePlan
    {
        TrueSizeWhy why = TrueSizeWhy::Unknown;
        double share = 1;        // that is kept, after the rule has had its say
        double asked = 1;        // that was measured, or set by hand
        bool raised = false;     // it is more than was measured or asked for: two passes at 4x would not reach the size
        PixelSize photo;         // as it is
        PixelSize aim;           // the size asked for, where one was (OutputSize.h)
        PixelSize input;         // the photo reduced
        int32_t second = 0;      // the scale of the second pass, 2 or 4; 0: there is none. (The first is always 4x.)
        double blur = 0;         // before it
        float timestep = 0;      // of it
        PixelSize made;          // what the last pass gives
        PixelSize result;        // the size saved: `made`, or less
        bool Active() const { return why == TrueSizeWhy::Active; }
    };
    // For a result `scale` (1, 2, 4) times the photo's size. `share`: set by hand, else 0 for the measured one.
    // `aim`: the result is to have this size instead, no larger than that (TrueSizeAim). It is met exactly: a share that is nearly enough for it is raised a little.
    TrueSizePlan PlanTrueSize(PixelSize photo, int32_t scale, TrueSizeMeasure const& measure, double share = 0, TrueSizeTuning const& tuning = {}, PixelSize aim = {});

    // What a result's record says of it, "true_size": {...}, so that it can be made again: how much was kept, who said so, and the chain. The rest of
    // the record tells of the last pass.
    struct TrueSizeFirst
    {
        float timestep = 0; // 0: of `creativity`
        int32_t creativity = 0;
        srup_tiling tiling = SRUP_TILING_AREA;
        std::string adapter;
    };
    std::string FirstPassJson(TrueSizeFirst const& first); // {...}
    std::string TrueSizeJson(TrueSizePlan const& plan, TrueSizeMeasure const& measure, int32_t scale, bool byHand, TrueSizeFirst const& first, float secondTimestep);
}
