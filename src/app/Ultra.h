// "Ultra upscale": the best picture there is at a size. The photo goes through as for 4x whatever size is asked for, and the finished result is
// drawn once more at twice its size (srup_job_create_finer), as boldly as at Creativity 8, and each tile is at once matched to that result: its
// broad tones, its softness, its grain. At 1x and 2x it is this 4x picture made smaller. The grain goes on last, after Sharpen (LayGrain).
// Plain C++; the application and the command line share it.
#pragma once

#include "ImageOps.h"
#include "Settings.h"
#include "Sizes.h"
#include "TrueSize.h"

#include <string>

namespace srup_app
{
    constexpr int kUltraRecipe = 2; // 1 was drawn at timestep 0.17 and not matched (never in a release)
    using TimestepsFn = decltype(&srup_get_timesteps);
    float UltraTimestep(TimestepsFn list); // of the last pass, whatever Creativity says: that of the last one at 4x; 0: there is none
    struct UltraPlan
    {
        PixelSize result;    // of the last pass: the 4x picture, or a half or a quarter of it. Where True size makes the photo smaller it can be a little larger than what is asked for
        int32_t shrink = 2;  // the last pass works at so many times that
        bool operator==(UltraPlan const&) const = default;
    };
    // What the passes before the last one go by: 4x, and no size of its own.
    UpscaleOptions BeforeUltra(UpscaleOptions o);
    // photo: as it is upscaled, after Resize before. sized: what True size does with BeforeUltra; with a photo it makes smaller, the passes before are its own.
    UltraPlan PlanUltra(PixelSize photo, int32_t scale, TrueSizePlan const& sized);

    // What a result's record says of it, "ultra": {...}: the scale asked for and, without True size, the first pass. The rest of the record tells of
    // the last pass.
    std::string UltraJson(UltraPlan const& plan, int32_t scale, TrueSizePlan const& sized, TrueSizeFirst const& first);

    // The grain of the last pass onto its picture (SRUP_LAYER_GRAIN, of the same pixels).
    void LayGrain(FloatImage& image, std::vector<float> const& grain);
}
