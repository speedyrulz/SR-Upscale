#include "Ultra.h"

#include <algorithm>

namespace srup_app
{
    float UltraTimestep(TimestepsFn list)
    {
        float presets[9]{};
        int32_t count = 0;
        return list(nullptr, 4, presets, 9, &count) == SRUP_OK && count > 0 ? presets[std::min(count, 9) - 1] : 0.0f;
    }

    UpscaleOptions BeforeUltra(UpscaleOptions o)
    {
        o.scale = 4;
        o.output = {};
        return o;
    }

    UltraPlan PlanUltra(PixelSize photo, int32_t scale, TrueSizePlan const& sized)
    {
        uint32_t smaller = 4 / uint32_t(std::clamp(scale, 1, 4));
        PixelSize const made = sized.Active() ? sized.made : Upscaled(photo, 4); // (its sides are multiples of 4 either way)
        if (sized.Active()) // what it makes can be a little less than 4x: then no more than leaves enough, and the rest when it is saved
        {
            PixelSize const asked = Upscaled(sized.photo, scale);
            while (smaller > 1 && (made.w / smaller < asked.w || made.h / smaller < asked.h)) smaller /= 2;
        }
        return {{made.w / smaller, made.h / smaller}, 2 * int32_t(smaller)};
    }

    std::string UltraJson(UltraPlan const& plan, int32_t scale, TrueSizePlan const& sized, TrueSizeFirst const& first)
    {
        std::string j = "\"ultra\": {\"recipe\": " + std::to_string(kUltraRecipe) + ", \"scale\": " + std::to_string(scale) + ", \"shrink\": " + std::to_string(plan.shrink);
        if (!sized.Active()) j += ", \"first\": " + FirstPassJson(first);
        return j + "}";
    }

    void LayGrain(FloatImage& image, std::vector<float> const& grain)
    {
        size_t const row = size_t(image.w) * 3;
        ParallelFor(image.h, [&](int32_t y0, int32_t y1) {
            for (size_t i = size_t(y0) * row; i < size_t(y1) * row; ++i) image.px[i] += grain[i];
        });
    }
}
