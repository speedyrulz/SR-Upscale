// Image size arithmetic shared by the options pane, the viewer and the queue: the pre-resize step (UI design 3.3) and
// the upscaled size. Plain C++, testable on its own.
#pragma once

#include <algorithm>
#include <cstdint>

#include "Settings.h"

namespace srup_app
{
    struct PixelSize
    {
        uint32_t w = 0;
        uint32_t h = 0;
        bool operator==(PixelSize const&) const = default;
    };

    // The size the engine receives after the pre-resize settings. Width or height alone keep the aspect ratio; width and
    // height use the fit mode (proportional fits inside, stretch and crop give exactly that size); longest and shortest
    // side scale that side to the size. "Only if larger" applies a resize only when it makes the image smaller (by area),
    // "only if smaller" only when it makes it larger.
    PixelSize PreResize(PixelSize source, ResizeSettings const& r);

    // A rectangle in source pixels.
    struct SourceRect
    {
        double x = 0, y = 0, w = 0, h = 0;
    };

    // The part of the source the output shows: all of it, except for "width and height" in crop mode, where the source
    // is scaled to cover that size and the middle is kept.
    SourceRect SourceRegion(PixelSize source, ResizeSettings const& r);

    // "Resize back to original size": the size a result is saved at, that of the part of the source it shows (so a source
    // cropped before the upscale keeps its shape). Empty in Auto (training buckets), whose results are exactly their bucket.
    PixelSize OriginalSize(PixelSize source, ResizeSettings const& r);

    // Passes: how many upscales come before the last one, whose result is the picture's. None in Auto (training buckets), whose results
    // are exactly their bucket, and with 16x, which has two passes of its own (TwoPasses.h).
    // Here whole: the worker's tests take RemotePlan.cpp without Sizes.cpp.
    inline int32_t EarlierPasses(UpscaleOptions const& o)
    {
        return o.twice || o.resize.mode == ResizeMode::Auto ? 0 : std::clamp(o.passes, 1, kMaxPasses) - 1;
    }

    // What pass `pass` (0: the first) upscales, when the first one gets `first`: the result before it, or that brought back to `first`.
    PixelSize PassInput(PixelSize first, int32_t pass, UpscaleOptions const& o);

    inline PixelSize Upscaled(PixelSize in, int32_t scale)
    {
        return {in.w * static_cast<uint32_t>(scale), in.h * static_cast<uint32_t>(scale)};
    }
}
