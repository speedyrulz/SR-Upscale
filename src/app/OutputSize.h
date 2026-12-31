// "Output size": how large a result is saved, whatever the model has made. And Auto of Scale, which picks the scale for it. Nothing is ever enlarged to
// reach a size. Plain C++; the application and the command line share it.
#pragma once

#include "Settings.h"
#include "Sizes.h"

#include <string>
#include <string_view>

namespace srup_app
{
    struct TrueSizePlan;

    // What is asked for, in the shape of what the result shows of the photo; {}: no size of its own (As upscaled), or the mode of Input size has one
    // (training buckets). Same as original is OriginalSize.
    PixelSize OutputTarget(PixelSize source, ResizeSettings const& r, OutputSettings const& out);
    // Whether an upscale of `input` by `scale` is as large as asked for. One of the sizes with a number.
    bool Reaches(PixelSize input, int32_t scale, OutputSettings const& out);
    // The size saved, of a result that is `input` times `scale`: as asked for, or that of the upscale where this is smaller.
    PixelSize OutputOf(PixelSize source, ResizeSettings const& r, OutputSettings const& out, PixelSize input, int32_t scale);
    // Auto: the smallest scale that reaches the size, else the largest there is. `can`: which of 1x, 2x, 4x the model has, as bits 1, 2 and 4.
    int32_t PickScale(PixelSize input, OutputSettings const& out, int32_t can);

    // With True size, what its passes are to reach: the size asked for, but no more than `scale` times the photo. {}: no size with a number.
    PixelSize TrueSizeAim(PixelSize photo, int32_t scale, OutputSettings const& out);
    // The size saved where True size has made the photo smaller.
    PixelSize TrueSizeResult(TrueSizePlan const& plan, int32_t scale, OutputSettings const& out);

    inline PixelSize Least(PixelSize a, PixelSize b) { return {a.w < b.w ? a.w : b.w, a.h < b.h ? a.h : b.h}; }

    // "upscaled", "original", "longest_side", ...: in the settings file and in the record.
    char const* OutputModeKey(OutputMode mode);
    bool ParseOutputMode(std::string_view key, OutputMode& mode); // false, and `mode` as it was: not a name
    // What the record says of a size with a number, "output_size": {...}; "" for the others. `saved`: what it came to.
    std::string OutputSizeJson(OutputSettings const& out, PixelSize saved);
}
