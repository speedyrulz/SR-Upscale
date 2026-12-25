// 16x: the 4x upscale of a picture, then a second 4x of that result, and what lies between the two passes.
//
// The first pass invents fine detail; the second would take it for the photo's own and draw it sharper still. A slight blur
// of the first result and a weak second pass keep that down: over two plain passes the finest detail comes out about four
// times weaker, near that of a true photo (measured on four pictures, 2026-12-23). A wider blur is worse: the second pass
// then makes up shapes of its own.
// Plain C++ over the engine's thread-safe calls; runs on worker threads.
#pragma once

#include "Engine.h"
#include "ImageDecode.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace srup_app
{
    constexpr double kBetweenBlur = 1.0;      // sigma in pixels of the first result
    constexpr float kSecondTimestep = 0.134f; // of the second pass, whatever Creativity says: a little below 0's (0.17)

    // A Gaussian blur of an 8-bit RGB picture, mirrored at its edges.
    std::vector<uint8_t> BlurRgb8(std::vector<uint8_t> const& rgb, int32_t width, int32_t height, double sigma);

    // The second pass's job, for a first pass that has every tile. `transformer`: the model's file; one without
    // kSecondTimestep takes Creativity 0. `view`, when given, gets the first result as the viewer shows it.
    std::shared_ptr<EngineJob> MakeSecondPass(std::shared_ptr<EngineJob> const& first, std::wstring const& transformer,
                                              std::shared_ptr<ImagePyramid>* view, EngineError& error);
}
