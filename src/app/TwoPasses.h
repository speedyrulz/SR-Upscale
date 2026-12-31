// 16x: the 4x upscale of a picture, then a second 4x of that result, and what lies between the two passes.
//
// The first pass invents fine detail; the second would take it for the photo's own and draw it sharper still. A slight blur
// of the first result and a weak second pass keep that down: over two plain passes the finest detail comes out about four
// times weaker, near that of a true photo (measured on four pictures, 2026-12-23). A wider blur is worse: the second pass
// then makes up shapes of its own. Where the photo itself is soft or has little detail (skin, a blurred background) the first pass makes up the most, and the
// blur grows there, up to 1.5: as far as the result is sharper than the photo (srup_between_blur).
// Plain C++ over the engine's thread-safe calls; runs on worker threads.
#pragma once

#include "Blur.h"
#include "Engine.h"
#include "ImageDecode.h"
#include "Sizes.h"
#include "SoftCard.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace srup_app
{
    constexpr double kBetweenBlur = 1.0;      // sigma in pixels of the first result
    constexpr float kSecondTimestep = 0.134f; // of the second pass, whatever Creativity says: a little below 0's (0.17)
    // The second pass, and the blur before it. As it stands: that of 16x. True size has its own (TrueSizeTuning).
    struct SecondPass
    {
        int32_t scale = 4;
        double blur = kBetweenBlur;
        float timestep = kSecondTimestep;
        int32_t shrink = 0; // the last pass of Ultra upscale (EngineJob::CreateFiner), at `result`; `scale`, `blur` and `timestep` are not used then
        PixelSize result;
        bool follows = false; // the blur is that of 16x now, `blur` where the photo is sharp, more where it is soft
    };
    // Where such a blur is worked out: on `device`, once the card is opened there; without one, or when that fails, on a processor.
    struct BetweenOn
    {
        std::shared_ptr<SoftCard> card; // nullptr: a processor
        int32_t device = -1;            // -1: as the card is
        uint64_t releases = 0;          // SoftCard::Releases, asked for with a model loaded
        std::shared_ptr<srup_cancel> stop;
        std::shared_ptr<std::string> said; // what took how long, for the log
    };

    // The second pass's job, for a first pass that has every tile. `transformer`: the model's file; one without
    // the timestep takes Creativity 0. `view`, when given, gets the first result as the viewer shows it. Of an edited photo
    // (EngineJob::Edited) the first result stays in float until the second pass's input is made of it. `like`: the second pass before a change
    // of the photo's touch-up; it keeps that one's tiling, so that it can have its tiles (TileStore.h). `redrawn`: what lies on the first result.
    std::shared_ptr<EngineJob> MakeSecondPass(std::shared_ptr<EngineJob> const& first, std::wstring const& transformer,
                                              std::shared_ptr<ImagePyramid>* view, EngineError& error, EngineJob const* like = nullptr,
                                              std::shared_ptr<RedrawLayer const> redrawn = nullptr, SecondPass const& pass = {}, BetweenOn const& on = {});
    // Where the first pass keeps the tiles of the photo without what is painted on it (EngineJob::KeepOutside), the second one does, too, when there is a second
    // pass of that: `before`, the one before this change of the touch-up, or the one that `before` has for this. Else its tiles are its own; or with `painted`
    // it keeps those of a second pass that was itself made of a painted photo, outside of what is painted on either: a file that was opened again has no other.
    void KeepSecondOutside(EngineJob& second, EngineJob const& first, std::shared_ptr<EngineJob> const& before, bool painted = false);
}
