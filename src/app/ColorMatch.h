// A painted color as the preview shows it: what the model made of the strokes on a black-and-white photo, moved pixel by pixel to the picked a*, b*, with a
// little of the model's own shades left, on the graphics card (srup.h, "color match"). LayInOrder says what each piece is on; this lays it. It calls the engine by its plain names, as SoftCard.h does. No WinRT.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "ImageOps.h" // PhotoLighter
#include "SoftCard.h"
#include "TouchMerge.h"

namespace srup_app
{
    // For each piece that LayInOrder was given. light: L*, 0..100; below 0: one from before there was this, or a gray one, which nothing is done to.
    struct PickedColor
    {
        float a = 0, b = 0, light = -1;
        float raise = 1; // what RaiseOf said: the model was asked for so many times the color
    };
    // `laid`: from LayInOrder with `apart`; its planes, mask and gray are then as without that, but with the pieces moved. rgb: the photo, 0..1, w x h.
    // plain, colored: as for LayInOrder. lighter: nullptr, as nothing gets lighter or darker now. said: what was done, for the log.
    EngineError MatchColors(std::shared_ptr<SoftCard> const& card, float const* rgb, float const* plain, float const* colored, int32_t w, int32_t h, std::vector<LaidPiece> const& pieces,
                            std::vector<PickedColor> const& picked, MaskEdge const& edge, LaidInOrder& laid, std::shared_ptr<PhotoLighter const>& lighter, std::string* said = nullptr);
}
