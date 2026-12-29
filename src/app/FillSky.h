// Fill in Touch-up, on the sky: the network that finds an object from a click takes a sky and the tree before it for one thing, or
// leaves out what lies behind the branches. A small model that knows nothing but the sky of a whole photo (srup.h, srup_sky_find) puts
// that right. Plain C++ without WinRT, and without the engine.
#pragma once

#include "FillGrow.h"

namespace srup_app
{
    // For the sky model, which sees little in a faded or a dim photo: `px` (all bytes of it alike) with the contrast that other photos have, or
    // three times its own if that is less. A photo with contrast enough stays as it is, and the nearer to that, the less is changed.
    void StretchForSky(std::vector<uint8_t>& px, GrowPhoto const& photo);

    // `areas`: the network's answer to the click at x, y (0..1): small, medium and large, kFillSide x kFillSide values each, above 0 inside.
    // `sky`: the sky model's answer for the photo, the same. When the click is meant for the sky, medium and large get the model's sky and lose
    // what is a tree by its lightness; the small one stays the network's own. False, and nothing is touched: the click is not on the sky, or
    // it is where the photo is dark, on a trunk or a thick branch, and means the tree.
    bool JoinSky(float* areas, float const* sky, GrowPhoto const& photo, float x, float y);

    // GrowAreas (FillGrow.h) after that: into the gaps, but not into what the model is sure is no sky, as snow at the horizon and a light dome.
    void GrowJoined(std::shared_ptr<FillMap const>* areas, size_t count, GrowPhoto const& photo, float const* sky);
}
