// How the colors of strokes and fills end at the edge of the thing they are on (Settings > Advanced).
#pragma once

namespace srup_app
{
    // In pixels at a long side of 1024, 0..100: how much further than the mask they reach, and over how much they fade. Below 0: automatic (srup.h,
    // srup_match_layer.grow, feather).
    struct MaskEdge
    {
        float grow = -1, feather = -1;
        bool Automatic() const { return grow < 0 && feather < 0; }
        bool operator==(MaskEdge const&) const = default;
    };
}
