// What a saved picture says of AI's part in it (srup_image_write_options.ai_use). It goes by what is in the picture that is written, not by the
// switches: a face that came out as haze, a stroke that was undone or erased, a signal that did not run are not in it. Plain C++.
#pragma once

#include <cstddef>

#include "srup.h"

namespace srup_app
{
    struct AiParts
    {
        size_t faces = 0;         // small faces that were drawn again and laid back
        size_t places = 0;        // the same of the Restore brush
        bool strokes = false;     // of Brush or Fill. On a photo that is treated as color they give things another color than they had; ...
        bool onGrey = false;      // ... one that is treated as black-and-white is colored, with them as without
        bool drawnAnew = false;   // the whole photo, by a signal for blurred prints or for black and white (RedrawsPhoto)
    };

    // Dodge, Burn and the sliders are no AI, and all else (the upscale, Restore colors, Recover tones, Skin tones) leaves what the photo shows.
    inline srup_ai_use AiUseOf(AiParts const& p)
    {
        return p.faces > 0 || p.places > 0 || (p.strokes && !p.onGrey) || p.drawnAnew ? SRUP_AI_USE_COMPOSITE : SRUP_AI_USE_ENHANCED;
    }
}
