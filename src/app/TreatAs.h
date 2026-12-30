// "Treat as" (Auto, Black-and-white, Color; the keys color_input and "colors" are older than the name): which of two ways a photo goes that Restore
// colors gives to a signal or a style. Always one of the two:
//   Black-and-white: it sees the photo without its colors and toning. Brush and Fill lie on that picture, and it is colored once.
//   Color: it sees the photo with its own colors or toning. Brush and Fill change the painted thing only, by a signal of their own.
// Plain C++.
#pragma once

#include "Adapters.h" // RedrawsPhoto
#include "Grey.h"
#include "Settings.h" // ColorInput

namespace srup_app
{
    struct TreatedAs
    {
        bool grey = false;          // the signal is given a copy without colors
        bool blackAndWhite = false; // which way: such a copy, or a photo that has no color to begin with
    };

    // A photo with no color at all has nothing that Color could keep: it is Black-and-white there too. In Auto such a one and a toned print are
    // Black-and-white, all others Color, faded ones too; but a signal that was taught with toned prints as they are gets them so (Color), one that
    // makes black-and-white photos gets a color photo without its colors, and a style that was taught with black-and-white photos only never sees any.
    inline TreatedAs TreatPhoto(ColorInput input, srup_adapter_info const& painter, BwMeasure const& photo)
    {
        bool grey = false;
        if (painter.pass_input == SRUP_PASS_INPUT_GREY || input == ColorInput::BlackAndWhite) grey = true;
        else if (input == ColorInput::AsIs) grey = photo.neutral;
        else if (MakesBlackAndWhite(painter)) grey = !photo.colourless;
        else grey = photo.colourless && painter.pass_input != SRUP_PASS_INPUT_OWN;
        return {grey, grey || photo.neutral};
    }
}
