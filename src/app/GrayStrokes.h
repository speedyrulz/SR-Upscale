// Gray strokes and fills on a photo that is colored from black and white. The model is shown a stroke as a thin color, and of gray on a gray photo there is
// nothing to see. So for them the whole photo gets one tone, a violet, and a stroke takes the tone away. A signal, for all looks the same one
// (Adapters::GrayHelper), colors it with all gray ones. One that was trained for it (FindsGray) leaves all in the tone that is not painted; any other gives
// things their colors, and is asked for the photo without strokes, too, which is kept. Where the answer is another than that, on the thing that a stroke is
// on, is what the stroke is for: that loses its color (LayInOrder in TouchMerge.h). Those of a color lie on the photo as it is, as ever.
//   Plain C++. Memory that is not there: std::bad_alloc.
#pragma once

#include <vector>

#include "TouchUp.h"

namespace srup_app
{
    // The strokes that are seen on such a photo (StrokesOnGrey), as they lie on it. Planes of place.input: a*, then b*, times how far each pixel is covered.
    struct SeenStrokes
    {
        std::vector<float> colors; // as PaintedColors gives them: under gray ones 0. Empty: no color can be seen
        std::vector<float> gray;   // how far gray ones cover each pixel, 0..1. Empty: none can be seen
        // The same, but only of those that were painted one after another and are all gray or all not, the first ones first: a later one counts more
        // (LayInOrder), and two of one color may have another one between them. A later one of the same color covers nothing of an earlier turn, so that this
        // means the same as before. Gray ones have kGrayMark in a*.
        struct Turn
        {
            bool gray = false;
            std::vector<float> planes;
        };
        std::vector<Turn> turns;
        std::vector<TouchActionPtr> list; // the strokes themselves
        bool Any() const { return !colors.empty() || !gray.empty(); }
    };
    inline constexpr float kGrayMark = 100;
    inline constexpr size_t kMostTurns = 32; // of more the earliest are taken together, gray over colors
    SeenStrokes SeenStrokesOf(std::vector<TouchActionPtr> const& actions, TouchPlace const& place, StopAsked const& stop = {});

    inline constexpr float kToneA = 14, kToneB = -16; // CIELAB, a violet: few things have it
    // What srup_engine_paint_strokes is to be given for the photo of `n` pixels in the tone, without it where gray strokes cover it (SeenStrokes::gray, or
    // none). `shown`: the share of a color that the engine lays on (srup_adapter_info::strokes_shown); the tone is there whole.
    std::vector<float> TonedPlanes(std::vector<float> const& gray, size_t n, float shown);
}
