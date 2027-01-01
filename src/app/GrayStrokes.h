// Gray strokes and fills on a photo that is colored from black and white. The model is shown a stroke as a thin color, and of gray on a gray photo there is
// nothing to see. So for them the whole photo gets one tone, a violet, and a stroke takes the tone away. A signal, for all looks the same one
// (Adapters::GrayHelper), colors it with all gray ones. One that was trained for it (FindsGray) leaves all in the tone that is not painted; any other gives
// things their colors, and is asked for the photo without strokes, too, which is kept. Where the answer is another than that, on the thing that a stroke is
// on, is what the stroke is for: that loses its color (LayInOrder in TouchMerge.h). Those of a color lie on the photo as it is, as ever.
//   Plain C++. Memory that is not there: std::bad_alloc.
#pragma once

#include <array>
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
    // A stroke or fill of a pale color is often not answered at all, whatever its hue: below this colorfulness, hypot(a*, b*), the model is asked for one of the
    // same hue that is as strong as this, and what it makes of it is taken back to the picked one (MatchColors). Measured on 48 things with 8 hues.
    inline constexpr float kFaintest = 50;
    // So many times stronger; 1: as it is, also gray and one from before there was a match (light below 0). a, b, light: hundredths.
    float RaiseOf(int16_t a, int16_t b, int16_t light);
    // A dull color is next to nothing in the planes that strokes are found in. There it is one of the same hue that can be told from none, and from the others.
    struct FoundAs
    {
        std::vector<TouchActionPtr> actions;
        std::vector<std::array<int16_t, 4>> dull; // a*, b* in `actions`, and as picked
        std::array<int16_t, 2> Picked(int16_t a, int16_t b) const;
    };
    FoundAs Findable(std::vector<TouchActionPtr> actions);
    bool AnyRaised(std::vector<TouchActionPtr> const& actions);
    std::vector<TouchActionPtr> Raised(std::vector<TouchActionPtr> actions); // only for the model: no other of its colors is what was picked

    SeenStrokes SeenStrokesOf(std::vector<TouchActionPtr> const& actions, TouchPlace const& place, StopAsked const& stop = {});

    // Which stroke or fill of a color and lightness was the last on a piece: of two that are on one thing the later one wins. 0 when none can be told.
    class LastStroke
    {
    public:
        LastStroke(std::vector<TouchActionPtr> const& list, TouchPlace const& place, StopAsked const& stop) : m_list(list), m_place(place), m_stop(stop), m_covers(list.size()) {}
        size_t operator()(int16_t a, int16_t b, int16_t light, std::vector<uint8_t> const& piece) const;

    private:
        bool Along(TouchAction const& s, std::vector<uint8_t> const& piece) const; // its line: quick, but a later stroke may lie on it
        bool Over(size_t k, std::vector<uint8_t> const& piece) const;              // all that it covers
        std::vector<TouchActionPtr> const& m_list;
        TouchPlace m_place;
        StopAsked const& m_stop;
        mutable std::vector<std::vector<uint8_t>> m_covers; // those that were asked for
    };

    // How far each of `lights` (TouchAction::light) is seen among the strokes with this color, 0..1 for each pixel: two picked colors may differ in nothing else.
    std::vector<std::vector<float>> SeenByLight(std::vector<TouchActionPtr> const& list, int16_t a, int16_t b, std::vector<int16_t> const& lights, TouchPlace const& place,
                                                StopAsked const& stop = {});

    inline constexpr float kToneA = 14, kToneB = -16; // CIELAB, a violet: few things have it
    // What srup_engine_paint_strokes is to be given for the photo of `n` pixels in the tone, without it where gray strokes cover it (SeenStrokes::gray, or
    // none). `shown`: the share of a color that the engine lays on (srup_adapter_info::strokes_shown); the tone is there whole.
    std::vector<float> TonedPlanes(std::vector<float> const& gray, size_t n, float shown);
}
