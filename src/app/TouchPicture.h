// The touch-up (TouchUp.h) on the pixels of a photo, before its upscale: what is computed of it on worker threads, by the engine's functions
// (srup_touch_*). The sliders for the tones come before the pass of a coloring adapter; Saturation, Vibrance, Warmth and Tint, Dodge and Burn and
// the color laid on by hand come after it (PhotoEdits.h has the whole order). Plain C++. Memory that is not there: std::bad_alloc.
#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "EngineApi.h"
#include "MaskEdge.h"
#include "TouchShow.h"
#include "TouchUp.h"

namespace srup_app
{
    // A photo's touch-up at one moment. It never changes, so several threads may have it while the user goes on.
    struct TouchState
    {
        TouchUp touch;
        TouchKey key;
        std::wstring text, tones; // the key's: of all of it, and of its part that a coloring pass sees ("": nothing)
        std::wstring whole;       // and of the sliders, which change the photo everywhere
        uint64_t wishes = 0;      // of the actions that ask for a color (WishKey), 0: none does
        MaskEdge edge;            // of those. One that is not automatic is in the keys of a photo that has any
    };
    using TouchStatePtr = std::shared_ptr<TouchState const>; // nullptr: nothing is done to the photo
    TouchStatePtr StateOf(TouchUp touch, MaskEdge const& edge = {});
    bool SameTouch(TouchStatePtr const& a, TouchStatePtr const& b); // by what they say, not by the object
    bool SamePhoto(TouchStatePtr const& a, TouchStatePtr const& b); // the same but for Redraw: the photo before its upscale is no other one

    // What the sliders for the tones have to know of a photo (srup_touch_measure): one for each input, measured by the first thread that asks.
    // Everything made of the photo gets the same, whatever its size.
    class PhotoLight
    {
    public:
        // `input`: the engine's input before any edit, always the same one. Takes 12 bytes for each of its pixels while it measures.
        std::shared_ptr<srup_touch_measure const> Of(EngineApi const& api, srup_image const& input, EngineError& error);
        // The same of the photo in float, 0..1, for the viewer before there is an input.
        std::shared_ptr<srup_touch_measure const> Of(EngineApi const& api, float const* rgb, int32_t w, int32_t h, EngineError& error);
        // The one there is, without waiting for a thread that is at it.
        std::shared_ptr<srup_touch_measure const> Made() const;

    private:
        void Measure(EngineApi const& api, float const* rgb, int32_t w, int32_t h, EngineError& error);
        mutable std::mutex m_lock;
        std::shared_ptr<srup_touch_measure const> m_measure;
    };

    // Auto levels, Brightness, Contrast, Highlights and Shadows on any picture of the photo, or the part `place` of one.
    EngineError ApplyTouchTones(EngineApi const& api, srup_touch_measure const& light, ToneSliders const& tones, float* rgb, int32_t w, int32_t h,
                                ImagePlace const& place = {});

    // For the viewer: all the sliders at one position, ready to be shown (TouchShow::Sliders). nullptr without an error: none of them does anything.
    // It takes some milliseconds with Highlights or Shadows, and the first one with Saturation or Vibrance takes 50. `rough`: for a slider on its way.
    // `later`: these milliseconds are for the first Paint that needs them: for the graphics card, which does that part itself. `soon`: and that Paint is then as with
    // `rough`.
    SliderPositionPtr PositionOf(EngineApi const& api, srup_touch_measure const& light, ToneSliders const& sliders, EngineError& error, bool rough = false, bool later = false, bool soon = false);
    // And the engine's part of showing it (TouchShow::Engine); `api` stays as long as that does.
    MoveSliders MoverOf(EngineApi const& api);
    MoveNumbers NumbersOf(EngineApi const& api); // the same for the graphics card's way

    // What the photo is like after the steps that follow the pass, for the job made of it and for the steps after its upscale.
    struct TouchedPicture
    {
        bool color = false;          // the touch-up has put color into it: a photo without colors is no longer gray
        bool strengthInside = false; // Recolor strength is in it, below the sliders for the colors: after the upscale it is 1
        std::shared_ptr<TouchHints const> hints;        // none: no color was laid on by hand
        std::shared_ptr<std::vector<float> const> held; // the colors the job is to be held at (EngineJob::HoldColors) instead of the signal's own; none: those
        TouchPaint inside;           // the signal has colored the photo with these on it: their colors are in its own, and none is laid on; nullptr: no
        TouchDrawn drawn;            // the strokes and fills that are in it, for the viewer (TouchShow.h), ...
        SliderPositionPtr sliders;   // ... and the sliders, from who has asked PositionOf for them
    };

    // Saturation, Vibrance, Warmth and Tint, then Dodge and Burn, then the color laid on by hand, on `photo`, whose pixels lie on the original
    // photo as `place` says. `signal`: the adapter that has colored it, or nullptr; `strength`: the Recolor strength that its colors are to
    // have. Nothing is cut to 0..1. Told to stop: SRUP_CANCELLED, and `photo` is of no use.
    //
    // With one of the four sliders the strength is laid on here, because after the upscale nothing can tell the signal's own colors any more. Without
    // them it can still be done there, but for the hints: at a pixel with the signal's color p that is left under a hint and the hint's color t
    // (both a*, b*) the color p + t is to become strength * p + t. The part of it that keeps its strength is t.(p + t) / |p + t|^2 (TouchHints), or
    // 1 where p + t is next to nothing. On a black-and-white signal's photo p counts as 0, and a hint without color makes it neutral;
    // Saturation and Vibrance have nothing to do there, and what is left of colors in its pixels goes after the upscale, as without them.
    // `drawn`: the actions as they were drawn already, used when they are for this place; nullptr: they are drawn here. When the signal has colored the
    // photo with the strokes on it (AdapterFields::strokes), their colors are not laid on: they are in its own.
    EngineError ApplyTouchColors(EngineApi const& api, TouchUp const& touch, TouchPlace const& place, AdapterFields const* signal, double strength,
                                 FloatImage& photo, TouchedPicture& made, StopAsked const& stop = {}, TouchDrawn const* drawn = nullptr);
}
