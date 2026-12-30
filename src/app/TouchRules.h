// Rules of the Touch-up panel that need no window: when the photo shown can be touched up, what is shown then, and how long the preview waits
// after a change. Plain C++.
#pragma once

#include <chrono>
#include <cstdint>

namespace srup_app
{
    // Why the photo shown cannot be touched up now: the first that applies, in this order.
    enum class TouchBlock : uint8_t
    {
        None,
        OldColors,  // a build with the earlier color methods has no Touch-up
        Simple,     // Advanced is off
        NoPhoto,    // the list is empty
        Video,
        ViewOnly,   // a result without its original
        NoEngine,   // still loading, missing or of another version
        Running,    // photos or videos are being upscaled
        Rented,     // this one is, on a rented GPU, or its result from there is in no file yet
        Unreadable, // the photo could not be decoded, or is too large to show
        Loading,    // it is being decoded
    };
    struct TouchSituation
    {
        bool oldColors = false, item = false, video = false, viewOnly = false, engine = false, running = false, image = false, failed = false, rented = false,
             simple = false;
    };
    TouchBlock WhyNotTouch(TouchSituation const& s);

    struct TouchLook
    {
        bool button = false;   // it is there,
        bool enabled = false;  // and can be pressed
        bool panel = false;    // the panel is open,
        bool contents = false; // and can be used
        bool drawing = false;  // the pointer draws on the photo, and the keys of the tools work
        bool operator==(TouchLook const&) const = default;
    };
    TouchLook LookOf(TouchBlock why, bool wanted);  // `wanted`: the user has the panel open
    wchar_t const* TouchTipKey(TouchBlock why);     // the text resource of the button's tooltip

    // The preview waits after a change, for another one may follow. A slider has waited by itself; Flash in one pass draws the whole photo anew.
    enum class TouchChange : uint8_t
    {
        Stroke, // also undo, redo, Reset
        Slider,
        Release, // of a slider that was held, and Auto levels: nothing else follows
    };
    std::chrono::milliseconds TouchPause(TouchChange how, bool onePass);
    // How long a timer has to run until then: rounded up to whole milliseconds, 0 when the time has come.
    std::chrono::milliseconds TimeLeft(std::chrono::steady_clock::time_point now, std::chrono::steady_clock::time_point until);
}
