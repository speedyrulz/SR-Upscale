// The touch-up of a photo in the record of its saved picture ("options.touch_up"): the sliders by name, the strokes and fills in one
// base64 string (ActionBytes). Plain C++.
#pragma once

#include <string>

#include "Sizes.h"
#include "TouchUp.h"

namespace srup_app
{
    struct JsonValue; // Restore.h

    struct TouchRecord
    {
        TouchUp touch;      // nothing in it: the record has none
        PixelSize photo;    // the size of the original, which the strokes are drawn in
        std::string signal; // what gave its things their colors ("signal-strokes-3"); "": they were laid on as they are
        bool unread = false; // there is one, but damaged or by a newer version: nothing of it is taken
    };

    // A JSON object, or "" for a touch-up that does nothing.
    std::string TouchRecordJson(TouchUp const& touch, PixelSize photo, std::string const& signal);
    // `options`: the record's; nullptr: none.
    TouchRecord ReadTouchRecord(JsonValue const* options);
}
