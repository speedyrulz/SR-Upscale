// A touch-up from a file, for tests of the window (SRUP_TOUCH_TEST, MainWindow.TouchUp.cpp). Plain C++.
#pragma once

#include <string>
#include <string_view>

#include "TouchUp.h"

namespace srup_app
{
    // JSON: {"auto_levels": true, "brightness": 20, "contrast": 0, "highlights": 0, "shadows": 0, "saturation": 0, "vibrance": 0, "warmth": 0,
    //   "tint": 0, "actions": [
    //   {"tool": "brush", "a": 40, "b": 20, "strength": 100, "feather": 50, "radius": 0.02, "points": [[0.3, 0.4], [0.5, 0.4]]},
    //   {"tool": "fill", "a": 0, "b": -30, "strength": 100, "ellipse": [0.5, 0.5, 0.2, 0.1]}]}
    // Also "eraser", "dodge", "burn", and "redraw" with a "method" of 1 to 4 (RedrawMethod). What is missing has its default. Points and the ellipse of a fill (center, half axes; instead of what the selection
    // model would find) are shares of the photo's width and height, a radius one of its long side: one file suits every photo.
    // false: `error` says what is wrong.
    bool ReadTouchTest(std::string_view json, PixelSize photo, TouchUp& out, std::string& error);
}
