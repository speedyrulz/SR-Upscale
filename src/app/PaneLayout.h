// How wide the panes at the sides of the main window may be, and the window with them. Plain C++, in effective pixels unless it says otherwise.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace srup_app
{
    inline constexpr double kLeastPane = 300, kPaneShare = 0.30, kPaneStep = 16;
    inline constexpr int32_t kLeastWindow = 900, kLeastWindowTouchUp = 1100;

    // The buttons above the panes with all their texts are as wide as the first; in a narrower window "Download models" has only its picture, below the second Touch-up, too, below the third Advanced, and below the last Ultra upscale (only with larger text: the window is never that narrow). `text`: the size of the text set in Windows, 1 for the normal one.
    inline constexpr double kFullToolbar = 1120, kMiddleToolbar = 990, kShortToolbar = 935, kLeastToolbar = 870;
    inline double ToolbarWidth(double normal, double text) { return normal + 460 * std::max(0.0, text - 1); }

    enum class PaneSide { Left, Right };

    inline double MostPane(double least, double body) { return std::max(least, std::floor(kPaneShare * body)); }

    // `kept`: the remembered width, 0 for the least one. It is not changed here: a window made larger again gets the wider pane back.
    inline double PaneWidth(double kept, double least, double body) { return kept > 0 ? std::clamp(kept, least, MostPane(least, body)) : least; }

    inline double PaneToKeep(double wanted, double least, double body)
    {
        double const w = std::clamp(wanted, least, MostPane(least, body));
        return w <= least + 0.5 ? 0 : w;
    }

    // The divider was moved by `by` to the right: the left pane gets wider, the right one narrower.
    inline double PaneMoved(PaneSide side, double width, double by) { return side == PaneSide::Left ? width + by : width - by; }

    // The least width of the window. `area`: of the screen without the taskbar, in physical pixels; the panel wants no window wider than that.
    inline int32_t LeastWindow(bool touchUp, int32_t area, uint32_t dpi)
    {
        if (!touchUp) return kLeastWindow;
        return std::clamp(static_cast<int32_t>(int64_t(area) * 96 / std::max(dpi, 1u)), kLeastWindow, kLeastWindowTouchUp);
    }

    // From left to right, in physical pixels.
    struct Across
    {
        int32_t x = 0, w = 0;
        bool operator==(Across const&) const = default;
    };
    // The window at least `least` wide: it grows to the right, and moves to the left where the screen ends.
    inline Across Widened(Across window, int32_t least, Across area)
    {
        least = std::min(least, area.w);
        if (window.w >= least) return window;
        return {std::max(area.x, std::min(window.x, area.x + area.w - least)), least};
    }
}
