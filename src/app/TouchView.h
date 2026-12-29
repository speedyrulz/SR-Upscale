// The tools of Touch-up on the screen: where the photo is, the pointer on it, and what a press, a move or a second finger means.
// Plain C++, testable on its own.
#pragma once

#include <cstdint>

#include "TouchUp.h" // TouchPoint
#include "ViewMath.h"

namespace srup_app
{
    struct ViewPoint
    {
        double x = 0, y = 0;
    };

    // What the viewer draws (ViewRenderer::DrawLayer), the same on either side of the divider. The screen is in physical pixels of the viewer.
    struct ViewPlace
    {
        SourceRect region;     // of the original photo: what is shown
        double inputPixel = 1; // the side of a pixel of the job's input, in pixels of the photo
        ViewState view;
        bool Ok() const { return HasImage(view) && view.zoom > 0 && region.w > 0 && region.h > 0; }
        double Across() const { return view.imageW / region.w * view.zoom; } // pixels of the screen for one of the photo
        double Down() const { return view.imageH / region.h * view.zoom; }
    };
    ViewPoint PhotoAt(ViewPlace const& p, ViewPoint screen);
    ViewPoint ScreenAt(ViewPlace const& p, ViewPoint photo);
    TouchPoint TouchPointAt(ViewPlace const& p, ViewPoint screen);
    // Of a stroke, in 1/64 pixel of the photo. `size`: the diameter in effective pixels; `scale`: physical ones for each of them. Never less
    // than half a pixel of the job's input: a thinner brush would get paler, and wider than its ring.
    int32_t RadiusFor(ViewPlace const& p, double size, double scale);

    struct RingSize // radii on the screen; inner: where the feather begins
    {
        double x = 0, y = 0, innerX = 0, innerY = 0;
    };
    RingSize RingFor(ViewPlace const& p, int32_t radius, int32_t feather);
    // Whether the brush there touches the part of the photo that is shown.
    bool Reaches(ViewPlace const& p, ViewPoint screen, RingSize const& ring);
    // Whether the same photo is under the pointer in both views, to one pixel of the screen.
    bool KeepsPoint(ViewPlace const& from, ViewPlace const& to, ViewPoint screen);

    // The keys [ and ]: 10 % of the size, at least 1; and 10 of the feather with Shift.
    int32_t StepSize(int32_t size, int32_t by);
    int32_t StepFeather(int32_t feather, int32_t by);
    // The slider of the size, finer at the small end: 0..100 for 2..400.
    double SizeToSlider(int32_t size);
    int32_t SliderToSize(double slider);
    inline constexpr int32_t kLeastSize = 2, kMostSize = 400;

    enum class ViewTool : uint8_t
    {
        Move,
        Fill,
        Brush,
        Eraser,
        Dodge,
        Burn,
        Redraw, // "Restore" on its button: what is painted over is drawn once more, larger (Redraw.h)
        Pick,   // the eyedropper
    };
    // Whether the panel offers Restore. Not in this version: "Blurred" spoils faces, and the tool waits for a better way. All of it stays built and tested, and strokes
    // that a saved result has are still drawn.
    inline constexpr bool kRestoreTool = false;
    constexpr bool Offered(ViewTool t) { return t != ViewTool::Redraw || kRestoreTool; }
    constexpr bool Draws(ViewTool t) { return t == ViewTool::Brush || t == ViewTool::Eraser || t == ViewTool::Dodge || t == ViewTool::Burn || t == ViewTool::Redraw; }
    constexpr bool TakesColor(ViewTool t) { return t == ViewTool::Brush || t == ViewTool::Fill; }

    struct PointerNow
    {
        enum class Kind : uint8_t { Mouse, Pen, Touch };
        uint32_t id = 0;
        Kind kind = Kind::Mouse;
        ViewPoint at;
        bool left = false, middle = false, ctrl = false; // left: also the tip of a pen or a finger that is down
        uint64_t ms = 0;
    };

    // What becomes of the pointer's events while a tool is chosen. It decides, the window acts.
    class ToolGesture
    {
    public:
        enum class Do : uint8_t
        {
            Nothing,
            Viewer, // as without a tool
            Pan,
            Begin, // a stroke, with this point
            Point,
            End,
            Drop,
            Pick,
            Fill,
        };
        struct Answer
        {
            Do first = Do::Nothing, then = Do::Nothing;
            bool operator==(Answer const&) const = default;
        };
        // `panKey`: Space is held. `reaches`: Reaches of this point.
        Answer Pressed(PointerNow const& p, ViewTool tool, bool panKey, bool reaches);
        Answer Moved(PointerNow const& p);
        Answer Released(PointerNow const& p);
        Answer Canceled(uint32_t id);    // the system took the pointer
        Answer CaptureLost(uint32_t id); // also comes after an ordinary release
        Answer Escape();                 // also Ctrl+Z
        Answer Leave();                  // the photo, the view, the run or the window becomes another
        bool Drawing() const { return m_drawing; } // the tool has the pointer: a stroke, or a finger that is to fill when it goes up
        bool Taps() const { return m_drawing && m_tap; }    // the latter
        bool Strokes() const { return m_drawing && !m_tap; } // the former
        bool Holds() const { return m_drawing || m_held; }  // or a pen that has filled and is not up yet: the hand that holds it does nothing

    private:
        Answer Stop(Do how);
        bool m_drawing = false, m_tap = false, m_held = false;
        uint32_t m_id = 0;
        PointerNow::Kind m_kind{};
        uint64_t m_since = 0;
    };
}
