// The white masks of the Restore brush over the pictures in the viewer: while it paints; then fainter, until the new detail is on the "after" side; and
// on the "before" side for good, where they show what was redrawn. They are in no picture and in no file. Plain C++; the calls that change it, and Paint
// while none of these runs, on any threads.
#pragma once

#include <cstdint>
#include <vector>

#include "TouchShow.h"

namespace srup_app
{
    class RedrawVeil
    {
    public:
        using Changed = SourceRect; // what changes on screen, on the photo; w = 0: nothing

        struct Mask
        {
            uint64_t stroke = 0; // TouchAction::hash
            TouchDrawn drawn;    // as a stroke of the Brush, with what the Eraser has left of it: only the weight counts
        };
        // The masks of a touch-up, exactly. On the calling thread; stopped: those it has got to, of no use.
        static std::vector<Mask> Draw(std::vector<TouchActionPtr> const& actions, TouchPlace const& place, StopAsked const& stop = {});

        void Clear(); // another photo, or none
        // Show original: the "before" side without the masks. The stroke under way, and a finished one until Now has it, are there all the same.
        Changed Original(bool shown);
        // The masks as they are now, with the finished strokes up to the number `strokes` (StrokeEnds); later ones stay on top.
        Changed Now(std::vector<Mask> masks, uint64_t strokes);
        // The strokes whose new detail the "after" side has: no mask there. `strokes`: their hashes.
        Changed Laid(std::vector<uint64_t> strokes);
        // The stroke under way, of the Restore brush or the Eraser: as TouchShow::Stroke.
        Changed Stroke(TouchDrawn drawn, TouchTool tool, PixelRect const& changed);
        uint64_t StrokeEnds();
        Changed StrokeDropped();
        uint64_t LastStroke() const { return m_strokes; }
        void GaveUp(uint64_t strokes) { m_gaveUp = strokes; } // as TouchShow, this one too
        bool Rests() const { return !m_drawing && std::all_of(m_finished.begin(), m_finished.end(), [&](Finished const& f) { return f.number <= m_gaveUp; }); }
        bool Nothing() const { return !m_drawing && m_finished.empty() && m_masks.empty(); }
        Changed Everything() const; // where any mask is

        // Whether anything may lie on these pixels of a picture (TouchShow::Paint).
        bool Lies(ViewLayer layer, TouchPlace const& at, PixelRect const& r) const;
        // Lays the masks on `r` of a picture: `from` its pixels as they are to be without them, which may be `to` itself. false: nothing lies there, or there
        // is no memory, and `to` is as it was.
        bool Paint(ViewLayer layer, TouchPlace const& at, PixelRect const& r, Pixels from, uint8_t* to, size_t stride) const;

        static constexpr float kPainting = 0.6f, kFaint = 0.35f; // how white they are where the brush has its full weight

    private:
        struct Finished
        {
            TouchDrawn drawn;
            TouchTool tool;
            uint64_t number;
        };
        bool Shown(Mask const& mask, ViewLayer layer) const;
        bool White(ViewLayer layer, TouchPlace const& at, PixelRect const& r, std::vector<float>& out) const;
        std::vector<Mask> m_masks;
        std::vector<uint64_t> m_laid;
        std::vector<Finished> m_finished; // not in m_masks yet
        TouchDrawn m_stroke;
        TouchTool m_tool = TouchTool::Redraw;
        bool m_drawing = false, m_original = false;
        uint64_t m_strokes = 0, m_gaveUp = 0;
    };
}
