// Which strokes, and which position of the sliders, each picture in the viewer has in its pixels, and which it is to show. Plain C++; the calls
// that change it, and Paint while none of these runs, on any threads.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "TouchLive.h"

struct srup_touch_position; // srup.h
struct srup_touch_numbers;

namespace srup_app
{
    // A position of the sliders for the whole photo, with what the engine has made ready for it. None of them does anything: nullptr instead.
    struct SliderPosition
    {
        ToneSliders sliders; // two with the same are the same
        std::shared_ptr<srup_touch_position const> ready; // nullptr: that could not be done, and no picture is moved from it or to it
        bool rough = false; // for a slider on its way: nearly right
        // Where `ready` is still to be made, by the first who asks and while all others wait: `quick` is nearly the same and there at once, until `exact` says that it is made.
        std::shared_ptr<SliderPosition const> quick;
        std::shared_ptr<std::atomic<bool>> exact;
        bool Waits() const { return quick && !exact->load(); }
    };
    using SliderPositionPtr = std::shared_ptr<SliderPosition const>;
    inline bool SamePosition(SliderPositionPtr const& a, SliderPositionPtr const& b) { return a == b || (a && b && a->sliders == b->sliders); }

    // Strokes that the model had before it when it colored a photo.
    using TouchPaint = std::shared_ptr<std::vector<TouchActionPtr> const>;

    // What the pixels of a picture were made with.
    struct TouchMade
    {
        TouchDrawn drawn;
        SliderPositionPtr sliders;
        bool laid = false; // its colors were laid on the light that the sliders had given (a signal's), else they are the photo's own and follow it
        // Its colors were made with these in sight: they are the coloring, and nothing of them lies on it, though `drawn` has them. Only paint that is new
        // since then is laid over it (NewPaint), until its next coloring is there. (What it was like without them, nobody knows: nothing is taken away.)
        // Not Dodge and Burn. nullptr: the colors of `drawn` lie on the picture.
        TouchPaint inside;
        TouchMade() = default;
        TouchMade(TouchDrawn d, SliderPositionPtr s = {}, bool l = false) : drawn(std::move(d)), sliders(std::move(s)), laid(l) {}
    };

    // w x h pixels in linear light, made with one position, as they are with another (srup_touch_move). `at`: their place on the part of the photo in
    // the viewer, which goes from 0 to 1. `plain`: the same without any position, or nullptr. false: it has failed.
    using MoveSliders = std::function<bool(srup_touch_position const* was, srup_touch_position const* now, bool laid, SourceRect const& at, float* rgb, int32_t w,
                                           int32_t h, float const* plain)>;
    // The numbers by which it does that, for a shader (srup_touch_move_numbers). false: it has failed.
    using MoveNumbers = std::function<bool(srup_touch_position const* was, srup_touch_position const* now, bool laid, srup_touch_numbers& out)>;

    // Where nothing but the sliders is to change, the graphics card can do it (SliderPass.h): pixels made with `was` as they are with `now`.
    struct CardMove
    {
        bool can = false; // else `was` is still given where nothing moves yet, but could: there are no strokes
        SliderPositionPtr was, now;
        bool laid = false;
        bool never = false; // the sliders are not for these pixels (Original)
        bool bare = false;  // there are no strokes at these pixels, and one position is good for all of them
    };
    struct CardPart
    {
        PixelRect at;
        CardMove move;
        bool strokes = false; // there are some: for the processor
    };

    // The pictures in the viewer, the lowest first (ViewRenderer): the photo, what the "after" side shows where no tile is there, and the tiles.
    enum class ViewLayer : uint8_t
    {
        Before,
        StandIn,
        After,
    };

    class TouchShow
    {
    public:
        // What changes on screen, on the photo; w = 0: nothing. Of each picture the pixels that touch it (PixelsAt) are to be painted anew, no others.
        // Not for the pixels that the caller itself brings (AfterIs, AfterGot, StandInIs).
        using Changed = SourceRect;

        // The engine's part, before the first position. Without it no picture shows a position that it was not made with.
        void Engine(MoveSliders move) { m_move = std::move(move); }

        // Another photo, or none: nothing is drawn on it, no picture has anything.
        void Clear();
        // The part of the photo in the viewer. What was drawn at another place stays right: everything here is kept on the photo.
        Changed Place(SourceRect const& shown, PixelSize photo);
        // Show original: whether the "before" side shows the photo as it is, without the sliders and the strokes. The stroke under way is there all the
        // same, and a finished one until Now has it: who paints on that side has to see where. At the start it does not.
        Changed Original(bool shown);
        bool OriginalShown() const { return m_original; }

        // The touch-up as it is now, drawn exactly. It has the finished strokes up to the number `strokes` (StrokeEnds); later ones stay on top.
        // `hints`: what the "before" side shows of it, when that is something else: the strokes themselves, not what the model has made of them.
        // `paint`: for the pictures with strokes inside their colors (Inside), what is new since each was made.
        struct New
        {
            TouchPaint had;
            TouchDrawn drawn;
        };
        Changed Now(TouchDrawn drawn, uint64_t strokes) { return Now(drawn, drawn, strokes); }
        Changed Now(TouchDrawn drawn, TouchDrawn hints, uint64_t strokes, std::vector<New> paint = {});
        // What the pictures have inside their colors, each once. One that Now has not told of is only a moment ahead: it gets the last of what was told.
        std::vector<TouchPaint> Inside() const;
        // The sliders as they are now.
        Changed Sliders(SliderPositionPtr now);
        SliderPositionPtr const& SlidersNow() const { return m_sliders; }
        // The stroke under way: all of it as it is now, at a place of its own; `changed` in pixels of that place, w = 0: all of it. (Not what
        // Extend gives for a point that it leaves out: nothing has changed then, and there is nothing to call.)
        // `strength`: of a color, which is drawn at 100 % (LayStroke).
        Changed Stroke(TouchDrawn drawn, TouchTool tool, PixelRect const& changed, float strength = 1.0f);
        uint64_t StrokeEnds();   // it stays on top until Now has it: its number, one more for each. Without a stroke: the last number
        Changed StrokeDropped();
        uint64_t LastStroke() const { return m_strokes; }
        // They cannot be drawn exactly, up to this number: they stay as they are, until a later Now has them.
        void GaveUp(uint64_t strokes) { m_gaveUp = strokes; }
        // No stroke is on its way: nothing that a copy of this shares with it changes any more.
        bool Rests() const { return !m_drawing && std::all_of(m_finished.begin(), m_finished.end(), [&](Finished const& f) { return f.number <= m_gaveUp; }); }
        bool Nothing() const; // no picture has anything of a touch-up, nor is to have

        // What the pixels of "after" were made with. All of them:
        void AfterIs(TouchMade made, PixelSize level0);
        // These parts of level 0, whatever they had before; after AfterIs, which gives its size:
        void AfterGot(std::vector<PixelRect> const& parts, TouchMade const& made);
        // Its pixels are right for this state as they are, those too that came with another: the model gave the same with a stroke as without it. But not these
        // parts of level 0, which keep the state that they have.
        Changed AfterStays(TouchMade made, std::vector<PixelRect> const& but = {});
        void StandInIs(TouchMade made); // without strokes, but for the result of a first pass
        // Whether some part of "after" has not what is to be shown: false once all tiles that a stroke or a slider changes are there. True while anything
        // is on top of the exact layers, and for less than a byte would show; else false in any case after AfterIs with the state of now.
        bool AfterDiffers() const;

        // `r` of a level that lies as `at` says, from its own pixels there, `from`, into `to`: both begin with the first pixel of `r`. false: its own
        // pixels are right as they are, or there is no memory; `to` is of no use then. `under`: gives the photo without strokes at pixels of `at`,
        // for places where a hint is taken away, and where a picture was made with sliders; asked for some rows at a time; may be empty.
        using UnderAt = std::function<bool(TouchPlace const& at, PixelRect const& r, std::vector<uint8_t>& bgra)>;
        // The position that the pixels of `under` were made with, and how: best none.
        void UnderIs(SliderPositionPtr sliders, bool laid) { m_under = {{}, std::move(sliders), laid}; }
        // `quick`: by a position that is there (SliderPosition::quick).
        bool Paint(ViewLayer layer, TouchPlace const& at, PixelRect const& r, Pixels from, uint8_t* to, size_t stride, UnderAt const& under, bool quick = false) const;
        bool Waits() const { return m_sliders && m_sliders->Waits(); }
        // Whether the graphics card can do what Paint does for these pixels: there is something to do, no stroke lies in them or on them, and all of them were made
        // with one position. Else Paint has to. (Paint is one step of 8 bits from what the card gives, in a few pixels some more.)
        CardMove ForCard(ViewLayer layer, TouchPlace const& at, PixelRect const& r) const;
        // The same where some of them were made with one position and some with another, as while new tiles take the places of older ones: all that the card has to do. (`can` as in ForCard.)
        // Empty: it can't.
        std::vector<CardPart> CardParts(ViewLayer layer, TouchPlace const& at, PixelRect const& r) const;
        // For a picture that was made with sliders: the photo without any at these pixels, in linear light. false: there is none, or no memory.
        bool Plain(TouchPlace const& at, PixelRect const& r, UnderAt const& under, std::vector<float>& rgb) const;
        // Where these pixels lie on the part of the photo in the viewer, which goes from 0 to 1.
        SourceRect OnShown(TouchPlace const& at, PixelRect const& r) const;

    private:
        struct Finished
        {
            TouchDrawn drawn;
            TouchTool tool;
            float strength;
            uint64_t number;
        };
        struct Part
        {
            PixelRect at; // of level 0 of "after"
            TouchMade made;
        };
        struct Cell;
        struct Here;
        struct Work;
        class Bench;
        Changed Everywhere() const { return {0, 0, static_cast<double>(m_photo.w), static_cast<double>(m_photo.h)}; }
        std::vector<Cell> Cells(TouchPlace const& at, PixelRect const& r) const;
        static void SampleCells(std::vector<Cell> const& cells, TouchPlace const& at, PixelRect const& r, TouchSample& out);
        Here At(ViewLayer layer, TouchPlace const& at, PixelRect const& r) const;
        void OnlyNew(TouchMade const& made, TouchPlace const& at, PixelRect const& r, TouchSample& was, TouchSample& now, TouchSample& work) const;
        void Move(SliderPositionPtr const& was, SliderPositionPtr const& now, bool laid, TouchPlace const& at, PixelRect const& r, float* rgb,
                  float const* plain, bool quick) const;
        bool Below(TouchPlace const& at, PixelRect const& r, UnderAt const& under, SliderPositionPtr const& with, Work& work, std::vector<float>& out) const;
        void PaintMoved(Here const& here, TouchPlace const& at, PixelRect const& r, Pixels from, uint8_t* to, size_t stride, UnderAt const& under,
                        Work& work) const;
        MoveSliders m_move;
        SourceRect m_shown;
        PixelSize m_photo;
        TouchDrawn m_now, m_hints;
        std::vector<New> m_new;
        static TouchDrawn const& NewIn(std::vector<New> const& told, TouchPaint const& had);
        SliderPositionPtr m_sliders;
        TouchMade m_standIn, m_after, m_under;
        std::vector<Finished> m_finished; // not in m_now yet
        std::vector<Part> m_parts;        // later ones count before earlier ones, all of them before m_after
        PixelSize m_afterSize;
        TouchDrawn m_stroke;
        float m_strength = 1;
        TouchTool m_tool = TouchTool::Brush;
        bool m_drawing = false, m_original = false;
        uint64_t m_strokes = 0, m_gaveUp = 0;
    };
}
