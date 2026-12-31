// Touch-up: what the user has done to one photo by hand (strokes, fills, sliders for the whole photo), as a list of actions in
// pixels of the original photo; the two layers made of them at the size of a job's input; and the steps that can be undone. Plain
// C++ without WinRT, testable on its own. Not to be confused with "paint" elsewhere: signals that color a photo before its upscale.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "ForEach.h"
#include "ImageOps.h" // ImagePlace
#include "Sizes.h"

namespace srup_app
{
    inline constexpr int32_t kTouchBlock = 256;         // side of a block of the layers, in pixels of the job's input
    inline constexpr int32_t kFillSide = 256;           // of the selection network's answer
    inline constexpr float kTouchStops = 1.6f;          // the most that Dodge or Burn does, in stops
    inline constexpr size_t kMostTouchActions = 10000;  // for one photo, and
    inline constexpr size_t kMostTouchFills = 1000;     // of these (a Fill has a map of 64 KB), and
    inline constexpr size_t kMostTouchPoints = 1000000; // of all strokes, and
    inline constexpr size_t kMostTouchBytes = 6u << 20; // of all together: see FitsRecord (as text a third more; the engine takes 16 MB)

    enum class TouchTool : uint8_t // the numbers are in saved pictures
    {
        Brush = 1,
        Eraser = 2,
        Dodge = 3,
        Burn = 4,
        Fill = 5,
        Redraw = 6, // the Restore brush: what lies under it is drawn once more, larger (Redraw.h). It leaves the photo and its layers alone
    };
    enum class RedrawMethod : uint8_t // of a Redraw stroke; the numbers are in saved pictures
    {
        Faithful = 1, // enlarged 2x plainly, then upscaled 4x: the closest to the photo; keeps glasses and mustaches
        Clean = 2,    // upscaled 4x, halved, upscaled 4x again: the clearest eyes and skin; it draws the first pass's mistakes well
        Soft = 3,     // nothing is drawn: the place gets the lightness of the 2x upscale (SoftParts.h), at 4x and 16x. Up to 0.5.0 the number of another way
        Clear = 4,    // cut from the finished 4x upscale and drawn as small faces are (FaceFinish.h), at 2x, 4x and 16x. The first two are only in saved pictures by now
    };

    struct TouchPoint // in quarters of a pixel of the original photo: 0, 0 is the outer corner of its first pixel
    {
        int32_t x = 0, y = 0;
        bool operator==(TouchPoint const&) const = default;
    };

    // How much of each cell is selected, 0..7, row by row; the cells cover the whole original photo.
    using FillMap = std::array<uint8_t, static_cast<size_t>(kFillSide) * kFillSide>;

    struct ToneSliders // all -100..100
    {
        bool autoLevels = false;
        int32_t brightness = 0, contrast = 0, highlights = 0, shadows = 0; // before the coloring pass
        int32_t warmth = 0, tint = 0;                                      // after it
        int32_t saturation = 0, vibrance = 0;                              // after it too, before Warmth and Tint
        bool Before() const { return autoLevels || brightness || contrast || highlights || shadows; }
        bool After() const { return Scales() || Tints(); }
        bool Scales() const { return saturation || vibrance; } // the colors there are: what has none stays gray
        bool Tints() const { return warmth || tint; }          // gray too
        bool operator==(ToneSliders const&) const = default;
    };

    struct TouchAction
    {
        TouchTool tool = TouchTool::Brush;
        int16_t a = 0, b = 0;   // Brush, Fill: a* and b* in hundredths, -12800..12800
        // Brush, Fill: L* of the picked color in hundredths, 0..10000, for a photo that is colored from black and white (ColorMatch.h). -1: none, as of all
        // from before there was this and of gray ones; such an action is in a record what it always was.
        int16_t light = -1;
        uint8_t strength = 100; // 0..100; the Eraser's and that of Redraw are always 100. Of a color how much of it there is; it covers what is below all the same
        uint8_t feather = 50;   // 0..100; not of a Fill
        int32_t radius = 0;     // in 1/64 pixel of the original photo, at least 1; not of a Fill
        uint8_t area = 1;       // Fill: 0 small, 1 medium, 2 large
        RedrawMethod method = RedrawMethod::Faithful; // Redraw
        std::shared_ptr<std::vector<TouchPoint> const> points; // of the stroke, at least one; of a Fill the click alone
        std::shared_ptr<FillMap const> map;                    // Fill
        uint32_t group = 0;                                    // Brush, Fill: see GroupFor. In no hash, no comparison and no record
        uint64_t hash = 0;                                     // of all the rest, and
        uint32_t bytes = 0;                                    // how long it is in a record: set by MakeAction
    };
    using TouchActionPtr = std::shared_ptr<TouchAction const>;
    // Holds the values to their ranges, sets those the tool does not have to their defaults, and hashes it. nullptr without a point,
    // for a Fill without a map, and for a tool that there is not.
    TouchActionPtr MakeAction(TouchAction action);
    inline bool HasColor(TouchTool tool) { return tool == TouchTool::Brush || tool == TouchTool::Fill; }
    // Strokes and fills painted one after another in the same color are a group, whatever Eraser, Dodge and Burn do between them; the last group is
    // the one that Hold gives a new color to (EditSteps.h: ChangeHeld). It stays together in every color: a thing that is tried in the color of the
    // one before does not take that one along from there on. This is the number for `next`, behind the actions that there are.
    uint32_t GroupFor(std::vector<TouchActionPtr> const& before, TouchAction const& next);

    // The touch-up of a photo. A value: a copy is a saved state, and the actions themselves are shared.
    struct TouchUp
    {
        ToneSliders tones;
        std::vector<TouchActionPtr> actions; // those in force, the oldest first; none is nullptr
        bool Empty() const;                  // nothing to do on the photo
        bool HasLayers() const;              // any action that is drawn on the photo's layers: all but Redraw
        bool operator==(TouchUp const& o) const;
    };

    // Its fingerprint in four parts: `tones`, which a coloring pass sees; `colors`, Saturation, Vibrance, Warmth and Tint, which come after
    // the pass but are of the whole photo; `local`, the actions but those of Redraw; and `redraw`, those, with each Eraser after the first of them.
    // A part without anything in it is 0.
    struct TouchKey
    {
        uint64_t tones = 0, colors = 0, local = 0, redraw = 0;
        bool operator==(TouchKey const&) const = default;
        std::wstring Text() const;                                      // (without Redraw the one it had before there was any)
        TouchKey OfPhoto() const { return {tones, colors, local, 0}; } // what the photo is like before its upscale
    };
    TouchKey KeyOf(TouchUp const& touch);

    // Whether a record takes them all. One with more is not read, so no more may be drawn either.
    bool FitsRecord(std::vector<TouchActionPtr> const& actions);
    // The actions as bytes, for the record of a saved picture (the sliders are written there by name).
    std::vector<uint8_t> ActionBytes(std::vector<TouchActionPtr> const& actions);
    // false: damaged, or written by a newer version; `out` is as before then.
    bool ReadActionBytes(uint8_t const* bytes, size_t count, std::vector<TouchActionPtr>& out);

    // What the job's input shows: `region` of the original photo, stretched to `input`.
    struct TouchPlace
    {
        SourceRect region;
        PixelSize photo, input;
        bool operator==(TouchPlace const& o) const;
    };

    struct PixelRect
    {
        int32_t x = 0, y = 0, w = 0, h = 0;
        bool operator==(PixelRect const&) const = default;
    };

    // The actions but those of Redraw, drawn: a color with its weight, and an exposure in stops, for each pixel of the job's input. Kept in blocks, only where
    // something is. This is how they were at one moment: it never changes, a copy costs nothing, and several threads may read it while the
    // user draws on. Blocks that are still the same are not kept twice.
    class TouchDrawn
    {
    public:
        TouchDrawn(); // nothing drawn, at no place

        struct Block
        {
            PixelRect at;                 // in the job's input
            float const* color = nullptr; // at.w x at.h x 3, packed: a* and b*, each times the weight, and the weight 0..1; or none
            float const* light = nullptr; // at.w x at.h, packed: stops; or none
        };
        TouchPlace const& Place() const;
        std::vector<Block> Blocks(PixelRect const& in) const; // those that touch the rectangle; good as long as this is
        std::vector<Block> Blocks() const;                    // all
        bool HasHints() const;                                // any color
        bool SameLight(TouchDrawn const& o) const;            // whether both have the same exposure everywhere, at the same place
        // The exposure of `drawn` with other colors: `planes` are a* and b*, each times the weight, and the weight 0..1, of w x h each. They show the same
        // part of the photo, at any size, and go over smoothly.
        static TouchDrawn Colored(TouchDrawn const& drawn, int32_t w, int32_t h, std::vector<float> const& planes);
        // The weight of the hints, 0..1, at the pixels of a picture of another size that shows the same: w x h values. In a smaller one the
        // mean of what a pixel covers. false, and all 0, when there is none in it.
        bool HintWeights(ImagePlace const& place, int32_t w, int32_t h, float* out) const;
        size_t Bytes() const; // of memory

    private:
        friend class TouchLayers;
        struct Data;
        explicit TouchDrawn(std::shared_ptr<Data const> data);
        std::shared_ptr<Data const> m_data;
    };

    // The same while it is being drawn, for one thread. The values depend on the actions and the place alone, to the last bit, whatever was
    // drawn before.
    class TouchLayers
    {
    public:
        using Block = TouchDrawn::Block;
        TouchLayers();
        ~TouchLayers();
        TouchLayers(TouchLayers&&) noexcept;
        TouchLayers& operator=(TouchLayers&&) noexcept;

        // Draws what is missing and takes back what is no longer there. Gives the blocks, cut to the input, whose values may have changed. At
        // another place everything is drawn anew, and all blocks that there are now are given. A stroke that is being drawn is dropped.
        // After an exception, here or in a stroke, and after one that was told to stop, the next Set draws everything anew and gives the whole input.
        std::vector<PixelRect> Set(std::vector<TouchActionPtr> const& actions, TouchPlace const& place, StopAsked const& stop = {});
        // What is there before the first action, from the next Set on; when that has another place, nothing.
        void Over(TouchDrawn const& base);

        // A stroke while the mouse is down, on top of what Set has drawn: Begin with the tool, its color, strength, feather and radius (one
        // that is still open is dropped without telling where: End or Drop it first); Extend
        // with each point (one very near the last is left out); then End, which gives the action, or Drop, which takes the stroke back. After
        // End, Set with the same list and this action behind it has nothing to do. What Extend and End give in rectangles: where values may
        // have changed, nothing (w = 0) if none has.
        void Begin(TouchAction const& style);
        PixelRect Extend(TouchPoint point);
        TouchActionPtr End(PixelRect* changed = nullptr); // nullptr when there was no point
        std::vector<PixelRect> Drop();
        bool Drawing() const;

        TouchDrawn Now() const; // as it is now, a stroke that is being drawn included

        // As those of TouchDrawn; the blocks are good until the next change.
        std::vector<Block> Blocks(PixelRect const& in) const;
        std::vector<Block> Blocks() const;
        bool HasHints() const;
        bool HintWeights(ImagePlace const& place, int32_t w, int32_t h, float* out) const;
        size_t Bytes() const; // with what is kept of a stroke that is being drawn

    private:
        struct State;
        std::unique_ptr<State> m_state;
    };

    // Of the hints, what the steps after the upscale have to know to leave them as the user chose them: at each pixel of the job's input the
    // weight, and how much of its color keeps its strength when Recolor strength pales the signal's (srup_contrast_apply_kept). It does not
    // change, and has none of the layers: 4 bytes for a pixel, in blocks where there are hints.
    class TouchHints
    {
    public:
        struct Block
        {
            PixelRect at;                 // in the job's input
            std::vector<uint16_t> weight; // 0..65535 for 0..1
            std::vector<int16_t> kept;    // in 1/16000, -1 to 2; empty: 0
        };
        // `color` as in TouchDrawn::Block; `kept`: at.w x at.h values, or none.
        static Block Pack(PixelRect const& at, float const* color, float const* kept);
        TouchHints(PixelSize input, std::vector<Block> blocks);
        // Both as TouchDrawn::HintWeights.
        bool Weights(ImagePlace const& place, int32_t w, int32_t h, float* out) const;
        bool Kept(ImagePlace const& place, int32_t w, int32_t h, float* out) const;
        PixelSize Input() const { return m_input; }
        std::vector<Block> const& Blocks() const { return m_blocks; }
        size_t Bytes() const;

    private:
        PixelSize m_input;
        std::vector<Block> m_blocks;
        std::vector<PixelRect> m_where;
    };

    // Where the two are not the same: the places, in the job's input, of the blocks that only one of them has. nullptr: no hints.
    std::vector<PixelRect> HintsApart(TouchHints const* a, TouchHints const* b);

    // The steps that can be undone, of one photo. S: the settings of the left pane, which all photos have in common.
    template <typename S>
    class TouchHistory
    {
    public:
        static constexpr size_t kMost = 100;
        struct Step
        {
            bool settings = false; // a change of the settings: from, to; else of the touch-up
            TouchUp touchFrom, touchTo;
            S from{}, to{};
            uint64_t number = 0; // a later one has a higher one
        };

        // Both do nothing when the two are equal. Else what was undone is gone, and with more than kMost steps the oldest.
        void Add(TouchUp from, TouchUp to)
        {
            if (from == to) return;
            Step s;
            s.touchFrom = std::move(from), s.touchTo = std::move(to);
            Push(std::move(s));
        }
        void AddSettings(S from, S to)
        {
            if (from == to) return;
            Step s;
            s.settings = true, s.from = std::move(from), s.to = std::move(to);
            Push(std::move(s));
        }

        // The step to take back or to take again, or nullptr; good until the next change.
        Step const* Undo() { return m_at > 0 ? &m_steps[--m_at] : nullptr; }
        Step const* Redo() { return m_at < m_steps.size() ? &m_steps[m_at++] : nullptr; }
        Step const* NextUndo() const { return m_at > 0 ? &m_steps[m_at - 1] : nullptr; }
        Step const* NextRedo() const { return m_at < m_steps.size() ? &m_steps[m_at] : nullptr; }

        // When another photo is shown: the photo keeps the steps of its touch-up alone.
        void DropSettings()
        {
            size_t at = 0, n = 0;
            for (size_t i = 0; i < m_steps.size(); ++i)
            {
                if (m_steps[i].settings) continue;
                if (i < m_at) ++at;
                if (n != i) m_steps[n] = std::move(m_steps[i]);
                ++n;
            }
            m_steps.resize(n);
            m_at = at;
        }
        void Clear() { m_steps.clear(), m_at = 0; }
        size_t Size() const { return m_steps.size(); }

    private:
        void Push(Step s)
        {
            m_steps.resize(m_at);
            s.number = ++m_number;
            m_steps.push_back(std::move(s));
            if (m_steps.size() > kMost) m_steps.erase(m_steps.begin());
            m_at = m_steps.size();
        }
        std::vector<Step> m_steps;
        size_t m_at = 0; // how many of them are done
        uint64_t m_number = 0;
    };
}
