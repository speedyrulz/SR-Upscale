// The clicks of Fill that wait until the network has found their object, and what was found for the last ones. What comes of a click does not depend on
// how long that takes: what is done meanwhile is written down, and is done once more behind the fill when that is there. Plain C++, for one thread.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <variant>
#include <vector>

#include "EditSteps.h"    // HeldChange, StepName
#include "ObjectFinder.h" // FoundAreas
#include "TouchPanel.h"   // HintColor
#include "TouchUp.h"

namespace srup_app
{
    struct FillClick
    {
        uint64_t item = 0;
        std::shared_ptr<ImagePyramid const> photo;
        PixelSize size; // of the photo
        TouchPoint point;
        HintColor color; // these three, and light, as they were at the click
        int32_t strength = 100, area = 1;
        bool again = false; // after the upscaler has given back its working memory
        uint64_t number = 0;
        int16_t light = -1; // of the color: TouchAction::light
    };
    // The fill, with what was found; nullopt: nothing in the area that was chosen.
    std::optional<TouchAction> FillOf(FillClick const& click, FoundAreas const& areas);

    // The three areas of the last fills, so that another one is at hand.
    class FillsFound
    {
    public:
        void Add(uint64_t item, TouchPoint point, FoundAreas const& areas);
        void Forget(uint64_t item);
        void Clear() { m_found.clear(); }
        // Gives change.area its map, that of the fill that Hold has. false: it is not known any more, or there is no such area.
        bool Complete(HeldChange& change, uint64_t item, TouchUp const& now) const;

    private:
        static constexpr size_t kMost = 16; // of 192 KB
        struct Fill
        {
            uint64_t item = 0;
            TouchPoint point;
            FoundAreas areas;
        };
        std::vector<Fill> m_found; // the newest last
    };

    // All on one photo.
    class FillClicks
    {
    public:
        using Actions = std::vector<TouchActionPtr>;
        explicit FillClicks(FillsFound const& found) : m_found(found) {}

        // `now`: what the photo has. The click gets its number. step: the last one in the history (EditSteps::Last) before this is done.
        FillClick const& Add(FillClick click, Actions const& now, uint64_t step);
        bool Any() const { return !m_done.empty(); }
        std::shared_ptr<ImagePyramid const> Photo() const { return m_done.empty() ? nullptr : Click(m_done.front())->photo; }
        FillClick* Waiting(uint64_t number); // nullptr: it was taken back. Good until the next call

        // The object is there (the areas are in `found` too), or there is none.
        void Answer(uint64_t number, FoundAreas areas);
        void Leave(uint64_t number);

        // What is done while one waits. false: it is no action.
        bool Stroke(TouchAction stroke, uint64_t step);
        void Held(HeldChange change, uint64_t step, bool drag); // drag: a slider is on its way, all its moves are one

        // What the photo is to have after any of these: all but the fills that still wait.
        Actions const& Now() const { return m_now; }

        StepName LastName() const; // of what TakeBack takes back
        uint64_t LastStep() const; // the step before it
        void TakeBack();           // the last thing that was done, the clicks among them
        void Drop();

    private:
        struct Filled
        {
            FillClick click;
            FoundAreas areas;
            bool answered = false;
        };
        struct Did
        {
            std::variant<Filled, TouchAction, HeldChange> what;
            bool nothing = false; // a change to what is so already. It may be one when the click before it finds nothing
            uint64_t step = 0;
        };
        static FillClick const* Click(Did const& d) { return &std::get<Filled>(d.what).click; }
        bool Do(TouchUp& t, Did const& d) const; // false: nothing has changed
        TouchUp After(size_t count) const;       // so many of them, with a stand-in for each fill that waits
        void Renew();
        FillsFound const& m_found;
        uint64_t m_item = 0;     // the photo
        TouchUp m_before;        // what it had before
        std::vector<Did> m_done; // these. The first one is a click that waits
        Actions m_now;
        uint64_t m_clicks = 0;   // so many there have been
    };
}
