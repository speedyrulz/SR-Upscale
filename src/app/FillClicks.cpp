#include "FillClicks.h"

#include <algorithm>
#include <utility>

namespace srup_app
{
    namespace
    {
        // The area of a fill that waits: Hold treats it like the others, and it is never in the photo.
        std::shared_ptr<FillMap const> const& NotFound()
        {
            static std::shared_ptr<FillMap const> const none = std::make_shared<FillMap>();
            return none;
        }

        TouchAction Fill(FillClick const& click, int32_t area, std::shared_ptr<FillMap const> map)
        {
            TouchAction fill;
            fill.tool = TouchTool::Fill;
            fill.a = click.color.a;
            fill.b = click.color.b;
            fill.light = click.light;
            fill.strength = uint8_t(std::clamp(click.strength, 0, 100));
            fill.area = uint8_t(area);
            fill.points = std::make_shared<std::vector<TouchPoint> const>(1, click.point);
            fill.map = std::move(map);
            return fill;
        }
        int32_t AreaOf(FillClick const& click) { return std::clamp(click.area, 0, int32_t(std::tuple_size_v<FoundAreas>) - 1); }
    }

    std::optional<TouchAction> FillOf(FillClick const& click, FoundAreas const& areas)
    {
        int32_t const area = AreaOf(click);
        if (!areas[size_t(area)]) return {};
        return Fill(click, area, areas[size_t(area)]);
    }

    // ---- the areas ---------------------------------------------------------------------------------------------

    void FillsFound::Add(uint64_t item, TouchPoint point, FoundAreas const& areas)
    {
        if (m_found.size() == kMost) m_found.erase(m_found.begin());
        m_found.push_back({item, point, areas});
    }

    void FillsFound::Forget(uint64_t item)
    {
        std::erase_if(m_found, [item](Fill const& f) { return f.item == item; });
    }

    bool FillsFound::Complete(HeldChange& change, uint64_t item, TouchUp const& now) const
    {
        TouchActionPtr const fill = HeldFill(now);
        if (!fill || !change.area) return false;
        auto const its = std::find_if(m_found.rbegin(), m_found.rend(), [&](Fill const& f) { return f.item == item && f.point == fill->points->front(); });
        if (its == m_found.rend()) return false;
        change.area = uint8_t(std::min<size_t>(*change.area, its->areas.size() - 1));
        change.map = its->areas[*change.area];
        return change.map != nullptr;
    }

    // ---- the clicks --------------------------------------------------------------------------------------------

    bool FillClicks::Do(TouchUp& t, Did const& d) const
    {
        std::optional<TouchUp> next;
        if (Filled const* const f = std::get_if<Filled>(&d.what); f && !f->answered)
        {
            TouchAction stand = Fill(f->click, AreaOf(f->click), NotFound());
            stand.group = GroupFor(t.actions, stand);
            next = t;
            next->actions.push_back(MakeAction(std::move(stand)));
        }
        else if (f)
        {
            if (std::optional<TouchAction> fill = FillOf(f->click, f->areas)) next = WithAction(t, std::move(*fill), f->click.size);
        }
        else if (TouchAction const* const stroke = std::get_if<TouchAction>(&d.what)) next = WithAction(t, *stroke);
        else
        {
            HeldChange change = std::get<HeldChange>(d.what);
            if (change.area)
            {
                if (TouchActionPtr const fill = HeldFill(t); fill && fill->map == NotFound()) change.map = NotFound();
                else if (!m_found.Complete(change, m_item, t)) return false;
            }
            next = ChangeHeld(t, change);
        }
        if (!next) return false;
        t = std::move(*next);
        return true;
    }

    TouchUp FillClicks::After(size_t count) const
    {
        TouchUp t = m_before;
        for (size_t i = 0; i < count; ++i) Do(t, m_done[i]);
        return t;
    }

    void FillClicks::Renew()
    {
        // What has nothing to wait for any more is done.
        while (!m_done.empty())
        {
            if (Filled const* const f = std::get_if<Filled>(&m_done.front().what); f && !f->answered) break;
            Do(m_before, m_done.front());
            m_done.erase(m_done.begin());
        }
        m_now = After(m_done.size()).actions;
        std::erase_if(m_now, [](TouchActionPtr const& a) { return a->map == NotFound(); });
    }

    FillClick const& FillClicks::Add(FillClick click, Actions const& now, uint64_t step)
    {
        if (m_done.empty()) m_before.actions = now, m_item = click.item;
        click.number = ++m_clicks;
        m_done.push_back({Filled{std::move(click), {}, false}, false, step});
        Renew();
        return *Click(m_done.back());
    }

    FillClick* FillClicks::Waiting(uint64_t number)
    {
        for (Did& d : m_done)
            if (Filled* const f = std::get_if<Filled>(&d.what); f && f->click.number == number && !f->answered) return &f->click;
        return nullptr;
    }

    void FillClicks::Answer(uint64_t number, FoundAreas areas)
    {
        for (Did& d : m_done)
            if (Filled* const f = std::get_if<Filled>(&d.what); f && f->click.number == number) f->areas = std::move(areas), f->answered = true;
        Renew();
    }

    void FillClicks::Leave(uint64_t number)
    {
        // As answered with nothing: it is gone from the list as soon as all before it is.
        Answer(number, {});
    }

    bool FillClicks::Stroke(TouchAction stroke, uint64_t step)
    {
        if (m_done.empty() || !MakeAction(stroke)) return false;
        m_done.push_back({std::move(stroke), false, step});
        Renew();
        return true;
    }

    void FillClicks::Held(HeldChange change, uint64_t step, bool drag)
    {
        if (m_done.empty()) return;
        if (HeldChange const* const last = std::get_if<HeldChange>(&m_done.back().what);
            drag && last && ((last->strength && change.strength) || (last->color && change.color)))
        {
            step = m_done.back().step;
            m_done.pop_back();
        }
        TouchUp t = After(m_done.size());
        Did d{std::move(change), false, step};
        d.nothing = !Do(t, d);
        m_done.push_back(std::move(d));
        Renew();
    }

    StepName FillClicks::LastName() const
    {
        auto const last = std::find_if(m_done.rbegin(), m_done.rend(), [](Did const& d) { return !d.nothing; });
        if (last == m_done.rend()) return StepName::None;
        if (std::holds_alternative<Filled>(last->what)) return StepName::Fill;
        if (TouchAction const* const stroke = std::get_if<TouchAction>(&last->what))
        {
            TouchUp one;
            one.actions.push_back(MakeAction(*stroke));
            return NameOf({}, one);
        }
        HeldChange const& change = std::get<HeldChange>(last->what);
        return change.color ? StepName::HeldColor : change.strength ? StepName::HeldStrength : StepName::LastArea;
    }

    uint64_t FillClicks::LastStep() const
    {
        auto const last = std::find_if(m_done.rbegin(), m_done.rend(), [](Did const& d) { return !d.nothing; });
        return last == m_done.rend() ? 0 : last->step;
    }

    void FillClicks::TakeBack()
    {
        while (!m_done.empty())
        {
            bool const nothing = m_done.back().nothing;
            m_done.pop_back();
            if (!nothing) break;
        }
        Renew();
    }

    void FillClicks::Drop()
    {
        m_done.clear();
        m_before = {};
        m_now.clear();
    }
}
