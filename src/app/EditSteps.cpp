#include "EditSteps.h"

#include <algorithm>

namespace srup_app
{
    namespace
    {
        using Actions = std::vector<TouchActionPtr>;
        bool Same(TouchActionPtr const& a, TouchActionPtr const& b) { return a == b || a->hash == b->hash; }
        bool SameFirst(Actions const& a, Actions const& b, size_t count) { return std::equal(a.begin(), a.begin() + std::ptrdiff_t(count), b.begin(), Same); }

        // Both have as many: what was changed in those that are there.
        StepName ChangeName(Actions const& from, Actions const& to)
        {
            StepName name = StepName::None;
            size_t others = 0;
            for (size_t i = 0; i < from.size(); ++i)
            {
                if (Same(from[i], to[i])) continue;
                TouchAction const &a = *from[i], &b = *to[i];
                ++others;
                if (a.tool != b.tool || !HasColor(a.tool)) return StepName::Touch;
                if (a.area != b.area) // also clicked anew
                {
                    name = StepName::LastArea;
                    continue;
                }
                if (a.feather != b.feather || a.radius != b.radius || !(*a.points == *b.points) || (a.map != b.map && *a.map != *b.map)) return StepName::Touch;
                if (name != StepName::LastArea) name = a.a != b.a || a.b != b.b || a.light != b.light ? StepName::HeldColor : name == StepName::None ? StepName::HeldStrength : name;
            }
            return name == StepName::LastArea && others > 1 ? StepName::Touch : name;
        }

        // The first of the last group, and behind it others that are none of it; end: there is no stroke and no fill.
        Actions::const_iterator HeldFrom(Actions const& actions)
        {
            auto const last = std::find_if(actions.rbegin(), actions.rend(), [](TouchActionPtr const& a) { return HasColor(a->tool); });
            if (last == actions.rend()) return actions.end();
            return std::find_if(actions.begin(), actions.end(), [&](TouchActionPtr const& a) { return a->group == (*last)->group && HasColor(a->tool); });
        }

        // Whether the fill has colored what lies under the point: half of the cell there, or more.
        bool Covers(TouchAction const& fill, TouchPoint p, PixelSize photo)
        {
            if (!photo.w || !photo.h) return false;
            auto const cell = [](int32_t at, uint32_t size) { return size_t(std::clamp<int64_t>(int64_t{at} * kFillSide / (int64_t{size} * 4), 0, kFillSide - 1)); };
            return (*fill.map)[cell(p.y, photo.h) * kFillSide + cell(p.x, photo.w)] >= 4;
        }

        StepName ToolName(TouchTool tool)
        {
            switch (tool)
            {
            case TouchTool::Brush: return StepName::Brush;
            case TouchTool::Eraser: return StepName::Eraser;
            case TouchTool::Dodge: return StepName::Dodge;
            case TouchTool::Burn: return StepName::Burn;
            case TouchTool::Fill: return StepName::Fill;
            case TouchTool::Redraw: return StepName::Redraw;
            }
            return StepName::Touch;
        }

        StepName SliderName(ToneSliders const& a, ToneSliders const& b)
        {
            StepName name = StepName::None;
            auto const differs = [&](bool yes, StepName n) {
                if (yes) name = name == StepName::None ? n : StepName::Touch;
            };
            differs(a.autoLevels != b.autoLevels, StepName::AutoLevels);
            differs(a.brightness != b.brightness, StepName::Brightness);
            differs(a.contrast != b.contrast, StepName::Contrast);
            differs(a.highlights != b.highlights, StepName::Highlights);
            differs(a.shadows != b.shadows, StepName::Shadows);
            differs(a.saturation != b.saturation, StepName::Saturation);
            differs(a.vibrance != b.vibrance, StepName::Vibrance);
            differs(a.warmth != b.warmth, StepName::Warmth);
            differs(a.tint != b.tint, StepName::Tint);
            return name;
        }
    }

    StepName NameOf(TouchUp const& from, TouchUp const& to)
    {
        if (from == to) return StepName::None;
        size_t const n = from.actions.size(), m = to.actions.size();
        if (from.tones == to.tones)
        {
            if (m == n + 1) // also under what was done while it waited for its object
            {
                size_t const at = size_t(std::mismatch(from.actions.begin(), from.actions.end(), to.actions.begin(), Same).second - to.actions.begin());
                if (std::equal(from.actions.begin() + std::ptrdiff_t(at), from.actions.end(), to.actions.begin() + std::ptrdiff_t(at) + 1, Same)) return ToolName(to.actions[at]->tool);
            }
            if (m == n && n > 0) return ChangeName(from.actions, to.actions);
        }
        else if (n == m && SameFirst(from.actions, to.actions, n))
            if (StepName const slider = SliderName(from.tones, to.tones); slider != StepName::Touch) return slider;
        return to.Empty() ? StepName::Reset : StepName::Touch;
    }

    StepName NameOf(SettingsStep const& from, SettingsStep const& to)
    {
        if (from == to) return StepName::None;
        if (from.model != to.model) return StepName::Model; // the scale may have followed it
        SettingsStep rest = from;
        UpscaleOptions& a = rest.options;
        UpscaleOptions const& b = to.options;
        StepName name = StepName::None;
        auto const row = [&](StepName n, auto&... fields) { // pairs of a field before and after
            bool other = false;
            auto const each = [&](auto& self, auto& x, auto const& y, auto&... more) -> void {
                if (!(x == y)) other = true, x = y;
                if constexpr (sizeof...(more) > 0) self(self, more...);
            };
            each(each, fields...);
            if (other) name = name == StepName::None ? n : StepName::Settings;
        };
        row(StepName::Scale, a.scale, b.scale, a.twice, b.twice, a.evenBlur, b.evenBlur, a.scaleAuto, b.scaleAuto);
        row(StepName::Passes, a.passes, b.passes, a.passesResize, b.passesResize);
        row(StepName::Creativity, a.creativity, b.creativity, a.buckets.creativity, b.buckets.creativity);
        row(StepName::Fidelity, a.fidelity, b.fidelity);
        row(StepName::Sharpen, a.sharpen, b.sharpen);
        row(StepName::SharpenMethod, a.sharpenMethod, b.sharpenMethod);
        row(StepName::ColorFix, a.colorFix, b.colorFix);
        row(StepName::RestoreColors, a.colorRestore, b.colorRestore);
        row(StepName::ColorModel, a.colorModel, b.colorModel);
        row(StepName::Colors, a.colorInput, b.colorInput);
        row(StepName::KeepTone, a.keepTint, b.keepTint);
        row(StepName::AutoContrast, a.contrast, b.contrast);
        row(StepName::FilmGrain, a.filmGrain, b.filmGrain);
        row(StepName::SkinTones, a.skinTones, b.skinTones);
        row(StepName::SmallFaces, a.smallFaces, b.smallFaces);
        row(StepName::RedEye, a.redEye, b.redEye);
        row(StepName::RecoverTones, a.tone, b.tone);
        row(StepName::ToneHighlights, a.toneHighlights, b.toneHighlights);
        row(StepName::ToneShadows, a.toneShadows, b.toneShadows);
        if (a.resize.keep != b.resize.keep || a.trueSize != b.trueSize) row(StepName::TrueSize, a.trueSize, b.trueSize, a.resize.keep, b.resize.keep);
        row(StepName::Resize, a.resize, b.resize);
        row(StepName::OutputSize, a.output, b.output);
        row(StepName::Seed, a.seed, b.seed);
        return rest == to && name != StepName::None ? name : StepName::Settings; // something without a row, also one that is new here
    }

    std::optional<TouchUp> WithAction(TouchUp const& now, TouchAction action, PixelSize photo)
    {
        action.group = GroupFor(now.actions, action);
        TouchActionPtr const made = MakeAction(std::move(action));
        if (!made) return {};
        TouchUp next = now;
        if (made->tool == TouchTool::Fill && !now.actions.empty())
            if (TouchAction const& last = *now.actions.back(); last.tool == TouchTool::Fill && last.a == made->a && last.b == made->b && last.light == made->light)
            {
                if (last.strength == made->strength && *last.map == *made->map) return {}; // (nothing adds up)
                if (last.area != made->area && Covers(last, made->points->front(), photo)) next.actions.pop_back();
            }
        next.actions.push_back(made);
        return next;
    }

    TouchActionPtr HeldFill(TouchUp const& now)
    {
        auto const first = HeldFrom(now.actions);
        for (auto i = now.actions.end(); i != first;)
            if (--i; (*i)->tool == TouchTool::Fill && (*i)->group == (*first)->group) return *i;
        return nullptr;
    }

    std::optional<TouchUp> ChangeHeld(TouchUp const& now, HeldChange const& change)
    {
        auto const first = HeldFrom(now.actions);
        TouchActionPtr const fill = change.area && change.map ? HeldFill(now) : nullptr;
        TouchUp next = now;
        for (auto i = first; i != now.actions.end(); ++i)
        {
            if (!HasColor((*i)->tool) || (*i)->group != (*first)->group) continue;
            TouchAction a = **i;
            if (change.color) a.a = change.color->first, a.b = change.color->second, a.light = change.light;
            if (change.strength) a.strength = *change.strength;
            if (*i == fill) a.map = change.map, a.area = *change.area;
            TouchActionPtr const made = MakeAction(std::move(a));
            if (!made) return {};
            next.actions[size_t(i - now.actions.begin())] = made;
        }
        if (next == now) return {};
        return next;
    }

    // ---- the steps ---------------------------------------------------------------------------------------------

    bool EditSteps::Show(uint64_t photo, bool undo, SettingsStep const& now)
    {
        if (photo == m_photo && !m_gone) return false;
        // Not Settle: settings that changed on the way here (16x goes off with a new picture) would become a step of the photo that
        // goes, and with it would go what was undone there.
        SettleMoves();
        if (auto const it = m_photos.find(m_photo); it != m_photos.end())
        {
            it->second.DropSettings();
            if (it->second.Size() == 0) m_photos.erase(it);
        }
        m_photo = photo;
        m_undo = undo;
        m_gone = false;
        m_settled = now;
        return true;
    }

    void EditSteps::Forget(uint64_t photo)
    {
        m_photos.erase(photo);
        if (photo != m_photo) return;
        m_gone = true;
        m_undo = false;
        m_moves.reset();
    }

    void EditSteps::ForgetAll()
    {
        m_photos.clear();
        Forget(m_photo);
    }

    bool EditSteps::Note(SettingsStep const& now)
    {
        if (!m_undo || now == m_settled) return false; // also a second, late note of the same change
        SettleMoves();
        return true;
    }

    void EditSteps::Did(TouchUp from, TouchUp to, SettingsStep const& now)
    {
        if (!m_undo) return;
        Settle(now);
        m_photos[m_photo].Add(std::move(from), std::move(to));
    }

    void EditSteps::Moves(StepName slider, TouchUp const& from, TouchUp to, SettingsStep const& now)
    {
        if (!m_undo) return;
        if (m_moves && m_moves->slider == slider && now == m_settled) m_moves->to = std::move(to);
        else
        {
            Settle(now);
            m_moves = Moving{slider, from, std::move(to)};
        }
    }

    void EditSteps::SettleMoves()
    {
        std::optional<Moving> moved;
        std::swap(moved, m_moves);
        if (moved && m_undo) m_photos[m_photo].Add(std::move(moved->from), std::move(moved->to));
    }

    // At most one of the two is open: Note closes a slider on its way, and Moves settles changed settings first. So the steps are in the order in
    // which the user began them.
    void EditSteps::Settle(SettingsStep const& now)
    {
        SettleMoves();
        if (m_undo && !(now == m_settled)) m_photos[m_photo].AddSettings(m_settled, now);
        m_settled = now;
    }

    StepName EditSteps::Name(int by, SettingsStep const& now) const
    {
        if (!m_undo) return StepName::None;
        StepName open = m_moves ? NameOf(m_moves->from, m_moves->to) : StepName::None;
        if (!(now == m_settled)) open = NameOf(m_settled, now);
        if (open != StepName::None) return by < 0 ? open : StepName::None; // a new step: there is nothing to take again
        auto const it = m_photos.find(m_photo);
        Step const* const next = it == m_photos.end() ? nullptr : by < 0 ? it->second.NextUndo() : it->second.NextRedo();
        return !next ? StepName::None : next->settings ? NameOf(next->from, next->to) : NameOf(next->touchFrom, next->touchTo);
    }

    EditSteps::Step const* EditSteps::Look(int by, SettingsStep const& now)
    {
        if (!m_undo) return nullptr;
        Settle(now);
        auto const it = m_photos.find(m_photo);
        return it == m_photos.end() ? nullptr : by < 0 ? it->second.NextUndo() : it->second.NextRedo();
    }

    uint64_t EditSteps::Last() const
    {
        auto const it = m_photos.find(m_photo);
        Step const* const last = it == m_photos.end() ? nullptr : it->second.NextUndo();
        return last ? last->number : 0;
    }

    bool EditSteps::OtherSince(uint64_t last, SettingsStep const& now) const
    {
        if (!m_undo) return false;
        if (!(now == m_settled)) return true;
        auto const only_tones = [](TouchUp const& a, TouchUp const& b) { return a.actions.size() == b.actions.size() && SameFirst(a.actions, b.actions, a.actions.size()); };
        if (m_moves && !(m_moves->from == m_moves->to)) return only_tones(m_moves->from, m_moves->to);
        auto const it = m_photos.find(m_photo);
        Step const* const step = it == m_photos.end() ? nullptr : it->second.NextUndo();
        return step && step->number > last && (step->settings || only_tones(step->touchFrom, step->touchTo));
    }

    void EditSteps::Took(int by, SettingsStep const& now)
    {
        if (auto const it = m_photos.find(m_photo); it != m_photos.end()) by < 0 ? it->second.Undo() : it->second.Redo();
        m_settled = now;
    }
}
