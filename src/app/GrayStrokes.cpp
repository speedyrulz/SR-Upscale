#include "GrayStrokes.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>

#include "StrokeWishes.h"
#include "StrokesOnGrey.h"
#include "TouchPanel.h" // IsGray

namespace srup_app
{
    namespace
    {

        using Ab = std::array<int16_t, 2>;
        constexpr float kSeen = 0.01f; // of a weight: less is nothing
        bool Gray(TouchAction const& a) { return IsGray({a.a, a.b}, a.light); }

        TouchDrawn Drawn(std::vector<TouchActionPtr> const& actions, TouchPlace const& place, StopAsked const& stop)
        {
            TouchLayers layers;
            layers.Set(actions, place, stop);
            return layers.Now();
        }
        // fn(pixel, a* and b* times the weight, and the weight)
        template <typename F> void Each(TouchDrawn const& drawn, F const& fn)
        {
            size_t const w = drawn.Place().input.w;
            for (TouchDrawn::Block const& b : drawn.Blocks())
            {
                if (!b.color) continue;
                for (int32_t y = 0; y < b.at.h; ++y)
                    for (int32_t x = 0; x < b.at.w; ++x) fn((size_t(b.at.y) + y) * w + size_t(b.at.x) + x, b.color + (size_t(y) * b.at.w + x) * 3);
            }
        }
        // The same strokes, each with a* and b* (hundredths) as color(stroke, its index) says.
        template <typename F> std::vector<TouchActionPtr> Recolored(std::vector<TouchActionPtr> list, F const& color)
        {
            for (size_t i = 0; i < list.size(); ++i)
            {
                if (!HasColor(list[i]->tool)) continue;
                Ab const to = color(*list[i], i);
                if (list[i]->a == to[0] && list[i]->b == to[1]) continue;
                TouchAction a = *list[i];
                a.a = to[0], a.b = to[1], a.light = -1;
                list[i] = MakeAction(std::move(a));
            }
            return list;
        }

        bool Like(TouchAction const& a, TouchAction const& b) { return Gray(a) == Gray(b) && (Gray(a) || (a.a == b.a && a.b == b.b)); }
    }

    float RaiseOf(int16_t a, int16_t b, int16_t light)
    {
        float const c = std::hypot(float(a), float(b)) / 100.0f;
        return light < 0 || IsGray({a, b}, light) || c >= kFaintest ? 1.0f : kFaintest / c;
    }

    std::array<int16_t, 2> FoundAs::Picked(int16_t a, int16_t b) const
    {
        for (auto const& d : dull)
            if (d[0] == a && d[1] == b) return {d[2], d[3]};
        return {a, b};
    }

    FoundAs Findable(std::vector<TouchActionPtr> actions)
    {
        constexpr double kFound = 500; // hundredths
        FoundAs out;
        auto const is_dull = [](TouchAction const& a) { return HasColor(a.tool) && !Gray(a) && std::hypot(double(a.a), double(a.b)) < kFound; };
        std::vector<Ab> taken;
        for (TouchActionPtr const& p : actions)
            if (HasColor(p->tool) && !is_dull(*p)) taken.push_back({p->a, p->b});
        for (TouchActionPtr& p : actions)
        {
            if (!is_dull(*p)) continue;
            auto known = std::find_if(out.dull.begin(), out.dull.end(), [&](auto const& d) { return d[2] == p->a && d[3] == p->b; });
            if (known == out.dull.end())
            {
                Ab as{};
                for (double by = kFound / std::hypot(double(p->a), double(p->b));; by *= 1.1)
                    if (as = {int16_t(std::lround(p->a * by)), int16_t(std::lround(p->b * by))}; std::find(taken.begin(), taken.end(), as) == taken.end() || std::hypot(double(as[0]), double(as[1])) > 5000) break;
                taken.push_back(as);
                known = out.dull.insert(out.dull.end(), {as[0], as[1], p->a, p->b});
            }
            TouchAction a = *p;
            a.a = (*known)[0], a.b = (*known)[1];
            p = MakeAction(std::move(a));
        }
        out.actions = std::move(actions);
        return out;
    }

    bool AnyRaised(std::vector<TouchActionPtr> const& actions)
    {
        return std::any_of(actions.begin(), actions.end(), [](TouchActionPtr const& a) { return HasColor(a->tool) && RaiseOf(a->a, a->b, a->light) > 1; });
    }

    std::vector<TouchActionPtr> Raised(std::vector<TouchActionPtr> actions)
    {
        for (TouchActionPtr& p : actions)
        {
            if (!HasColor(p->tool)) continue;
            float const by = RaiseOf(p->a, p->b, p->light);
            if (by <= 1) continue;
            TouchAction a = *p;
            a.a = int16_t(std::lround(a.a * by)), a.b = int16_t(std::lround(a.b * by));
            p = MakeAction(std::move(a));
        }
        return actions;
    }

    SeenStrokes SeenStrokesOf(std::vector<TouchActionPtr> const& actions, TouchPlace const& place, StopAsked const& stop)
    {
        constexpr float kSeenColor = 0.5f; // CIELAB, as in PaintedColors
        SeenStrokes out;
        size_t const n = size_t(place.input.w) * place.input.h;
        // (By the colors they have: two grays of the user's own are two colors there.)
        std::vector<TouchActionPtr> list = StrokesOnGrey(actions, place.photo, stop);
        std::erase_if(list, [](TouchActionPtr const& a) { return !(HasColor(a->tool) && a->strength > 0) && a->tool != TouchTool::Eraser; });
        // How far gray ones are seen among them.
        bool seen = false;
        out.gray.assign(n, 0.0f);
        if (std::any_of(list.begin(), list.end(), [](TouchActionPtr const& a) { return HasColor(a->tool) && Gray(*a); }))
            Each(Drawn(Recolored(list, [](TouchAction const& a, size_t) { return Gray(a) ? Ab{int16_t(kGrayMark * 100), 0} : Ab{}; }), place, stop), [&](size_t i, float const* c) {
                out.gray[i] = std::clamp(c[0] / kGrayMark, 0.0f, 1.0f);
                seen = seen || out.gray[i] >= kSeen;
            });
        if (Stopped(stop)) return {};
        if (!seen) // the way there always was
        {
            out.gray.clear();
            out.colors = PaintedColors(actions, place, stop);
            if (Stopped(stop) || out.colors.empty()) return {};
            out.turns.push_back({false, out.colors});
            out.list = std::move(list);
            return out;
        }
        // Together on the photo as it is: gray ones cover the others and are no color there.
        seen = false;
        out.colors.assign(2 * n, 0.0f);
        Each(Drawn(Recolored(list, [](TouchAction const& a, size_t) { return Gray(a) ? Ab{} : Ab{a.a, a.b}; }), place, stop), [&](size_t i, float const* c) {
            out.colors[i] = c[0], out.colors[n + i] = c[1];
            seen = seen || std::hypot(c[0], c[1]) >= kSeenColor;
        });
        if (!seen) out.colors.clear();

        // One that the Eraser has taken away, or that is beside the picture, must not part those before it from those after it.
        {
            std::vector<uint8_t> none(list.size());
            for (size_t i = 0; i < list.size() && !Stopped(stop); ++i)
            {
                if (!HasColor(list[i]->tool)) continue;
                std::vector<TouchActionPtr> alone{list[i]};
                std::copy_if(list.begin() + i + 1, list.end(), std::back_inserter(alone), [](TouchActionPtr const& a) { return a->tool == TouchTool::Eraser; });
                none[i] = 1;
                Each(Drawn(alone, place, stop), [&](size_t, float const* c) { none[i] &= c[2] < kSeen; });
            }
            if (Stopped(stop)) return {};
            size_t i = 0;
            std::erase_if(list, [&](TouchActionPtr const&) { return none[i++] != 0; });
        }
        std::vector<size_t> turn(list.size()); // of each stroke
        std::vector<bool> grays;               // of each turn
        for (size_t i = 0; i < list.size(); ++i)
        {
            if (!HasColor(list[i]->tool)) continue;
            if (bool const g = Gray(*list[i]); grays.empty() || grays.back() != g) grays.push_back(g);
            turn[i] = grays.size() - 1;
        }
        // Those of turns [from, to), covered by later ones of other colors. One of its own color takes nothing away from a stroke: what were left of it, its
        // soft edge or an end on another thing, would be a piece by itself, and that means something else than the stroke did.
        auto const add = [&](size_t from, size_t to, bool gray) {
            SeenStrokes::Turn t{gray, std::vector<float>(2 * n)};
            auto const mine = [&](size_t i) { return HasColor(list[i]->tool) && turn[i] >= from && turn[i] < to && Gray(*list[i]) == gray; };
            std::vector<TouchAction const*> kinds;
            for (size_t i = 0; i < list.size(); ++i)
                if (mine(i) && std::none_of(kinds.begin(), kinds.end(), [&](TouchAction const* k) { return Like(*k, *list[i]); })) kinds.push_back(list[i].get());
            auto const again = [&](TouchAction const& kind) {
                for (size_t i = 0; i < list.size(); ++i)
                    if (HasColor(list[i]->tool) && turn[i] >= to && Like(kind, *list[i])) return true;
                return false;
            };
            // Of the kinds that `picked` names, with all the others over them and nothing by themselves.
            auto const lay = [&](auto const& picked) {
                std::vector<TouchActionPtr> some;
                std::vector<uint8_t> shows;
                for (size_t i = 0; i < list.size(); ++i)
                {
                    if (HasColor(list[i]->tool) && turn[i] >= to && picked(*list[i])) continue;
                    some.push_back(list[i]), shows.push_back(mine(i) && picked(*list[i]));
                }
                auto const color = [&](TouchAction const& a, size_t i) { return !shows[i] ? Ab{} : gray ? Ab{int16_t(kGrayMark * 100), 0} : Ab{a.a, a.b}; };
                Each(Drawn(Recolored(some, color), place, stop), [&](size_t i, float const* c) { t.planes[i] += c[0], t.planes[n + i] += c[1]; });
            };
            if (std::any_of(kinds.begin(), kinds.end(), [&](TouchAction const* k) { return !again(*k); })) lay([&](TouchAction const& a) { return !again(a); });
            for (TouchAction const* const k : kinds)
                if (again(*k)) lay([&](TouchAction const& a) { return Like(*k, a); });
            out.turns.push_back(std::move(t));
        };
        size_t const first = grays.size() > kMostTurns ? grays.size() - (kMostTurns - 2) : 0;
        if (first) add(0, first, false), add(0, first, true);
        for (size_t t = first; t < grays.size() && !Stopped(stop); ++t) add(t, t + 1, grays[t]);
        std::erase_if(out.turns, [&](SeenStrokes::Turn const& t) { return (t.gray ? out.gray : out.colors).empty(); }); // the model is not asked about those
        if (Stopped(stop) || !out.Any()) return {};
        out.list = std::move(list);
        return out;
    }

    std::vector<std::vector<float>> SeenByLight(std::vector<TouchActionPtr> const& list, int16_t a, int16_t b, std::vector<int16_t> const& lights, TouchPlace const& place, StopAsked const& stop)
    {
        std::vector<std::vector<float>> out;
        for (int16_t const light : lights)
        {
            std::vector<float>& v = out.emplace_back(size_t(place.input.w) * place.input.h);
            auto const mark = [&](TouchAction const& s, size_t) { return s.a == a && s.b == b && s.light == light ? Ab{int16_t(kGrayMark * 100), 0} : Ab{}; };
            Each(Drawn(Recolored(list, mark), place, stop), [&](size_t i, float const* c) { v[i] = c[0] / kGrayMark; });
        }
        return out;
    }

    size_t LastStroke::operator()(int16_t a, int16_t b, int16_t light, std::vector<uint8_t> const& piece) const
    {
        for (bool const all : {false, true})
            for (size_t k = m_list.size(); k-- > 0;)
            {
                TouchAction const& s = *m_list[k];
                if (!HasColor(s.tool) || s.light != light || s.a != a || s.b != b) continue;
                if (s.tool == TouchTool::Fill || all ? Over(k, piece) : Along(s, piece)) return k;
            }
        return 0;
    }

    bool LastStroke::Along(TouchAction const& s, std::vector<uint8_t> const& piece) const
    {
        int32_t const w = int32_t(m_place.input.w), h = int32_t(m_place.input.h);
        double const kx = w / m_place.region.w, ky = h / m_place.region.h;
        double fromX = 0, fromY = 0;
        for (size_t i = 0; i < s.points->size(); ++i)
        {
            double const x = ((*s.points)[i].x / 4.0 - m_place.region.x) * kx, y = ((*s.points)[i].y / 4.0 - m_place.region.y) * ky;
            if (i == 0) fromX = x, fromY = y;
            int32_t const steps = 1 + int32_t(std::min(std::hypot(x - fromX, y - fromY), 1e5));
            for (int32_t q = 0; q <= steps; ++q)
            {
                double const px = std::floor(fromX + (x - fromX) * q / steps), py = std::floor(fromY + (y - fromY) * q / steps);
                if (px >= 0 && py >= 0 && px < w && py < h && piece[size_t(py) * w + size_t(px)]) return true;
            }
            fromX = x, fromY = y;
        }
        return false;
    }

    bool LastStroke::Over(size_t k, std::vector<uint8_t> const& piece) const
    {
        std::vector<uint8_t>& cover = m_covers[k];
        if (cover.empty())
        {
            cover.resize(piece.size());
            Each(Drawn({m_list[k]}, m_place, m_stop), [&](size_t i, float const* c) { cover[i] = c[2] >= kSeen; });
        }
        for (size_t i = 0; i < piece.size(); ++i)
            if (piece[i] && cover[i]) return true;
        return false;
    }

    std::vector<float> TonedPlanes(std::vector<float> const& gray, size_t n, float shown)
    {
        float const share = shown > 0 ? shown : 1; // as the engine has it
        std::vector<float> planes(2 * n);
        for (size_t i = 0; i < n; ++i)
        {
            float const left = gray.empty() ? 1.0f : 1 - gray[i];
            planes[i] = kToneA * left / share;
            planes[n + i] = kToneB * left / share;
        }
        return planes;
    }
}
