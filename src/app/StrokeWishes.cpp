#include "StrokeWishes.h"

#include "StrokesOnGrey.h"

#include <algorithm>
#include <cmath>
#include <iterator>

namespace srup_app
{
    namespace
    {
        // Of the line that the model is shown for a stroke, in pixels of the pass. It was taught with lines of 5 to 44 pixels across that stay well
        // inside a thing; what is wider runs over the borders of things, and their neighbors get the color too.
        constexpr double kLeastRadius = 5, kMostRadius = 13;
        constexpr uint8_t kMostFeather = 50;
        constexpr size_t kMostWishes = 24; // from here on strokes of one color are one wish wherever they lie: each takes its time
        constexpr size_t kMostEver = 32;   // and its memory, some 40 MB with the engine's: of more than these the two most alike become one
        constexpr double kLeft = 0.1;      // so much of a stroke must be left by the Eraser

        bool Colors(TouchAction const& a) { return (a.tool == TouchTool::Brush || a.tool == TouchTool::Fill) && a.strength > 0; }
        // Those that put color on the photo, or take it off.
        std::vector<TouchActionPtr> Paint(std::vector<TouchActionPtr> const& actions)
        {
            std::vector<TouchActionPtr> paint;
            std::copy_if(actions.begin(), actions.end(), std::back_inserter(paint), [](TouchActionPtr const& a) { return Colors(*a) || a->tool == TouchTool::Eraser; });
            return paint;
        }
        bool Same(TouchActionPtr const& a, TouchActionPtr const& b) { return a == b || a->hash == b->hash; }

        // fn(pixel, how far it is covered) for each pixel that the action covers.
        template <typename F>
        void Covered(TouchDrawn const& drawn, F const& fn)
        {
            size_t const w = drawn.Place().input.w;
            for (TouchDrawn::Block const& b : drawn.Blocks())
            {
                if (!b.color) continue;
                for (int32_t y = 0; y < b.at.h; ++y)
                    for (int32_t x = 0; x < b.at.w; ++x)
                        if (float const c = b.color[(size_t(y) * b.at.w + x) * 3 + 2]; c > 0) fn((size_t(b.at.y) + y) * w + size_t(b.at.x) + x, std::min(c, 1.0f));
            }
        }

        // The action alone, whole, whatever its strength; an Eraser as a Brush.
        TouchDrawn Alone(TouchAction whole, TouchPlace const& place, StopAsked const& stop)
        {
            whole.strength = 100;
            if (whole.tool == TouchTool::Eraser) whole.tool = TouchTool::Brush, whole.a = whole.b = 0;
            TouchLayers layers;
            layers.Set({MakeAction(std::move(whole))}, place, stop);
            return layers.Now();
        }

        // The line that the model is shown for a stroke. false: the stroke itself.
        bool Line(TouchAction& a, TouchPlace const& place)
        {
            if (a.tool != TouchTool::Brush) return false;
            double const pixel = std::sqrt(place.region.w * place.region.h / (double(place.input.w) * place.input.h)); // in pixels of the photo
            int32_t const least = int32_t(std::ceil(kLeastRadius * pixel * 64));
            int32_t const radius = std::clamp(a.radius, least, std::max(least, int32_t(std::floor(kMostRadius * pixel * 64))));
            uint8_t const feather = std::min(a.feather, kMostFeather);
            if (radius == a.radius && feather == a.feather) return false;
            a.radius = radius, a.feather = feather;
            return true;
        }

        void Lay(std::vector<float>& on, TouchDrawn const& drawn)
        {
            Covered(drawn, [&](size_t i, float c) { on[i] = std::max(on[i], c); });
        }
        double Sum(std::vector<float> const& of)
        {
            double sum = 0;
            for (float const v : of) sum += v;
            return sum;
        }
    }

    namespace
    {
        TouchDrawn DrawnOnly(std::vector<TouchActionPtr> const& actions, TouchPlace const& place, StopAsked const& stop)
        {
            TouchLayers layers;
            layers.Set(actions, place, stop);
            return layers.Now();
        }
    }

    TouchDrawn PaintedStrokes::Drawn(StopAsked const& stop) const { return DrawnOnly(Paint(StrokesOnGrey(actions, place.photo, stop)), place, stop); }

    TouchDrawn NewPaint(std::vector<TouchActionPtr> const& had, std::vector<TouchActionPtr> const& now, TouchPlace const& place, StopAsked const& stop)
    {
        // By what was painted: that an earlier stroke goes with a new one, or comes back without it, makes none of the others new.
        auto const all = [](std::vector<TouchActionPtr> const& of) {
            std::vector<TouchActionPtr> paint = Paint(of);
            for (TouchActionPtr& a : paint) a = WholeOnGrey(a);
            return paint;
        };
        std::vector<TouchActionPtr> const a = all(had), b = all(now);
        auto const first = std::mismatch(b.begin(), b.end(), a.begin(), a.end(), Same).first;
        if (first == b.end()) return {};
        std::vector<TouchActionPtr> const lie = Paint(StrokesOnGrey(now, place.photo, stop)); // those of b that stay, in their order
        auto from = lie.end(); // counted from the end: a new one may be the same as an earlier one that is gone
        for (auto i = b.end(); i != first && from != lie.begin();)
            if (Same(*--i, *std::prev(from))) --from;
        return from == lie.end() ? TouchDrawn() : DrawnOnly({from, lie.end()}, place, stop);
    }

    std::vector<float> PaintedColors(std::vector<TouchActionPtr> const& actions, TouchPlace const& place, StopAsked const& stop)
    {
        constexpr float kSeen = 0.5f; // CIELAB: less is no step of the photo's 8 bits
        size_t const w = place.input.w, n = w * place.input.h;
        TouchDrawn const drawn = PaintedStrokes{actions, place}.Drawn(stop);
        std::vector<float> planes;
        bool seen = false;
        for (TouchDrawn::Block const& b : drawn.Blocks())
        {
            if (!b.color) continue;
            if (planes.empty()) planes.assign(2 * n, 0.0f);
            for (int32_t y = 0; y < b.at.h; ++y)
                for (int32_t x = 0; x < b.at.w; ++x)
                {
                    float const* const c = b.color + (size_t(y) * b.at.w + x) * 3;
                    size_t const i = (size_t(b.at.y) + y) * w + size_t(b.at.x) + x;
                    planes[i] = c[0], planes[n + i] = c[1];
                    seen = seen || std::hypot(c[0], c[1]) >= kSeen;
                }
        }
        if (!seen || Stopped(stop)) planes.clear();
        return planes;
    }

    uint64_t WishKey(std::vector<TouchActionPtr> const& actions)
    {
        uint64_t key = 14695981039346656037ull;
        bool any = false;
        for (TouchActionPtr const& a : actions)
        {
            any = any || Colors(*a);
            if (!Colors(*a) && !(any && (a->tool == TouchTool::Eraser || HasColor(a->tool)))) continue;
            for (int i = 0; i < 64; i += 8) key = (key ^ (a->hash >> i & 255)) * 1099511628211ull;
        }
        return any ? std::max<uint64_t>(key, 1) : 0;
    }

    StrokeWishes WishesOf(std::vector<TouchActionPtr> const& actions, TouchPlace const& place, StopAsked const& stop)
    {
        StrokeWishes out;
        out.w = int32_t(place.input.w), out.h = int32_t(place.input.h);
        size_t const n = size_t(out.w) * out.h;
        std::vector<double> whole; // of each wish: as much as was painted, before any Eraser
        if (!n || !(place.region.w > 0) || !(place.region.h > 0)) return out;

        auto const painted = [](StrokeWishes::One& w) -> std::vector<float>& { return w.painted.empty() ? w.shape : w.painted; };
        auto const same = [](StrokeWishes::One const& w, TouchAction const& a) {
            return !w.filled && a.tool == TouchTool::Brush && w.a == a.a / 100.0f && w.b == a.b / 100.0f && w.strength == a.strength / 100.0f;
        };
        auto const touches = [&](StrokeWishes::One& w, TouchDrawn const& drawn) {
            std::vector<float> const& on = painted(w);
            bool any = false;
            Covered(drawn, [&](size_t i, float) { any = any || on[i] > 0; });
            return any;
        };
        auto const erase = [&](size_t k) { out.wishes.erase(out.wishes.begin() + ptrdiff_t(k)), whole.erase(whole.begin() + ptrdiff_t(k)); };
        // Lays an earlier wish of the same color and its strokes to a later one.
        auto const unite = [&](StrokeWishes::One& to, StrokeWishes::One& from) {
            if (to.painted.empty() && !from.painted.empty()) to.painted = to.shape;
            if (!to.kept.empty() || !from.kept.empty())
            {
                // What the Eraser took from either stays away, but not what was painted there after it.
                if (to.kept.empty()) to.kept.assign(n, 1.0f);
                for (size_t i = 0; i < n; ++i)
                    to.kept[i] = std::max({std::min(to.kept[i], from.kept.empty() ? 1.0f : from.kept[i]), painted(to)[i], painted(from)[i]});
            }
            if (!to.painted.empty())
                for (size_t i = 0; i < n; ++i) to.painted[i] = std::max(to.painted[i], painted(from)[i]);
            for (size_t i = 0; i < n; ++i) to.shape[i] = std::max(to.shape[i], from.shape[i]);
        };
        // Whether wish k has nothing in common with those after `from` and before `to`.
        auto const clear = [&](size_t k, size_t from, size_t to) {
            for (size_t m = from + 1; m < to; ++m)
                for (size_t i = 0; i < n; ++i)
                    if (painted(out.wishes[m])[i] > 0 && painted(out.wishes[k])[i] > 0) return false;
            return true;
        };
        // One less: the two with the most similar colors become one, in the color of the larger. Neighbors in the order always can.
        auto const shorten = [&] {
            struct Pair
            {
                float far;
                size_t i, k;
            };
            std::vector<Pair> pairs;
            for (size_t k = 1; k < out.wishes.size(); ++k)
                for (size_t i = 0; i < k; ++i)
                {
                    StrokeWishes::One const &p = out.wishes[i], &q = out.wishes[k];
                    pairs.push_back({std::hypot(p.a - q.a, p.b - q.b) + 50 * std::fabs(p.strength - q.strength) + (p.filled == q.filled ? 0 : 1000.0f), i, k});
                }
            std::sort(pairs.begin(), pairs.end(), [](Pair const& p, Pair const& q) { return p.far != q.far ? p.far < q.far : p.k != q.k ? p.k > q.k : p.i > q.i; });
            for (auto const [far, i, k] : pairs)
            {
                bool const up = clear(i, i, k);
                if (!up && !clear(k, i, k)) continue;
                size_t const to = up ? k : i, from = up ? i : k;
                StrokeWishes::One &t = out.wishes[to], &f = out.wishes[from];
                if (whole[from] > whole[to]) t.a = f.a, t.b = f.b, t.strength = f.strength;
                t.filled = t.filled && f.filled;
                unite(t, f);
                whole[to] += whole[from];
                erase(from);
                return;
            }
        };

        for (TouchActionPtr const& action : actions)
        {
            if (Stopped(stop)) return out;
            TouchAction const& a = *action;
            bool const eraser = a.tool == TouchTool::Eraser || (HasColor(a.tool) && a.strength == 0); // (that covers what is below, with nothing)
            if (!Colors(a) && !(eraser && !out.wishes.empty())) continue;
            TouchDrawn const drawn = Alone(a, place, stop);
            if (Stopped(stop)) return out;
            if (eraser)
            {
                for (StrokeWishes::One& w : out.wishes)
                {
                    if (w.kept.empty()) w.kept.assign(n, 1.0f);
                    Covered(drawn, [&](size_t i, float c) {
                        w.shape[i] *= 1 - c, w.kept[i] *= 1 - c;
                        if (!w.painted.empty()) w.painted[i] *= 1 - c;
                    });
                }
                continue;
            }
            StrokeWishes::One w;
            w.a = a.a / 100.0f, w.b = a.b / 100.0f, w.strength = a.strength / 100.0f;
            w.filled = a.tool == TouchTool::Fill;
            w.shape.resize(n);
            if (TouchAction line = a; Line(line, place))
            {
                w.painted.resize(n);
                Lay(w.painted, drawn);
                Lay(w.shape, Alone(std::move(line), place, stop));
                if (Stopped(stop)) return out;
            }
            else Lay(w.shape, drawn);
            double const sum = Sum(painted(w));
            if (!(sum > 0)) continue; // beside the part of the photo that is upscaled

            // From the last one back: what this stroke touches in the same color becomes one with it, up to a wish of another color that it lies over.
            // With very many of them also what it does not touch.
            size_t into = out.wishes.size();
            for (size_t k = out.wishes.size(); k-- > 0;)
            {
                bool const on = touches(out.wishes[k], drawn), many = out.wishes.size() >= kMostWishes && into == out.wishes.size();
                if (same(out.wishes[k], a) && ((on && out.wishes[k].kept.empty()) || many))
                {
                    if (into == out.wishes.size())
                    {
                        StrokeWishes::One& to = out.wishes[k];
                        double const before = Sum(painted(to));
                        unite(to, w);
                        whole[k] += Sum(painted(to)) - before;
                        into = k;
                        continue;
                    }
                    // Another one, which the stroke joins to it: unless one of another color was laid on it in between.
                    if (!clear(k, k, into)) break;
                    unite(out.wishes[into], out.wishes[k]);
                    whole[into] = Sum(painted(out.wishes[into]));
                    erase(k);
                    --into;
                }
                else if (on) break;
            }
            if (into < out.wishes.size()) continue;
            out.wishes.push_back(std::move(w)), whole.push_back(sum);
            if (out.wishes.size() > kMostEver) shorten();
        }
        for (size_t k = out.wishes.size(); k-- > 0;)
            if (!out.wishes[k].kept.empty() && Sum(painted(out.wishes[k])) < kLeft * whole[k]) erase(k);
        return out;
    }

    TouchDrawn const& StrokeLayers::Colored(Known const& of)
    {
        if (m_of.answer == of.answer && m_colored.Place() == of.strokes.Place() && m_of.strokes.SameLight(of.strokes)) return m_colored;
        m_of = Known(); // (until this has come to its end)
        m_colored = TouchDrawn::Colored(of.strokes, of.answer->width, of.answer->height, of.answer->planes);
        m_of = of;
        return m_colored;
    }

    bool ShowsPlace(AdapterFields const& answer, TouchPlace const& place)
    {
        SourceRect const &a = answer.region, &b = place.region;
        return !(a.w > 0) || (a.x == b.x && a.y == b.y && a.w == b.w && a.h == b.h);
    }

    StrokeLayers::Drawn StrokeLayers::Set(std::vector<TouchActionPtr> const& actions, TouchPlace const& place, bool asked,
                                          std::shared_ptr<AdapterFields const> const& answer, StopAsked const& stop)
    {
        constexpr size_t kMost = 8;
        m_strokes.Set(actions, place, stop);
        if (Stopped(stop)) return {};
        Drawn d;
        d.strokes = d.result = m_strokes.Now();
        if (!asked)
        {
            m_known.clear();
            m_of = Known(), m_colored = TouchDrawn(), m_since = TouchLayers();
            return d;
        }
        std::erase_if(m_known, [&](Known const& k) { return !(k.strokes.Place() == place); });
        if (answer && ShowsPlace(*answer, place))
        {
            Known known{actions, d.strokes, answer};
            std::erase_if(m_known, [&](Known const& k) {
                return k.answer == answer && k.actions.size() == actions.size() && std::equal(k.actions.begin(), k.actions.end(), actions.begin(), Same);
            });
            m_known.push_back(known);
            if (m_known.size() > kMost) m_known.erase(m_known.begin());
            d.result = Colored(known);
            return d;
        }
        Known const* most = nullptr;
        for (Known const& k : m_known)
            if (k.actions.size() <= actions.size() && (!most || k.actions.size() >= most->actions.size()) && std::equal(k.actions.begin(), k.actions.end(), actions.begin(), Same))
                most = &k;
        if (!most) return d;
        m_since.Over(Colored(*most));
        m_since.Set({actions.begin() + ptrdiff_t(most->actions.size()), actions.end()}, place, stop);
        if (Stopped(stop)) return {};
        d.result = m_since.Now();
        return d;
    }
}
