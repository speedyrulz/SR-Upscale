#include "TouchShow.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <new>
#include <tuple>
#include <utility>

namespace srup_app
{
    // A piece of a picture that was made with one state of the layers and the sliders, in pixels of the level that is drawn: x0 <= x < x1, y0 <= y < y1.
    struct TouchShow::Cell
    {
        TouchMade const* made = nullptr;
        double x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        bool Empty() const { return !(x0 < x1) || !(y0 < y1); }
        PixelRect Pixels() const // that it touches
        {
            int32_t const x = static_cast<int32_t>(std::floor(x0)), y = static_cast<int32_t>(std::floor(y0));
            return {x, y, static_cast<int32_t>(std::ceil(x1)) - x, static_cast<int32_t>(std::ceil(y1)) - y};
        }
    };

    namespace
    {
        using Block = TouchDrawn::Block;

        void Join(SourceRect& all, SourceRect const& r)
        {
            if (r.w <= 0 || r.h <= 0) return;
            if (all.w <= 0 || all.h <= 0)
            {
                all = r;
                return;
            }
            double const x = std::min(all.x, r.x), y = std::min(all.y, r.y);
            all = {x, y, std::max(all.x + all.w, r.x + r.w) - x, std::max(all.y + all.h, r.y + r.h) - y};
        }

        // Where a picture changes when these pixels of the layers do: one farther, because a finer one goes over smoothly from pixel to pixel.
        SourceRect Reach(TouchPlace const& at, PixelRect const& r)
        {
            if (r.w <= 0 || r.h <= 0) return {};
            int32_t const x0 = std::max(r.x - 1, 0), x1 = std::min(r.x + r.w + 1, static_cast<int32_t>(at.input.w));
            int32_t const y0 = std::max(r.y - 1, 0), y1 = std::min(r.y + r.h + 1, static_cast<int32_t>(at.input.h));
            return PhotoRect(at, {x0, y0, x1 - x0, y1 - y0});
        }
        SourceRect AreaOf(TouchDrawn const& d)
        {
            SourceRect all;
            for (Block const& b : d.Blocks()) Join(all, Reach(d.Place(), b.at));
            return all;
        }

        // The blocks of two states at the same place that are not the same ones: fn(block of a, block of b), nullptr for one that is not there.
        // The states of one TouchLayers share what has not changed from one to the next; in the others the values may still be equal. fn gives
        // false to stop.
        template <typename F>
        void Apart(TouchDrawn const& a, TouchDrawn const& b, PixelRect const& in, F const& fn)
        {
            std::vector<Block> const x = a.Blocks(in), y = b.Blocks(in); // both from the top down, and from left to right
            auto const before = [](Block const& p, Block const& q) { return p.at.y != q.at.y ? p.at.y < q.at.y : p.at.x < q.at.x; };
            for (size_t i = 0, j = 0; i < x.size() || j < y.size();)
            {
                Block const* p = i < x.size() ? &x[i] : nullptr;
                Block const* q = j < y.size() ? &y[j] : nullptr;
                if (p && q && before(*p, *q)) q = nullptr;
                if (p && q && before(*q, *p)) p = nullptr;
                i += p != nullptr, j += q != nullptr;
                if (p && q && p->color == q->color && p->light == q->light) continue;
                if (!fn(p, q)) return;
            }
        }
        PixelRect All(TouchPlace const& at) { return {0, 0, static_cast<int32_t>(at.input.w), static_cast<int32_t>(at.input.h)}; }

        SourceRect AreaBetween(TouchDrawn const& a, TouchDrawn const& b)
        {
            SourceRect all;
            if (a.Place() == b.Place())
            {
                Apart(a, b, All(a.Place()), [&](Block const* p, Block const* q) {
                    Join(all, Reach(a.Place(), (p ? p : q)->at));
                    return true;
                });
                return all;
            }
            all = AreaOf(a);
            Join(all, AreaOf(b));
            return all;
        }

        // Whether anything may be there at these pixels of a picture.
        bool Touches(TouchDrawn const& d, TouchPlace const& at, PixelRect const& r) { return !d.Blocks(PixelsOf(at, r, d.Place())).empty(); }

        // Whether both have the same blocks at these pixels of a picture. false does not say that anything differs.
        bool SameBlocks(TouchDrawn const& a, TouchDrawn const& b, TouchPlace const& at, PixelRect const& r)
        {
            if (!(a.Place() == b.Place())) return !Touches(a, at, r) && !Touches(b, at, r);
            bool same = true;
            Apart(a, b, PixelsOf(at, r, a.Place()), [&](Block const*, Block const*) { return same = false; });
            return same;
        }

        // Whether a layer (`each` values for a pixel, nullptr: all 0) is another one in `r`, both in pixels of the layers.
        bool Differs(float const* a, float const* b, int32_t each, PixelRect const& block, PixelRect const& r)
        {
            if (a == b) return false;
            int32_t const x0 = std::max(block.x, r.x), x1 = std::min(block.x + block.w, r.x + r.w);
            int32_t const y0 = std::max(block.y, r.y), y1 = std::min(block.y + block.h, r.y + r.h);
            if (x0 >= x1) return false;
            size_t const n = static_cast<size_t>(x1 - x0) * each;
            for (int32_t y = y0; y < y1; ++y)
            {
                size_t const first = (static_cast<size_t>(y - block.y) * block.w + (x0 - block.x)) * each;
                if (a && b && std::memcmp(a + first, b + first, n * sizeof(float)) == 0) continue; // (much faster, and it is nearly always so)
                for (size_t i = first; i < first + n; ++i)
                    if ((a ? a[i] : 0) != (b ? b[i] : 0)) return true;
            }
            return false;
        }
        // The same of all there is at these pixels of a picture. States at two places are taken to differ where one has anything.
        bool Differs(TouchDrawn const& a, TouchDrawn const& b, TouchPlace const& at, PixelRect const& r)
        {
            if (!(a.Place() == b.Place())) return !SameBlocks(a, b, at, r);
            PixelRect const in = PixelsOf(at, r, a.Place());
            bool differs = false;
            Apart(a, b, in, [&](Block const* p, Block const* q) {
                differs = Differs(p ? p->color : nullptr, q ? q->color : nullptr, 3, (p ? p : q)->at, in) ||
                          Differs(p ? p->light : nullptr, q ? q->light : nullptr, 1, (p ? p : q)->at, in);
                return !differs;
            });
            return differs;
        }

        // Of two samples of the same pixels. A layer that is not there is 0 everywhere.
        bool Same(std::vector<float> const& a, std::vector<float> const& b)
        {
            auto const none = [](std::vector<float> const& v) { return std::all_of(v.begin(), v.end(), [](float x) { return x == 0; }); };
            return a.empty() ? none(b) : b.empty() ? none(a) : a == b;
        }

        // Pixels of a level for one of level 0. Each level halves the one before and rounds up (BuildPyramid): the last pixel may have less in it.
        double Halved(uint32_t level0, uint32_t level)
        {
            for (uint64_t by = 1; by < 2 * uint64_t{level0}; by *= 2)
                if ((level0 + by - 1) / by == level) return 1.0 / by;
            return static_cast<double>(level) / level0;
        }
    }

    // `at`: level 0 or a smaller one of "after".
    std::vector<TouchShow::Cell> TouchShow::Cells(TouchPlace const& at, PixelRect const& r) const
    {
        double const x0 = r.x, y0 = r.y, x1 = x0 + r.w, y1 = y0 + r.h;
        std::vector<Cell> cells{{&m_after, x0, y0, x1, y1}};
        if (!m_afterSize.w || !m_afterSize.h) return cells;
        double const sx = Halved(m_afterSize.w, at.input.w), sy = Halved(m_afterSize.h, at.input.h);
        int32_t const w = static_cast<int32_t>(m_afterSize.w), h = static_cast<int32_t>(m_afterSize.h);
        std::vector<Cell> left;
        for (Part const& p : m_parts)
        {
            Cell c{&p.made, std::max(p.at.x * sx, x0), std::max(p.at.y * sy, y0), x1, y1};
            if (p.at.x + p.at.w < w) c.x1 = std::min((p.at.x + p.at.w) * sx, x1); // (at the end of the picture: all of the last pixel)
            if (p.at.y + p.at.h < h) c.y1 = std::min((p.at.y + p.at.h) * sy, y1);
            if (c.Empty()) continue;
            left.clear();
            for (Cell const& o : cells) // what is left of the others: above, below, and beside it
            {
                double const top = std::clamp(c.y0, o.y0, o.y1), bottom = std::clamp(c.y1, o.y0, o.y1);
                for (Cell const& piece : {Cell{o.made, o.x0, o.y0, o.x1, top}, Cell{o.made, o.x0, bottom, o.x1, o.y1},
                                          Cell{o.made, o.x0, top, std::min(c.x0, o.x1), bottom}, Cell{o.made, std::max(c.x1, o.x0), top, o.x1, bottom}})
                    if (!piece.Empty()) left.push_back(piece);
            }
            left.push_back(c);
            cells.swap(left);
        }
        return cells;
    }

    // The layers in `r` of a picture made of such pieces. A pixel with a line between two in it has the mean by area: so it came to be, too, as a
    // pixel of a smaller level.
    void TouchShow::SampleCells(std::vector<Cell> const& cells, TouchPlace const& at, PixelRect const& r, TouchSample& out)
    {
        if (cells.size() == 1)
        {
            SampleTouch(cells[0].made->drawn, at, r, out);
            return;
        }
        size_t const n = static_cast<size_t>(r.w) * r.h;
        out = {r.w, r.h, {}, {}};
        std::vector<float> covered(n); // the share of each pixel that has been counted
        TouchSample s;
        for (Cell const& c : cells)
        {
            PixelRect const q = c.Pixels();
            SampleTouch(c.made->drawn, at, q, s);
            if (!s.color.empty()) out.color.resize(n * 3);
            if (!s.light.empty()) out.light.resize(n);
            for (int32_t y = 0; y < q.h; ++y)
            {
                double const down = std::min(c.y1, q.y + y + 1.0) - std::max(c.y0, static_cast<double>(q.y) + y);
                for (int32_t x = 0; x < q.w; ++x)
                {
                    double const across = std::min(c.x1, q.x + x + 1.0) - std::max(c.x0, static_cast<double>(q.x) + x);
                    size_t const i = static_cast<size_t>(q.y + y - r.y) * r.w + (q.x + x - r.x), j = static_cast<size_t>(y) * q.w + x;
                    float const share = static_cast<float>(across * down), f = share / (covered[i] += share);
                    // (so that equal ones stay as they are, to the last bit)
                    auto const mix = [f](float& to, float v) { to += f * (v - to); };
                    if (!out.color.empty())
                        for (int k = 0; k < 3; ++k) mix(out.color[3 * i + k], s.color.empty() ? 0 : s.color[3 * j + k]);
                    if (!out.light.empty()) mix(out.light[i], s.light.empty() ? 0 : s.light[j]);
                }
            }
        }
    }

    // For a picture with strokes inside its colors: of what was in it nothing, and of what is wanted now only the paint that is new. The light as always.
    void TouchShow::OnlyNew(TouchMade const& made, TouchPlace const& at, PixelRect const& r, TouchSample& was, TouchSample& now, TouchSample& work) const
    {
        if (!made.inside) return;
        was.color.clear(), now.color.clear();
        if (!SampleTouch(NewIn(m_new, made.inside), at, r, work) || work.color.empty()) return;
        now.w = r.w, now.h = r.h;
        now.color.swap(work.color);
    }

    // (A tile of the next coloring: what lay on the tile before it goes on lying there until its own is told, or new paint would blink.)
    TouchDrawn const& TouchShow::NewIn(std::vector<New> const& told, TouchPaint const& had)
    {
        static TouchDrawn const none;
        auto const it = std::find_if(told.begin(), told.end(), [&](New const& n) { return n.had == had; });
        return it != told.end() ? it->drawn : told.empty() ? none : told.back().drawn;
    }

    std::vector<TouchPaint> TouchShow::Inside() const
    {
        std::vector<TouchPaint> all;
        auto const add = [&](TouchMade const& made) {
            if (made.inside && std::find(all.begin(), all.end(), made.inside) == all.end()) all.push_back(made.inside);
        };
        add(m_standIn), add(m_after);
        for (Part const& p : m_parts) add(p.made);
        return all;
    }

    void TouchShow::Clear()
    {
        TouchShow next;
        next.m_original = m_original;
        next.m_move = m_move;
        next.m_strokes = next.m_gaveUp = m_strokes; // (an answer about the photo before must not take a stroke of this one for its own)
        *this = std::move(next);
    }

    TouchShow::Changed TouchShow::Place(SourceRect const& shown, PixelSize photo)
    {
        if (shown.x == m_shown.x && shown.y == m_shown.y && shown.w == m_shown.w && shown.h == m_shown.h && photo == m_photo) return {};
        m_shown = shown, m_photo = photo;
        if (m_sliders || m_standIn.sliders || m_after.sliders) return shown;
        for (TouchDrawn const* d : {&m_now, &m_hints, &m_stroke, &m_standIn.drawn, &m_after.drawn})
            if (!d->Blocks().empty()) return shown;
        for (Finished const& f : m_finished)
            if (!f.drawn.Blocks().empty()) return shown;
        for (Part const& p : m_parts)
            if (p.made.sliders || !p.made.drawn.Blocks().empty()) return shown;
        return {};
    }

    TouchShow::Changed TouchShow::Original(bool shown)
    {
        if (std::exchange(m_original, shown) == shown) return {};
        return m_sliders ? Everywhere() : AreaOf(m_hints);
    }

    TouchShow::Changed TouchShow::Sliders(SliderPositionPtr now)
    {
        bool const same = SamePosition(m_sliders, now);
        m_sliders = std::move(now);
        return same ? Changed{} : Everywhere();
    }

    TouchShow::Changed TouchShow::Now(TouchDrawn drawn, TouchDrawn hints, uint64_t strokes, std::vector<New> paint)
    {
        Changed changed = AreaBetween(m_now, drawn);
        for (New const& n : paint) Join(changed, AreaBetween(NewIn(m_new, n.had), n.drawn));
        for (New const& n : m_new) Join(changed, AreaBetween(n.drawn, NewIn(paint, n.had)));
        Join(changed, AreaBetween(NewIn(m_new, nullptr), NewIn(paint, nullptr))); // of those that are not told of yet
        if (!m_original) Join(changed, AreaBetween(m_hints, hints));
        auto const has = [&](Finished const& f) { return f.number <= strokes; };
        for (Finished const& f : m_finished)
            if (has(f)) Join(changed, AreaOf(f.drawn));
        std::erase_if(m_finished, has);
        m_now = std::move(drawn), m_hints = std::move(hints), m_new = std::move(paint);
        return changed;
    }

    TouchShow::Changed TouchShow::Stroke(TouchDrawn drawn, TouchTool tool, PixelRect const& changed, float strength)
    {
        // At another place (the view has moved) all of it is another, and what was drawn at the old one goes.
        bool const part = changed.w > 0 && changed.h > 0 && (m_stroke.Place() == drawn.Place() || m_stroke.Blocks().empty());
        Changed all = part ? Reach(drawn.Place(), changed) : AreaOf(m_stroke);
        if (!part) Join(all, AreaOf(drawn));
        m_stroke = std::move(drawn);
        m_tool = tool;
        m_strength = strength;
        m_drawing = true;
        return all;
    }

    uint64_t TouchShow::StrokeEnds()
    {
        if (!m_drawing) return m_strokes;
        TouchDrawn none;
        m_finished.push_back({m_stroke, m_tool, m_strength, m_strokes + 1}); // (nothing below fails)
        m_stroke = std::move(none);
        m_drawing = false;
        return ++m_strokes;
    }

    TouchShow::Changed TouchShow::StrokeDropped()
    {
        Changed const changed = AreaOf(m_stroke);
        m_stroke = TouchDrawn();
        m_drawing = false;
        return changed;
    }

    void TouchShow::AfterIs(TouchMade made, PixelSize level0)
    {
        m_after = std::move(made);
        m_afterSize = level0;
        m_parts.clear();
    }

    void TouchShow::AfterGot(std::vector<PixelRect> const& parts, TouchMade const& made)
    {
        m_parts.reserve(m_parts.size() + parts.size()); // (nothing below fails)
        for (PixelRect const& p : parts)
        {
            if (p.w <= 0 || p.h <= 0) continue;
            std::erase_if(m_parts, [&](Part const& o) { // those that lie in it
                return o.at.x >= p.x && o.at.y >= p.y && o.at.x + o.at.w <= p.x + p.w && o.at.y + o.at.h <= p.y + p.h;
            });
            m_parts.push_back({p, made});
        }
    }

    TouchShow::Changed TouchShow::AfterStays(TouchMade made, std::vector<PixelRect> const& but)
    {
        Changed changed;
        if (!m_afterSize.w || !m_afterSize.h) return changed;
        TouchPlace const at{m_shown, m_photo, m_afterSize};
        for (Cell const& c : Cells(at, All(at)))
        {
            TouchMade const& was = *c.made;
            SourceRect const all = PhotoRect(at, c.Pixels());
            SourceRect other;
            if (!SamePosition(was.sliders, made.sliders) || was.laid != made.laid) other = all;
            else other = AreaBetween(was.drawn, made.drawn);
            Join(other, AreaBetween(NewIn(m_new, was.inside), NewIn(m_new, made.inside)));
            if (!was.inside != !made.inside) // what lay on it lies in it now, or the other way round (OnlyNew)
            {
                for (TouchMade const* m : {&was, &std::as_const(made)}) Join(other, AreaOf(m->inside ? NewIn(m_new, m->inside) : m->drawn));
                Join(other, AreaOf(m_now));
            }
            double const x0 = std::max(all.x, other.x), x1 = std::min(all.x + all.w, other.x + other.w);
            double const y0 = std::max(all.y, other.y), y1 = std::min(all.y + all.h, other.y + other.h);
            if (x0 < x1 && y0 < y1) Join(changed, {x0, y0, x1 - x0, y1 - y0});
        }
        std::vector<Part> kept;
        for (PixelRect const& r : but)
            if (r.w > 0 && r.h > 0)
                for (Cell const& c : Cells(at, r)) kept.push_back({c.Pixels(), *c.made});
        m_after = std::move(made); // (nothing fails from here on)
        m_parts = std::move(kept);
        return changed;
    }

    void TouchShow::StandInIs(TouchMade made) { m_standIn = std::move(made); }

    bool TouchShow::Nothing() const
    {
        auto const bare = [](TouchMade const& m) { return !m.sliders && m.drawn.Blocks().empty(); };
        return !m_drawing && m_finished.empty() && !m_sliders && m_now.Blocks().empty() && m_hints.Blocks().empty() && bare(m_standIn) && bare(m_after) && bare(m_under) &&
               std::all_of(m_parts.begin(), m_parts.end(), [&](Part const& p) { return bare(p.made); });
    }

    bool TouchShow::AfterDiffers() const
    {
        if (!m_afterSize.w || !m_afterSize.h) return false;
        if (!m_stroke.Blocks().empty()) return true;
        if (std::any_of(m_finished.begin(), m_finished.end(), [](Finished const& f) { return !f.drawn.Blocks().empty(); })) return true;
        TouchPlace const at{m_shown, m_photo, m_afterSize};
        std::vector<Cell> const cells = Cells(at, All(at));
        return std::any_of(cells.begin(), cells.end(), [&](Cell const& c) {
            return !SamePosition(c.made->sliders, m_sliders) || Differs(c.made->drawn, m_now, at, c.Pixels());
        });
    }

    // What there is at some pixels of a picture.
    struct TouchShow::Here
    {
        TouchDrawn const* below = nullptr; // the exact layers that it is to show
        SliderPositionPtr sliders;         // and the sliders
        std::vector<Cell> cells;           // and what it was made with
        bool same = false;                 // the layers below and in the cells
        bool moved = false;                // the sliders of some cell are others
        std::vector<std::tuple<TouchDrawn const*, TouchTool, float>> strokes; // on top, the oldest first, each with its strength

        bool Nothing() const { return same && !moved && strokes.empty(); }
    };

    TouchShow::Here TouchShow::At(ViewLayer layer, TouchPlace const& at, PixelRect const& r) const
    {
        static TouchMade const none;
        bool const plain = layer == ViewLayer::Before && m_original;
        Here h;
        h.below = layer != ViewLayer::Before ? &m_now : plain ? &none.drawn : &m_hints;
        if (!plain) h.sliders = m_sliders;
        if (layer == ViewLayer::After) h.cells = Cells(at, r);
        else h.cells.resize(1), h.cells[0].made = layer == ViewLayer::StandIn ? &m_standIn : &none;
        h.same = std::all_of(h.cells.begin(), h.cells.end(), [&](Cell const& c) {
            return SameBlocks(c.made->drawn, *h.below, at, h.cells.size() == 1 ? r : c.Pixels());
        });
        h.moved = m_move && std::any_of(h.cells.begin(), h.cells.end(), [&](Cell const& c) { return !SamePosition(c.made->sliders, h.sliders); });
        for (Finished const& f : m_finished)
            if (Touches(f.drawn, at, r)) h.strokes.emplace_back(&f.drawn, f.tool, f.strength);
        if (Touches(m_stroke, at, r)) h.strokes.emplace_back(&m_stroke, m_tool, m_strength);
        return h;
    }

    // Kept from one band to the next, and for the next picture: while a slider moves, getting this memory anew would take longer than the arithmetic.
    struct TouchShow::Work
    {
        TouchSample was, now, stroke;
        std::vector<uint8_t> photo;
        std::vector<float> rgb, piece, plain, below, covered;
        bool quick = false; // Paint
    };
    class TouchShow::Bench
    {
    public:
        Bench()
        {
            std::lock_guard guard(Lock());
            if (Free().empty()) return;
            m_work = std::move(Free().back());
            Free().pop_back();
        }
        ~Bench()
        {
            if (!m_work) return;
            std::lock_guard guard(Lock());
            if (Free().size() < kMost) Free().push_back(std::move(m_work)); // (there is room for so many)
        }
        Bench(Bench const&) = delete;
        Bench& operator=(Bench const&) = delete;
        Work& Get()
        {
            if (!m_work) m_work = std::make_unique<Work>();
            return *m_work;
        }

    private:
        static constexpr size_t kMost = 16; // threads
        using All = std::vector<std::unique_ptr<Work>>;
        static std::mutex& Lock()
        {
            static std::mutex m;
            return m;
        }
        static All& Free()
        {
            static All all = [] {
                All a;
                a.reserve(kMost);
                return a;
            }();
            return all;
        }
        std::unique_ptr<Work> m_work;
    };

    void TouchShow::Move(SliderPositionPtr const& was, SliderPositionPtr const& now, bool laid, TouchPlace const& at, PixelRect const& r, float* rgb,
                         float const* plain, bool quick) const
    {
        if (SamePosition(was, now) || (was && !was->ready) || (now && !now->ready)) return;
        SourceRect const on = OnShown(at, r);
        auto const by = [quick](SliderPositionPtr const& p) { return !p ? nullptr : quick && p->Waits() ? p->quick->ready.get() : p->ready.get(); };
        srup_touch_position const *const from = by(was), *const to = by(now);
        if (!m_move(from, to, laid, on, rgb, r.w, r.h, plain)) throw std::bad_alloc();
        if (was && was->quick && from == was->ready.get()) *was->exact = true;
        if (now && now->quick && to == now->ready.get()) *now->exact = true;
    }

    SourceRect TouchShow::OnShown(TouchPlace const& at, PixelRect const& r) const
    {
        SourceRect const p = PhotoRect(at, r);
        return {(p.x - m_shown.x) / m_shown.w, (p.y - m_shown.y) / m_shown.h, p.w / m_shown.w, p.h / m_shown.h};
    }

    CardMove TouchShow::ForCard(ViewLayer layer, TouchPlace const& at, PixelRect const& r) const
    {
        if (r.w <= 0 || r.h <= 0) return {};
        if (layer == ViewLayer::Before && m_original) return {false, nullptr, nullptr, false, true};
        try
        {
            Here const here = At(layer, at, r);
            if (!m_move || !here.strokes.empty() || Touches(*here.below, at, r)) return {};
            TouchMade const& made = *here.cells[0].made;
            for (Cell const& c : here.cells)
                if (!SamePosition(c.made->sliders, made.sliders) || c.made->laid != made.laid || Touches(c.made->drawn, at, r)) return {};
            auto const ready = [](SliderPositionPtr const& p) { return !p || p->ready; };
            if (!ready(made.sliders) || !ready(here.sliders)) return {};
            return {here.moved, made.sliders, here.sliders, made.laid, false, true};
        }
        catch (std::bad_alloc const&)
        {
            return {};
        }
    }

    std::vector<CardPart> TouchShow::CardParts(ViewLayer layer, TouchPlace const& at, PixelRect const& r) const
    {
        if (r.w <= 0 || r.h <= 0 || (layer == ViewLayer::Before && m_original)) return {};
        try
        {
            Here const here = At(layer, at, r);
            if (!m_move) return {};
            std::vector<CardPart> parts;
            std::vector<SliderPosition const*> positions; // the card has room for a few
            for (Cell const& c : here.cells)
            {
                TouchMade const& made = *c.made;
                if ((made.sliders && !made.sliders->ready) || (here.sliders && !here.sliders->ready)) return {};
                PixelRect const all = here.cells.size() == 1 ? r : c.Pixels();
                auto const drawn = [&](PixelRect const& q) {
                    return Touches(*here.below, at, q) || Touches(made.drawn, at, q) || std::any_of(here.strokes.begin(), here.strokes.end(), [&](auto const& s) { return Touches(*std::get<0>(s), at, q); });
                };
                CardMove const move{here.moved, made.sliders, here.sliders, made.laid};
                if (!drawn(all)) parts.push_back({all, move});
                else
                {
                    // In squares, those side by side as one: strokes seldom lie on much of a tile.
                    constexpr int32_t kSquare = 64;
                    for (int32_t y = 0; y < all.h; y += kSquare)
                        for (int32_t x = 0, from = 0; x < all.w; x += kSquare)
                        {
                            auto const square = [&](int32_t s) { return PixelRect{all.x + s, all.y + y, std::min(kSquare, all.w - s), std::min(kSquare, all.h - y)}; };
                            bool const strokes = drawn(square(x));
                            if (x + kSquare < all.w && drawn(square(x + kSquare)) == strokes) continue;
                            PixelRect const run{all.x + from, all.y + y, std::min(x + kSquare, all.w) - from, std::min(kSquare, all.h - y)};
                            parts.push_back({run, move, strokes});
                            from = x + kSquare;
                        }
                }
                if (std::find(positions.begin(), positions.end(), made.sliders.get()) == positions.end()) positions.push_back(made.sliders.get());
            }
            if (positions.size() > 4) return {};
            // (Those of one position after each other.)
            std::stable_sort(parts.begin(), parts.end(), [](CardPart const& a, CardPart const& b) { return std::less<>()(a.move.was.get(), b.move.was.get()); });
            return parts;
        }
        catch (std::bad_alloc const&)
        {
            return {};
        }
    }

    bool TouchShow::Plain(TouchPlace const& at, PixelRect const& r, UnderAt const& under, std::vector<float>& rgb) const
    {
        try
        {
            Bench bench;
            bench.Get().quick = false;
            return Below(at, r, under, nullptr, bench.Get(), rgb);
        }
        catch (...)
        {
            return false;
        }
    }

    // The photo without strokes at these pixels, in linear light, as it is `with` a position. false: there is none.
    bool TouchShow::Below(TouchPlace const& at, PixelRect const& r, UnderAt const& under, SliderPositionPtr const& with, Work& work,
                          std::vector<float>& out) const
    {
        size_t const row = static_cast<size_t>(r.w) * 4;
        if (!under || !under(at, r, work.photo) || work.photo.size() < row * r.h) return false;
        out.resize(static_cast<size_t>(r.w) * r.h * 3);
        ToLinear({work.photo.data(), row}, r.w, r.h, out.data());
        Move(m_under.sliders, with, m_under.laid, at, r, out.data(), nullptr, work.quick);
        return true;
    }

    // Some rows where the sliders of some piece, or of the photo below, are others: the strokes in it are taken away, then the sliders are moved, then the
    // strokes that there are now are laid on.
    void TouchShow::PaintMoved(Here const& here, TouchPlace const& at, PixelRect const& r, Pixels from, uint8_t* to, size_t stride, UnderAt const& under,
                               Work& w) const
    {
        size_t const n = static_cast<size_t>(r.w) * r.h;
        bool const one = here.cells.size() == 1;
        w.rgb.resize(n * 3);
        if (!one) w.covered.assign(n, 0.0f);
        for (Cell const& c : here.cells)
        {
            PixelRect const q = one ? r : c.Pixels();
            size_t const m = static_cast<size_t>(q.w) * q.h;
            std::vector<float>& rgb = one ? w.rgb : w.piece;
            rgb.resize(m * 3);
            Pixels const own{from.px + static_cast<size_t>(q.y - r.y) * from.stride + static_cast<size_t>(q.x - r.x) * 4, from.stride};
            ToLinear(own, q.w, q.h, rgb.data());

            SampleTouch(*here.below, at, q, w.now);
            SampleTouch(c.made->drawn, at, q, w.was);
            OnlyNew(*c.made, at, q, w.was, w.now, w.stroke);
            for (auto const& [drawn, tool, strength] : here.strokes)
                if (SampleTouch(*drawn, at, q, w.stroke)) LayStroke(w.now, w.stroke, tool, strength);
            SliderPositionPtr const& was = c.made->sliders;
            if (SamePosition(was, here.sliders))
            {
                if (!Same(w.was.color, w.now.color) || !Same(w.was.light, w.now.light))
                {
                    bool const has = NeedsUnder(w.was, w.now) && Below(at, q, under, was, w, w.below);
                    MixTouch(rgb.data(), q.w, q.h, w.was, w.now, has ? w.below.data() : nullptr);
                }
            }
            else
            {
                static TouchSample const none;
                bool const plain = was && Below(at, q, under, nullptr, w, w.plain); // (from no position there is nothing to ask it)
                if (!w.was.Empty())
                {
                    bool has = NeedsUnder(w.was, none);
                    if (has && was)
                    {
                        has = plain;
                        if (has) w.below = w.plain, Move(nullptr, was, m_under.laid, at, q, w.below.data(), nullptr, w.quick);
                    }
                    else if (has) has = Below(at, q, under, nullptr, w, w.below);
                    MixTouch(rgb.data(), q.w, q.h, w.was, none, has ? w.below.data() : nullptr);
                }
                Move(was, here.sliders, c.made->laid, at, q, rgb.data(), plain ? w.plain.data() : nullptr, w.quick);
                if (!w.now.Empty()) MixTouch(rgb.data(), q.w, q.h, none, w.now, nullptr);
            }
            if (one) break;
            for (int32_t y = 0; y < q.h; ++y) // a pixel with a line between two pieces in it: as in SampleCells
            {
                double const down = std::min(c.y1, q.y + y + 1.0) - std::max(c.y0, static_cast<double>(q.y) + y);
                for (int32_t x = 0; x < q.w; ++x)
                {
                    double const across = std::min(c.x1, q.x + x + 1.0) - std::max(c.x0, static_cast<double>(q.x) + x);
                    size_t const i = static_cast<size_t>(q.y + y - r.y) * r.w + (q.x + x - r.x), j = static_cast<size_t>(y) * q.w + x;
                    float const share = static_cast<float>(across * down), f = share / (w.covered[i] += share);
                    for (int k = 0; k < 3; ++k)
                        if (f == 1) w.rgb[3 * i + k] = rgb[3 * j + k];
                        else w.rgb[3 * i + k] += f * (rgb[3 * j + k] - w.rgb[3 * i + k]);
                }
            }
        }
        FromLinear(w.rgb.data(), from, r.w, r.h, to, stride);
    }

    bool TouchShow::Paint(ViewLayer layer, TouchPlace const& at, PixelRect const& r, Pixels from, uint8_t* to, size_t stride, UnderAt const& under, bool quick) const
    {
        if (r.w <= 0 || r.h <= 0 || !from.px || !to) return false;
        try
        {
            if (At(layer, at, r).Nothing()) return false; // (as nearly always, and at once)

            // Some rows at a time, or the memory for the samples of a tile would take longer than the arithmetic.
            constexpr int32_t kBand = 32;
            size_t const row = static_cast<size_t>(r.w) * 4;
            Bench bench;
            Work& work = bench.Get();
            work.quick = quick;
            TouchSample &was = work.was, &now = work.now;
            int32_t done = 0; // rows; none before the first one with something to do
            auto const leave = [&](int32_t end) { // as they are
                for (; done < end; ++done) std::memcpy(to + static_cast<size_t>(done) * stride, from.px + static_cast<size_t>(done) * from.stride, row);
            };
            for (int32_t y = 0; y < r.h; y += kBand)
            {
                PixelRect const band{r.x, r.y + y, r.w, std::min(kBand, r.h - y)};
                Here const here = At(layer, at, band);
                if (here.Nothing()) continue;
                Pixels const own{from.px + static_cast<size_t>(y) * from.stride, from.stride};
                uint8_t* const out = to + static_cast<size_t>(y) * stride;
                bool const inside = std::any_of(here.cells.begin(), here.cells.end(), [](Cell const& c) { return c.made->inside != nullptr; });
                if (here.moved || (inside && here.cells.size() > 1)) // (each piece by itself)
                {
                    leave(y);
                    PaintMoved(here, at, band, own, out, stride, under, work);
                    done = y + band.h;
                    continue;
                }
                SampleTouch(*here.below, at, band, now);
                if (here.same) was = now;
                else SampleCells(here.cells, at, band, was);
                if (inside) OnlyNew(*here.cells[0].made, at, band, was, now, work.stroke);
                for (auto const& [drawn, tool, strength] : here.strokes)
                    if (SampleTouch(*drawn, at, band, work.stroke)) LayStroke(now, work.stroke, tool, strength);
                if (Same(was.color, now.color) && Same(was.light, now.light)) continue;

                leave(y);
                bool const needs = under && NeedsUnder(was, now);
                if (needs && m_move && !SamePosition(m_under.sliders, here.sliders)) PaintMoved(here, at, band, own, out, stride, under, work); // (`under` is)
                else
                {
                    bool const has = needs && under(at, band, work.photo) && work.photo.size() >= row * band.h;
                    MixTouch(own, out, stride, band.w, band.h, was, now, has ? Pixels{work.photo.data(), row} : Pixels{});
                }
                done = y + band.h;
            }
            if (!done) return false;
            leave(r.h);
            return true;
        }
        catch (...) // no memory: the picture is without the strokes then
        {
            return false;
        }
    }
}
