#include "StrokesOnGrey.h"

#include "ForEach.h"

#include <algorithm>
#include <cmath>
#include <list>
#include <memory>
#include <mutex>

namespace srup_app
{
    namespace
    {
        constexpr double kSide = 2048;               // the longer side of the photo here: the thinnest line is still some pixels wide
        constexpr size_t kMostBytes = 48u << 20;     // of what is kept
        constexpr size_t kMostLists = 8;
        constexpr int32_t kCell = 32; // the side of a cell; the blocks of the layers are whole ones
        static_assert(kTouchBlock % kCell == 0);

        // How far an action covers each pixel, in 1/255, in cells where it covers anything.
        struct Cover
        {
            struct Cell
            {
                int32_t x = 0, y = 0;    // counted in cells
                size_t n = 0;            // of pixels: fewer at the edges of the photo
                std::vector<uint8_t> px; // empty: 255 everywhere
                float At(size_t i) const { return px.empty() ? 1.0f : px[i] / 255.0f; }
            };
            // What its shape comes from: not the color, for that changes with each move while one is chosen.
            std::shared_ptr<std::vector<TouchPoint> const> points;
            std::shared_ptr<FillMap const> map;
            int32_t radius = 0;
            uint8_t feather = 0;
            PixelSize photo;
            std::vector<Cell> cells; // by y, then x

            bool Of(TouchAction const& a, PixelSize size) const
            {
                return map == a.map && radius == a.radius && feather == a.feather && photo == size && (map || points == a.points);
            }
            Cell const* Find(int32_t x, int32_t y) const
            {
                auto const at = std::lower_bound(cells.begin(), cells.end(), std::pair(y, x), [](Cell const& c, std::pair<int32_t, int32_t> const& p) { return std::pair(c.y, c.x) < p; });
                return at != cells.end() && at->x == x && at->y == y ? &*at : nullptr;
            }
            size_t Bytes() const
            {
                size_t sum = sizeof(*this);
                for (Cell const& c : cells) sum += sizeof(c) + c.px.capacity();
                return sum;
            }
        };
        using CoverPtr = std::shared_ptr<Cover const>;

        TouchPlace PlaceFor(PixelSize photo)
        {
            double const by = std::min(1.0, kSide / std::max(photo.w, photo.h));
            auto const side = [&](uint32_t v) { return std::max(1u, uint32_t(std::lround(v * by))); };
            return {{0, 0, double(photo.w), double(photo.h)}, photo, {side(photo.w), side(photo.h)}};
        }

        CoverPtr Measure(TouchAction const& a, PixelSize photo, StopAsked const& stop)
        {
            auto cover = std::make_shared<Cover>();
            cover->points = a.points, cover->map = a.map, cover->radius = a.radius, cover->feather = a.feather, cover->photo = photo;
            TouchAction whole = a;
            whole.strength = 100, whole.a = whole.b = 0;
            if (whole.tool == TouchTool::Eraser) whole.tool = TouchTool::Brush;
            TouchLayers layers;
            layers.Set({MakeAction(std::move(whole))}, PlaceFor(photo), stop);
            if (Stopped(stop)) return nullptr;
            for (TouchLayers::Block const& b : layers.Blocks())
            {
                if (!b.color) continue;
                for (int32_t y0 = 0; y0 < b.at.h; y0 += kCell)
                    for (int32_t x0 = 0; x0 < b.at.w; x0 += kCell)
                    {
                        int32_t const w = std::min(kCell, b.at.w - x0), h = std::min(kCell, b.at.h - y0);
                        Cover::Cell to{(b.at.x + x0) / kCell, (b.at.y + y0) / kCell, size_t(w) * h, std::vector<uint8_t>(size_t(w) * h)};
                        uint8_t least = 255, most = 0;
                        for (int32_t y = 0; y < h; ++y)
                            for (int32_t x = 0; x < w; ++x)
                            {
                                float const c = b.color[3 * (size_t(y0 + y) * b.at.w + x0 + x) + 2];
                                uint8_t const v = to.px[size_t(y) * w + x] = uint8_t(std::lround(255 * std::clamp(c, 0.0f, 1.0f)));
                                least = std::min(least, v), most = std::max(most, v);
                            }
                        if (!most) continue;
                        if (least == 255) std::vector<uint8_t>().swap(to.px);
                        cover->cells.push_back(std::move(to));
                    }
            }
            std::sort(cover->cells.begin(), cover->cells.end(), [](Cover::Cell const& p, Cover::Cell const& q) { return std::pair(p.y, p.x) < std::pair(q.y, q.x); });
            return cover;
        }

        // What was measured, the last used first; and the lists that were asked for.
        class Kept
        {
        public:
            struct List
            {
                PixelSize photo;
                std::vector<TouchActionPtr> asked, given;
            };

            CoverPtr Of(TouchAction const& a, PixelSize photo, StopAsked const& stop)
            {
                {
                    std::lock_guard<std::mutex> guard(m_lock);
                    for (auto i = m_covers.begin(); i != m_covers.end(); ++i)
                        if ((*i)->Of(a, photo))
                        {
                            m_covers.splice(m_covers.begin(), m_covers, i);
                            return m_covers.front();
                        }
                }
                CoverPtr const made = Measure(a, photo, stop); // (two threads may both do it: the same comes out)
                if (!made) return nullptr;
                std::lock_guard<std::mutex> guard(m_lock);
                m_covers.push_front(made);
                m_bytes += made->Bytes();
                // Not those that are in use: of very many strokes the one needed next would always be the one that has just gone.
                for (auto i = m_covers.end(); m_bytes > kMostBytes && i != m_covers.begin();)
                    if (--i; i->use_count() == 1) m_bytes -= (*i)->Bytes(), i = m_covers.erase(i);
                return made;
            }
            bool Find(std::vector<TouchActionPtr> const& actions, PixelSize photo, std::vector<TouchActionPtr>& out)
            {
                std::lock_guard<std::mutex> guard(m_lock);
                for (List const& l : m_lists)
                    if (l.photo == photo && l.asked == actions)
                    {
                        out = l.given;
                        return true;
                    }
                return false;
            }
            void Add(List list)
            {
                std::lock_guard<std::mutex> guard(m_lock);
                m_lists.push_front(std::move(list));
                if (m_lists.size() > kMostLists) m_lists.pop_back();
            }

        private:
            std::mutex m_lock;
            std::list<CoverPtr> m_covers;
            std::list<List> m_lists;
            size_t m_bytes = 0;
        };

        // Whether later colors cover more than half of what the Eraser has left of actions[k]. A later one counts also when it is itself gone.
        bool Goes(std::vector<TouchActionPtr> const& actions, std::vector<CoverPtr> const& covers, size_t k)
        {
            TouchAction const& mine = *actions[k];
            double covered = 0, left = 0;
            std::vector<float> stays, open; // of the action, by the Eraser; of the photo, by later colors
            for (Cover::Cell const& c : covers[k]->cells)
            {
                stays.assign(c.n, 1.0f), open.assign(c.n, 1.0f);
                for (size_t j = k + 1; j < actions.size(); ++j)
                {
                    if (!covers[j]) continue;
                    bool const eraser = actions[j]->tool == TouchTool::Eraser;
                    if (!eraser && actions[j]->a == mine.a && actions[j]->b == mine.b && actions[j]->light == mine.light) continue;
                    Cover::Cell const* const over = covers[j]->Find(c.x, c.y);
                    if (!over) continue;
                    std::vector<float>& of = eraser ? stays : open;
                    for (size_t i = 0; i < c.n; ++i) of[i] *= 1 - over->At(i);
                }
                for (size_t i = 0; i < c.n; ++i)
                {
                    double const there = double(c.At(i)) * stays[i];
                    covered += there * (1 - open[i]), left += there * open[i];
                }
            }
            return covered > left;
        }
    }

    TouchActionPtr WholeOnGrey(TouchActionPtr const& a)
    {
        if (!HasColor(a->tool) || a->strength == 100) return a;
        TouchAction whole = *a;
        whole.strength = 100;
        return MakeAction(std::move(whole));
    }

    std::vector<TouchActionPtr> StrokesOnGrey(std::vector<TouchActionPtr> const& actions, PixelSize photo, StopAsked const& stop)
    {
        static Kept kept;
        auto const lies = [](TouchActionPtr const& a) { return HasColor(a->tool) && a->strength > 0; }; // (at 0 nothing was asked for)
        auto const first = std::find_if(actions.begin(), actions.end(), lies);
        if (first == actions.end() || !photo.w || !photo.h) return actions;
        std::vector<TouchActionPtr> out;
        if (kept.Find(actions, photo, out)) return out;

        std::vector<uint8_t> goes(actions.size());
        if (std::any_of(first, actions.end(), [&](TouchActionPtr const& a) { return lies(a) && (a->a != (*first)->a || a->b != (*first)->b || a->light != (*first)->light); }))
        {
            std::vector<CoverPtr> covers(actions.size());
            for (size_t k = 0; k < actions.size(); ++k) // (each is drawn by several threads)
                if (lies(actions[k]) || actions[k]->tool == TouchTool::Eraser)
                    if (covers[k] = kept.Of(*actions[k], photo, stop); !covers[k]) return actions;
            ForEach<char>(actions.size(), [&](size_t k, char&) { goes[k] = lies(actions[k]) && Goes(actions, covers, k); }, stop);
            if (Stopped(stop)) return actions;
        }
        for (size_t k = 0; k < actions.size(); ++k)
        {
            if (goes[k] || (HasColor(actions[k]->tool) && !lies(actions[k]))) continue;
            out.push_back(WholeOnGrey(actions[k]));
        }
        kept.Add({photo, actions, out});
        return out;
    }
}
