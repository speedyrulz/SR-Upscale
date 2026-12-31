#include "FaceRules.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <unordered_map>

#include "Redraw.h" // FineDetail

namespace srup_app
{
    namespace
    {
        // Boxes by size and by place. Two that have a good part in common are about as large and lie close: only those are held against one another.
        class Places
        {
        public:
            explicit Places(float overlap) : m_overlap(std::max(overlap, 0.01f)), m_sizes(static_cast<int>(std::ceil(-std::log2(m_overlap)))) {}
            static bool Usable(FaceBox const& b)
            {
                return b.x1 > b.x0 && b.y1 > b.y0 && std::isfinite(b.x0) && std::isfinite(b.y0) && std::isfinite(b.x1) && std::isfinite(b.y1) &&
                       std::max(b.x1 - b.x0, b.y1 - b.y0) < 0x1p30f; // (larger ones would lie in cells without number)
            }
            bool Has(FaceBox const& b) const
            {
                float const w = b.x1 - b.x0, h = b.y1 - b.y0, side = std::max(w, h);
                double const cx = b.x0 + w / 2, cy = b.y0 + h / 2;
                int const size = Size(side);
                for (int s = size - m_sizes; s <= size + m_sizes; ++s)
                {
                    double const cell = std::ldexp(1.0, s + 1), reach = (side + cell) / 2; // no box of that size touches this one from farther away
                    for (int64_t y = Cell(cy - reach, cell), y1 = Cell(cy + reach, cell); y <= y1; ++y)
                        for (int64_t x = Cell(cx - reach, cell), x1 = Cell(cx + reach, cell); x <= x1; ++x)
                        {
                            auto const it = m_cells.find(Key(s, x, y));
                            if (it == m_cells.end()) continue;
                            for (FaceBox const& k : it->second)
                            {
                                float const iw = std::min(b.x1, k.x1) - std::max(b.x0, k.x0), ih = std::min(b.y1, k.y1) - std::max(b.y0, k.y0);
                                if (iw <= 0 || ih <= 0) continue;
                                float const both = iw * ih;
                                if (both > m_overlap * (w * h + (k.x1 - k.x0) * (k.y1 - k.y0) - both)) return true;
                            }
                        }
                }
                return false;
            }
            void Put(FaceBox const& b)
            {
                int const size = Size(std::max(b.x1 - b.x0, b.y1 - b.y0));
                double const cell = std::ldexp(1.0, size + 1);
                m_cells[Key(size, Cell((b.x0 + b.x1) / 2.0, cell), Cell((b.y0 + b.y1) / 2.0, cell))].push_back(b);
            }

        private:
            static int Size(float side) { return std::clamp(std::ilogb(side), -30, 30); }
            static int64_t Cell(double at, double cell) { return static_cast<int64_t>(std::floor(at / cell)); }
            static uint64_t Key(int size, int64_t x, int64_t y)
            {
                return static_cast<uint64_t>(size + 64) << 56 | (static_cast<uint64_t>(x) & 0xfffffff) << 28 | (static_cast<uint64_t>(y) & 0xfffffff);
            }
            float const m_overlap;
            int const m_sizes;
            std::unordered_map<uint64_t, std::vector<FaceBox>> m_cells;
        };

        // The window's place along one side: heads and their surroundings from `low` to `high`, their own middle at `middle`
        int32_t Placed(double low, double high, double middle, int32_t side, int32_t photo)
        {
            int32_t at = static_cast<int32_t>(std::floor(middle - side / 2.0));
            int32_t const most = static_cast<int32_t>(std::floor(low)), least = static_cast<int32_t>(std::ceil(high)) - side;
            if (least <= most) at = std::clamp(at, least, most);
            return std::clamp(at, 0, std::max(photo - side, 0));
        }

        struct Need // a head with its surroundings, cut to the photo
        {
            double x0, y0, x1, y1;
        };
        bool Holds(PixelRect const& w, Need const& n) { return n.x0 >= w.x && n.y0 >= w.y && n.x1 <= w.x + w.w && n.y1 <= w.y + w.h; }
    }

    HeadBox HeadOf(FaceBox const& f)
    {
        double const w = double(f.x1) - f.x0, h = double(f.y1) - f.y0, cx = (double(f.x0) + f.x1) / 2, cy = (double(f.y0) + f.y1) / 2;
        return {cx - 0.95 * w, cy - h, cx + 0.95 * w, cy + 0.68 * h};
    }

    HeadBox CrowdBox(HeadBox const& head)
    {
        double const h = head.Height(), cx = (head.x0 + head.x1) / 2, cy = (head.y0 + head.y1) / 2 + 0.15 * h;
        return {cx - 0.62 * h, cy - 0.7 * h, cx + 0.62 * h, cy + 0.7 * h};
    }

    std::vector<bool> InCrowd(std::vector<FaceBox> const& finds, double witness)
    {
        constexpr double kLargest = 60, kLike = 2, kSelf = 0.35, kNear = 2, kFar = 5, kCertain = 0.8; // of a head's height; nearer than kSelf it is the same head
        constexpr int kNeighbors = 5, kSure = 3;
        struct Head
        {
            double x, y, h, score;
            size_t of;
        };
        std::vector<Head> heads;
        for (size_t i = 0; i < finds.size(); ++i)
        {
            HeadBox const b = HeadOf(finds[i]);
            if (b.Height() > 0 && b.Height() <= kLargest) heads.push_back({(b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2, b.Height(), finds[i].score, i});
        }
        std::sort(heads.begin(), heads.end(), [](Head const& a, Head const& b) { return a.y != b.y ? a.y < b.y : a.x != b.x ? a.x < b.x : a.of < b.of; });
        std::vector<bool> out(finds.size(), false);
        for (Head const& a : heads)
        {
            int around = 0, sure = 0;
            int64_t certain = 0; // in millionths: no sum depends on its order
            double const reach = kFar * kLike * a.h; // none about as large counts from farther away
            for (auto b = std::lower_bound(heads.begin(), heads.end(), a.y - reach, [](Head const& h, double y) { return h.y < y; }); b != heads.end() && b->y <= a.y + reach; ++b)
            {
                double const dx = b->x - a.x, dy = b->y - a.y, large = std::max(a.h, b->h);
                if (std::abs(dx) > reach || !(a.h < kLike * b->h && b->h < kLike * a.h)) continue;
                double const d2 = (dx * dx + dy * dy) / (large * large);
                if (!(d2 > kSelf * kSelf)) continue;
                if (d2 < kNear * kNear) ++around, certain += std::llround(std::min(b->score, double(kSureFace)) * 1e6);
                if (d2 < kFar * kFar && b->score >= kSureFace && b->h < witness) ++sure;
            }
            out[a.of] = around >= kNeighbors && certain >= std::llround(kCertain * 1e6) && sure >= kSure;
        }
        return out;
    }

    void RemoveDoubles(std::vector<FaceBox>& boxes, float overlap)
    {
        // Always in the same order, whatever order they came in
        std::sort(boxes.begin(), boxes.end(), [](FaceBox const& a, FaceBox const& b) {
            if (a.score != b.score) return a.score > b.score;
            if (a.y0 != b.y0) return a.y0 < b.y0;
            if (a.x0 != b.x0) return a.x0 < b.x0;
            return a.y1 != b.y1 ? a.y1 < b.y1 : a.x1 < b.x1;
        });
        Places kept(overlap);
        std::vector<FaceBox> out;
        for (FaceBox const& b : boxes)
            if (Places::Usable(b) && !kept.Has(b)) kept.Put(b), out.push_back(b);
        boxes = std::move(out);
    }

    size_t AddNewFaces(std::vector<FaceBox>& known, std::vector<FaceBox> more, float overlap)
    {
        auto const head = [](FaceBox const& f) {
            HeadBox const h = HeadOf(f);
            return FaceBox{float(h.x0), float(h.y0), float(h.x1), float(h.y1), f.score};
        };
        RemoveDoubles(more);
        Places there(overlap);
        for (FaceBox const& f : known)
            if (Places::Usable(f)) there.Put(head(f));
        size_t const before = known.size();
        for (FaceBox const& f : more)
            if (FaceBox const h = head(f); !there.Has(h)) there.Put(h), known.push_back(f);
        return known.size() - before;
    }

    namespace
    {
        // The heads of a photo, and three ways to put them into windows; each a list of the heads that share one
        struct Cover
        {
            using Groups = std::vector<std::vector<uint32_t>>;
            int32_t const W, H, sw, sh;         // the photo, a window
            int32_t const cw = W / sw + 1, ch = H / sh + 1;
            std::vector<Need> own, needs;       // the heads as far as they are in the photo, without their surroundings and with them
            std::vector<uint32_t> order, alone; // those that fit into a window, and the others
            std::vector<std::vector<uint32_t>> cells; // the first by place: what can be in a window with a head is in the cells around it

            Cover(std::vector<HeadBox> const& heads, int32_t w, int32_t h, CoverRule const& rule) : W(w), H(h), sw(std::min(rule.side, w)), sh(std::min(rule.side, h))
            {
                cells.resize(size_t(cw) * ch);
                for (HeadBox const& q : heads)
                {
                    double const margin = own.size() < rule.close ? 0 : rule.margin;
                    Need const o{std::clamp(q.x0, 0.0, double(W)), std::clamp(q.y0, 0.0, double(H)), std::clamp(q.x1, 0.0, double(W)), std::clamp(q.y1, 0.0, double(H))};
                    double const mx = std::max(margin, kPastHead * q.Width()), my = std::max(margin, kPastHead * q.Height());
                    Need const n{std::max(o.x0 - mx, 0.0), std::max(o.y0 - my, 0.0), std::min(o.x1 + mx, double(W)), std::min(o.y1 + my, double(H))};
                    uint32_t const i = uint32_t(own.size());
                    own.push_back(o), needs.push_back(n);
                    if (n.x1 - std::floor(n.x0) > sw || n.y1 - std::floor(n.y0) > sh) alone.push_back(i); // (a window begins at a whole pixel)
                    else order.push_back(i), cells[Cell(n.x0, n.y0)].push_back(i);
                }
            }
            size_t Cell(double x, double y) const { return size_t(std::min(int32_t(y) / sh, ch - 1)) * cw + std::min(int32_t(x) / sw, cw - 1); }

            // Row by row, or column by column: the topmost head left sets the row, the leftmost one in it the window, which takes all that fit. For any
            // number of heads.
            Groups ByRows(bool columns) const
            {
                auto const from = [&](Need const& n, bool down) { return down != columns ? n.y0 : n.x0; };
                auto const to = [&](Need const& n, bool down) { return down != columns ? n.y1 : n.x1; };
                auto const start = [&](double low, bool down) {
                    int32_t const side = down != columns ? sh : sw, all = down != columns ? H : W;
                    return std::clamp(int32_t(low), 0, all - side);
                };
                int32_t const deep = columns ? sw : sh, wide = columns ? sh : sw;
                std::vector<uint32_t> left = order, row, in;
                std::stable_sort(left.begin(), left.end(), [&](uint32_t a, uint32_t b) { return from(needs[a], true) < from(needs[b], true); });
                std::vector<char> taken(needs.size(), 0);
                Groups out;
                for (size_t first = 0; first < left.size();)
                {
                    if (taken[left[first]])
                    {
                        ++first;
                        continue;
                    }
                    int32_t const y = start(from(needs[left[first]], true), true);
                    row.clear();
                    double x0 = 1e9;
                    for (size_t k = first; k < left.size() && from(needs[left[k]], true) < y + deep; ++k)
                        if (!taken[left[k]] && to(needs[left[k]], true) <= y + deep) row.push_back(left[k]), x0 = std::min(x0, from(needs[left[k]], false));
                    int32_t const x = start(x0, false);
                    in.clear();
                    for (uint32_t i : row)
                        if (to(needs[i], false) <= x + wide) in.push_back(i), taken[i] = 1;
                    out.push_back(in);
                }
                return out;
            }

            // Always the window that holds the most of those left; it begins at the left edge of one head and at the upper edge of another, both of them
            // in it. For few heads: the work grows with the number that share a window. Empty: too many.
            Groups ByMost() const
            {
                struct Try
                {
                    int32_t x, y;
                    uint32_t count;
                    // Of two with as many heads the upper one, then the left one: not the one whose heads came first
                    bool operator<(Try const& o) const { return count != o.count ? count < o.count : y != o.y ? y > o.y : x > o.x; }
                };
                constexpr size_t kMostTries = 4000;
                if (order.size() > 400) return {};
                std::vector<char> left(needs.size(), 1);
                auto const inside = [&](int32_t x, int32_t y, auto const& fn) {
                    PixelRect const w{x, y, sw, sh};
                    for (int32_t j = y / sh; j <= std::min(y / sh + 1, ch - 1); ++j)
                        for (int32_t i = x / sw; i <= std::min(x / sw + 1, cw - 1); ++i)
                            for (uint32_t k : cells[size_t(j) * cw + i])
                                if (left[k] && Holds(w, needs[k])) fn(k);
                };
                std::vector<Try> tries;
                for (uint32_t i : order)
                {
                    int32_t const x = std::clamp(int32_t(needs[i].x0), 0, W - sw), top = std::clamp(int32_t(std::ceil(needs[i].y1)) - sh, 0, H - sh);
                    // Heads whose upper edge lies between the highest place of a window that holds this one and this one's own
                    for (int32_t cy = top / sh; cy <= std::min(int32_t(needs[i].y0) / sh, ch - 1); ++cy)
                        for (int32_t cx = x / sw; cx <= std::min(x / sw + 1, cw - 1); ++cx)
                            for (uint32_t j : cells[size_t(cy) * cw + cx])
                            {
                                int32_t const y = std::clamp(int32_t(needs[j].y0), 0, H - sh);
                                PixelRect const w{x, y, sw, sh};
                                if (Holds(w, needs[i]) && Holds(w, needs[j])) tries.push_back({x, y, 0});
                            }
                    if (tries.size() > kMostTries) return {};
                }
                for (Try& t : tries) inside(t.x, t.y, [&](uint32_t) { ++t.count; });
                // What was counted before can only have become less: only the best one is counted again
                std::priority_queue<Try> best(std::less<Try>(), std::move(tries));
                std::vector<uint32_t> in;
                Groups out;
                while (!best.empty())
                {
                    Try t = best.top();
                    best.pop();
                    in.clear();
                    inside(t.x, t.y, [&](uint32_t k) { in.push_back(k); });
                    if (in.empty()) continue;
                    if (!best.empty() && in.size() < best.top().count)
                    {
                        t.count = uint32_t(in.size());
                        best.push(t);
                        continue;
                    }
                    for (uint32_t k : in) left[k] = 0;
                    out.push_back(in);
                }
                return out;
            }

            PixelRect Window(std::vector<uint32_t> const& in) const // in the middle of its heads
            {
                Need a{1e9, 1e9, -1e9, -1e9}, b = a;
                for (uint32_t i : in)
                {
                    a = {std::min(a.x0, own[i].x0), std::min(a.y0, own[i].y0), std::max(a.x1, own[i].x1), std::max(a.y1, own[i].y1)};
                    b = {std::min(b.x0, needs[i].x0), std::min(b.y0, needs[i].y0), std::max(b.x1, needs[i].x1), std::max(b.y1, needs[i].y1)};
                }
                return {Placed(b.x0, b.x1, (a.x0 + a.x1) / 2, sw, W), Placed(b.y0, b.y1, (a.y0 + a.y1) / 2, sh, H), sw, sh};
            }

            std::vector<FaceWindow> Finish(Groups const& groups) const
            {
                std::vector<FaceWindow> out;
                for (auto const& in : groups) out.push_back({Window(in), {}});
                // Some hold nothing any more that no other window has: out with them, those with the fewest heads first
                std::vector<std::vector<uint32_t>> windowsAt(cells.size()), holds(out.size());
                for (uint32_t k = 0; k < out.size(); ++k) windowsAt[Cell(out[k].at.x, out[k].at.y)].push_back(k);
                std::vector<uint32_t> times(needs.size(), 0);
                auto const around = [&](uint32_t i, auto const& fn) { // the windows that hold a head
                    int32_t const cx = std::min(int32_t(needs[i].x0) / sw, cw - 1), cy = std::min(int32_t(needs[i].y0) / sh, ch - 1);
                    for (int32_t y = std::max(cy - 1, 0); y <= cy; ++y)
                        for (int32_t x = std::max(cx - 1, 0); x <= cx; ++x)
                            for (uint32_t k : windowsAt[size_t(y) * cw + x])
                                if (Holds(out[k].at, needs[i])) fn(k);
                };
                for (uint32_t i : order) around(i, [&](uint32_t k) { holds[k].push_back(i), ++times[i]; });
                std::vector<uint32_t> byCount(out.size());
                std::iota(byCount.begin(), byCount.end(), 0u);
                std::stable_sort(byCount.begin(), byCount.end(), [&](uint32_t a, uint32_t b) { return holds[a].size() < holds[b].size(); });
                std::vector<char> gone(out.size(), 0);
                for (uint32_t k : byCount)
                {
                    if (std::any_of(holds[k].begin(), holds[k].end(), [&](uint32_t i) { return times[i] < 2; })) continue;
                    gone[k] = 1;
                    for (uint32_t i : holds[k]) --times[i];
                }
                // Each head from the window in which it lies farthest from the border; the edge of the photo is none
                for (uint32_t i : order)
                {
                    double most = -1;
                    uint32_t from = 0;
                    around(i, [&](uint32_t k) {
                        if (gone[k]) return;
                        PixelRect const& a = out[k].at;
                        Need const& h = own[i];
                        double d = 1e9;
                        if (a.x > 0) d = std::min(d, h.x0 - a.x);
                        if (a.y > 0) d = std::min(d, h.y0 - a.y);
                        if (a.x + a.w < W) d = std::min(d, a.x + a.w - h.x1);
                        if (a.y + a.h < H) d = std::min(d, a.y + a.h - h.y1);
                        if (d > most) most = d, from = k;
                    });
                    out[from].heads.push_back(i);
                }
                std::erase_if(out, [](FaceWindow const& w) { return w.heads.empty(); });
                return out;
            }
        };
    }

    bool LiesIn(HeadBox const& h, PixelRect const& w, PixelSize photo)
    {
        double const x = kPastHead * h.Width(), y = kPastHead * h.Height();
        return (w.x <= 0 || h.x0 - x >= w.x) && (w.y <= 0 || h.y0 - y >= w.y) && (w.x + w.w >= static_cast<int32_t>(photo.w) || h.x1 + x <= w.x + w.w) &&
               (w.y + w.h >= static_cast<int32_t>(photo.h) || h.y1 + y <= w.y + w.h);
    }

    std::vector<FaceWindow> CoverHeads(std::vector<HeadBox> const& heads, PixelSize photo, CoverRule const& rule)
    {
        if (heads.empty() || !photo.w || !photo.h || rule.side <= 0) return {};
        Cover const cover(heads, static_cast<int32_t>(photo.w), static_cast<int32_t>(photo.h), rule);
        // None of the three ways is always the best one, and all together take less than a millisecond for a school class
        std::vector<FaceWindow> out = cover.Finish(cover.ByRows(false));
        for (Cover::Groups const& groups : {cover.ByRows(true), cover.ByMost()})
            if (!groups.empty())
                if (auto other = cover.Finish(groups); other.size() < out.size()) out = std::move(other);
        for (uint32_t i : cover.alone) out.push_back({cover.Window({i}), {i}});
        std::sort(out.begin(), out.end(), [](FaceWindow const& a, FaceWindow const& b) {
            return a.at.y != b.at.y ? a.at.y < b.at.y : a.at.x != b.at.x ? a.at.x < b.at.x : a.heads < b.heads;
        });
        return out;
    }

    double HeadSigma(std::vector<double> heights)
    {
        std::sort(heights.begin(), heights.end());
        size_t const n = heights.size();
        return n ? (n % 2 ? heights[n / 2] : (heights[n / 2 - 1] + heights[n / 2]) / 2) / 5 : 0;
    }

    size_t LayHeads(FaceWindow const& window, std::vector<HeadBox> const& heads, PixelSize photo, double scale, std::shared_ptr<FloatImage const> const& redrawn,
                    std::shared_ptr<FloatImage const> const& plain, bool whole, std::vector<LayWindow>& out)
    {
        if (window.heads.empty() || !redrawn) return 0;
        LayWindow sharp;
        sharp.at = {int32_t(std::lround(window.at.x * scale)), int32_t(std::lround(window.at.y * scale)), redrawn->w, redrawn->h};
        std::vector<double> heights;
        for (uint32_t i : window.heads) heights.push_back(heads[i].Height() * scale);
        sharp.sigma = HeadSigma(std::move(heights));
        sharp.color = sharp.sigma * kColorOfSigma;
        LayWindow soft = sharp;
        sharp.redrawn = redrawn, soft.redrawn = plain;
        sharp.whole = whole;
        for (uint32_t i : window.heads)
        {
            HeadBox const& h = heads[i];
            if (!LiesIn(h, window.at, photo)) continue;
            bool other = false;
            if (plain && plain->w == redrawn->w && plain->h == redrawn->h)
            {
                int32_t const x0 = std::max(int32_t(scale * (h.x0 - window.at.x)), 0), y0 = std::max(int32_t(scale * (h.y0 - window.at.y)), 0);
                PixelRect const part{x0, y0, int32_t(scale * (h.x1 - window.at.x)) - x0, int32_t(scale * (h.y1 - window.at.y)) - y0};
                other = CameOutSoft(FineDetail(*redrawn, part, nullptr), FineDetail(*plain, part, nullptr));
            }
            (other ? soft : sharp).masks.push_back(HeadMask(h.x0 * scale, h.y0 * scale, h.x1 * scale, h.y1 * scale));
        }
        size_t const count = soft.masks.size();
        if (whole || !sharp.masks.empty()) out.push_back(std::move(sharp));
        if (count) out.push_back(std::move(soft));
        return count;
    }
}
