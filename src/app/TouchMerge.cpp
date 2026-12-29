#include "TouchMerge.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <utility>

#include "TouchUp.h" // kFillSide, FillMap

namespace srup_app
{
    namespace
    {
        using Mask = std::vector<uint8_t>;

        struct None
        {
        };

        struct Size
        {
            int32_t w = 0, h = 0;
            size_t N() const { return size_t(w) * h; }
        };

        // One pixel more to each of the four sides, `by` times; of what is outside the picture nothing is known: it neither adds nor takes away.
        template <class Pick> void Step(Mask& m, Size s, int32_t by, Pick pick)
        {
            Mask from(m.size());
            for (int32_t i = 0; i < by; ++i)
            {
                from.swap(m);
                for (int32_t y = 0; y < s.h; ++y)
                {
                    uint8_t const* const row = from.data() + size_t(y) * s.w;
                    uint8_t const* const up = y > 0 ? row - s.w : row;
                    uint8_t const* const down = y + 1 < s.h ? row + s.w : row;
                    uint8_t* const to = m.data() + size_t(y) * s.w;
                    for (int32_t x = 0; x < s.w; ++x) to[x] = pick(row[x], pick(up[x], down[x]));
                    for (int32_t x = 1; x < s.w; ++x) to[x] = pick(to[x], row[x - 1]);
                    for (int32_t x = 0; x + 1 < s.w; ++x) to[x] = pick(to[x], row[x + 1]);
                }
            }
        }
        void Grow(Mask& m, Size s, int32_t by) { Step(m, s, by, [](uint8_t p, uint8_t q) { return uint8_t(p | q); }); }
        void Shrink(Mask& m, Size s, int32_t by) { Step(m, s, by, [](uint8_t p, uint8_t q) { return uint8_t(p & q); }); }

        // The squared distance of each pixel to the nearest one that is 1; without any: infinity.
        std::vector<float> Distance2(Mask const& m, Size s)
        {
            constexpr float kNone = 1e6f;
            std::vector<float> d(s.N());
            // Distances along the columns, a row at a time (a column has each of its pixels in another part of the memory).
            for (int32_t y = 0; y < s.h; ++y)
            {
                uint8_t const* const on = m.data() + size_t(y) * s.w;
                float* const row = d.data() + size_t(y) * s.w;
                float const* const up = y > 0 ? row - s.w : nullptr;
                for (int32_t x = 0; x < s.w; ++x) row[x] = on[x] ? 0 : (up ? up[x] : kNone) + 1;
            }
            for (int32_t y = s.h - 1; y-- > 0;)
            {
                float* const row = d.data() + size_t(y) * s.w;
                float const* const down = row + s.w;
                for (int32_t x = 0; x < s.w; ++x) row[x] = std::min(row[x], down[x] + 1);
            }
            // Along the rows: the lower envelope of the parabolas over them.
            std::vector<int32_t> at(s.w);
            std::vector<double> from(size_t(s.w) + 1), f(s.w);
            for (int32_t y = 0; y < s.h; ++y)
            {
                float* const row = d.data() + size_t(y) * s.w;
                for (int32_t x = 0; x < s.w; ++x) f[x] = double(row[x]) * row[x];
                int32_t k = 0;
                at[0] = 0, from[0] = -std::numeric_limits<double>::infinity(), from[1] = -from[0];
                for (int32_t x = 1; x < s.w; ++x)
                {
                    double cut = 0;
                    while (cut = ((f[x] + double(x) * x) - (f[at[k]] + double(at[k]) * at[k])) / (2.0 * (x - at[k])), cut <= from[k]) --k;
                    at[++k] = x, from[k] = cut, from[size_t(k) + 1] = std::numeric_limits<double>::infinity();
                }
                k = 0;
                for (int32_t x = 0; x < s.w; ++x)
                {
                    while (from[size_t(k) + 1] < x) ++k;
                    row[x] = float(double(x - at[k]) * (x - at[k]) + f[at[k]]);
                }
            }
            return d;
        }

        // Grown by a circle of `r` and shrunk again: narrow gaps are closed.
        Mask Closed(Mask const& m, Size s, double r)
        {
            float const r2 = float(r * r);
            // (The picture goes on beyond its edges with nothing known there: shrinking does not start from them.)
            std::vector<float> const to = Distance2(m, s);
            Mask out(s.N());
            for (size_t i = 0; i < out.size(); ++i) out[i] = to[i] > r2;
            std::vector<float> const back = Distance2(out, s);
            for (size_t i = 0; i < out.size(); ++i) out[i] = back[i] > r2;
            return out;
        }

        // Numbers the pieces that hang together by their sides, from 1 on; 0 is outside. Returns how many numbers there are, with 0.
        int32_t Label(Mask const& m, Size s, std::vector<int32_t>& label)
        {
            label.assign(s.N(), 0);
            std::vector<int32_t> todo;
            int32_t count = 1;
            for (size_t i = 0; i < m.size(); ++i)
            {
                if (!m[i] || label[i]) continue;
                label[i] = count;
                todo.push_back(int32_t(i));
                while (!todo.empty())
                {
                    int32_t const p = todo.back(), x = p % s.w, y = p / s.w;
                    todo.pop_back();
                    auto const go = [&](int32_t q) {
                        if (m[q] && !label[q]) label[q] = count, todo.push_back(q);
                    };
                    if (x > 0) go(p - 1);
                    if (x + 1 < s.w) go(p + 1);
                    if (y > 0) go(p - s.w);
                    if (y + 1 < s.h) go(p + s.w);
                }
                ++count;
            }
            return count;
        }

        // Takes the soft edges of the pieces out of `m`: what hangs together with one of them in it, as far from it as half its width. pieceOf(i): the number
        // of the piece that a pixel is of, below `count`, or 0.
        template <class PieceOf> void TakeEdges(Mask& m, Size s, PieceOf pieceOf, size_t count)
        {
            std::vector<uint32_t> area(count), border(count);
            std::vector<std::pair<int32_t, int32_t>> now, next; // a pixel, and the piece that it was come to from
            auto const around = [&](int32_t p, auto const& fn) {
                int32_t const x = p % s.w, y = p / s.w;
                if (x > 0) fn(p - 1);
                if (x + 1 < s.w) fn(p + 1);
                if (y > 0) fn(p - s.w);
                if (y + 1 < s.h) fn(p + s.w);
            };
            for (size_t i = 0; i < m.size(); ++i)
                if (int32_t const piece = pieceOf(i))
                {
                    bool edge = false;
                    around(int32_t(i), [&](int32_t q) {
                        edge |= pieceOf(size_t(q)) != piece;
                        if (m[q]) m[q] = 0, next.emplace_back(q, piece);
                    });
                    ++area[piece], border[piece] += edge;
                }
            for (uint32_t steps = 1; !next.empty(); ++steps)
            {
                now.swap(next), next.clear();
                for (auto const [p, piece] : now)
                    if (steps < 2 + 2 * area[piece] / std::max(border[piece], 1u))
                        around(p, [&, piece = piece](int32_t q) {
                            if (m[q]) m[q] = 0, next.emplace_back(q, piece);
                        });
            }
        }

        void Smooth(float* plane, Size s, double sigma)
        {
            int32_t const r = std::max(1, int32_t(std::lround(4 * sigma)));
            std::vector<float> k(size_t(r) + 1);
            double sum = 0;
            for (int32_t i = 0; i <= r; ++i) sum += (i ? 2 : 1) * (k[i] = float(std::exp(-0.5 * i * i / (sigma * sigma))));
            for (float& v : k) v = float(v / sum);
            auto const mirror = [](int32_t i, int32_t n) { // d c b a | a b c d | d c b a
                int32_t const m = ((i % (2 * n)) + 2 * n) % (2 * n);
                return m < n ? m : 2 * n - 1 - m;
            };
            std::vector<float> mid(s.N());
            for (int32_t y = 0; y < s.h; ++y)
            {
                float* const to = mid.data() + size_t(y) * s.w;
                float const* const own = plane + size_t(y) * s.w;
                for (int32_t x = 0; x < s.w; ++x) to[x] = own[x] * k[0];
                for (int32_t i = 1; i <= r; ++i)
                {
                    float const *const up = plane + size_t(mirror(y - i, s.h)) * s.w, *const down = plane + size_t(mirror(y + i, s.h)) * s.w;
                    for (int32_t x = 0; x < s.w; ++x) to[x] += k[i] * (up[x] + down[x]);
                }
            }
            std::vector<float> row(size_t(s.w) + 2 * size_t(r));
            for (int32_t y = 0; y < s.h; ++y)
            {
                float const* const from = mid.data() + size_t(y) * s.w;
                for (int32_t x = -r; x < s.w + r; ++x) row[size_t(x + r)] = from[mirror(x, s.w)];
                float* const to = plane + size_t(y) * s.w;
                for (int32_t x = 0; x < s.w; ++x)
                {
                    float const* const c = row.data() + x + r;
                    float v = c[0] * k[0];
                    for (int32_t i = 1; i <= r; ++i) v += k[i] * (c[-i] + c[i]);
                    to[x] = v;
                }
            }
        }

        float Median(std::vector<float>& v)
        {
            if (v.empty()) return 0;
            auto const mid = v.begin() + v.size() / 2;
            std::nth_element(v.begin(), mid, v.end());
            return *mid;
        }

        float At(float const* m, int32_t mw, int32_t mh, double x, double y)
        {
            x = std::clamp(x, 0.0, mw - 1.0), y = std::clamp(y, 0.0, mh - 1.0);
            int32_t const x0 = std::min(int32_t(x), std::max(mw - 2, 0)), y0 = std::min(int32_t(y), std::max(mh - 2, 0));
            int32_t const x1 = std::min(x0 + 1, mw - 1), y1 = std::min(y0 + 1, mh - 1);
            float const fx = float(x - x0), fy = float(y - y0);
            float const *const p = m + size_t(y0) * mw, *const q = m + size_t(y1) * mw;
            return (p[x0] * (1 - fx) + p[x1] * fx) * (1 - fy) + (q[x0] * (1 - fx) + q[x1] * fx) * fy;
        }

        // 1 in it, and fading outward only.
        std::vector<float> Faded(Mask const& m, Size s)
        {
            std::vector<float> out = Distance2(m, s);
            float const feather = float(5 * std::max(s.w, s.h) / 1024.0);
            for (float& v : out)
            {
                float const x = std::clamp(1 - std::sqrt(v) / feather, 0.0f, 1.0f);
                v = x * x * (3 - 2 * x);
            }
            return out;
        }

        // What all pieces share.
        struct Change
        {
            Size s;
            double k = 1;              // of the sizes below, which are for a long side of 1024
            std::vector<float> da, db; // how a* and b* changed, smoothed, without what changed over all
            std::vector<float> oa, ob; // how they were, smoothed
            std::vector<float> d;      // the length of da, db
            int32_t Px(double at1024) const { return std::max(1, int32_t(std::lround(at1024 * k))); }
        };

        // Where the thing is that a piece lies on, by the network: more than a third of the points say so, or, when they are on many things alike (three
        // windows), as many as say the same anywhere, two at least. The points that are beside that are on another thing (a stroke over a tie and a jacket):
        // they are asked among themselves.
        Mask ThingOf(PieceArea const& area, PaintedPiece const& piece, Change const& c)
        {
            constexpr int32_t kSide = kFillSide;
            Size const s = c.s;
            Mask thing(s.N());
            PiecePoints const points = PointsOn(piece, s.w, s.h);
            uint32_t asked = (1u << points.size()) - 1;
            for (int32_t round = 0; round < 5 && asked; ++round)
            {
                float const share = 1.0f / std::popcount(asked);
                std::vector<float> votes(area.size());
                int32_t most = 0;
                for (size_t i = 0; i < votes.size(); ++i)
                {
                    int32_t const said = std::popcount(uint32_t(area[i]) & asked);
                    votes[i] = share * said, most = std::max(most, said);
                }
                float const least = most >= 2 ? std::min(0.34f, 0.9f * share * most) : 0.34f;
                Mask one(s.N());
                for (int32_t y = 0; y < s.h; ++y)
                    for (int32_t x = 0; x < s.w; ++x)
                        one[size_t(y) * s.w + x] = At(votes.data(), kSide, kSide, (x + 0.5) * kSide / s.w - 0.5, (y + 0.5) * kSide / s.h - 0.5) > least;
                Grow(one, s, c.Px(4)), Shrink(one, s, c.Px(4));
                Shrink(one, s, c.Px(2)), Grow(one, s, c.Px(2));
                for (size_t i = 0; i < one.size(); ++i) thing[i] |= one[i];
                uint32_t beside = 0;
                for (size_t i = 0; i < points.size(); ++i)
                    if (asked >> i & 1 && !thing[size_t(points[i][1] * s.h) * s.w + size_t(points[i][0] * s.w)]) beside |= 1u << i;
                if (beside == asked) break;
                asked = beside;
            }
            return thing;
        }

        // The network's outline is a little rough, so what lies just beside it counts too (`near`). But not where it goes on from there: that is another
        // thing of the same color, behind this one or before it. Of that there is only a narrow edge.
        void EndAtOutline(Mask& counts, Mask const& own, Mask const& thing, Mask const& near, Change const& c)
        {
            Size const s = c.s;
            Mask beside(counts.size()), edge = thing;
            for (size_t i = 0; i < beside.size(); ++i) beside[i] = counts[i] && !thing[i] && !own[i];
            Grow(edge, s, c.Px(2));
            std::vector<int32_t> label;
            std::vector<size_t> beyond(size_t(Label(beside, s, label)));
            for (size_t i = 0; i < beside.size(); ++i) beyond[label[i]] += beside[i] && !near[i];
            for (size_t i = 0; i < beside.size(); ++i)
                if (beside[i]) counts[i] = near[i] && (edge[i] || beyond[label[i]] < 40 * c.k * c.k);
        }

        // The part of the picture that is taken for one piece.
        Mask TakenFor(Change const& c, PaintedPiece const& piece, PieceArea const& area, StopAsked const& stop)
        {
            Size const s = c.s;
            size_t const n = s.N();
            Mask const own(piece.begin(), piece.end());
            std::vector<float> under;
            for (size_t i = 0; i < n; ++i)
                if (own[i]) under.push_back(c.d[i]);
            if (under.empty()) return Mask(n);
            float const least = 0.5f * Median(under);
            double ma = 0, mb = 0;
            std::vector<float> a, b;
            for (size_t i = 0; i < n; ++i)
                if (own[i] && c.d[i] >= least) ma += c.da[i], mb += c.db[i], a.push_back(c.oa[i]), b.push_back(c.ob[i]);
            ma /= a.size(), mb /= a.size();
            float const M = float(std::hypot(ma, mb)), a0 = Median(a), b0 = Median(b);
            if (M < 1) return own; // the thing had that color
            std::vector<float> na, nb; // and its color now
            for (size_t i = 0; i < n; ++i)
                if (own[i]) na.push_back(c.oa[i] + c.da[i]), nb.push_back(c.ob[i] + c.db[i]);
            float const a1 = Median(na), b1 = Median(nb);

            // The thing, as far as it is known.
            Mask thing(n), reach(n, 1);
            bool known = false;
            if (area.size() == size_t(kFillSide) * kFillSide)
            {
                thing = ThingOf(area, piece, c);
                size_t on = 0;
                for (size_t i = 0; i < n; ++i) on += own[i] & thing[i];
                known = on > 0.3 * under.size(); // else it is about something else
            }
            if (known)
            {
                reach = thing;
                Grow(reach, s, c.Px(10));
                for (size_t i = 0; i < n; ++i) reach[i] |= own[i];
            }
            if (Stopped(stop)) return {};

            // What went the same way there, and had no other color before; of the thing itself also what has the same color now, whatever it had.
            float const way = known ? 0.7f : 0.85f, far = known ? std::max(1.0f, 0.1f * M) : std::max(1.0f, 0.35f * M), other = known ? 6 + 0.7f * M : 4 + 0.6f * M;
            Mask same(n), counts(n);
            for (size_t i = 0; i < n; ++i)
            {
                same[i] = c.da[i] * ma + c.db[i] * mb > way * c.d[i] * M;
                counts[i] = same[i] && c.d[i] > far && std::hypot(c.oa[i] - a0, c.ob[i] - b0) < other;
                if (known && thing[i] && c.d[i] > far && std::hypot(c.oa[i] + c.da[i] - a1, c.ob[i] + c.db[i] - b1) < 3 + 0.15f * M) same[i] = counts[i] = 1;
                if (own[i]) counts[i] = 1; // what is painted is taken in any case
            }
            if (known) EndAtOutline(counts, own, thing, reach, c);
            Mask joined = counts;
            Grow(joined, s, 1), Shrink(joined, s, 1);
            for (size_t i = 0; i < n; ++i) joined[i] |= counts[i];
            std::vector<int32_t> label;
            struct Part
            {
                size_t size = 0, in = 0;
                double change = 0;
                bool touched = false;
            };
            std::vector<Part> parts(size_t(Label(joined, s, label)));
            for (size_t i = 0; i < n; ++i)
                if (Part& p = parts[label[i]]; label[i]) ++p.size, p.in += thing[i], p.change += c.d[i], p.touched |= own[i] != 0;
            Mask taken(n);
            for (size_t i = 0; i < n; ++i)
            {
                Part const& p = parts[label[i]];
                taken[i] = label[i] && (p.touched || (known && p.size >= 40 * c.k * c.k && p.change > 0.15 * M * p.size && 2 * p.in > p.size));
            }
            if (Stopped(stop)) return {};

            // Without gaps: frames and panes between what was taken, but nothing that went another way.
            Mask whole = taken;
            Grow(whole, s, c.Px(2)), Shrink(whole, s, c.Px(2));
            for (size_t i = 0; i < n; ++i) whole[i] |= taken[i];
            if (known)
            {
                Mask const wide = Closed(taken, s, 12 * c.k);
                Mask against(n);
                for (size_t i = 0; i < n; ++i) against[i] = c.d[i] > 1.5f && !counts[i];
                Shrink(against, s, 1), Grow(against, s, 1);
                for (size_t i = 0; i < n; ++i) whole[i] |= wide[i] && thing[i] && !against[i];
            }
            Mask rest(n);
            for (size_t i = 0; i < n; ++i) rest[i] = !whole[i];
            struct Hole
            {
                size_t size = 0, otherWay = 0, in = 0;
                bool open = false; // to the edge of the picture
            };
            std::vector<Hole> holes(size_t(Label(rest, s, label)));
            for (int32_t y = 0; y < s.h; ++y)
                for (int32_t x = 0; x < s.w; ++x)
                    if (size_t const i = size_t(y) * s.w + x; label[i])
                    {
                        Hole& hole = holes[label[i]];
                        ++hole.size, hole.otherWay += c.d[i] > 2 && !same[i], hole.in += thing[i];
                        hole.open |= x == 0 || y == 0 || x + 1 == s.w || y + 1 == s.h;
                    }
            // (Somebody before a painted wall is a hole in it, too, and no part of it.)
            double const px = c.k * c.k;
            for (size_t i = 0; i < n; ++i)
                if (Hole const& hole = holes[label[i]]; label[i] && !hole.open && hole.otherWay < 0.4 * hole.size && (hole.size < 40 * px || (known ? 2 * hole.in > hole.size : hole.size < 2300 * px)))
                    whole[i] = 1;
            return whole;
        }
    }

    std::vector<PaintedPiece> PiecesOf(std::vector<float> const& painted, int32_t w, int32_t h, std::vector<PlaneColor> const& colors)
    {
        constexpr size_t kMost = 96, kLeast = 4; // pieces; pixels of one
        Size const s{w, h};
        size_t const n = s.N();
        std::vector<PaintedPiece> pieces;
        if (!n || painted.size() != 2 * n) return pieces;
        // Whose each pixel is: the color that it is nearest to, where that covers half of it or more.
        std::vector<int32_t> of(n, -1);
        for (size_t i = 0; i < n; ++i)
        {
            float const a = painted[i], b = painted[n + i];
            if (a == 0 && b == 0) continue;
            float best = std::numeric_limits<float>::max();
            for (size_t c = 0; c < colors.size(); ++c)
            {
                float const off = std::hypot(a - colors[c].a, b - colors[c].b);
                if (off < best && off <= 0.5f * std::hypot(colors[c].a, colors[c].b)) best = off, of[i] = int32_t(c);
            }
        }
        struct Found
        {
            size_t color, size = 0;
            double x = 0, y = 0; // the middle
        };
        std::vector<Found> found(1);
        std::vector<int32_t> which(n), label; // of `found`, from 1 on
        auto const find = [&](size_t c, Mask const& m, size_t least) {
            int32_t const from = int32_t(found.size()) - 1;
            int32_t const count = Label(m, s, label);
            found.resize(found.size() + size_t(count) - 1, Found{c});
            for (size_t i = 0; i < n; ++i)
                if (label[i])
                {
                    Found& f = found[size_t(from + label[i])];
                    which[i] = from + label[i], ++f.size, f.x += double(i % s.w), f.y += double(i / s.w);
                }
            for (size_t k = size_t(from) + 1; k < found.size(); ++k)
                if (found[k].x /= found[k].size, found[k].y /= found[k].size; found[k].size < least) found[k].size = 0;
        };
        for (size_t c = 0; c < colors.size(); ++c)
        {
            Mask m(n);
            for (size_t i = 0; i < n; ++i) m[i] = of[i] == int32_t(c);
            find(c, m, kLeast);
        }
        // What is painted so thin or so small that it is not there yet: all that can be seen of it, each pixel for the color that it is nearest to in hue. It
        // may hang together with other paint, as a thin line does that begins on a fill; the soft edges of what is there are none of it.
        size_t const whole = found.size(); // the pieces so far
        Mask seen(n), thin(n);
        for (size_t i = 0; i < n; ++i) seen[i] = std::hypot(painted[i], painted[n + i]) >= 0.5f;
        std::vector<uint8_t> has(size_t(Label(seen, s, label)));
        for (size_t i = 0; i < n; ++i) has[label[i]] |= which[i] && found[which[i]].size;
        std::vector<uint8_t> touches(n); // other paint
        bool any = false;
        for (size_t i = 0; i < n; ++i) any |= (thin[i] = label[i] && !(which[i] && found[which[i]].size)) != 0, touches[i] = has[label[i]];
        if (any)
        {
            for (size_t i = 0; i < n; ++i)
            {
                if (!thin[i]) continue;
                float const a = painted[i], b = painted[n + i];
                float best = -2;
                of[i] = -1, which[i] = 0;
                for (size_t c = 0; c < colors.size(); ++c)
                    if (float const near = (a * colors[c].a + b * colors[c].b) / (std::hypot(a, b) * std::hypot(colors[c].a, colors[c].b)); near > best) best = near, of[i] = int32_t(c);
            }
            for (size_t c = 0; c < colors.size(); ++c)
            {
                Mask m(n);
                for (size_t i = 0; i < n; ++i) m[i] = thin[i] && of[i] == int32_t(c);
                std::vector<uint8_t> like(whole); // the pieces whose edges have this hue
                for (size_t k = 1; k < whole; ++k)
                {
                    PlaneColor const &p = colors[found[k].color], &q = colors[c];
                    like[k] = found[k].size && p.a * q.a + p.b * q.b > 0.95f * std::hypot(p.a, p.b) * std::hypot(q.a, q.b);
                }
                TakeEdges(m, s, [&](size_t i) { return size_t(which[i]) < whole && like[which[i]] ? which[i] : 0; }, whole);
                Mask alone = m;
                for (size_t i = 0; i < n; ++i) (touches[i] ? alone : m)[i] = 0;
                find(c, alone, 1);
                find(c, m, kLeast);
            }
        }
        std::vector<size_t> order;
        for (size_t k = 1; k < found.size(); ++k)
            if (found[k].size) order.push_back(k);
        if (order.size() > kMost)
        {
            // The largest stay, and of each color one in any case.
            std::stable_sort(order.begin(), order.end(), [&](size_t p, size_t q) { return found[p].size > found[q].size; });
            std::vector<uint8_t> first(found.size()), had(colors.size());
            for (size_t const k : order) first[k] = !std::exchange(had[found[k].color], uint8_t(1));
            std::stable_partition(order.begin(), order.end(), [&](size_t k) { return first[k] != 0; });
        }
        std::vector<size_t> to(found.size(), kMost); // the piece that each goes to
        for (size_t k = 0; k < order.size(); ++k)
        {
            if (k < kMost)
            {
                to[order[k]] = k;
                continue;
            }
            Found const& f = found[order[k]];
            double best = std::numeric_limits<double>::infinity();
            for (size_t q = 0; q < kMost; ++q)
            {
                Found const& p = found[order[q]];
                double const off = std::hypot(p.x - f.x, p.y - f.y) + (p.color == f.color ? 0 : 1e9);
                if (off < best) best = off, to[order[k]] = q;
            }
        }
        pieces.assign(std::min(order.size(), kMost), PaintedPiece(n));
        for (size_t i = 0; i < n; ++i)
            if (size_t const p = to[size_t(which[i])]; which[i] && p < pieces.size()) pieces[p][i] = 1;
        return pieces;
    }

    PiecePoints PointsOn(PaintedPiece const& piece, int32_t w, int32_t h)
    {
        PiecePoints out{};
        size_t const n = size_t(w) * h, count = size_t(std::count(piece.begin(), piece.end(), uint8_t(1)));
        if (!count) return out;
        // Evenly by the number of its pixels, down it or across it, whichever is longer; and in the middle of it there.
        int32_t x0 = w, x1 = 0, y0 = h, y1 = 0;
        for (size_t i = 0; i < n; ++i)
            if (piece[i]) x0 = std::min(x0, int32_t(i % w)), x1 = std::max(x1, int32_t(i % w)), y0 = std::min(y0, int32_t(i / w)), y1 = std::max(y1, int32_t(i / w));
        bool const down = y1 - y0 >= x1 - x0;
        int32_t const lines = down ? h : w, along = down ? w : h;
        auto const at = [&](int32_t line, int32_t i) { return piece[down ? size_t(line) * w + i : size_t(i) * w + line] != 0; };
        size_t seen = 0, next = 0;
        for (int32_t line = 0; line < lines && next < out.size(); ++line)
        {
            std::vector<int32_t> on;
            for (int32_t i = 0; i < along; ++i)
                if (at(line, i)) on.push_back(i);
            seen += on.size();
            for (; !on.empty() && next < out.size() && double(seen) >= (next + 0.5) * count / out.size(); ++next)
            {
                int32_t const i = on[on.size() / 2];
                out[next] = {float((down ? i : line) + 0.5f) / w, float((down ? line : i) + 0.5f) / h};
            }
        }
        return out;
    }

    std::vector<float> MergeMask(float const* before, float const* after, int32_t w, int32_t h, std::vector<PaintedPiece> const& pieces, std::vector<PieceArea> const& areas,
                                 StopAsked const& stop)
    {
        Change c;
        c.s = {w, h};
        c.k = std::max(w, h) / 1024.0;
        size_t const n = c.s.N();
        if (pieces.empty()) return std::vector<float>(n);
        c.da.resize(n), c.db.resize(n), c.d.resize(n);
        c.oa.assign(before, before + n), c.ob.assign(before + n, before + 2 * n);
        for (size_t i = 0; i < n; ++i) c.da[i] = after[i] - before[i], c.db[i] = after[n + i] - before[n + i];
        // The model shifts the colors of the whole picture a little, too: that is no change of a thing.
        Mask strokes(n);
        for (PaintedPiece const& p : pieces)
            for (size_t i = 0; i < n; ++i) strokes[i] |= p[i];
        {
            // It is measured far from the strokes, and not on what they are on: that may be most of the picture, as a sky is.
            Mask rest(n);
            {
                std::vector<float> const away = Distance2(strokes, c.s);
                float const from = float(100 * c.k * 100 * c.k);
                for (size_t i = 0; i < n; ++i) rest[i] = away[i] > from;
            }
            for (PieceArea const& area : areas)
                if (area.size() == size_t(kFillSide) * kFillSide)
                    for (int32_t y = 0; y < h; ++y)
                        for (int32_t x = 0; x < w; ++x)
                            if (area[size_t(int64_t(y) * kFillSide / h) * kFillSide + size_t(int64_t(x) * kFillSide / w)]) rest[size_t(y) * w + x] = 0;
            for (PaintedPiece const& p : pieces)
            {
                double ma = 0, mb = 0;
                size_t count = 0;
                for (size_t i = 0; i < n; ++i)
                    if (p[i]) ma += c.da[i], mb += c.db[i], ++count;
                if (!count) continue;
                ma /= count, mb /= count;
                double const M = std::hypot(ma, mb);
                for (size_t i = 0; i < n && M > 3; ++i)
                    if (double const along = c.da[i] * ma + c.db[i] * mb; along > 0.35 * M * M && along > 0.85 * M * std::hypot(c.da[i], c.db[i])) rest[i] = 0;
            }
            std::vector<float> a, b;
            for (size_t i = 0; i < n; ++i)
                if (rest[i]) a.push_back(c.da[i]), b.push_back(c.db[i]);
            if (a.size() > n / 20) // else there is too little to know it by
            {
                float const sa = Median(a), sb = Median(b), most = std::min(1.0f, 6 / std::max(std::hypot(sa, sb), 1e-6f));
                for (size_t i = 0; i < n; ++i) c.da[i] -= sa * most, c.db[i] -= sb * most;
            }
        }
        std::array<std::vector<float>*, 4> const planes{&c.da, &c.db, &c.oa, &c.ob};
        ForEach<None>(planes.size(), [&](size_t i, None&) { Smooth(planes[i]->data(), c.s, 2 * c.k); }, stop);
        for (size_t i = 0; i < n; ++i) c.d[i] = std::hypot(c.da[i], c.db[i]);
        if (Stopped(stop)) return {};

        std::vector<Mask> taken(pieces.size());
        ForEach<None>(pieces.size(), [&](size_t i, None&) { taken[i] = TakenFor(c, pieces[i], i < areas.size() ? areas[i] : PieceArea(), stop); }, stop);
        if (Stopped(stop)) return {};
        Mask all(n);
        for (Mask const& m : taken)
            for (size_t i = 0; i < m.size(); ++i) all[i] |= m[i];
        return Faded(all, c.s);
    }

    std::vector<float> AroundMask(std::vector<float> const& mask, int32_t w, int32_t h)
    {
        Mask any(mask.size());
        for (size_t i = 0; i < any.size(); ++i) any[i] = mask[i] > 0;
        return Faded(any, {w, h});
    }

    void MergePlanes(float const* before, float* after, std::vector<float> const& mask)
    {
        size_t const n = mask.size();
        for (size_t plane = 0; plane < 2; ++plane)
            for (size_t i = 0; i < n; ++i)
            {
                float const m = mask[i], was = before[plane * n + i];
                float& v = after[plane * n + i];
                v = m <= 0 ? was : m >= 1 ? v : was + (v - was) * m;
            }
    }

    void MergePictures(uint8_t const* before, uint8_t* after, int32_t w, int32_t h, std::vector<float> const& mask, int32_t mw, int32_t mh)
    {
        ForEach<None>(size_t(h), [&](size_t y, None&) {
            size_t const row = y * w * 3;
            for (int32_t x = 0; x < w; ++x)
            {
                float const m = At(mask.data(), mw, mh, (x + 0.5) * mw / w - 0.5, (double(y) + 0.5) * mh / h - 0.5);
                if (m >= 1) continue;
                for (size_t i = row + size_t(x) * 3, end = i + 3; i < end; ++i)
                    after[i] = m <= 0 ? before[i] : uint8_t(std::clamp(before[i] + (float(after[i]) - before[i]) * m + 0.5f, 0.0f, 255.0f));
            }
        });
    }
}
