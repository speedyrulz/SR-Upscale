#include "TouchMerge.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <tuple>
#include <utility>

#include "GrayStrokes.h" // kToneA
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

        srup_mask_step StepOf(int32_t kind, Size s)
        {
            srup_mask_step q{};
            q.size = sizeof(q), q.kind = kind, q.width = s.w, q.height = s.h;
            return q;
        }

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

        // Several of these in a row: more pixels, or, below 0, fewer.
        void Around(Mask& m, Size s, std::array<int32_t, 4> const& by, MaskSteps* card)
        {
            if (card)
            {
                srup_mask_step q = StepOf(SRUP_MASK_AROUND, s);
                std::copy(by.begin(), by.end(), q.numbers);
                Mask out(m.size());
                q.mask = m.data(), q.out_mask = out.data();
                if (card->Do(q)) return m.swap(out);
            }
            for (int32_t const n : by) n < 0 ? Shrink(m, s, -n) : Grow(m, s, n);
        }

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
        Mask Closed(Mask const& m, Size s, double r, MaskSteps* card = nullptr)
        {
            if (card)
            {
                srup_mask_step q = StepOf(SRUP_MASK_CLOSE, s);
                Mask out(s.N());
                q.numbers[0] = r, q.mask = m.data(), q.out_mask = out.data();
                if (card->Do(q)) return out;
            }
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
        std::vector<float> Faded(Mask const& m, Size s, MaskSteps* card = nullptr)
        {
            float const feather = float(5 * std::max(s.w, s.h) / 1024.0);
            if (card)
            {
                srup_mask_step q = StepOf(SRUP_MASK_FADE, s);
                std::vector<float> faded(s.N());
                q.numbers[0] = feather, q.mask = m.data(), q.out = faded.data();
                if (card->Do(q)) return faded;
            }
            std::vector<float> out = Distance2(m, s);
            for (float& v : out)
            {
                float const x = std::clamp(1 - std::sqrt(v) / feather, 0.0f, 1.0f);
                v = x * x * (3 - 2 * x);
            }
            return out;
        }

        // As the card has it.
        float Length(float a, float b) { return std::sqrt(a * a + b * b); }

        // What all pieces share.
        struct Change
        {
            Size s;
            double k = 1;              // of the sizes below, which are for a long side of 1024
            std::vector<float> da, db; // how a* and b* changed, smoothed, without what changed over all
            std::vector<float> oa, ob; // how they were, smoothed
            std::vector<float> d;      // the length of da, db
            MaskSteps* card = nullptr;
            uint64_t kept = 0;         // the number that these planes have on the card; 0: they are not there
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
                bool done = false;
                if (c.card)
                {
                    srup_mask_step q = StepOf(SRUP_MASK_VOTES, s);
                    double const by[]{double(c.Px(4)), -double(c.Px(4)), -double(c.Px(2)), double(c.Px(2)), least};
                    std::copy(std::begin(by), std::end(by), q.numbers);
                    q.plane = votes.data(), q.out_mask = one.data();
                    done = c.card->Do(q);
                }
                if (!done)
                {
                    for (int32_t y = 0; y < s.h; ++y)
                        for (int32_t x = 0; x < s.w; ++x)
                            one[size_t(y) * s.w + x] = At(votes.data(), kSide, kSide, (x + 0.5) * kSide / s.w - 0.5, (y + 0.5) * kSide / s.h - 0.5) > least;
                    Around(one, s, {c.Px(4), -c.Px(4), -c.Px(2), c.Px(2)}, nullptr);
                }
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
            Around(edge, s, {c.Px(2)}, c.card);
            std::vector<int32_t> label;
            std::vector<size_t> beyond(size_t(Label(beside, s, label)));
            for (size_t i = 0; i < beside.size(); ++i) beyond[label[i]] += beside[i] && !near[i];
            for (size_t i = 0; i < beside.size(); ++i)
                if (beside[i]) counts[i] = near[i] && (edge[i] || beyond[label[i]] < 40 * c.k * c.k);
        }

        // For each pixel the mean, or the largest, of the square of 2 r + 1 around it, as far as that is in the picture.
        template <class Fold> std::vector<float> Square(std::vector<float> const& of, Size s, int32_t r, Fold fold)
        {
            std::vector<float> mid(s.N()), out(s.N());
            for (int32_t y = 0; y < s.h; ++y)
                for (int32_t x = 0; x < s.w; ++x) mid[size_t(y) * s.w + x] = fold(of.data() + size_t(y) * s.w, 1, std::max(x - r, 0), std::min(x + r, s.w - 1));
            for (int32_t y = 0; y < s.h; ++y)
                for (int32_t x = 0; x < s.w; ++x) out[size_t(y) * s.w + x] = fold(mid.data() + x, s.w, std::max(y - r, 0), std::min(y + r, s.h - 1));
            return out;
        }
        float MeanOf(float const* v, int32_t step, int32_t from, int32_t to)
        {
            float sum = 0;
            for (int32_t i = from; i <= to; ++i) sum += v[size_t(i) * step];
            return sum / float(to - from + 1);
        }
        float MostOf(float const* v, int32_t step, int32_t from, int32_t to)
        {
            float most = v[size_t(from) * step];
            for (int32_t i = from + 1; i <= to; ++i) most = std::max(most, v[size_t(i) * step]);
            return most;
        }
        std::vector<float> SquareOn(MaskSteps* card, std::vector<float> const& of, Size s, int32_t r, bool most)
        {
            if (card)
            {
                srup_mask_step q = StepOf(SRUP_MASK_SQUARE, s);
                std::vector<float> out(s.N());
                q.numbers[0] = r, q.numbers[1] = most, q.plane = of.data(), q.out = out.data();
                if (card->Do(q)) return out;
            }
            return most ? Square(of, s, r, MostOf) : Square(of, s, r, MeanOf);
        }
        float Soft(float v, float lo, float hi)
        {
            float const x = std::clamp((v - lo) / (hi - lo), 0.0f, 1.0f);
            return x * x * (3 - 2 * x);
        }

        // How much of each pixel goes gray with one piece. `d`: how far its color moved, or, `alone`, how far it is from the tone.
        std::vector<float> GrayFor(std::vector<float> const& d, bool alone, PaintedPiece const& piece, PieceArea const& area, Size s, MaskSteps* card)
        {
            size_t const n = s.N();
            std::vector<float> under;
            for (size_t i = 0; i < n; ++i)
                if (piece[i]) under.push_back(d[i]);
            if (under.empty()) return std::vector<float>(n);
            float const M = std::max(8.0f, Median(under));
            std::vector<float> in(n, 1.0f);
            bool known = false;
            if (area.size() == size_t(kFillSide) * kFillSide)
            {
                std::vector<float> votes(area.size());
                for (size_t i = 0; i < votes.size(); ++i) votes[i] = float(std::popcount(uint32_t(area[i]))) / float(PiecePoints().size());
                std::vector<float> thing(n);
                size_t on = 0;
                Mask is(n);
                srup_mask_step q = StepOf(SRUP_MASK_VOTES, s);
                q.numbers[4] = 0.34f, q.plane = votes.data(), q.out_mask = is.data();
                if (!card || !card->Do(q))
                    for (int32_t y = 0; y < s.h; ++y)
                        for (int32_t x = 0; x < s.w; ++x)
                            is[size_t(y) * s.w + x] = At(votes.data(), kFillSide, kFillSide, (x + 0.5) * kFillSide / s.w - 0.5, (y + 0.5) * kFillSide / s.h - 0.5) > 0.34f;
                for (size_t i = 0; i < n; ++i) thing[i] = is[i], on += piece[i] && is[i];
                known = on > 0.3 * under.size(); // else it is about something else
                if (known) in = SquareOn(card, thing, s, 2, false);
            }
            // (Without it nothing ends at the edge of the thing but the change itself.)
            float const lo = (known ? 0.20f : 0.35f) + (alone ? 0.10f : 0), hi = (known ? 0.40f : 0.60f) + (alone ? 0.30f : 0), least = known ? 2.0f : 4.0f, all = known ? 5.0f : 8.0f;
            std::vector<float> out(n);
            Mask seen(n);
            for (size_t i = 0; i < n; ++i) out[i] = Soft(d[i] / M, lo, hi) * Soft(d[i], least, all) * in[i], seen[i] = out[i] > 0.3f;
            std::vector<int32_t> label;
            std::vector<uint8_t> touched(size_t(Label(seen, s, label)));
            for (size_t i = 0; i < n; ++i) touched[label[i]] |= piece[i];
            std::vector<float> own(n);
            for (size_t i = 0; i < n; ++i) own[i] = label[i] && touched[label[i]] ? 1.0f : 0.0f;
            own = SquareOn(card, own, s, 2, true);
            for (size_t i = 0; i < n; ++i) out[i] *= own[i];
            return out;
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
                Around(reach, s, {c.Px(10)}, c.card);
                for (size_t i = 0; i < n; ++i) reach[i] |= own[i];
            }
            if (Stopped(stop)) return {};

            // What went the same way there, and had no other color before; of the thing itself also what has the same color now, whatever it had.
            float const way = known ? 0.7f : 0.85f, far = known ? std::max(1.0f, 0.1f * M) : std::max(1.0f, 0.35f * M), other = known ? 6 + 0.7f * M : 4 + 0.6f * M;
            Mask same(n), counts(n);
            float const alike = 3 + 0.15f * M;
            bool done = false;
            if (c.card && c.kept)
            {
                srup_mask_step q = StepOf(SRUP_MASK_COUNTS, s);
                double const of[]{double(known), ma, mb, M, a0, b0, a1, b1, way, far, other, alike};
                std::copy(std::begin(of), std::end(of), q.numbers);
                q.kept = c.kept, q.mask = own.data(), q.other = thing.data(), q.out_mask = counts.data(), q.out_other = same.data();
                done = c.card->Do(q);
            }
            for (size_t i = 0; i < n && !done; ++i)
            {
                same[i] = c.da[i] * ma + c.db[i] * mb > way * c.d[i] * M;
                counts[i] = same[i] && c.d[i] > far && Length(c.oa[i] - a0, c.ob[i] - b0) < other;
                if (known && thing[i] && c.d[i] > far && Length(c.oa[i] + c.da[i] - a1, c.ob[i] + c.db[i] - b1) < alike) same[i] = counts[i] = 1;
                if (own[i]) counts[i] = 1; // what is painted is taken in any case
            }
            if (known) EndAtOutline(counts, own, thing, reach, c);
            Mask joined = counts;
            Around(joined, s, {1, -1}, c.card);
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
            Around(whole, s, {c.Px(2), -c.Px(2)}, c.card);
            for (size_t i = 0; i < n; ++i) whole[i] |= taken[i];
            if (known)
            {
                Mask const wide = Closed(taken, s, 12 * c.k, c.card);
                Mask against(n);
                for (size_t i = 0; i < n; ++i) against[i] = c.d[i] > 1.5f && !counts[i];
                Around(against, s, {-1, 1}, c.card);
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

    std::vector<PaintedPiece> PiecesOf(std::vector<float> const& painted, int32_t w, int32_t h, std::vector<PlaneColor> const& colors, std::vector<size_t>* colorOf)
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
        if (colorOf)
            for (size_t k = 0; k < pieces.size(); ++k) colorOf->push_back(found[order[k]].color);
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

    namespace
    {
    // How the picture changed with these pieces.
    Change ChangeOf(float const* before, float const* after, int32_t w, int32_t h, std::vector<PaintedPiece> const& pieces, std::vector<PieceArea> const& areas, StopAsked const& stop, MaskSteps* card)
    {
        Change c;
        c.s = {w, h};
        c.card = card;
        c.k = std::max(w, h) / 1024.0;
        size_t const n = c.s.N();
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
                srup_mask_step q = StepOf(SRUP_MASK_FAR, c.s);
                q.numbers[0] = 100 * c.k, q.mask = strokes.data(), q.out_mask = rest.data();
                if (!card || !card->Do(q))
                {
                    std::vector<float> const away = Distance2(strokes, c.s);
                    float const from = float(100 * c.k * (100 * c.k));
                    for (size_t i = 0; i < n; ++i) rest[i] = away[i] > from;
                }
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
        if (card)
        {
            std::vector<float> all(4 * n), out(5 * n);
            for (size_t i = 0; i < planes.size(); ++i) std::copy(planes[i]->begin(), planes[i]->end(), all.begin() + ptrdiff_t(i * n));
            srup_mask_step q = StepOf(SRUP_MASK_CHANGE, c.s);
            q.numbers[0] = 2 * c.k, q.plane = all.data(), q.out = out.data();
            if (card->Do(q))
            {
                for (size_t i = 0; i < planes.size(); ++i) std::copy_n(out.begin() + ptrdiff_t(i * n), n, planes[i]->begin());
                std::copy_n(out.begin() + ptrdiff_t(4 * n), n, c.d.begin());
                c.kept = q.kept;
                return c;
            }
        }
        ForEach<None>(planes.size(), [&](size_t i, None&) { Smooth(planes[i]->data(), c.s, 2 * c.k); }, stop);
        for (size_t i = 0; i < n; ++i) c.d[i] = Length(c.da[i], c.db[i]);
        return c;
    }
    }

    std::vector<float> MergeMask(float const* before, float const* after, int32_t w, int32_t h, std::vector<PaintedPiece> const& pieces, std::vector<PieceArea> const& areas,
                                 StopAsked const& stop, MaskSteps* card)
    {
        size_t const n = Size{w, h}.N();
        if (pieces.empty()) return std::vector<float>(n);
        Change const c = ChangeOf(before, after, w, h, pieces, areas, stop, card);
        if (Stopped(stop)) return {};

        std::vector<Mask> taken(pieces.size());
        ForEach<None>(pieces.size(), [&](size_t i, None&) { taken[i] = TakenFor(c, pieces[i], i < areas.size() ? areas[i] : PieceArea(), stop); }, stop);
        if (Stopped(stop)) return {};
        Mask all(n);
        for (Mask const& m : taken)
            for (size_t i = 0; i < m.size(); ++i) all[i] |= m[i];
        return Faded(all, c.s, card);
    }

    LaidInOrder LayInOrder(float const* plain, float const* colored, float const* without, float const* with, int32_t w, int32_t h, std::vector<LaidPiece> const& pieces,
                           std::vector<PieceArea> const& areas, StopAsked const& stop, bool apart, MaskSteps* card)
    {
        Size const s{w, h};
        size_t const n = s.N();
        auto const area = [&](size_t i) { return i < areas.size() ? areas[i] : PieceArea(); };
        std::vector<size_t> grays, colors;
        for (size_t i = 0; i < pieces.size(); ++i) (pieces[i].gray ? grays : colors).push_back(i);

        // Whether pieces[later] lies on what an earlier one of the other kind took: a fifth of it is enough.
        auto const on = [&](size_t later, std::vector<float> const& took) {
            size_t all = 0, there = 0;
            for (size_t i = 0; i < n; ++i)
                if (pieces[later].covers[i]) ++all, there += took[i] > 0.5f;
            return there * 5 >= all;
        };
        std::vector<PaintedPiece> took(apart ? pieces.size() : 0); // what each has for itself
        std::vector<size_t> leader(pieces.size()); // the piece at which its layer is
        for (size_t i = 0; i < pieces.size(); ++i) leader[i] = i;
        std::vector<std::vector<float>> taken(pieces.size()); // for each piece; of those in color of one turn together, at the first of them
        if (!grays.empty())
        {
            std::vector<float> d(n);
            for (size_t i = 0; i < n; ++i) d[i] = std::hypot(with[i] - (without ? without[i] : kToneA), with[n + i] - (without ? without[n + i] : kToneB));
            d = SquareOn(card, d, s, 1, false);
            ForEach<None>(grays.size(), [&](size_t i, None&) { taken[grays[i]] = GrayFor(d, !without, pieces[grays[i]].covers, area(grays[i]), s, card); }, stop);
            if (Stopped(stop)) return {};
        }
        if (!colors.empty())
        {
            std::vector<PaintedPiece> covers;
            std::vector<PieceArea> things;
            for (size_t const i : colors) covers.push_back(pieces[i].covers), things.push_back(area(i));
            Change const c = ChangeOf(plain, colored, w, h, covers, things, stop, card);
            if (Stopped(stop)) return {};
            std::vector<Mask> masks(colors.size());
            ForEach<None>(colors.size(), [&](size_t i, None&) { masks[i] = TakenFor(c, covers[i], things[i], stop); }, stop);
            if (Stopped(stop)) return {};
            for (size_t k = 0; k < colors.size(); ++k)
                for (size_t const g : grays)
                    if (pieces[g].turn < pieces[colors[k]].turn && !masks[k].empty() && !on(colors[k], taken[g]))
                        for (size_t i = 0; i < n; ++i) masks[k][i] &= taken[g][i] <= 0.5f;
            for (size_t k = 0; apart && k < colors.size(); ++k) took[colors[k]] = masks[k];
            for (size_t k = 0; k < colors.size(); ++k)
            {
                if (masks[k].empty()) continue; // it is with an earlier one
                for (size_t j = k + 1; j < colors.size(); ++j)
                {
                    if (pieces[colors[j]].turn != pieces[colors[k]].turn) continue;
                    for (size_t i = 0; i < n; ++i) masks[k][i] |= masks[j][i];
                    masks[j].clear();
                    leader[colors[j]] = colors[k];
                }
                taken[colors[k]] = Faded(masks[k], s, card);
                for (size_t const g : grays)
                    if (pieces[g].turn > pieces[colors[k]].turn && !on(g, taken[colors[k]]))
                        for (size_t i = 0; i < n; ++i) taken[g][i] *= 1 - taken[colors[k]][i];
            }
        }

        std::vector<size_t> order;
        for (size_t i = 0; i < pieces.size(); ++i)
            if (!taken[i].empty()) order.push_back(i);
        std::stable_sort(order.begin(), order.end(), [&](size_t p, size_t q) { return pieces[p].turn < pieces[q].turn; });
        LaidInOrder out{std::vector<float>(plain, plain + 2 * n), std::vector<float>(n), std::vector<float>(n)};
        if (apart)
        {
            std::vector<int32_t> at(pieces.size(), -1);
            for (size_t k = 0; k < order.size(); ++k)
            {
                LaidPiece const& p = pieces[order[k]];
                if (p.gray && k > 0 && pieces[order[k - 1]].gray && pieces[order[k - 1]].turn == p.turn)
                    for (size_t i = 0; i < n; ++i) out.layers.back().mask[i] = std::max(out.layers.back().mask[i], taken[order[k]][i]);
                else out.layers.push_back({std::move(taken[order[k]]), p.gray});
                at[order[k]] = int32_t(out.layers.size()) - 1;
            }
            out.things = std::move(took);
            for (size_t const i : leader) out.layer.push_back(at[i]);
            return out;
        }
        std::vector<float> most(n); // of the gray ones of one turn
        for (size_t k = 0; k < order.size(); ++k)
        {
            LaidPiece const& p = pieces[order[k]];
            std::vector<float> const& m = taken[order[k]];
            for (size_t i = 0; i < n; ++i) out.mask[i] = std::max(out.mask[i], m[i]);
            if (!p.gray)
            {
                std::vector<float> to(colored, colored + 2 * n);
                MergePlanes(out.planes.data(), to.data(), m);
                out.planes = std::move(to);
                for (size_t i = 0; i < n; ++i) out.gray[i] *= 1 - m[i];
                continue;
            }
            for (size_t i = 0; i < n; ++i) most[i] = std::max(most[i], m[i]);
            if (k + 1 < order.size() && pieces[order[k + 1]].gray && pieces[order[k + 1]].turn == p.turn) continue;
            for (size_t i = 0; i < n; ++i)
                if (most[i] > 0) out.planes[i] *= 1 - most[i], out.planes[n + i] *= 1 - most[i], out.gray[i] = std::max(out.gray[i], most[i]);
            std::fill(most.begin(), most.end(), 0.0f);
        }
        return out;
    }

    namespace
    {
    // How well the points of a piece agree on an area: the overlap of what each of them says with what they say together, of the one in the middle and of a
    // poor one.
    struct Agreement
    {
        float middle = 0, poor = 0;
    };
    Agreement AgreementOn(PieceArea const& area)
    {
        constexpr size_t kPoints = std::tuple_size_v<PiecePoints>;
        std::array<size_t, kPoints> both{}, any{};
        for (uint16_t const said : area)
        {
            if (!said) continue;
            bool const in = std::popcount(uint32_t(said)) > 0.34 * kPoints;
            for (size_t k = 0; k < kPoints; ++k)
            {
                bool const own = said >> k & 1;
                both[k] += own && in, any[k] += own || in;
            }
        }
        std::array<float, kPoints> of{};
        for (size_t k = 0; k < kPoints; ++k) of[k] = any[k] ? float(both[k]) / float(any[k]) : 0.0f;
        std::sort(of.begin(), of.end());
        return {of[kPoints / 2], of[2]};
    }
    }

    namespace
    {
    // The mean of the square of 2 r + 1 around each pixel, as far as that is in the picture.
    void BoxMean(std::vector<float>& v, Size s, int32_t r)
    {
        std::vector<float> mid(s.N());
        for (int32_t y = 0; y < s.h; ++y)
        {
            float const* const from = v.data() + size_t(y) * s.w;
            double sum = 0;
            for (int32_t x = 0; x < std::min(r, s.w); ++x) sum += from[x];
            for (int32_t x = 0; x < s.w; ++x)
            {
                if (x + r < s.w) sum += from[x + r];
                if (x - r > 0) sum -= from[x - r - 1];
                mid[size_t(y) * s.w + x] = float(sum / (std::min(x + r, s.w - 1) - std::max(x - r, 0) + 1));
            }
        }
        std::vector<double> sums(size_t(s.w));
        auto const add = [&](int32_t y, double sign) {
            for (int32_t x = 0; x < s.w; ++x) sums[x] += sign * mid[size_t(y) * s.w + x];
        };
        for (int32_t y = 0; y < std::min(r, s.h); ++y) add(y, 1);
        for (int32_t y = 0; y < s.h; ++y)
        {
            if (y + r < s.h) add(y + r, 1);
            if (y - r > 0) add(y - r - 1, -1);
            double const n = std::min(y + r, s.h - 1) - std::max(y - r, 0) + 1;
            for (int32_t x = 0; x < s.w; ++x) v[size_t(y) * s.w + x] = float(sums[x] / n);
        }
    }

    // A rough mask, with its outline where the photo has an edge near by: a guided filter with the photo's colors (He et al.), its result made steeper.
    // Farther from the outline than its reach it is the mask. Laid into `out` where that is less.
    void LayAlongEdges(Mask const& thing, std::vector<float> const& photo, Size s, int32_t r, std::vector<float>& out, MaskSteps* card = nullptr)
    {
        int32_t x0 = s.w, y0 = s.h, x1 = -1, y1 = -1;
        for (int32_t y = 0; y < s.h; ++y)
            for (int32_t x = 0; x < s.w; ++x)
                if (thing[size_t(y) * s.w + x]) x0 = std::min(x0, x), x1 = std::max(x1, x), y0 = std::min(y0, y), y1 = std::max(y1, y);
        if (x1 < 0) return;
        x0 = std::max(x0 - 3 * r, 0), y0 = std::max(y0 - 3 * r, 0), x1 = std::min(x1 + 3 * r + 1, s.w), y1 = std::min(y1 + 3 * r + 1, s.h);
        Size const part{x1 - x0, y1 - y0};
        size_t const n = part.N();
        if (card)
        {
            std::vector<float> colors(3 * n), made(n);
            Mask on(n);
            for (int32_t y = 0; y < part.h; ++y)
            {
                size_t const at = size_t(y + y0) * s.w + x0, to = size_t(y) * part.w;
                std::copy_n(photo.begin() + ptrdiff_t(3 * at), 3 * size_t(part.w), colors.begin() + ptrdiff_t(3 * to));
                std::copy_n(thing.begin() + ptrdiff_t(at), part.w, on.begin() + ptrdiff_t(to));
            }
            srup_mask_step q = StepOf(SRUP_MASK_EDGES, part);
            q.numbers[0] = r, q.plane = colors.data(), q.mask = on.data(), q.out = made.data();
            if (card->Do(q))
            {
                for (int32_t y = 0; y < part.h; ++y)
                    for (int32_t x = 0; x < part.w; ++x)
                    {
                        float& to = out[size_t(y + y0) * s.w + x + x0];
                        to = std::max(to, made[size_t(y) * part.w + x]);
                    }
                return;
            }
        }
        // 0..2: the photo; 3: the mask; 4..9: rr rg rb gg gb bb; 10..12: each color times the mask.
        std::array<std::vector<float>, 13> v;
        std::array<std::vector<float>, 3> rgb;
        Mask in(n);
        for (auto& plane : v) plane.resize(n);
        for (int32_t y = 0; y < part.h; ++y)
            for (int32_t x = 0; x < part.w; ++x)
            {
                size_t const i = size_t(y) * part.w + x, at = size_t(y + y0) * s.w + x + x0;
                float const *const c = &photo[3 * at], m = thing[at] ? 1.0f : 0.0f;
                in[i] = thing[at];
                v[0][i] = c[0], v[1][i] = c[1], v[2][i] = c[2], v[3][i] = m;
                v[4][i] = c[0] * c[0], v[5][i] = c[0] * c[1], v[6][i] = c[0] * c[2], v[7][i] = c[1] * c[1], v[8][i] = c[1] * c[2], v[9][i] = c[2] * c[2];
                v[10][i] = c[0] * m, v[11][i] = c[1] * m, v[12][i] = c[2] * m;
            }
        for (size_t k = 0; k < 3; ++k) rgb[k] = v[k];
        ForEach<None>(v.size(), [&](size_t k, None&) { BoxMean(v[k], part, r); });
        for (size_t i = 0; i < n; ++i)
        {
            constexpr double kEven = 1e-4;
            double const R = v[0][i], G = v[1][i], B = v[2][i], m = v[3][i];
            double const rr = v[4][i] - R * R + kEven, rg = v[5][i] - R * G, rb = v[6][i] - R * B, gg = v[7][i] - G * G + kEven, gb = v[8][i] - G * B, bb = v[9][i] - B * B + kEven;
            double const p = v[10][i] - R * m, q = v[11][i] - G * m, t = v[12][i] - B * m;
            double const a = gg * bb - gb * gb, b = rb * gb - rg * bb, c = rg * gb - rb * gg, d = rr * bb - rb * rb, e = rg * rb - rr * gb, f = rr * gg - rg * rg;
            double const by = 1 / std::max(rr * a + rg * b + rb * c, 1e-18);
            double const ar = (a * p + b * q + c * t) * by, ag = (b * p + d * q + e * t) * by, ab = (c * p + e * q + f * t) * by;
            v[0][i] = float(ar), v[1][i] = float(ag), v[2][i] = float(ab), v[3][i] = float(m - ar * R - ag * G - ab * B);
        }
        ForEach<None>(4, [&](size_t k, None&) { BoxMean(v[k], part, r); });
        std::vector<float> const outside = Distance2(in, part);
        for (uint8_t& one : in) one = !one;
        std::vector<float> const inside = Distance2(in, part);
        float const far2 = float(r) * float(r);
        for (int32_t y = 0; y < part.h; ++y)
            for (int32_t x = 0; x < part.w; ++x)
            {
                size_t const i = size_t(y) * part.w + x;
                float const said = v[0][i] * rgb[0][i] + v[1][i] * rgb[1][i] + v[2][i] * rgb[2][i] + v[3][i];
                float const m = outside[i] > far2 ? 0.0f : inside[i] > far2 ? 1.0f : std::clamp((said - 0.3f) / 0.4f, 0.0f, 1.0f);
                float& to = out[size_t(y + y0) * s.w + x + x0];
                to = std::max(to, m);
            }
    }
    }

    std::vector<PaintedPiece> ApartPieces(PaintedPiece const& piece, int32_t w, int32_t h, size_t most)
    {
        std::vector<int32_t> label;
        size_t const count = size_t(Label(Mask(piece.begin(), piece.end()), {w, h}, label)) - 1;
        if (count < 2 || most < 2) return {piece};
        std::vector<PaintedPiece> out(std::min(count, most), PaintedPiece(piece.size()));
        for (size_t i = 0; i < label.size(); ++i)
            if (label[i]) out[std::min(size_t(label[i]) - 1, out.size() - 1)][i] = 1;
        return out;
    }

    bool LimitLayer(std::vector<float>& layer, int32_t w, int32_t h, std::vector<LayerPiece> const& pieces, std::vector<PieceArea> const& areas, StopAsked const& stop,
                    std::vector<float> const& photo, MaskSteps* card, MaskEdge const& edge)
    {
        constexpr size_t kArea = size_t(kFillSide) * kFillSide, kSizes = 3;
        Change c;
        c.s = {w, h};
        c.k = std::max(w, h) / 1024.0;
        c.card = card;
        size_t const n = c.s.N();
        if (!n || layer.size() < 3 * n || pieces.empty()) return true;
        float const* const weight = layer.data() + 2 * n;
        Mask reach(n);
        bool const seen = photo.size() == 3 * n;
        std::vector<float> along(n);
        for (size_t p = 0; p < pieces.size(); ++p)
        {
            if (Stopped(stop)) return false;
            PaintedPiece const& own = pieces[p].covers;
            size_t const all = size_t(std::count_if(own.begin(), own.end(), [](uint8_t v) { return v != 0; }));
            if (!all) continue;
            Mask thing(own.begin(), own.end());
            bool known = pieces[p].filled;
            if (!known)
            {
                known = p < areas.size() && areas[p].size() == kSizes * kArea;
                if (known)
                {
                    std::array<PieceArea, kSizes> of;
                    std::array<Mask, kSizes> is;
                    std::array<float, kSizes> holds{}; // so much of the piece
                    for (size_t i = 0; i < kSizes; ++i) of[i].assign(areas[p].begin() + ptrdiff_t(i * kArea), areas[p].begin() + ptrdiff_t((i + 1) * kArea));
                    auto const look = [&](size_t i) {
                        is[i] = ThingOf(of[i], own, c);
                        size_t on = 0;
                        for (size_t k = 0; k < n; ++k) on += own[k] && is[i][k];
                        holds[i] = float(on) / float(all);
                    };
                    Agreement const small = AgreementOn(of[0]), middle = AgreementOn(of[1]);
                    size_t pick = 1;
                    if (small.middle >= 0.95f && small.poor >= 0.9f && small.middle >= middle.middle + 0.08f)
                        if (look(0); holds[0] >= 0.85f) pick = 0;
                    if (pick == 1)
                        if (look(1); holds[1] < 0.7f)
                            if (look(2); holds[2] >= holds[1] + 0.18f) pick = 2;
                    known = holds[pick] > 0.3f; // else it is about something else
                    if (known)
                        for (size_t k = 0; k < n; ++k) thing[k] |= is[pick][k];
                }
                if (!known)
                {
                    Mask colored(n);
                    for (size_t k = 0; k < n; ++k) colored[k] = own[k] || weight[k] > 0.05f;
                    std::vector<int32_t> label;
                    std::vector<uint8_t> touched(size_t(Label(colored, c.s, label)));
                    for (size_t k = 0; k < n; ++k) touched[label[k]] |= own[k] != 0;
                    for (size_t k = 0; k < n; ++k) thing[k] |= label[k] && touched[label[k]];
                }
            }
            if (known && seen)
            {
                LayAlongEdges(thing, photo, c.s, c.Px(8), along, card);
                for (size_t k = 0; k < n; ++k)
                    if (own[k]) along[k] = 1;
                continue;
            }
            // (The network's outline is a little rough; the layer's own is the finer one.)
            Around(thing, c.s, {c.Px(3)}, card);
            for (size_t k = 0; k < n; ++k) reach[k] |= thing[k];
        }
        std::vector<float> m = Faded(reach, c.s, card);
        for (size_t k = 0; k < n; ++k) m[k] = std::max(m[k], along[k]);
        if (!edge.Automatic()) // else as the photo's own edges are
        {
            float const by = std::max(edge.grow, 0.0f) * float(c.k), fade = std::max((edge.feather < 0 ? 5 : edge.feather) * float(c.k), 1e-3f);
            Mask full(n);
            for (size_t k = 0; k < n; ++k) full[k] = m[k] >= 0.5f;
            std::vector<float> const way = Distance2(full, c.s);
            for (size_t k = 0; k < n; ++k)
            {
                float const x = std::clamp((by + fade - std::sqrt(way[k])) / fade, 0.0f, 1.0f), wide = x * x * (3 - 2 * x);
                m[k] = edge.feather < 0 ? std::max(m[k], wide) : wide;
            }
        }
        for (size_t plane = 0; plane < 3; ++plane)
            for (size_t k = 0; k < n; ++k)
                if (m[k] < 1) layer[plane * n + k] *= m[k];
        return true;
    }

    std::vector<float> AroundMask(std::vector<float> const& mask, int32_t w, int32_t h, MaskSteps* card)
    {
        Mask any(mask.size());
        for (size_t i = 0; i < any.size(); ++i) any[i] = mask[i] > 0;
        return Faded(any, {w, h}, card);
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

    void TakeColorOut(uint8_t* picture, int32_t w, int32_t h, std::vector<float> const& mask, int32_t mw, int32_t mh)
    {
        std::array<float, 256> light; // of a value of sRGB
        for (size_t v = 0; v < light.size(); ++v)
        {
            float const c = v / 255.0f;
            light[v] = c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
        }
        ForEach<None>(size_t(h), [&](size_t y, None&) {
            uint8_t* px = picture + y * w * 3;
            for (int32_t x = 0; x < w; ++x, px += 3)
            {
                float const m = std::min(At(mask.data(), mw, mh, (x + 0.5) * mw / w - 0.5, (double(y) + 0.5) * mh / h - 0.5), 1.0f);
                if (m <= 0 || (px[0] == px[1] && px[1] == px[2])) continue;
                float const Y = 0.2126f * light[px[0]] + 0.7152f * light[px[1]] + 0.0722f * light[px[2]];
                float const gray = 255 * (Y <= 0.0031308f ? 12.92f * Y : 1.055f * std::pow(Y, 1 / 2.4f) - 0.055f);
                for (size_t c = 0; c < 3; ++c) px[c] = uint8_t(std::clamp(px[c] + (gray - px[c]) * m + 0.5f, 0.0f, 255.0f));
            }
        });
    }
}
