#include "SoftParts.h"

#include "Team.h"

#include <emmintrin.h> // four at a time: every x64 processor has it, so the outcome is the same everywhere

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <set>
#include <stdexcept>

namespace srup_app
{
    namespace
    {
        constexpr size_t kThreads = 4;
        constexpr int32_t kRows = 64; // for one thread at a time

        constexpr double kPhotoBlur = 0.8;                   // from this on a head is out of focus in the photo, ...
        constexpr double kTwiceBlur = 0.5, kSharpened = 1.6; // ... and flagged when the 2x upscale has more than this, and so many times what the 4x one has
        constexpr double kAround = 12;                       // pixels of the photo around a flagged head whose tiles are laid
        constexpr int32_t kSeam = 24;                        // cells in which one tile goes over into the next
        constexpr int32_t kFadeNone = 6, kFadeFull = 24;     // cells from what no tile covers
        constexpr float kPart = 0.25f;                       // a connected part has more than this
        constexpr int32_t kWiden = 6;                        // cells, each way
        constexpr double kNearSigma = 2;
        constexpr int32_t kMargin = 9;                       // more than the reach of that blur
        constexpr int32_t kShared = 8;                       // so many cells each way two tiles must share for one to call for the other
        constexpr float kSeen = 1.5f;                        // levels of detail that differ: more than this shows, ...
        constexpr int64_t kOneIn = 10;                       // ... and more than one cell in so many calls for the next tile
        constexpr float kLeast = 0.004f;                     // less is nothing: not one step of 8 bits
        constexpr double kToneSigma = 16, kColorSigma = 1;

        int32_t Right(PixelRect const& r) { return r.x + r.w; }
        int32_t Bottom(PixelRect const& r) { return r.y + r.h; }
        PixelRect Common(PixelRect const& a, PixelRect const& b)
        {
            int32_t const x = std::max(a.x, b.x), y = std::max(a.y, b.y), x1 = std::min(Right(a), Right(b)), y1 = std::min(Bottom(a), Bottom(b));
            return x < x1 && y < y1 ? PixelRect{x, y, x1 - x, y1 - y} : PixelRect{};
        }
        PixelRect Grown(PixelRect const& r, int32_t by, PixelRect const& within) { return Common({r.x - by, r.y - by, r.w + 2 * by, r.h + 2 * by}, within); }
        size_t Count(PixelRect const& r) { return size_t(r.w) * size_t(r.h); }
        size_t At(PixelRect const& r, int32_t x, int32_t y) { return size_t(y - r.y) * size_t(r.w) + size_t(x - r.x); }

        void Rows(Team& team, int32_t h, std::function<void(int32_t, int32_t)> const& fn)
        {
            team.Run(size_t((h + kRows - 1) / kRows), [&](size_t band) { fn(int32_t(band) * kRows, std::min(h, (int32_t(band) + 1) * kRows)); });
        }

        void AddBoth(float* to, float const* a, float const* b, float v, size_t n) // to += v * (a + b)
        {
            __m128 const share = _mm_set1_ps(v);
            size_t i = 0;
            for (; i + 4 <= n; i += 4) _mm_storeu_ps(to + i, _mm_add_ps(_mm_loadu_ps(to + i), _mm_mul_ps(share, _mm_add_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)))));
            for (; i < n; ++i) to[i] += v * (a[i] + b[i]);
        }
        void Least(float* to, float const* a, float const* b, float more, size_t n) // to = the least of to, a + more, b + more
        {
            __m128 const plus = _mm_set1_ps(more);
            size_t i = 0;
            for (; i + 4 <= n; i += 4) _mm_storeu_ps(to + i, _mm_min_ps(_mm_loadu_ps(to + i), _mm_add_ps(plus, _mm_min_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)))));
            for (; i < n; ++i) to[i] = std::min(to[i], more + std::min(a[i], b[i]));
        }

        // A Gaussian in place, 4 sigma far. Past the edge: the picture mirrored, or nothing.
        void Soften(std::vector<float>& v, int32_t w, int32_t h, double sigma, bool mirror, Team& team)
        {
            int32_t const reach = int32_t(4 * sigma + 0.5);
            std::vector<double> exact(size_t(reach) + 1);
            double all = 0;
            for (int32_t i = 0; i <= reach; ++i) all += (i ? 2 : 1) * (exact[size_t(i)] = std::exp(-0.5 * i * i / (sigma * sigma)));
            std::vector<float> weights;
            for (double const e : exact) weights.push_back(float(e / all));
            auto const mirrored = [](int32_t i, int32_t n) { // (a picture can be smaller than the reach)
                i = ((i % (2 * n)) + 2 * n) % (2 * n);
                return i < n ? i : 2 * n - 1 - i;
            };
            size_t const n = size_t(w);
            std::vector<float> down(v.size());
            std::vector<float> const none(mirror ? 0 : n);
            Rows(team, h, [&](int32_t y0, int32_t y1) {
                auto const row = [&](int32_t y) { return y >= 0 && y < h ? v.data() + size_t(y) * n : mirror ? v.data() + size_t(mirrored(y, h)) * n : none.data(); };
                for (int32_t y = y0; y < y1; ++y)
                {
                    float* const to = down.data() + size_t(y) * n;
                    float const* const middle = row(y);
                    for (size_t i = 0; i < n; ++i) to[i] = middle[i] * weights[0];
                    for (int32_t k = 1; k <= reach; ++k) AddBoth(to, row(y - k), row(y + k), weights[size_t(k)], n);
                }
            });
            Rows(team, h, [&](int32_t y0, int32_t y1) {
                std::vector<float> wide(n + 2 * size_t(reach));
                float* const middle = wide.data() + reach;
                for (int32_t y = y0; y < y1; ++y)
                {
                    float const* const from = down.data() + size_t(y) * n;
                    std::copy(from, from + n, middle);
                    for (int32_t k = 1; mirror && k <= reach; ++k) *(middle - k) = from[mirrored(-k, w)], middle[w - 1 + k] = from[mirrored(w - 1 + k, w)];
                    float* const to = v.data() + size_t(y) * n;
                    for (size_t i = 0; i < n; ++i) to[i] = middle[i] * weights[0];
                    for (int32_t k = 1; k <= reach; ++k) AddBoth(to, middle - k, middle + k, weights[size_t(k)], n);
                }
            });
        }

        // 1 for each cell with a 1 at most `by` cells away, each way
        void Widen(std::vector<uint8_t>& v, int32_t w, int32_t h, int32_t by, Team& team)
        {
            size_t const n = size_t(w);
            std::vector<uint8_t> across(v.size());
            Rows(team, h, [&](int32_t y0, int32_t y1) {
                std::vector<uint8_t> wide(n + 2 * size_t(by));
                for (int32_t y = y0; y < y1; ++y)
                {
                    std::copy_n(v.data() + size_t(y) * n, n, wide.data() + by);
                    uint8_t* const to = across.data() + size_t(y) * n;
                    for (int32_t k = 0; k <= 2 * by; ++k)
                    {
                        uint8_t const* const from = wide.data() + k;
                        for (size_t i = 0; i < n; ++i) to[i] |= from[i];
                    }
                }
            });
            Rows(team, h, [&](int32_t y0, int32_t y1) {
                for (int32_t y = y0; y < y1; ++y)
                    for (int32_t k = std::max(y - by, 0); k <= std::min(y + by, h - 1); ++k)
                    {
                        uint8_t* const to = v.data() + size_t(y) * n;
                        uint8_t const* const from = across.data() + size_t(k) * n;
                        for (size_t i = 0; i < n; ++i) to[i] |= from[i];
                    }
            });
        }

        // ---- the laid tiles together ----

        struct Laid
        {
            PixelRect cells;
            SoftSeen const* seen;
        };
        struct Sheet
        {
            PixelRect at;                    // around all laid tiles, with a margin where the photo goes on
            std::vector<float> mask, grain;  // the means of the tiles, which go over into each other
            std::vector<float> cover;        // above 0: a tile is there
            std::vector<float> fade;         // toward cells that no tile covers
            std::vector<float> chosen;        // what hangs together with a flagged head, softened: 1, and 0 far from it; empty: nothing does
            float Whole(size_t i) const { return chosen.empty() ? 0.0f : mask[i] * chosen[i]; } // without the fade
        };

        void Merge(Sheet& s, std::vector<Laid> const& laid, PixelRect const& grid, bool grain, Team& team)
        {
            s.mask.assign(Count(s.at), 0.0f), s.cover.assign(Count(s.at), 0.0f);
            if (grain) s.grain.assign(Count(s.at), 0.0f);
            // The way from 0 to 1 at the sides of a tile; the edge of the photo is none
            auto const ramp = [](int32_t from, int32_t n, int32_t end) {
                std::vector<float> out(size_t(n), 1.0f);
                for (int32_t i = 0; i < std::min(n, kSeam); ++i)
                {
                    float const v = float((i + 0.5) / kSeam);
                    if (from > 0) out[size_t(i)] = std::min(out[size_t(i)], v);
                    if (from + n < end) out[size_t(n - 1 - i)] = std::min(out[size_t(n - 1 - i)], v);
                }
                return out;
            };
            std::vector<std::vector<float>> across, down;
            for (Laid const& t : laid) across.push_back(ramp(t.cells.x, t.cells.w, grid.w)), down.push_back(ramp(t.cells.y, t.cells.h, grid.h));
            Rows(team, s.at.h, [&](int32_t y0, int32_t y1) {
                for (size_t k = 0; k < laid.size(); ++k) // in order: sums of floats depend on it
                {
                    PixelRect const& c = laid[k].cells;
                    for (int32_t y = std::max(s.at.y + y0, c.y); y < std::min(s.at.y + y1, Bottom(c)); ++y)
                    {
                        float const *const m = laid[k].seen->mask.data() + At(c, c.x, y), *const share = across[k].data();
                        float const most = down[k][size_t(y - c.y)], g = laid[k].seen->grain;
                        size_t const at = At(s.at, c.x, y);
                        float *const mask = s.mask.data() + at, *const cover = s.cover.data() + at;
                        for (int32_t i = 0; i < c.w; ++i)
                        {
                            float const v = std::min(share[i], most);
                            mask[i] += v * m[i], cover[i] += v;
                        }
                        if (float* const to = grain ? s.grain.data() + at : nullptr)
                            for (int32_t i = 0; i < c.w; ++i) to[i] += std::min(share[i], most) * g;
                    }
                }
                for (size_t i = size_t(y0) * s.at.w; i < size_t(y1) * s.at.w; ++i)
                {
                    if (!(s.cover[i] > 0)) continue;
                    s.mask[i] /= s.cover[i];
                    if (grain) s.grain[i] /= s.cover[i];
                }
            });
        }

        // 0 up to kFadeNone cells from the nearest one without a tile, 1 from kFadeFull on
        void Fade(Sheet& s, Team& team)
        {
            size_t const n = size_t(s.at.w);
            constexpr float kFar = float(kFadeFull);
            std::vector<float> up(Count(s.at)); // how far it is in the column
            for (int32_t y = 0; y < s.at.h; ++y)
            {
                float const* const cover = s.cover.data() + size_t(y) * n;
                float* const to = up.data() + size_t(y) * n;
                for (size_t i = 0; i < n; ++i) to[i] = !(cover[i] > 0) ? 0.0f : y ? std::min(kFar, *(to + i - n) + 1) : kFar;
            }
            for (int32_t y = s.at.h - 1; y-- > 0;)
            {
                float* const to = up.data() + size_t(y) * n;
                Least(to, to + n, to + n, 1.0f, n);
            }
            s.fade.assign(Count(s.at), 1.0f);
            Rows(team, s.at.h, [&](int32_t y0, int32_t y1) {
                std::vector<float> wide(n + 2 * kFadeFull, kFar * kFar), best(n);
                for (int32_t y = y0; y < y1; ++y)
                {
                    float const* const from = up.data() + size_t(y) * n;
                    if (std::all_of(from, from + n, [&](float v) { return v == kFar; })) continue;
                    float* const middle = wide.data() + kFadeFull;
                    for (size_t i = 0; i < n; ++i) best[i] = middle[i] = from[i] * from[i];
                    for (int32_t k = 1; k < kFadeFull; ++k) Least(best.data(), middle - k, middle + k, float(k * k), n);
                    float* const to = s.fade.data() + size_t(y) * n;
                    for (size_t i = 0; i < n; ++i)
                    {
                        float const t = std::clamp((std::sqrt(best[i]) - kFadeNone) / (kFadeFull - kFadeNone), 0.0f, 1.0f);
                        to[i] = t * t * (3 - 2 * t);
                    }
                }
            });
        }

        // Only what hangs together with a flagged head: a blurred thing elsewhere may be one that the 4x upscale does well.
        void Choose(Sheet& s, std::vector<SoftHead> const& flagged, Team& team)
        {
            s.chosen.clear();
            int32_t const w = s.at.w, h = s.at.h;
            std::vector<uint8_t> marks(Count(s.at));
            std::vector<uint32_t> todo;
            auto const look = [&](size_t i) {
                if (!marks[i] && s.mask[i] * s.fade[i] > kPart) marks[i] = 1, todo.push_back(uint32_t(i));
            };
            for (SoftHead const& f : flagged)
            {
                int32_t const x0 = int32_t(std::floor(f.x0 / 2)), y0 = int32_t(std::floor(f.y0 / 2));
                PixelRect const box = Common({x0, y0, int32_t(std::ceil(f.x1 / 2)) - x0, int32_t(std::ceil(f.y1 / 2)) - y0}, s.at);
                for (int32_t y = box.y; y < Bottom(box); ++y)
                    for (int32_t x = box.x; x < Right(box); ++x) look(At(s.at, x, y));
            }
            if (todo.empty()) return;
            while (!todo.empty())
            {
                size_t const i = todo.back(), x = i % size_t(w), y = i / size_t(w);
                todo.pop_back();
                if (x > 0) look(i - 1);
                if (x + 1 < size_t(w)) look(i + 1);
                if (y > 0) look(i - size_t(w));
                if (y + 1 < size_t(h)) look(i + size_t(w));
            }
            Widen(marks, w, h, kWiden, team);
            s.chosen.assign(marks.begin(), marks.end());
            Soften(s.chosen, w, h, kNearSigma, true, team); // (its reach is less than the margin: mirrored at the photo's edge alone)
            for (float& v : s.chosen) v = std::min(v, 1.0f);
        }

        Sheet Together(std::vector<Laid> const& laid, PixelRect const& grid, std::vector<SoftHead> const& flagged, bool grain, Team& team)
        {
            Sheet s;
            int32_t x0 = grid.w, y0 = grid.h, x1 = 0, y1 = 0;
            for (Laid const& t : laid) x0 = std::min(x0, t.cells.x), y0 = std::min(y0, t.cells.y), x1 = std::max(x1, Right(t.cells)), y1 = std::max(y1, Bottom(t.cells));
            s.at = Grown({x0, y0, x1 - x0, y1 - y0}, kMargin, grid);
            Merge(s, laid, grid, grain, team);
            Fade(s, team);
            Choose(s, flagged, team);
            return s;
        }

        // ---- heads, strokes and tiles ----

        // The tile whose edges are farthest from the middle of the head; -1: there is none
        int32_t TileOf(SoftHead const& head, std::vector<PixelRect> const& cells, PixelRect const& grid)
        {
            constexpr double kFar = std::numeric_limits<double>::infinity();
            double const x = (head.x0 + head.x1) / 2, y = (head.y0 + head.y1) / 2;
            int32_t best = -1;
            double depth = 0;
            for (size_t i = 0; i < cells.size(); ++i)
            {
                PixelRect const& c = cells[i];
                if (!c.w) continue;
                double const d = std::min({c.x <= 0 ? kFar : x - 2.0 * c.x, c.y <= 0 ? kFar : y - 2.0 * c.y, Right(c) >= grid.w ? kFar : 2.0 * Right(c) - x,
                                           Bottom(c) >= grid.h ? kFar : 2.0 * Bottom(c) - y});
                if (best < 0 || d > depth) best = int32_t(i), depth = d;
            }
            return best;
        }
        double AtHead(std::vector<float> const& map, PixelRect const& cells, SoftHead const& head)
        {
            auto const cell = [](double middle, int32_t from, int32_t n) { return int32_t(std::clamp(std::floor(middle / 2), double(from), double(from + n - 1))); };
            return map[At(cells, cell((head.x0 + head.x1) / 2, cells.x, cells.w), cell((head.y0 + head.y1) / 2, cells.y, cells.h))];
        }
        bool Touches(SoftHead const& h, PixelRect const& c)
        {
            return h.x0 - kAround < 2.0 * Right(c) && h.x1 + kAround > 2.0 * c.x && h.y0 - kAround < 2.0 * Bottom(c) && h.y1 + kAround > 2.0 * c.y;
        }
        bool Touches(SoftStroke const& s, PixelRect const& c) // the painted cells, not the box around them
        {
            PixelRect const both = Common(s.cells, c);
            for (int32_t y = both.y; y < Bottom(both); ++y)
            {
                float const* const row = s.weight.data() + At(s.cells, both.x, y);
                if (std::any_of(row, row + both.w, [](float v) { return v >= kLeast; })) return true;
            }
            return false;
        }

        std::vector<PixelRect> CellsOf(std::vector<SoftTile> const& tiles, PixelSize input)
        {
            std::vector<PixelRect> out;
            for (SoftTile const& t : tiles) out.push_back(SoftCells(t.at, input)); // (w = 0: nothing to measure there, as if there were no tile)
            return out;
        }
        template <typename T>
        T const* Find(std::map<int32_t, std::shared_ptr<T const>> const& in, int32_t tile, std::vector<PixelRect> const& cells)
        {
            auto const it = in.find(tile);
            if (it == in.end() || !it->second) return nullptr;
            if (it->second->cells != cells.at(size_t(tile))) throw std::invalid_argument("soft parts: what is known is of another tile"); // it would be read past its end
            return it->second.get();
        }
        std::vector<Laid> LaidOf(std::vector<int32_t> const& numbers, std::vector<PixelRect> const& cells, SoftKnown const& known)
        {
            std::vector<Laid> out;
            for (int32_t const t : numbers)
            {
                SoftSeen const* const s = Find(known.tiles, t, cells);
                if (!s) throw std::invalid_argument("soft parts: a tile is laid that is not known");
                out.push_back({cells[size_t(t)], s});
            }
            return out;
        }

        // `map`: of the whole cells, `each` values for one
        std::vector<float> Filled(std::vector<float> map, PixelRect const& whole, PixelRect const& cells, size_t each)
        {
            if (map.size() != Count(whole) * each) throw std::invalid_argument("soft parts: a map of another size than its tile");
            if (whole == cells || !whole.w) return map;
            std::vector<float> out;
            out.reserve(Count(cells) * each);
            for (int32_t y = 0; y < cells.h; ++y)
                for (int32_t x = 0; x < cells.w; ++x)
                {
                    auto const from = map.begin() + ptrdiff_t((size_t(std::min(y, whole.h - 1)) * whole.w + std::min(x, whole.w - 1)) * each);
                    out.insert(out.end(), from, from + ptrdiff_t(each));
                }
            return out;
        }
    }

    bool CanBeSoft(SoftHead const& h, PixelSize photo)
    {
        return h.Height() >= kSoftLeast && h.Height() <= kSoftMost && h.Width() > 0 && h.x1 > 0 && h.y1 > 0 && h.x0 < photo.w && h.y0 < photo.h;
    }

    PixelRect SoftGrid(PixelSize input) { return {0, 0, int32_t((input.w + 1) / 2), int32_t((input.h + 1) / 2)}; }

    PixelRect SoftWhole(PixelRect const& t, PixelSize input)
    {
        int32_t const x = (std::max(t.x, 0) + 1) / 2, y = (std::max(t.y, 0) + 1) / 2;
        int32_t const x1 = std::min(Right(t), int32_t(input.w)) / 2, y1 = std::min(Bottom(t), int32_t(input.h)) / 2;
        return x < x1 && y < y1 ? PixelRect{x, y, x1 - x, y1 - y} : PixelRect{};
    }

    PixelRect SoftCells(PixelRect const& t, PixelSize input)
    {
        PixelRect out = SoftWhole(t, input);
        if (!out.w) return out;
        PixelRect const grid = SoftGrid(input);
        if (Right(t) >= int32_t(input.w)) out.w = grid.w - out.x;
        if (Bottom(t) >= int32_t(input.h)) out.h = grid.h - out.y;
        return out;
    }

    SoftBlur SoftBlurOf(PixelRect const& tile, PixelSize input, std::vector<float> sigma)
    {
        PixelRect const cells = SoftCells(tile, input);
        return {cells, Filled(std::move(sigma), SoftWhole(tile, input), cells, 1)};
    }

    SoftSeen SoftSeenOf(PixelRect const& tile, PixelSize input, SoftSeen m)
    {
        PixelRect const whole = SoftWhole(tile, input), cells = SoftCells(tile, input);
        for (auto* v : {&m.mask, &m.blurTwice, &m.blurLarge, &m.detail}) *v = Filled(std::move(*v), whole, cells, 1);
        m.means = Filled(std::move(m.means), whole, cells, 3);
        if (!m.paint.empty()) m.paint = Filled(std::move(m.paint), whole, cells, 3);
        m.cells = cells;
        return m;
    }

    SoftState SoftNext(SoftWish const& wish, std::vector<SoftTile> const& tiles, SoftKnown const& known)
    {
        PixelRect const grid = SoftGrid(wish.input);
        std::vector<PixelRect> const cells = CellsOf(tiles, wish.input);
        SoftState out;
        struct Tiles
        {
            std::set<int32_t> want, waits, laid;
        } heads, strokes; // for whom; many are for both
        std::set<int32_t> photo, grow;
        auto const seen = [&](int32_t t, Tiles& of) { // what is known of it; nothing: it is asked for
            SoftSeen const* const s = Find(known.tiles, t, cells);
            if (!s) (tiles[size_t(t)].ready ? of.want : of.waits).insert(t);
            return s;
        };

        if (wish.judged) out.flagged = wish.heads;
        else
            for (SoftHead const& h : wish.heads)
            {
                int32_t const t = TileOf(h, cells, grid);
                if (t < 0) continue;
                SoftBlur const* const blur = Find(known.photo, t, cells);
                if (!blur) photo.insert(t);
                else if (AtHead(blur->sigma, cells[size_t(t)], h) >= kPhotoBlur)
                    if (SoftSeen const* const s = seen(t, heads))
                    {
                        double const twice = AtHead(s->blurTwice, cells[size_t(t)], h), large = AtHead(s->blurLarge, cells[size_t(t)], h);
                        if (twice > kTwiceBlur && twice / large > kSharpened) out.flagged.push_back(h);
                    }
            }

        std::vector<bool> missing(wish.strokes.size()); // a tile of the stroke
        for (int32_t t = 0; t < int32_t(tiles.size()); ++t)
        {
            PixelRect const& c = cells[size_t(t)];
            if (!c.w) continue;
            if (std::any_of(out.flagged.begin(), out.flagged.end(), [&](SoftHead const& h) { return Touches(h, c); }) && seen(t, heads)) heads.laid.insert(t);
            bool any = false;
            for (size_t i = 0; i < wish.strokes.size(); ++i)
                if (Touches(wish.strokes[i], c)) any = true, missing[i] = missing[i] || !Find(known.tiles, t, cells);
            if (any && seen(t, strokes)) strokes.laid.insert(t);
        }
        for (size_t i = 0; i < wish.strokes.size(); ++i)
            if (!missing[i]) out.strokes.push_back(wish.strokes[i].hash);

        // The soft area of the heads goes on into the tiles beside, as far as it hangs together; tiles that are there for a stroke alone are none of it. Only
        // once all that is laid for the heads for certain is known: a round without a part of it could call for a tile that nobody needs in the end.
        Team team(kThreads);
        std::set<int32_t>& laid = heads.laid;
        while (photo.empty() && heads.want.empty() && !laid.empty())
        {
            std::vector<int32_t> const numbers(laid.begin(), laid.end());
            std::vector<Laid> const parts = LaidOf(numbers, cells, known);
            Sheet const s = Together(parts, grid, out.flagged, false, team);
            if (s.chosen.empty()) break;
            std::set<int32_t> more;
            for (Laid const& t : parts)
                for (int32_t q = 0; q < int32_t(tiles.size()); ++q)
                {
                    PixelRect const both = Common(t.cells, cells[size_t(q)]);
                    if (both.w < kShared || both.h < kShared || laid.contains(q) || heads.waits.contains(q) || more.contains(q)) continue;
                    int64_t shows = 0;
                    for (int32_t y = both.y; y < Bottom(both); ++y)
                    {
                        size_t const at = At(s.at, both.x, y);
                        float const* const detail = t.seen->detail.data() + At(t.cells, both.x, y);
                        for (int32_t i = 0; i < both.w; ++i) shows += s.Whole(at + size_t(i)) * detail[i] > kSeen;
                    }
                    if (shows * kOneIn > int64_t(Count(both))) more.insert(q);
                }
            size_t const before = laid.size();
            for (int32_t const q : more)
            {
                if (seen(q, heads)) laid.insert(q);
                else if (heads.waits.contains(q) && !strokes.waits.contains(q)) grow.insert(q);
            }
            if (laid.size() == before) break;
        }

        out.forHeads.assign(laid.begin(), laid.end());
        for (auto const part : {&Tiles::want, &Tiles::waits, &Tiles::laid}) (heads.*part).insert((strokes.*part).begin(), (strokes.*part).end());
        out.wantPhoto.assign(photo.begin(), photo.end()), out.wantTiles.assign(heads.want.begin(), heads.want.end());
        out.waitsFor.assign(heads.waits.begin(), heads.waits.end()), out.waitsGrow.assign(grow.begin(), grow.end());
        out.laid.assign(laid.begin(), laid.end());
        out.settled = photo.empty() && heads.want.empty() && heads.waits.empty();
        return out;
    }

    std::vector<SoftSheet> SoftSheetsOf(SoftState const& state)
    {
        std::vector<SoftSheet> out;
        bool const one = state.laid == state.forHeads;
        if (!state.forHeads.empty()) out.push_back({state.forHeads, true, one});
        if (!one) out.push_back({state.laid, false, true});
        return out;
    }

    SoftMap SoftMapOf(SoftWish const& wish, std::vector<SoftTile> const& tiles, SoftKnown const& known, SoftState const& state, SoftSheet const& sheet, SoftMeans const& twice,
                      SoftMap const* under)
    {
        SoftMap out;
        if (sheet.tiles.empty()) return out;
        PixelRect const grid = SoftGrid(wish.input);
        if (twice.rgb.size() != 3 * Count(twice.cells)) throw std::invalid_argument("soft parts: the means of the 2x upscale have another size than their cells");
        std::vector<Laid> const laid = LaidOf(sheet.tiles, CellsOf(tiles, wish.input), known);
        Team team(kThreads);
        Sheet const s = Together(laid, grid, sheet.heads ? state.flagged : std::vector<SoftHead>{}, true, team);

        std::vector<float> mask(Count(s.at));
        for (size_t i = 0; i < mask.size(); ++i) mask[i] = s.Whole(i) * s.fade[i];
        for (SoftStroke const& stroke : wish.strokes)
        {
            if (!sheet.strokes) break;
            PixelRect const both = Common(stroke.cells, s.at);
            for (int32_t y = both.y; y < Bottom(both); ++y)
                for (int32_t x = both.x; x < Right(both); ++x)
                {
                    size_t const i = At(s.at, x, y);
                    mask[i] = std::max(mask[i], std::min(stroke.weight[At(stroke.cells, x, y)], 1.0f) * s.fade[i]);
                }
        }
        if (under && under->cells.w > 0)
        {
            PixelRect const both = Common(under->cells, s.at);
            for (int32_t y = both.y; y < Bottom(both); ++y)
                for (int32_t x = both.x; x < Right(both); ++x)
                    if (float const has = under->mask[At(under->cells, x, y)]; has > 0)
                        if (float& v = mask[At(s.at, x, y)]; v > 0) v = v > has ? (v - has) / (1 - has) : 0.0f; // of what is left of the 4x upscale there
        }
        int32_t x0 = grid.w, y0 = grid.h, x1 = -1, y1 = -1;
        for (int32_t y = 0; y < s.at.h; ++y)
            for (int32_t x = 0; x < s.at.w; ++x)
                if (float& v = mask[size_t(y) * s.at.w + x]; !(v >= kLeast)) v = 0;
                else x0 = std::min(x0, x), x1 = std::max(x1, x), y0 = std::min(y0, y), y1 = std::max(y1, y);
        if (x1 < 0) return out;
        // (where the photo goes on the sheet has a margin, and nothing is soft in that: one more cell is still inside)
        out.cells = Grown({s.at.x + x0, s.at.y + y0, x1 - x0 + 1, y1 - y0 + 1}, 1, grid);
        out.mask.reserve(Count(out.cells)), out.grain.reserve(Count(out.cells));
        for (int32_t y = out.cells.y; y < Bottom(out.cells); ++y)
        {
            size_t const at = At(s.at, out.cells.x, y);
            out.mask.insert(out.mask.end(), mask.begin() + ptrdiff_t(at), mask.begin() + ptrdiff_t(at + size_t(out.cells.w)));
            out.grain.insert(out.grain.end(), s.grain.begin() + ptrdiff_t(at), s.grain.begin() + ptrdiff_t(at + size_t(out.cells.w)));
        }

        // What the 2x upscale lacks to the tones of the 4x one: its lightness only where it is broad, its color as it is, but for a little softness.
        // From the covered cells alone, as far as the blur sees.
        PixelRect const at = Grown(out.cells, int32_t(4 * kToneSigma + 0.5), s.at);
        size_t const n = Count(at);
        int32_t const wholeW = int32_t(wish.input.w / 2), wholeH = int32_t(wish.input.h / 2);
        std::vector<float> light(n), color[3]{std::vector<float>(n), std::vector<float>(n), std::vector<float>(n)}, there(n);
        for (Laid const& t : laid)
            if (PixelRect const c = Common({t.cells.x, t.cells.y, std::min(Right(t.cells), wholeW) - t.cells.x, std::min(Bottom(t.cells), wholeH) - t.cells.y}, at);
                c.w && Common(c, twice.cells) != c)
                throw std::invalid_argument("soft parts: the means of the 2x upscale do not cover its tiles");
        Rows(team, at.h, [&](int32_t from, int32_t to) {
            for (Laid const& t : laid) // of several the one with the lowest number counts: the others find the place taken
            {
                PixelRect const c = Common(t.cells, at);
                for (int32_t y = std::max(c.y, at.y + from); y < std::min(Bottom(c), at.y + to); ++y)
                    for (int32_t x = c.x; x < Right(c); ++x)
                    {
                        size_t const i = At(at, x, y);
                        if (there[i] > 0) continue;
                        there[i] = 1;
                        // (a cell half outside the photo has the values of its neighbor, here too)
                        float const *const large = t.seen->means.data() + 3 * At(t.cells, x, y),
                                    *const small = twice.rgb.data() + 3 * At(twice.cells, std::min(x, wholeW - 1), std::min(y, wholeH - 1));
                        float const d[3]{large[0] - small[0], large[1] - small[1], large[2] - small[2]};
                        light[i] = 0.299f * d[0] + 0.587f * d[1] + 0.114f * d[2];
                        for (int k = 0; k < 3; ++k) color[k][i] = d[k] - light[i];
                        if (!t.seen->paint.empty()) // (nothing of it goes on into the broad lightness: that is of the whole soft area)
                            for (int k = 0; k < 3; ++k) color[k][i] += t.seen->paint[3 * At(t.cells, x, y) + size_t(k)];
                    }
            }
        });
        std::vector<float> broad = there, fine = there;
        Soften(light, at.w, at.h, kToneSigma, false, team), Soften(broad, at.w, at.h, kToneSigma, false, team);
        for (std::vector<float>& c : color) Soften(c, at.w, at.h, kColorSigma, false, team);
        Soften(fine, at.w, at.h, kColorSigma, false, team);
        out.tone.reserve(3 * Count(out.cells));
        for (int32_t y = out.cells.y; y < Bottom(out.cells); ++y)
            for (int32_t x = out.cells.x; x < Right(out.cells); ++x)
            {
                size_t const i = At(at, x, y);
                bool const covered = there[i] > 0; // (then both weights are far above 0: the cell itself is in them)
                for (std::vector<float> const& c : color) out.tone.push_back(covered ? light[i] / broad[i] + c[i] / fine[i] : 0.0f);
            }
        return out;
    }
}
