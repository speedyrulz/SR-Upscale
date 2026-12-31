#include "Redraw.h"
#include "SmallFaces.h"
#include "Team.h"

#include "Buckets.h" // PillowResize

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <utility>

namespace srup_app
{
    namespace
    {
        constexpr double kPi = 3.14159265358979323846;

        int64_t Area(PixelRect const& r) { return int64_t(r.w) * r.h; }
        PixelRect Common(PixelRect const& a, PixelRect const& b)
        {
            int32_t const x0 = std::max(a.x, b.x), y0 = std::max(a.y, b.y);
            int32_t const x1 = std::min(a.x + a.w, b.x + b.w), y1 = std::min(a.y + a.h, b.y + b.h);
            return x0 < x1 && y0 < y1 ? PixelRect{x0, y0, x1 - x0, y1 - y0} : PixelRect{};
        }

        // The mask cut to where it has something.
        RedrawMask Tight(RedrawMask&& m)
        {
            int32_t x0 = m.at.w, y0 = m.at.h, x1 = 0, y1 = 0;
            for (int32_t y = 0; y < m.at.h; ++y)
            {
                float const* const row = m.weight.data() + size_t(y) * m.at.w;
                for (int32_t x = 0; x < m.at.w; ++x)
                    if (row[x] > 0) x0 = std::min(x0, x), x1 = std::max(x1, x + 1), y0 = std::min(y0, y), y1 = y + 1;
            }
            if (x0 >= x1) return {};
            if (x0 == 0 && y0 == 0 && x1 == m.at.w && y1 == m.at.h) return std::move(m);
            RedrawMask out;
            out.at = {m.at.x + x0, m.at.y + y0, x1 - x0, y1 - y0};
            out.weight.reserve(size_t(out.at.w) * out.at.h);
            for (int32_t y = y0; y < y1; ++y)
            {
                auto const row = m.weight.begin() + ptrdiff_t(y) * m.at.w;
                out.weight.insert(out.weight.end(), row + x0, row + x1);
            }
            return out;
        }
    }

    RedrawSteps StepsOf(RedrawMethod method)
    {
        switch (method)
        {
        case RedrawMethod::Clean: return {1, 2};
        case RedrawMethod::Soft: return {1, 0};
        default: return {2, 1};
        }
    }

    void SetRedrawTiles(srup_job_settings& settings, int32_t w, int32_t h, decltype(&srup_grid_compute_ex) grid)
    {
        srup_grid g{};
        g.size = sizeof(g);
        if (grid(w, h, settings.scale, settings.overlap, settings.tiling, &g) != SRUP_OK || g.tile_count <= 1) return; // what is wrong, the job says
        settings.tiling = SRUP_TILING_FITTED;
        settings.overlap = std::max(settings.overlap, kRedrawOverlap);
    }

    // ---- from several tiles to one picture -------------------------------------------------------------------------

    namespace
    {
        using Plane = std::vector<float>; // w * h

        // A Gauss filter; beyond the edge the last pixel goes on.
        Plane Blurred(Plane const& from, int32_t w, int32_t h, double sigma)
        {
            int32_t const reach = int32_t(std::ceil(3 * sigma));
            std::vector<float> k;
            double sum = 0;
            for (int32_t i = 0; i <= reach; ++i) sum += (i ? 2 : 1) * std::exp(-0.5 * i * i / (sigma * sigma));
            for (int32_t i = 0; i <= reach; ++i) k.push_back(float(std::exp(-0.5 * i * i / (sigma * sigma)) / sum));
            Plane across(from.size()), out(from.size());
            // Several threads take longer to begin than a small plane does.
            auto const rows = [&](auto const& fn) { from.size() < size_t(1) << 20 ? fn(0, h) : ParallelFor(h, fn); };
            rows([&](int32_t y0, int32_t y1) {
                std::vector<float> line(size_t(w) + 2 * reach);
                for (int32_t y = y0; y < y1; ++y)
                {
                    float const* const s = from.data() + size_t(y) * w;
                    std::fill_n(line.begin(), reach, s[0]);
                    std::copy_n(s, w, line.begin() + reach);
                    std::fill_n(line.begin() + reach + w, reach, s[w - 1]);
                    float const* const m = line.data() + reach;
                    float* const d = across.data() + size_t(y) * w;
                    for (int32_t x = 0; x < w; ++x) d[x] = k[0] * m[x];
                    for (int32_t i = 1; i <= reach; ++i)
                        for (int32_t x = 0; x < w; ++x) d[x] += k[size_t(i)] * (m[x - i] + m[x + i]);
                }
            });
            rows([&](int32_t y0, int32_t y1) {
                for (int32_t y = y0; y < y1; ++y)
                {
                    float* const d = out.data() + size_t(y) * w;
                    for (int32_t i = 0; i <= reach; ++i)
                    {
                        float const *const a = across.data() + size_t(std::max(y - i, 0)) * w, *const b = across.data() + size_t(std::min(y + i, h - 1)) * w;
                        float const v = i ? k[size_t(i)] : k[0] / 2;
                        for (int32_t x = 0; x < w; ++x) d[x] += v * (a[x] + b[x]);
                    }
                }
            });
            return out;
        }

        struct Part // columns x0..x1 of a picture: its channels, and its light last
        {
            int32_t w, h;
            Plane c[4];
            Part(FloatImage const& image, int32_t x0, int32_t x1) : w(x1 - x0), h(image.h)
            {
                for (Plane& p : c) p.resize(size_t(w) * h);
                for (int32_t y = 0; y < h; ++y)
                {
                    float const* s = image.Row(y) + size_t(x0) * 3;
                    size_t const at = size_t(y) * w;
                    for (int32_t x = 0; x < w; ++x, s += 3)
                    {
                        for (int i = 0; i < 3; ++i) c[i][at + x] = s[i];
                        c[3][at + x] = 0.299f * s[0] + 0.587f * s[1] + 0.114f * s[2];
                    }
                }
            }
        };

        // Two kinds of fine detail, between a blur and a wider one, in units
        constexpr double kFineBands[][2] = {{0, 1.5}, {1.5, 4}};
        constexpr double kStrengthAround = 6;      // the strength is told from so far around a pixel (sigma), in units
        constexpr double kJoinWidth = 3;           // of the way from one to the other, in units, where they are alike; ...
        constexpr double kAlike = 0.15, kNotAlike = 0.45; // ... it grows between these (the logarithm of how much stronger the detail of one is)
        constexpr float kLeastGain = 0.6f, kMostGain = 1.7f;
        constexpr float kLeastStrength = 0.3f / (255 * 255); // squared: an empty wall is not to become grain

        Plane Band(Plane const& p, int32_t w, int32_t h, double from, double to)
        {
            Plane out = Blurred(p, w, h, to);
            if (from > 0)
            {
                Plane const fine = Blurred(p, w, h, from);
                for (size_t i = 0; i < out.size(); ++i) out[i] = fine[i] - out[i];
            }
            else
                for (size_t i = 0; i < out.size(); ++i) out[i] = p[i] - out[i];
            return out;
        }
        // How strong the detail of a band is around each pixel
        Plane Strength(Plane const& light, int32_t w, int32_t h, double const (&band)[2], double unit)
        {
            Plane d = Band(light, w, h, band[0] * unit, band[1] * unit);
            for (float& v : d) v *= v;
            d = Blurred(d, w, h, kStrengthAround * unit);
            for (float& v : d) v = std::sqrt(v + kLeastStrength);
            return d;
        }

        // Where to go from one to the other, for each row of the overlap: the way down it that costs least. `cost`: n * h.
        std::vector<int32_t> LeastWay(Plane cost, int32_t n, int32_t h)
        {
            int32_t const border = std::max(2, n / 8); // the pixels at the edge of a tile are the worst it has
            for (int32_t y = 0; y < h; ++y)
                for (int32_t x = 0; x < n; ++x)
                    if (x < border || x >= n - border) cost[size_t(y) * n + x] = 1e6f;
            std::vector<int8_t> from(cost.size());
            Plane sum = cost;
            for (int32_t y = 1; y < h; ++y)
                for (int32_t x = 0; x < n; ++x)
                {
                    float const* const above = sum.data() + size_t(y - 1) * n;
                    float const own = cost[size_t(y) * n + x], aside = 0.4f * own; // a slanting step is longer
                    float best = above[x];
                    int8_t by = 0;
                    if (x > 0 && above[x - 1] + aside < best) best = above[x - 1] + aside, by = -1;
                    if (x + 1 < n && above[x + 1] + aside < best) best = above[x + 1] + aside, by = 1;
                    sum[size_t(y) * n + x] += best;
                    from[size_t(y) * n + x] = by;
                }
            std::vector<int32_t> way(static_cast<size_t>(h));
            auto const last = sum.end() - n;
            way.back() = int32_t(std::min_element(last, sum.end()) - last);
            for (int32_t y = h - 1; y > 0; --y) way[size_t(y - 1)] = way[size_t(y)] + from[size_t(y) * n + way[size_t(y)]];
            return way;
        }
    }

    FloatImage Turned(FloatImage const& image)
    {
        FloatImage out;
        out.w = image.h, out.h = image.w;
        out.px.resize(image.px.size());
        for (int32_t y = 0; y < out.h; ++y)
        {
            float* d = out.Row(y);
            for (int32_t x = 0; x < out.w; ++x, d += 3) std::copy_n(image.Row(x) + size_t(y) * 3, 3, d);
        }
        return out;
    }

    void TakeTones(FloatImage& image, FloatImage const& from, double sigma, int32_t x, int32_t y)
    {
        Team(3).Run(3, [&](size_t i) {
            Plane d(size_t(image.w) * image.h);
            for (int32_t v = 0; v < image.h; ++v)
                for (int32_t u = 0; u < image.w; ++u) d[size_t(v) * image.w + u] = from.Row(y + v)[size_t(x + u) * 3 + i] - image.Row(v)[size_t(u) * 3 + i];
            d = Blurred(d, image.w, image.h, sigma);
            for (size_t k = 0; k < d.size(); ++k) image.px[k * 3 + i] = std::clamp(image.px[k * 3 + i] + d[k], 0.0f, 1.0f);
        });
    }

    FloatImage JoinTiles(FloatImage const& left, FloatImage const& right, int32_t overlap, double unit)
    {
        int32_t const h = left.h, n = overlap, before = left.w - n;
        // What changes, and what the filters read around it
        int32_t const reach = int32_t(std::ceil(3 * (kStrengthAround + kFineBands[1][0] + kFineBands[1][1]) * unit)) + 3;
        int32_t const l = std::min(before, reach), r = std::min(right.w - n, reach), w = l + n + r;
        Part const a(left, before - l, left.w), b(right, 0, n + r); // a: columns 0..l+n of the part, b: from l on
        Plane strength[2][2];
        Team team(4); // each plane is done by one thread; to begin new ones for its rows takes longer than the rows
        team.Run(4, [&](size_t i) {
            strength[i / 2][i % 2] = Strength((i % 2 ? b : a).c[3], (i % 2 ? b : a).w, h, kFineBands[i / 2], unit);
        });

        // The difference without the broad tones, and that of the finest detail's strength
        Plane cost(size_t(n) * h), change[3];
        team.Run(3, [&](size_t i) {
            Plane d(cost.size());
            for (int32_t y = 0; y < h; ++y)
                for (int32_t x = 0; x < n; ++x) d[size_t(y) * n + x] = a.c[i][size_t(y) * a.w + l + x] - b.c[i][size_t(y) * b.w + x];
            change[i] = Band(d, n, h, 0, kJoinTones * unit);
        });
        for (size_t i = 0; i < cost.size(); ++i) cost[i] = (std::fabs(change[0][i]) + std::fabs(change[1][i]) + std::fabs(change[2][i])) * (255.0f / 3);
        cost = Blurred(cost, n, h, unit);
        Plane unlike(cost.size());
        for (int32_t y = 0; y < h; ++y)
            for (int32_t x = 0; x < n; ++x)
            {
                auto const times = [&](int k) { return std::fabs(std::log(strength[k][0][size_t(y) * a.w + l + x] / strength[k][1][size_t(y) * b.w + x])); };
                float const fine = times(0);
                cost[size_t(y) * n + x] += 0.15f + 8 * fine;
                unlike[size_t(y) * n + x] = (fine + times(1)) / 2;
            }
        std::vector<int32_t> const way = LeastWay(std::move(cost), n, h);

        // How wide the change is in each row: by how unlike they are around the line
        double const around = 8 * unit;
        Plane wide(static_cast<size_t>(h));
        for (int32_t y = 0; y < h; ++y)
        {
            double sum = 0, all = 0;
            for (int32_t x = 0; x < n; ++x)
            {
                double const d = (x - way[size_t(y)]) / around, k = std::exp(-0.5 * d * d);
                sum += k * unlike[size_t(y) * n + x], all += k;
            }
            wide[size_t(y)] = float(sum / all);
        }
        wide = Blurred(wide, 1, h, around);
        for (float& v : wide)
        {
            double const t = std::clamp((v - kAlike) / (kNotAlike - kAlike), 0.0, 1.0);
            v = float(t * t * (3 - 2 * t));
        }

        FloatImage out;
        out.w = before + right.w, out.h = h;
        out.px.resize(size_t(out.w) * h * 3);
        for (int32_t y = 0; y < h; ++y)
        {
            std::copy_n(left.Row(y), size_t(left.w) * 3, out.Row(y));
            std::copy_n(right.Row(y) + size_t(n) * 3, size_t(right.w - n) * 3, out.Row(y) + size_t(left.w) * 3);
            double const all = wide[size_t(y)], middle = way[size_t(y)] + all * (n / 2.0 - way[size_t(y)]);
            double const width = kJoinWidth * unit + all * std::max(0.0, n - (4 + kJoinWidth) * unit); // not the last pixels of a tile
            for (int32_t x = 0; x < n; ++x)
            {
                float const t = std::clamp(float((x - middle) / width + 0.5), 0.0f, 1.0f), v = t * t * (3 - 2 * t);
                float const* const s = right.Row(y) + size_t(x) * 3;
                float* const d = out.Row(y) + size_t(before + x) * 3;
                for (int i = 0; i < 3; ++i) d[i] += v * (s[i] - d[i]);
            }
        }

        // The strength that the detail is to have: from the one's to the other's along all of the overlap
        std::vector<float> share(static_cast<size_t>(n));
        for (int32_t x = 0; x < n; ++x)
        {
            double const t = (x + 0.5) / n;
            share[size_t(x)] = float(t * t * (3 - 2 * t));
        }
        for (int k = 0; k < 2; ++k)
        {
            Part const now(out, before - l, before + n + r);
            Plane has, band[3];
            team.Run(4, [&](size_t i) {
                if (i < 3) band[i] = Band(now.c[i], w, h, kFineBands[k][0] * unit, kFineBands[k][1] * unit);
                else has = Strength(now.c[3], w, h, kFineBands[k], unit);
            });
            for (int32_t y = 0; y < h; ++y)
            {
                float* d = out.Row(y) + size_t(before - l) * 3;
                for (int32_t x = 0; x < w; ++x, d += 3)
                {
                    float const s = x < l ? 0.0f : x < l + n ? share[size_t(x - l)] : 1.0f;
                    float const wanted = (s < 1 ? (1 - s) * strength[k][0][size_t(y) * a.w + x] : 0) + (s > 0 ? s * strength[k][1][size_t(y) * b.w + x - l] : 0);
                    float const more = std::clamp(wanted / has[size_t(y) * w + x], kLeastGain, kMostGain) - 1;
                    for (int i = 0; i < 3; ++i) d[i] = std::clamp(d[i] + more * band[i][size_t(y) * w + x], 0.0f, 1.0f);
                }
            }
        }
        return out;
    }

    // ---- which parts of the photo ----------------------------------------------------------------------------------

    RedrawMask MaskOf(TouchAction const& stroke, std::vector<TouchActionPtr> const& later, TouchPlace const& place)
    {
        TouchAction shape;
        shape.tool = TouchTool::Brush; // whose weight is the shape of the stroke
        shape.strength = 100;
        shape.feather = stroke.feather;
        shape.radius = stroke.radius;
        shape.points = stroke.points;
        std::vector<TouchActionPtr> actions{MakeAction(std::move(shape))};
        if (!actions[0]) return {};
        for (TouchActionPtr const& a : later)
            if (a->tool == TouchTool::Eraser) actions.push_back(a);
        TouchLayers layers;
        layers.Set(actions, place);
        std::vector<TouchLayers::Block> const blocks = layers.Blocks();
        int32_t x0 = INT32_MAX, y0 = INT32_MAX, x1 = 0, y1 = 0;
        for (auto const& b : blocks)
            if (b.color) x0 = std::min(x0, b.at.x), y0 = std::min(y0, b.at.y), x1 = std::max(x1, b.at.x + b.at.w), y1 = std::max(y1, b.at.y + b.at.h);
        if (x0 >= x1) return {};
        RedrawMask m;
        m.at = {x0, y0, x1 - x0, y1 - y0};
        m.weight.assign(size_t(m.at.w) * m.at.h, 0.0f);
        for (auto const& b : blocks)
        {
            if (!b.color) continue;
            for (int32_t y = 0; y < b.at.h; ++y)
            {
                float const* s = b.color + size_t(y) * b.at.w * 3 + 2;
                float* const d = m.weight.data() + size_t(b.at.y - y0 + y) * m.at.w + (b.at.x - x0);
                for (int32_t x = 0; x < b.at.w; ++x, s += 3) d[x] = std::clamp(*s, 0.0f, 1.0f);
            }
        }
        return Tight(std::move(m));
    }

    void GiveWay(RedrawMask& below, RedrawMask const& above)
    {
        PixelRect const both = below.Empty() || above.Empty() ? PixelRect{} : Common(below.at, above.at);
        if (both.w == 0) return;
        for (int32_t y = both.y; y < both.y + both.h; ++y)
        {
            float* const d = below.weight.data() + size_t(y - below.at.y) * below.at.w + (both.x - below.at.x);
            float const* const s = above.weight.data() + size_t(y - above.at.y) * above.at.w + (both.x - above.at.x);
            for (int32_t x = 0; x < both.w; ++x) d[x] *= 1 - s[x];
        }
        below = Tight(std::move(below));
    }

    PixelRect CutFor(PixelRect const& place, PixelSize input)
    {
        auto const side = [](int32_t from, int32_t n, int32_t most, int32_t& start, int32_t& length) {
            int32_t a = std::max(0, from - kRedrawMargin), b = std::min(most, from + n + kRedrawMargin);
            int32_t const least = std::min(kRedrawCut, most);
            if (b - a < least)
            {
                a = std::clamp(from + n / 2 - least / 2, 0, most - least);
                b = a + least;
            }
            start = a, length = b - a;
        };
        PixelRect r;
        side(place.x, place.w, int32_t(input.w), r.x, r.w);
        side(place.y, place.h, int32_t(input.h), r.y, r.h);
        return r;
    }

    namespace
    {
        // A place is divided along lines between cells. Around a line one part goes over into the other, a cell to either side.
        constexpr int32_t kCell = 8;
        constexpr double kWorth = 0.75; // two cut-outs instead of one, when they are so much less to compute

        struct Line
        {
            bool down = false;  // the line lies across: what is above it and what is below it
            int32_t at = 0;     // in pixels of the mask
            bool after = false; // this part is the one after it
            float Share(int32_t x, int32_t y) const
            {
                float const t = std::clamp((float(down ? y : x) + 0.5f - float(at - kCell)) / (2 * kCell), 0.0f, 1.0f);
                return after ? t : 1 - t;
            }
        };
        struct Cells // of the mask: which have anything
        {
            int32_t w = 0, h = 0;
            std::vector<uint8_t> any;
            bool At(int32_t x, int32_t y) const { return any[size_t(y) * w + x] != 0; }
        };
        struct Box // in cells
        {
            int32_t x0 = INT32_MAX, y0 = INT32_MAX, x1 = 0, y1 = 0;
            bool Empty() const { return x0 >= x1; }
            void Add(Box const& b) { x0 = std::min(x0, b.x0), y0 = std::min(y0, b.y0), x1 = std::max(x1, b.x1), y1 = std::max(y1, b.y1); }
        };

        class Divider
        {
        public:
            Divider(RedrawMask const& mask, PixelSize input) : m_mask(mask), m_input(input)
            {
                m_cells.w = (mask.at.w + kCell - 1) / kCell;
                m_cells.h = (mask.at.h + kCell - 1) / kCell;
                m_cells.any.assign(size_t(m_cells.w) * m_cells.h, 0);
                for (int32_t y = 0; y < mask.at.h; ++y)
                    for (int32_t x = 0; x < mask.at.w; ++x)
                        if (mask.weight[size_t(y) * mask.at.w + x] > 0) m_cells.any[size_t(y / kCell) * m_cells.w + x / kCell] = 1;
            }
            // false: more than kRedrawMostPixels in all
            bool Divide(Box in, std::vector<Line> const& lines, std::vector<RedrawPart>& out)
            {
                // Of each column, and of each row, what is in it; then of all before a line, and of all after it.
                std::vector<Box> columns(size_t(in.x1 - in.x0)), rows(size_t(in.y1 - in.y0));
                for (int32_t y = in.y0; y < in.y1; ++y)
                    for (int32_t x = in.x0; x < in.x1; ++x)
                        if (m_cells.At(x, y)) columns[size_t(x - in.x0)].Add({x, y, x + 1, y + 1}), rows[size_t(y - in.y0)].Add({x, y, x + 1, y + 1});
                Box all;
                for (Box const& b : columns) all.Add(b);
                if (all.Empty()) return true;
                PixelRect const cut = CutFor(Pixels(all), m_input);
                bool const must = cut.w > kRedrawMostCut || cut.h > kRedrawMostCut;
                double best = must ? 1e300 : kWorth * double(Area(cut));
                Box first, second;
                Line line;
                bool divided = false;
                for (bool const down : {false, true})
                {
                    if (must && (down ? cut.h : cut.w) <= kRedrawMostCut) continue;
                    std::vector<Box> const& strips = down ? rows : columns;
                    int32_t const n = int32_t(strips.size());
                    std::vector<Box> before(strips.size()), after(strips.size()); // up to and with this one
                    for (int32_t i = 0; i < n; ++i) before[size_t(i)] = strips[size_t(i)], before[size_t(i)].Add(i ? before[size_t(i - 1)] : Box{});
                    for (int32_t i = n; i-- > 0;) after[size_t(i)] = strips[size_t(i)], after[size_t(i)].Add(i + 1 < n ? after[size_t(i + 1)] : Box{});
                    for (int32_t i = 2; i + 2 <= n; ++i) // the line before strip i: each part goes one strip further
                    {
                        Box const &a = before[size_t(i)], &b = after[size_t(i - 1)];
                        if (a.Empty() || b.Empty()) continue;
                        double const cost = double(Area(CutFor(Pixels(a), m_input))) + double(Area(CutFor(Pixels(b), m_input)));
                        if (cost >= best) continue;
                        best = cost, first = a, second = b, divided = true;
                        line = {down, ((down ? in.y0 : in.x0) + i) * kCell, false};
                    }
                }
                if (must && best >= kWorth * double(Area(cut))) Even(cut.h > cut.w, in, rows, columns, first, second, line);
                if (!divided) return Put(all, lines, out);
                std::vector<Line> with = lines;
                with.push_back(line);
                if (!Divide(first, with, out)) return false;
                with.back().after = true;
                return Divide(second, with, out);
            }
            Box All() const { return {0, 0, m_cells.w, m_cells.h}; }

        private:
            // A place with no gap to gain from: in even parts, as few as kRedrawMostCut allows. (By the least area it would lose a strip at its
            // edge, again and again: many small drawings that meet inside one face.) `in` has something in its first and its last strip.
            static void Even(bool down, Box const& in, std::vector<Box> const& rows, std::vector<Box> const& columns, Box& first, Box& second, Line& line)
            {
                // A part of 60 cells still fits, and each of two that meet goes one cell over the line: n parts are up to 58 n + 2 cells.
                constexpr int32_t kStep = (kRedrawMostCut - 2 * kRedrawMargin) / kCell - 2;
                std::vector<Box> const& strips = down ? rows : columns;
                int32_t const cells = int32_t(strips.size()), n = std::max(2, (cells - 2 + kStep - 1) / kStep), k = n / 2;
                int32_t const i = std::clamp((2 * cells * k + n) / (2 * n), std::max(2, cells - 1 - kStep * (n - k)), std::min(cells - 2, kStep * k + 1));
                first = second = {};
                for (int32_t s = 0; s <= i; ++s) first.Add(strips[size_t(s)]);
                for (int32_t s = i - 1; s < cells; ++s) second.Add(strips[size_t(s)]);
                line = {down, ((down ? in.y0 : in.x0) + i) * kCell, false};
            }
            PixelRect Pixels(Box const& b) const
            {
                int32_t const x1 = std::min(b.x1 * kCell, m_mask.at.w), y1 = std::min(b.y1 * kCell, m_mask.at.h);
                return {m_mask.at.x + b.x0 * kCell, m_mask.at.y + b.y0 * kCell, x1 - b.x0 * kCell, y1 - b.y0 * kCell};
            }
            bool Put(Box const& in, std::vector<Line> const& lines, std::vector<RedrawPart>& out)
            {
                RedrawMask m;
                m.at = Pixels(in);
                m.weight.resize(size_t(m.at.w) * m.at.h);
                int32_t const left = m.at.x - m_mask.at.x, top = m.at.y - m_mask.at.y;
                for (int32_t y = 0; y < m.at.h; ++y)
                    for (int32_t x = 0; x < m.at.w; ++x)
                    {
                        float w = m_mask.weight[size_t(top + y) * m_mask.at.w + left + x];
                        for (Line const& l : lines) w *= l.Share(left + x, top + y);
                        m.weight[size_t(y) * m.at.w + x] = w;
                    }
                m = Tight(std::move(m));
                if (m.Empty()) return true;
                PixelRect const cut = CutFor(m.at, m_input);
                m_pixels += Area(cut);
                out.push_back({cut, std::move(m)});
                return m_pixels <= kRedrawMostPixels;
            }
            RedrawMask const& m_mask;
            PixelSize m_input;
            Cells m_cells;
            int64_t m_pixels = 0;
        };
    }

    std::vector<RedrawPart> PartsOf(RedrawMask const& mask, PixelSize input, bool* tooLarge)
    {
        if (tooLarge) *tooLarge = false;
        std::vector<RedrawPart> parts;
        if (mask.Empty()) return parts;
        Divider divider(mask, input);
        if (divider.Divide(divider.All(), {}, parts)) return parts;
        if (tooLarge) *tooLarge = true;
        return {};
    }

    PixelRect MovedCut(PixelRect const& cut, PixelRect const& place, int32_t attempt, PixelSize input)
    {
        // By how much, one try after another; then the same again with a wider picture around it. (By 8 both ways the model sees the same again.)
        static constexpr int32_t kMoves[][2] = {{0, 0}, {5, 3}, {-3, 6}, {-6, -4}, {4, -7}, {7, 1}, {-7, 5}, {1, -5}};
        constexpr int32_t kCount = int32_t(std::size(kMoves));
        if (attempt <= 0) return cut;
        int32_t const wider = 5 * (attempt / kCount);
        auto const side = [&](int32_t start, int32_t length, int32_t from, int32_t n, int32_t by, int32_t most, int32_t& s, int32_t& l) {
            int32_t a = start + by - wider, b = start + length + by + wider;
            a = std::clamp(std::min(a, from), 0, most); // the place stays in it, and so the cut-out grows where it cannot move
            b = std::clamp(std::max(b, from + n), 0, most);
            s = a, l = b - a;
        };
        int32_t const* const move = kMoves[attempt % kCount];
        PixelRect r;
        side(cut.x, cut.w, place.x, place.w, move[0], int32_t(input.w), r.x, r.w);
        side(cut.y, cut.h, place.y, place.h, move[1], int32_t(input.h), r.y, r.h);
        return r;
    }

    int32_t AttemptOf(std::vector<RedrawStroke> const& strokes, size_t index)
    {
        RedrawStroke const& s = strokes[index];
        int32_t n = 0;
        for (size_t i = 0; i < index; ++i)
            if (strokes[i].method == s.method && 2 * Area(Common(strokes[i].at, s.at)) > std::min(Area(strokes[i].at), Area(s.at))) ++n;
        return n;
    }

    // ---- the pixels ------------------------------------------------------------------------------------------------

    std::vector<uint8_t> CutOut(uint8_t const* rgb, PixelSize size, PixelRect const& cut, int32_t by)
    {
        size_t const stride = size_t(size.w) * 3;
        if (by > 1)
            return PillowResize(rgb, int32_t(size.w), int32_t(size.h), stride, 3, {double(cut.x), double(cut.y), double(cut.x + cut.w), double(cut.y + cut.h)},
                                cut.w * by, cut.h * by, PillowFilter::Bicubic);
        std::vector<uint8_t> out;
        out.reserve(size_t(cut.w) * cut.h * 3);
        for (int32_t y = 0; y < cut.h; ++y)
        {
            uint8_t const* const s = rgb + size_t(cut.y + y) * stride + size_t(cut.x) * 3;
            out.insert(out.end(), s, s + size_t(cut.w) * 3);
        }
        return out;
    }

    int32_t ReduceReach(int32_t by) { return by > 1 ? 3 * by : 0; }

    void ReduceRows(FloatImage const& rows, int32_t top, int32_t height, int32_t by, int32_t y0, int32_t y1, FloatImage& out)
    {
        // The pixels that one of the smaller picture is made of, from `first` on; those outside do not count.
        struct Taps
        {
            int32_t first;
            std::vector<float> weight;
        };
        auto const taps = [by](int32_t at, int32_t size) {
            Taps t{at, {1.0f}};
            if (by <= 1) return t;
            double const middle = (at + 0.5) * by, reach = 3.0 * by;
            t.first = std::max(0, int32_t(std::floor(middle - reach + 0.5)));
            int32_t const last = std::min(size, int32_t(std::floor(middle + reach + 0.5)));
            std::vector<double> w;
            double sum = 0;
            for (int32_t i = t.first; i < last; ++i)
            {
                double const x = kPi * (i + 0.5 - middle) / by;
                sum += w.emplace_back(std::fabs(x) < 1e-9 ? 1.0 : 3 * std::sin(x) * std::sin(x / 3) / (x * x));
            }
            t.weight.clear();
            for (double const v : w) t.weight.push_back(float(v / sum));
            return t;
        };
        std::vector<Taps> across;
        for (int32_t x = 0; x < out.w; ++x) across.push_back(taps(x, rows.w));
        ParallelFor(y1 - y0, [&](int32_t from, int32_t until) {
            std::vector<float> line(size_t(rows.w) * 3);
            for (int32_t y = y0 + from; y < y0 + until; ++y)
            {
                Taps const down = taps(y, height);
                std::fill(line.begin(), line.end(), 0.0f);
                for (size_t i = 0; i < down.weight.size(); ++i)
                {
                    float const* const s = rows.Row(down.first + int32_t(i) - top);
                    float const k = down.weight[i];
                    for (size_t x = 0; x < line.size(); ++x) line[x] += k * std::clamp(s[x], 0.0f, 1.0f);
                }
                float* d = out.Row(y);
                for (Taps const& t : across)
                {
                    float sum[3]{};
                    float const* s = line.data() + size_t(t.first) * 3;
                    for (float const k : t.weight)
                        for (int c = 0; c < 3; ++c) sum[c] += k * *s++;
                    for (int c = 0; c < 3; ++c) *d++ = std::clamp(sum[c], 0.0f, 1.0f);
                }
            }
        });
    }

    FloatImage Reduced(FloatImage const& image, int32_t by)
    {
        FloatImage out;
        out.w = image.w / by;
        out.h = image.h / by;
        out.px.resize(size_t(out.w) * out.h * 3);
        ReduceRows(image, 0, image.h, by, 0, out.h, out);
        return out;
    }

    // ---- soft drawings ---------------------------------------------------------------------------------------------

    double FineShare(FloatImage const& twice)
    {
        if (twice.w <= 0 || twice.h <= 0) return 0;
        int32_t const w = twice.w, h = twice.h;
        std::vector<float> light(size_t(w) * h);
        for (size_t i = 0; i < light.size(); ++i) light[i] = (twice.px[i * 3] + twice.px[i * 3 + 1] + twice.px[i * 3 + 2]) / 3;
        auto const mirror = [](int32_t i, int32_t n) {
            while (i < 0 || i >= n) i = i < 0 ? -1 - i : 2 * n - 1 - i;
            return i;
        };
        auto const blurred = [&](std::vector<float> const& from, double sigma) {
            int32_t const reach = int32_t(std::ceil(4 * sigma));
            std::vector<float> k;
            double sum = 0;
            for (int32_t i = -reach; i <= reach; ++i) sum += std::exp(-0.5 * i * i / (sigma * sigma));
            for (int32_t i = -reach; i <= reach; ++i) k.push_back(float(std::exp(-0.5 * i * i / (sigma * sigma)) / sum));
            std::vector<float> across(from.size()), out(from.size());
            ParallelFor(h, [&](int32_t y0, int32_t y1) {
                std::vector<float> line(size_t(w + 2 * reach));
                for (int32_t y = y0; y < y1; ++y)
                {
                    for (int32_t x = -reach; x < w + reach; ++x) line[size_t(x + reach)] = from[size_t(y) * w + mirror(x, w)];
                    for (int32_t x = 0; x < w; ++x)
                    {
                        float v = 0;
                        for (size_t i = 0; i < k.size(); ++i) v += k[i] * line[size_t(x) + i];
                        across[size_t(y) * w + x] = v;
                    }
                }
            });
            ParallelFor(h, [&](int32_t y0, int32_t y1) {
                for (int32_t y = y0; y < y1; ++y)
                    for (int32_t i = -reach; i <= reach; ++i)
                    {
                        float const* const s = across.data() + size_t(mirror(y + i, h)) * w;
                        float* const d = out.data() + size_t(y) * w;
                        float const by = k[size_t(i + reach)];
                        for (int32_t x = 0; x < w; ++x) d[x] += by * s[x];
                    }
            });
            return out;
        };
        auto const strength = [&](std::vector<float> const& a, std::vector<float> const& b) {
            double mean = 0, square = 0;
            for (size_t i = 0; i < a.size(); ++i)
            {
                double const v = double(a[i]) - b[i];
                mean += v, square += v * v;
            }
            mean /= double(a.size());
            return std::sqrt(std::max(0.0, square / double(a.size()) - mean * mean));
        };
        // One blur after the other: 1.5, then 3, then 6 pixels in all.
        std::vector<float> const fine = blurred(light, 1.5), broad = blurred(fine, std::sqrt(9 - 2.25)), broader = blurred(broad, std::sqrt(36.0 - 9));
        double const of = strength(broad, broader);
        return of > 1e-4 ? strength(light, fine) / of : 1.0; // an empty wall is not out of focus
    }

    bool OutOfFocus(FloatImage const& normal, int32_t scale) { return FineShare(scale > 2 ? Reduced(normal, scale / 2) : normal) < kBlurredShare; }

    double FineDetail(FloatImage const& image, PixelRect const& at, float const* weight)
    {
        PixelRect const in = Common(at, {0, 0, image.w, image.h});
        if (in.w == 0) return 0;
        constexpr double kSigma = 1.5;
        constexpr int32_t kReach = 6; // four sigma
        float k[2 * kReach + 1];
        double sum = 0;
        for (int32_t i = -kReach; i <= kReach; ++i) sum += std::exp(-0.5 * i * i / (kSigma * kSigma));
        for (int32_t i = -kReach; i <= kReach; ++i) k[i + kReach] = float(std::exp(-0.5 * i * i / (kSigma * kSigma)) / sum);
        auto const mirror = [](int32_t i, int32_t n) {
            while (i < 0 || i >= n) i = i < 0 ? -1 - i : 2 * n - 1 - i;
            return i;
        };
        auto const light = [&](int32_t x, int32_t y) {
            float const* const p = image.Row(mirror(y, image.h)) + size_t(mirror(x, image.w)) * 3;
            return (p[0] + p[1] + p[2]) / 3;
        };
        // Blurred across first, for the rows that the blur down needs.
        int32_t const rows = in.h + 2 * kReach;
        std::vector<float> own(size_t(in.w) * rows), across(size_t(in.w) * rows);
        ParallelFor(rows, [&](int32_t y0, int32_t y1) {
            std::vector<float> line(size_t(in.w + 2 * kReach));
            for (int32_t y = y0; y < y1; ++y)
            {
                for (int32_t x = 0; x < in.w + 2 * kReach; ++x) line[size_t(x)] = light(in.x - kReach + x, in.y - kReach + y);
                for (int32_t x = 0; x < in.w; ++x)
                {
                    float v = 0;
                    for (int32_t i = 0; i <= 2 * kReach; ++i) v += k[i] * line[size_t(x + i)];
                    across[size_t(y) * in.w + x] = v;
                    own[size_t(y) * in.w + x] = line[size_t(x + kReach)];
                }
            }
        });
        double n = 0, mean = 0, square = 0;
        for (int32_t y = 0; y < in.h; ++y)
            for (int32_t x = 0; x < in.w; ++x)
            {
                double const w = weight ? weight[size_t(in.y - at.y + y) * at.w + (in.x - at.x + x)] : 1.0;
                if (w <= 0) continue;
                float blur = 0;
                for (int32_t i = 0; i <= 2 * kReach; ++i) blur += k[i] * across[size_t(y + i) * in.w + x];
                double const v = own[size_t(y + kReach) * in.w + x] - blur;
                n += w, mean += w * v, square += w * v * v;
            }
        if (n <= 0) return 0;
        mean /= n;
        return std::sqrt(std::max(0.0, square / n - mean * mean));
    }

    // ---- what is kept ----------------------------------------------------------------------------------------------

    RedrawKey KeyOf(uint8_t const* rgb, PixelSize size, PixelRect const& cut, RedrawMethod method, int32_t scale, std::wstring const& settings)
    {
        constexpr int32_t kAround = 2; // so far the enlargement reads
        int32_t const x0 = std::max(0, cut.x - kAround), y0 = std::max(0, cut.y - kAround);
        int32_t const x1 = std::min(int32_t(size.w), cut.x + cut.w + kAround), y1 = std::min(int32_t(size.h), cut.y + cut.h + kAround);
        RedrawKey key;
        key.pixels = 14695981039346656037ull; // FNV-1a, and beside it a sum that is mixed in another way
        for (int32_t y = y0; y < y1; ++y)
        {
            uint8_t const* p = rgb + (size_t(y) * size.w + x0) * 3;
            for (uint8_t const* const end = p + size_t(x1 - x0) * 3; p < end; ++p)
            {
                key.pixels = (key.pixels ^ *p) * 1099511628211ull;
                key.more = (key.more + *p + 1) * 0x9E3779B97F4A7C15ull;
                key.more ^= key.more >> 29;
            }
        }
        for (int32_t const v : {cut.x, cut.y, cut.w, cut.h, int32_t(size.w), int32_t(size.h), int32_t(method), scale})
            key.made += std::to_wstring(v) + L",";
        key.made += settings;
        return key;
    }

    std::wstring FirstPassSettings(std::wstring settings)
    {
        size_t const scale = settings.find(L'|'); // right after the model's path
        if (scale != std::wstring::npos && settings.compare(scale, 4, L"|16|") == 0) settings.replace(scale, 4, L"|4|");
        return settings;
    }

    RedrawnCutPtr RedrawStore::Find(RedrawKey const& key)
    {
        std::lock_guard<std::mutex> guard(m_lock);
        auto const it = std::find_if(m_kept.rbegin(), m_kept.rend(), [&](auto const& k) { return k.first == key; });
        if (it == m_kept.rend()) return nullptr;
        auto found = std::move(*it);
        m_kept.erase(std::next(it).base());
        m_kept.push_back(std::move(found));
        return m_kept.back().second;
    }

    void RedrawStore::Keep(RedrawKey key, RedrawnCutPtr cut)
    {
        if (!cut) return;
        {
            std::lock_guard<std::mutex> guard(m_lock);
            std::erase_if(m_kept, [&](auto const& k) { return k.first == key; });
            m_kept.emplace_back(std::move(key), std::move(cut));
        }
        Trim(kMost);
    }

    void RedrawStore::Trim(uint64_t most)
    {
        std::deque<std::pair<RedrawKey, RedrawnCutPtr>> gone; // given back after the lock
        std::lock_guard<std::mutex> guard(m_lock);
        auto const idle = [](auto const& k) { return k.second.use_count() == 1; };
        uint64_t bytes = 0;
        for (auto const& k : m_kept) bytes += idle(k) ? k.second->Bytes() : 0;
        for (auto it = m_kept.begin(); it != m_kept.end() && bytes > most;)
        {
            if (!idle(*it))
            {
                ++it;
                continue;
            }
            bytes -= it->second->Bytes();
            gone.push_back(std::move(*it));
            it = m_kept.erase(it);
        }
    }

    bool RedrawStore::Empty() const
    {
        std::lock_guard<std::mutex> guard(m_lock);
        return m_kept.empty();
    }

    uint64_t RedrawStore::Idle() const
    {
        std::lock_guard<std::mutex> guard(m_lock);
        uint64_t bytes = 0;
        for (auto const& k : m_kept) bytes += k.second.use_count() == 1 ? k.second->Bytes() : 0;
        return bytes;
    }

    uint64_t RedrawStore::Bytes() const
    {
        std::lock_guard<std::mutex> guard(m_lock);
        uint64_t bytes = 0;
        for (auto const& k : m_kept) bytes += k.second->Bytes();
        return bytes;
    }

    // ---- laying back -----------------------------------------------------------------------------------------------

    LayMask LayMaskOf(RedrawMask const& mask, int32_t scale)
    {
        LayMask out;
        out.at = {mask.at.x * scale, mask.at.y * scale, mask.at.w * scale, mask.at.h * scale};
        auto plane = std::make_shared<std::vector<float>>(size_t(out.at.w) * out.at.h);
        auto const at = [&](int32_t x, int32_t y) { return mask.weight[size_t(std::clamp(y, 0, mask.at.h - 1)) * mask.at.w + std::clamp(x, 0, mask.at.w - 1)]; };
        for (int32_t y = 0; y < out.at.h; ++y)
        {
            float const v = (y + 0.5f) / scale - 0.5f;
            int32_t const y0 = int32_t(std::floor(v));
            for (int32_t x = 0; x < out.at.w; ++x)
            {
                if (!(at(x / scale, y / scale) > 0)) continue; // where the stroke has nothing, nothing changes: also beside its edge
                float const u = (x + 0.5f) / scale - 0.5f;
                int32_t const x0 = int32_t(std::floor(u));
                float const fx = u - x0, fy = v - y0;
                float const above = at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx, below = at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx;
                (*plane)[size_t(y) * out.at.w + x] = above * (1 - fy) + below * fy;
            }
        }
        out.plane = std::move(plane);
        return out;
    }

    double LaySigma(double radius, TouchPlace const& place, int32_t scale)
    {
        double const by = place.region.w > 0 ? double(place.input.w) / place.region.w : 1.0; // the input's pixels for one of the photo
        return std::max(radius / 2, 4.0) * by * scale;
    }

    // ---- from the strokes to the windows ---------------------------------------------------------------------------

    std::vector<RedrawWish> RedrawWishesOf(std::vector<TouchActionPtr> const& actions)
    {
        std::vector<RedrawWish> out;
        for (TouchActionPtr const& a : actions)
        {
            if (a->tool == TouchTool::Redraw) out.push_back({a, a->method, {}});
            if (a->tool == TouchTool::Eraser)
                for (RedrawWish& w : out) w.later.push_back(a);
        }
        return out;
    }

    namespace
    {
        // `part` of `whole`, of which `left` is what the Eraser has left.
        void KeepShare(RedrawMask& part, RedrawMask const& whole, RedrawMask const& left)
        {
            for (int32_t y = 0; y < part.at.h; ++y)
                for (int32_t x = 0; x < part.at.w; ++x)
                {
                    auto const of = [&](RedrawMask const& m) {
                        int32_t const u = part.at.x + x - m.at.x, v = part.at.y + y - m.at.y;
                        return u >= 0 && v >= 0 && u < m.at.w && v < m.at.h ? m.weight[size_t(v) * m.at.w + u] : 0.0f;
                    };
                    float const before = of(whole), now = of(left);
                    if (now < before) part.weight[size_t(y) * part.at.w + x] *= now / before; // else as it was, to the last bit
                }
            part = Tight(std::move(part));
        }
    }

    SoftStroke SoftStrokeOf(RedrawMask const& mask, PixelSize input)
    {
        SoftStroke out;
        int32_t const x0 = std::max(0, mask.at.x), y0 = std::max(0, mask.at.y);
        int32_t const x1 = std::min(int32_t(input.w), mask.at.x + mask.at.w), y1 = std::min(int32_t(input.h), mask.at.y + mask.at.h);
        if (mask.Empty() || x0 >= x1 || y0 >= y1) return out;
        out.cells = {x0 / 2, y0 / 2, (x1 + 1) / 2 - x0 / 2, (y1 + 1) / 2 - y0 / 2};
        out.weight.reserve(size_t(out.cells.w) * out.cells.h);
        out.hash = 14695981039346656037ull; // FNV-1a
        auto const add = [&](uint32_t v) {
            for (int i = 0; i < 32; i += 8) out.hash = (out.hash ^ ((v >> i) & 255)) * 1099511628211ull;
        };
        for (int32_t const v : {out.cells.x, out.cells.y, out.cells.w, out.cells.h, int32_t(input.w), int32_t(input.h)}) add(uint32_t(v));
        for (int32_t y = out.cells.y; y < out.cells.y + out.cells.h; ++y)
            for (int32_t x = out.cells.x; x < out.cells.x + out.cells.w; ++x)
            {
                float sum = 0;
                for (int32_t v = std::max(y0, 2 * y); v < std::min(y1, 2 * y + 2); ++v)
                    for (int32_t u = std::max(x0, 2 * x); u < std::min(x1, 2 * x + 2); ++u) sum += mask.weight[size_t(v - mask.at.y) * mask.at.w + (u - mask.at.x)];
                int32_t const pixels = std::min(2, int32_t(input.w) - 2 * x) * std::min(2, int32_t(input.h) - 2 * y); // at the end of an odd photo fewer
                add(std::bit_cast<uint32_t>(out.weight.emplace_back(std::min(sum / float(pixels), 1.0f))));
            }
        return out;
    }

    std::vector<RedrawPlace> PlacesOf(std::vector<RedrawWish> const& wishes, TouchPlace const& place, int32_t scale, std::vector<size_t>* tooLarge,
                                      std::vector<RedrawSoft>* soft)
    {
        if (tooLarge) tooLarge->clear();
        if (soft) soft->clear();
        PixelSize const input{uint32_t(place.input.w), uint32_t(place.input.h)};
        // Each as it was painted: an Eraser neither moves its cut-outs, and so changes the drawing, nor makes the next one a first try again.
        std::vector<RedrawStroke> strokes;
        std::vector<std::vector<RedrawPart>> divided;
        std::vector<RedrawMask> whole, masks; // `masks`: less what the Eraser took. Empty: nothing is drawn, and the older ones stay as they are.
        for (size_t i = 0; i < wishes.size(); ++i)
        {
            RedrawWish const& w = wishes[i];
            if (StepsOf(w.method).passes == 0) // Soft: no cut-outs, and no tries. (Its mask can be as large as the photo: there is one of it.)
            {
                whole.emplace_back(), divided.emplace_back(), strokes.push_back({w.method, {}});
                masks.push_back(w.stroke && !w.off ? MaskOf(*w.stroke, w.later, place) : RedrawMask{});
                continue;
            }
            bool large = false;
            whole.push_back(w.stroke ? MaskOf(*w.stroke, {}, place) : RedrawMask{});
            divided.push_back(PartsOf(whole[i], input, &large));
            masks.push_back(whole[i].Empty() || w.later.empty() ? whole[i] : MaskOf(*w.stroke, w.later, place));
            if (large && !w.later.empty()) divided[i] = PartsOf(whole[i] = masks[i], input, &large); // the Eraser may have made it small enough
            if (large && tooLarge) tooLarge->push_back(i);
            strokes.push_back({w.method, large ? PixelRect{} : whole[i].at});
            if (w.off) divided[i].clear();
            if (divided[i].empty()) masks[i] = {};
        }
        std::vector<RedrawPlace> out;
        for (size_t i = 0; i < wishes.size(); ++i)
        {
            int32_t const attempt = AttemptOf(strokes, i);
            for (RedrawPart& part : divided[i])
            {
                RedrawPlace p;
                p.wish = i, p.method = wishes[i].method, p.upscaled = p.method == RedrawMethod::Clear;
                p.cut = MovedCut(part.cut, part.mask.at, attempt, input);
                p.sigma = LaySigma(wishes[i].stroke->radius / 64.0, place, scale);
                if (!wishes[i].later.empty()) KeepShare(part.mask, whole[i], masks[i]);
                for (size_t above = i + 1; above < wishes.size(); ++above) GiveWay(part.mask, masks[above]);
                if (part.mask.Empty()) continue;
                p.mask = std::move(part.mask);
                out.push_back(std::move(p));
            }
        }
        for (size_t i = 0; soft && i < wishes.size(); ++i)
            if (StepsOf(wishes[i].method).passes == 0 && !masks[i].Empty()) soft->push_back({i, std::move(masks[i])});
        return out;
    }

    PixelRect WindowAt(RedrawPlace const& place, int32_t scale) { return {place.cut.x * scale, place.cut.y * scale, place.cut.w * scale, place.cut.h * scale}; }

    std::optional<LayWindow> WindowOf(RedrawPlace const& place, RedrawnCutPtr const& drawn, int32_t scale)
    {
        if (place.Found()) return FaceWindowOf(place, drawn, scale);
        LayWindow window;
        window.at = WindowAt(place, scale);
        window.sigma = place.sigma;
        if (!drawn || drawn->picture.w != window.at.w || drawn->picture.h != window.at.h) return std::nullopt;
        window.redrawn = std::shared_ptr<FloatImage const>(drawn, &drawn->picture);
        window.masks = {LayMaskOf(place.mask, scale)};
        return window;
    }
}
