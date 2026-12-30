#include "FillBorder.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "TouchUp.h" // kFillSide

namespace srup_app
{
    namespace
    {
        constexpr int32_t n = kFillSide;

        // Lengths are parts of the photo's longer side, lightness is 0..255.
        constexpr float kDeepest = 0.12f;  // of the photo's width or height: what is even further inward is no border
        constexpr float kOuter = 0.003f;   // the outermost pixels are not looked at: often the scanner's own edge
        constexpr float kStrip = 0.004f;   // how light the border is, is told from this much next to them
        constexpr float kRough = 8;        // more deviation than this in it, and it is not even
        constexpr float kStep = 10;        // the edge is where the lightness goes further off than this, or than three deviations
        constexpr float kSharp = 0.004f;   // and it does so within this length to both sides: a sky gets darker slowly
        constexpr float kSlant = 0.026f;   // a scan is as crooked as this at the most (1.5 degrees)
        constexpr float kStraight = 0.003f; // the edge may be this far off a straight line
        constexpr float kOnLine = 0.6f;    // of the places along the side: so many show the edge there. In the others the picture may be as light as
        constexpr float kEarly = 0.1f;     // the border, but few may show it further out: dust, or writing
        constexpr float kAlike = 16;       // between the sides
        constexpr float kEnds = 0.14f;     // of a side, at both ends: there the borders of the next sides may lie
        constexpr int32_t kPlaces = 180;   // along a side

        struct Side
        {
            bool found = false;
            float level = 0;
            float begin = 0, end = 0; // how deep it is, in pixels, at both ends of the side
        };

        float Middle(std::vector<float>& v)
        {
            auto const at = v.begin() + ptrdiff_t(v.size() / 2);
            std::nth_element(v.begin(), at, v.end());
            return *at;
        }

        // `at(along, deep)`: the photo seen from this side.
        template <class At> Side SideOf(At const& at, int32_t length, int32_t depth, int32_t longest)
        {
            Side side;
            auto const part = [&](float of, int32_t least) { return std::max(int32_t(std::lround(of * float(longest))), least); };
            int32_t const outer = part(kOuter, 1), strip = part(kStrip, 2), sharp = part(kSharp, 2), deepest = int32_t(kDeepest * float(depth));
            if (deepest <= outer + strip + sharp || length < 2 * kPlaces) return side;

            // Each place is a few pixels wide, so that grain and dust do not count.
            float const from = kEnds * float(length), apart = (1 - 2 * kEnds) * float(length) / float(kPlaces);
            int32_t const wide = std::max(int32_t(apart / 2), 1), rows = deepest + sharp + 1;
            std::vector<float> places(size_t(kPlaces) * rows);
            for (int32_t p = 0; p < kPlaces; ++p)
                for (int32_t d = 0; d < rows; ++d)
                {
                    int32_t sum = 0;
                    for (int32_t i = 0; i < wide; ++i) sum += at(int32_t(from + float(p) * apart) + i, d);
                    places[size_t(p) * rows + d] = float(sum) / float(wide);
                }
            std::vector<float> outermost;
            for (int32_t p = 0; p < kPlaces; ++p)
                for (int32_t d = outer; d < outer + strip; ++d) outermost.push_back(places[size_t(p) * rows + d]);
            side.level = Middle(outermost);
            for (float& v : outermost) v = std::abs(v - side.level);
            float const rough = 1.5f * Middle(outermost), step = std::max(kStep, 3 * rough);
            if (rough > kRough) return side;

            std::vector<int32_t> edge(kPlaces, deepest); // where the border ends; `deepest`: it is not seen
            for (int32_t p = 0; p < kPlaces; ++p)
                for (int32_t d = outer; d < deepest; ++d)
                    if (std::abs(places[size_t(p) * rows + d] - side.level) > step && std::abs(places[size_t(p) * rows + d + 1] - side.level) > step)
                    {
                        edge[size_t(p)] = d;
                        break;
                    }

            // The straight line on which the most of them lie, through one of the first third and one of the last.
            float const near = std::max(kStraight * float(longest), 1.5f);
            int32_t best = 0;
            float slope = 0, base = 0;
            for (int32_t a = 0; a < kPlaces / 3; a += 3)
                for (int32_t b = kPlaces - 1; b >= kPlaces * 2 / 3; b -= 3)
                {
                    if (edge[size_t(a)] == deepest || edge[size_t(b)] == deepest) continue;
                    float const s = float(edge[size_t(b)] - edge[size_t(a)]) / float(b - a);
                    if (std::abs(s) > kSlant * apart) continue;
                    int32_t on = 0;
                    for (int32_t p = 0; p < kPlaces; ++p) on += edge[size_t(p)] < deepest && std::abs(float(edge[size_t(p)]) - float(edge[size_t(a)]) - s * float(p - a)) <= near;
                    if (on > best) best = on, slope = s, base = float(edge[size_t(a)]) - s * float(a);
                }
            if (float(best) < kOnLine * kPlaces) return side;
            int32_t early = 0;
            std::vector<float> steps;
            for (int32_t p = 0; p < kPlaces; ++p)
            {
                int32_t const e = edge[size_t(p)];
                float const off = float(e) - base - slope * float(p);
                early += off < -near;
                if (e < deepest && std::abs(off) <= near) steps.push_back(std::abs(places[size_t(p) * rows + e + sharp] - places[size_t(p) * rows + std::max(e - sharp, 0)]));
            }
            if (float(early) > kEarly * kPlaces || Middle(steps) < step) return side;
            side.begin = base - slope * from / apart;
            side.end = side.begin + slope * float(length) / apart;
            side.found = side.begin > 0 && side.end > 0;
            return side;
        }
    }

    PhotoBorder FindBorder(std::vector<uint8_t> const& light, int32_t w, int32_t h)
    {
        PhotoBorder border{0, 0, w, h, {}};
        if (w < 1 || h < 1 || light.size() != size_t(w) * h) return border;
        auto const at = [&](int32_t x, int32_t y) { return int32_t(light[size_t(y) * w + x]); };
        int32_t const longest = std::max(w, h);
        std::array<Side, 4> const sides = {SideOf([&](int32_t a, int32_t d) { return at(d, a); }, h, w, longest),            // left
                                           SideOf([&](int32_t a, int32_t d) { return at(a, d); }, w, h, longest),            // top
                                           SideOf([&](int32_t a, int32_t d) { return at(w - 1 - d, a); }, h, w, longest),    // right
                                           SideOf([&](int32_t a, int32_t d) { return at(a, h - 1 - d); }, w, h, longest)};   // bottom
        std::array<bool, 4> best{};
        size_t most = 0;
        for (Side const& like : sides)
        {
            std::array<bool, 4> is{};
            size_t count = 0;
            for (size_t i = 0; i < 4; ++i) is[i] = like.found && sides[i].found && std::abs(sides[i].level - like.level) <= kAlike, count += is[i];
            if (count > most && ((is[0] && is[2]) || (is[1] && is[3]))) most = count, best = is;
        }
        if (!most) return border;

        std::array<std::array<float, 2>, 4> deep{};
        std::array<int32_t, 4> off{};
        for (size_t i = 0; i < 4; ++i)
            if (best[i])
            {
                float const more = std::max(kStraight * float(longest), 1.5f) / 2; // the edge is not quite sharp
                deep[i] = {sides[i].begin + more, sides[i].end + more};
                off[i] = int32_t(std::ceil(std::max(deep[i][0], deep[i][1])));
            }
        border.x = off[0];
        border.y = off[1];
        border.w = w - off[0] - off[2];
        border.h = h - off[1] - off[3];
        border.cells.resize(size_t(n) * n);
        for (int32_t cy = 0; cy < n; ++cy)
            for (int32_t cx = 0; cx < n; ++cx)
            {
                float const px = (float(cx) + 0.5f) / n, py = (float(cy) + 0.5f) / n;
                auto const on = [&](size_t i, float along, float in) { return in < deep[i][0] + (deep[i][1] - deep[i][0]) * along; };
                border.cells[size_t(cy) * n + cx] = on(0, py, px * float(w)) || on(1, px, py * float(h)) || on(2, py, (1 - px) * float(w)) || on(3, px, (1 - py) * float(h));
            }
        return border;
    }

    std::vector<float> InsideBorder(std::vector<float> const& map, PhotoBorder const& border, int32_t w, int32_t h, float none)
    {
        if (border.cells.empty()) return map;
        std::vector<float> out(map.size(), none);
        for (int32_t cy = 0; cy < n; ++cy)
            for (int32_t cx = 0; cx < n; ++cx)
            {
                size_t const cell = size_t(cy) * n + cx;
                if (border.cells[cell]) continue;
                // In straight lines between the middles of the model's cells. What lies aslant outside of the picture inside gets what is next to it.
                auto const place = [](int32_t c, int32_t whole, int32_t from, int32_t size) {
                    return std::clamp(((float(c) + 0.5f) * float(whole) / n - float(from)) * n / float(size) - 0.5f, 0.0f, float(n - 1));
                };
                float const x = place(cx, w, border.x, border.w), y = place(cy, h, border.y, border.h);
                int32_t const x0 = std::min(int32_t(x), n - 2), y0 = std::min(int32_t(y), n - 2);
                float const fx = x - float(x0), fy = y - float(y0);
                float const* const v = map.data() + size_t(y0) * n + x0;
                out[cell] = (v[0] * (1 - fx) + v[1] * fx) * (1 - fy) + (v[n] * (1 - fx) + v[n + 1] * fx) * fy;
            }
        return out;
    }
}
