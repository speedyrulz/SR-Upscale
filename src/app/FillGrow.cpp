#include "FillGrow.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <queue>
#include <utility>

namespace srup_app
{
    namespace
    {
        constexpr int32_t n = kFillSide;
        constexpr size_t kAll = size_t(n) * n;
        constexpr std::pair<int32_t, int32_t> kSides[] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};

        // Lightness is 0..255. The numbers were found on 22 photos with their sky marked by hand, and on 173 clicks on other things.

        // What a sky is. There may be twigs in what was found already, so this is told from its smooth cells: in a sky they are light and much
        // alike (the range was 55 and less), with a tree some of them are dark (71 and more). Faces, coats, snow and water that are as light and as
        // smooth do not reach the top of the photo, and few walls do.
        constexpr size_t kLeast = 200;      // cells well inside, to tell anything from
        constexpr float kRange = 62;        // between the darkest and the lightest twentieth of the smooth ones, at least a third of them
        constexpr float kLight = 175;       // the middle lightness
        constexpr float kCoarse = 18;       // the middle deviation within a cell: the photo's grain
        constexpr int32_t kTopRows = 20;    // a border of paper may lie above it
        constexpr int32_t kTopColumns = 26; // of the photo's width, a tenth
        constexpr size_t kUpper = kAll * 35 / 100; // half of it lies in this part of the photo

        // What belongs to it. Next to what is known the sky is about as light; a wall or a roof seldom is.
        constexpr float kDarker = 2, kLighter = 3; // smooth surroundings may be this much off: a step at a straight edge is more
        constexpr float kFewDark = 0.05f;          // smooth is what has fewer dark pixels than this part,
        constexpr float kEven = 1.5f;              // or hardly more deviation than the grain (and 1, where there is none)
        constexpr float kOff = 4;                  // and a smooth cell among others, which may be a wall between windows; half the grain more
        constexpr float kSeen = 0.12f;             // of the surroundings: with less sky than this it is a crown, or no sky at all
        constexpr float kGlare = 8;                // the lightest tenth of the surroundings may be this much lighter: snow on branches is more
        constexpr float kDim = 20;                 // sky among twigs is blurred with them, and up to this much darker,
        constexpr float kContrast = 180;           // in a photo where the darker things are so much darker than the sky; else less in proportion
        constexpr int32_t kGap = 4;                // so many cells in a row may be all branch
        constexpr size_t kPiece = 100;             // a smaller piece left over inside is taken too: a blot, or a knot of twigs

        // How fast the sky may change from cell to cell. Among twigs one sees it badly: there it is held back.
        constexpr float kSlope = 2, kSlopeDown = 0.7f, kSlopeUp = 0.5f;
        // And there it may get only so much darker or lighter than where it was seen clearly for the last time. A cell with a piece of wall and a
        // piece of dark ground looks like sky with a twig: along such an edge it would come to be like the wall, and the whole wall would be sky.
        constexpr float kFollowDown = 5, kFollowUp = 3;
        // A piece left over that is a thing before the sky (a tower, a balloon) is smooth and this much lighter or darker; in a smaller one that
        // is not to be told from twigs.
        constexpr float kThing = 14;
        constexpr size_t kThingCells = 16;

        constexpr int32_t kBorder = 20; // paper or film around the photo, a part of 20 at each side: black and white however faded the photo is
        constexpr float kFew = 0.02f;
    }

    GrowPhoto::GrowPhoto(uint8_t const* rgb, int32_t w, int32_t h) : m_w(w)
    {
        if (!rgb || w < 1 || h < 1) return;
        size_t const count = size_t(w) * h;
        m_light.resize(count);
        for (size_t i = 0; i < count; ++i) m_light[i] = uint8_t((299 * rgb[3 * i] + 587 * rgb[3 * i + 1] + 114 * rgb[3 * i + 2] + 500) / 1000);
        auto const places = [](int32_t size) {
            std::vector<int32_t> at(size_t(n) + 1);
            for (int32_t i = 0; i <= n; ++i) at[size_t(i)] = int32_t(int64_t(i) * size / n);
            return at;
        };
        m_x = places(w);
        m_y = places(h);
        m_cells.resize(kAll);
        for (int32_t cy = 0; cy < n; ++cy)
            for (int32_t cx = 0; cx < n; ++cx)
            {
                uint64_t sum = 0, squares = 0, some = 0;
                for (int32_t y = m_y[cy]; y < std::max(m_y[cy + 1], m_y[cy] + 1); ++y) // in a photo with fewer pixels, cells share them
                    for (int32_t x = m_x[cx]; x < std::max(m_x[cx + 1], m_x[cx] + 1); ++x)
                    {
                        uint64_t const v = m_light[size_t(y) * w + x];
                        sum += v;
                        squares += v * v;
                        ++some;
                    }
                double const mean = double(sum) / double(some);
                m_cells[size_t(cy) * n + cx] = {float(mean), float(std::sqrt(std::max(0.0, double(squares) / double(some) - mean * mean)))};
            }
        std::array<int64_t, 256> of{};
        int64_t inner = 0;
        m_border = FindBorder(m_light, w, h);
        PhotoBorder in = m_border;
        if (in.cells.empty()) in = {w / kBorder, h / kBorder, w - 2 * (w / kBorder), h - 2 * (h / kBorder), {}}; // there may be one all the same
        for (int32_t y = in.y; y < in.y + in.h; ++y)
            for (int32_t x = in.x; x < in.x + in.w; ++x) ++of[m_light[size_t(y) * w + x]], ++inner;
        auto const at = [&](float part) {
            int64_t left = int64_t(part * double(inner - 1));
            int32_t v = 0;
            while (v < 255 && (left -= of[size_t(v)]) >= 0) ++v;
            return float(v);
        };
        m_dark = at(kFew);
        m_range = at(1 - kFew) - m_dark;
    }

    // The area grows cell by cell from its edge, the nearest and clearest first. Each cell taken remembers how light the sky is there, so that
    // a sky that gets darker to one side is followed, and the next cells are measured against it.
    class Growing
    {
    public:
        Growing(FillMap const& map, GrowPhoto const& photo) : m_map(map), m_photo(photo) {}

        std::shared_ptr<FillMap const> Run()
        {
            if (!Begin()) return nullptr;
            bool const spread = Spread(), filled = Leftovers();
            if (!spread && !filled) return nullptr;
            auto out = std::make_shared<FillMap>(m_map);
            for (int32_t y = 0; y < n; ++y)
                for (int32_t x = 0; x < n; ++x)
                    if (m_state[At(x, y)] == Grown) (*out)[At(x, y)] = std::max((*out)[At(x, y)], LevelOf(x, y));
            return *out == m_map ? nullptr : out;
        }

    private:
        enum State : uint8_t { Out, Found, Grown };

        // Some cells' pixels, counted by their lightness.
        struct Pixels
        {
            int32_t count = 0;
            std::array<int32_t, 256> of{};
            float Part(float from, float to) const // from <= lightness < to
            {
                int32_t some = 0;
                for (int32_t v = std::max(0, int32_t(std::ceil(from))); v < 256 && float(v) < to; ++v) some += of[size_t(v)];
                return float(some) / float(count);
            }
            GrowPhoto::Cell Whole() const
            {
                int64_t sum = 0, squares = 0;
                for (int64_t v = 0; v < 256; ++v) sum += v * of[size_t(v)], squares += v * v * of[size_t(v)];
                double const mean = double(sum) / count;
                return {float(mean), float(std::sqrt(std::max(0.0, double(squares) / count - mean * mean)))};
            }
            float Quantile(float part) const
            {
                int32_t left = int32_t(part * float(count - 1)), v = 0;
                while (v < 255 && (left -= of[size_t(v)]) >= 0) ++v;
                return float(v);
            }
        };

        static size_t At(int32_t x, int32_t y) { return size_t(y) * n + x; }
        static float Smooth(float grain) { return 2 * grain + 1.5f; } // a cell with less deviation is; 1.5 for a photo without grain
        static bool Inside(int32_t x, int32_t y) { return x >= 0 && y >= 0 && x < n && y < n; }

        template <class Fn>
        void ForPixels(int32_t cx, int32_t cy, Fn const& fn) const
        {
            for (int32_t y = m_photo.m_y[cy]; y < std::max(m_photo.m_y[cy + 1], m_photo.m_y[cy] + 1); ++y)
                for (int32_t x = m_photo.m_x[cx]; x < std::max(m_photo.m_x[cx + 1], m_photo.m_x[cx] + 1); ++x) fn(m_photo.m_light[size_t(y) * m_photo.m_w + x]);
        }
        void Add(Pixels& p, int32_t cx, int32_t cy) const
        {
            ForPixels(cx, cy, [&](uint8_t v) {
                ++p.count;
                ++p.of[v];
            });
        }

        // Whether the area is a sky, and what is known of it.
        bool Begin()
        {
            std::vector<uint8_t> core(kAll); // cells that are inside with all around them
            std::vector<float> means, deviations, outside;
            size_t inside = 0, upper = 0;
            for (int32_t y = 0; y < n; ++y)
                for (int32_t x = 0; x < n; ++x)
                {
                    GrowPhoto::Cell const& cell = m_photo.m_cells[At(x, y)];
                    if (m_map[At(x, y)] < 4)
                    {
                        outside.push_back(cell.mean);
                        continue;
                    }
                    ++inside;
                    upper += At(x, y) < kUpper;
                    bool whole = true;
                    for (int32_t j = -1; j <= 1; ++j)
                        for (int32_t i = -1; i <= 1; ++i) whole = whole && m_map[At(std::clamp(x + i, 0, n - 1), std::clamp(y + j, 0, n - 1))] >= 7;
                    if (!whole) continue;
                    core[At(x, y)] = 1;
                    means.push_back(cell.mean);
                    deviations.push_back(cell.deviation);
                }
            if (means.size() < kLeast || outside.empty() || 2 * upper < inside) return false;
            int32_t top = 0;
            for (int32_t x = 0; x < n; ++x)
                for (int32_t y = 0; y < kTopRows; ++y)
                    if (m_map[At(x, y)] >= 4)
                    {
                        ++top;
                        break;
                    }
            if (top < kTopColumns) return false;
            auto const quantile = [](auto&& v, double part) {
                auto const at = v.begin() + ptrdiff_t(part * double(v.size() - 1));
                std::nth_element(v.begin(), at, v.end());
                return *at;
            };
            // Twigs may be in what was found. Then the smooth cells alone tell what the sky is like; a fifth of the cells is without twigs.
            float smooth = Smooth(quantile(std::vector<float>(deviations), 0.2));
            std::vector<float> evenMeans, evenDeviations;
            for (size_t i = 0; i < means.size(); ++i)
                if (deviations[i] < smooth)
                {
                    evenMeans.push_back(means[i]);
                    evenDeviations.push_back(deviations[i]);
                }
            float const lowest = quantile(evenMeans, 0.95) - kRange;
            if (evenMeans.size() * 3 < means.size() || quantile(evenMeans, 0.05) < lowest) return false;
            if (evenMeans.size() * 2 > means.size()) smooth = 256; // hardly any: all of them tell
            else means.swap(evenMeans), deviations.swap(evenDeviations);
            float const light = quantile(means, 0.5);
            m_grain = quantile(deviations, 0.5);
            if (light < kLight || m_grain > kCoarse) return false;
            m_dim = kDim * std::clamp((light - quantile(outside, 0.25)) / kContrast, 0.0f, 1.0f);

            m_state.assign(kAll, Out);
            m_sky.assign(kAll, -1);
            m_gap.assign(kAll, 0);
            for (size_t i = 0; i < kAll; ++i)
                if (m_map[i] >= 4)
                {
                    m_state[i] = Found;
                    GrowPhoto::Cell const& cell = m_photo.m_cells[i];
                    if (!core[i] || cell.deviation >= smooth) continue;
                    if (cell.mean < lowest) m_state[i] = Out; // something dark that was found with the sky: it stays, but nothing grows from it
                    else m_sky[i] = cell.mean;
                }
            // Where branches are in the cells already, as at the edge of what was found, how light the sky is comes from the cells around.
            for (int32_t round = 0; round < 6; ++round)
            {
                std::vector<float> next = m_sky;
                for (int32_t y = 0; y < n; ++y)
                    for (int32_t x = 0; x < n; ++x)
                        if (m_state[At(x, y)] == Found && m_sky[At(x, y)] < 0) next[At(x, y)] = Around(m_sky, x, y);
                m_sky.swap(next);
            }
            m_clear = m_sky;
            for (size_t i = 0; i < kAll; ++i)
                if (m_sky[i] < 0) m_state[i] = Out; // far from any such cell: what is found there stays, but tells nothing
            return true;
        }

        // How light the sky is around a cell, by m_sky or m_clear; below 0 where none is near.
        float Around(std::vector<float> const& light, int32_t x, int32_t y) const
        {
            float sum = 0, weight = 0;
            for (int32_t j = -2; j <= 2; ++j)
                for (int32_t i = -2; i <= 2; ++i)
                {
                    if (!Inside(x + i, y + j) || !m_state[At(x + i, y + j)] || light[At(x + i, y + j)] < 0) continue;
                    float const w = 1.0f / float(i * i + j * j + 1);
                    sum += w * light[At(x + i, y + j)];
                    weight += w;
                }
            return weight > 0 ? sum / weight : -1;
        }

        bool Spread()
        {
            struct Next
            {
                float cost;
                int32_t at;
                bool operator<(Next const& o) const { return cost != o.cost ? cost > o.cost : at > o.at; } // the least first; no two are equal
            };
            std::priority_queue<Next> queue;
            std::vector<uint8_t> tries(kAll); // one from each side: more is known then
            auto const push = [&](int32_t x, int32_t y, float cost) {
                for (auto const& [i, j] : kSides)
                    if (Inside(x + i, y + j) && !m_state[At(x + i, y + j)] && tries[At(x + i, y + j)] < 4)
                    {
                        queue.push({cost + 1, int32_t(At(x + i, y + j))});
                        ++tries[At(x + i, y + j)];
                    }
            };
            for (int32_t y = 0; y < n; ++y)
                for (int32_t x = 0; x < n; ++x)
                    if (m_state[At(x, y)]) push(x, y, 0);
            bool any = false;
            while (!queue.empty())
            {
                Next const next = queue.top();
                queue.pop();
                int32_t const x = next.at % n, y = next.at / n;
                float unclear = 0;
                if (m_state[At(x, y)] || !Take(x, y, unclear)) continue;
                any = true;
                push(x, y, next.cost + unclear);
            }
            return any;
        }

        // Takes a cell beside the area when sky is seen in it or around it. `unclear`: how little.
        bool Take(int32_t x, int32_t y, float& unclear)
        {
            float const sky = Around(m_sky, x, y);
            if (sky < 0) return false;
            float const dim = sky - m_dim - m_grain, wide = std::max(12.0f, 2.5f * m_grain);
            Pixels around; // with the cells next to it that are not taken either
            for (int32_t j = -1; j <= 1; ++j)
                for (int32_t i = -1; i <= 1; ++i)
                    if (Inside(x + i, y + j) && !m_state[At(x + i, y + j)]) Add(around, x + i, y + j);
            GrowPhoto::Cell const whole = around.Whole();
            bool const clearly = around.Part(0, sky - wide) < kFewDark || whole.deviation < kEven * m_grain + 1;
            if (clearly)
            {
                float const off = whole.mean - sky;
                if (off < -kDarker || off > kLighter) return false;
            }
            else
            {
                float const seen = around.Part(dim, sky + wide);
                if (seen < kSeen || around.Quantile(0.9f) > sky + kGlare + 2 * m_grain) return false;
                unclear = 3 * (1 - seen);
            }
            GrowPhoto::Cell const& cell = m_photo.m_cells[At(x, y)];
            bool const smooth = cell.deviation < Smooth(m_grain);
            if (smooth && std::abs(cell.mean - sky) > kOff + 0.5f * m_grain) return false;
            Pixels own;
            Add(own, x, y);
            float here = sky, clear = Around(m_clear, x, y);
            int32_t gap = 0;
            if (own.Part(dim, sky + wide) >= 0.15f)
            {
                // Among twigs the lightest pixels are the sky, and their grain makes them lighter than it.
                float const seen = smooth ? cell.mean : own.Quantile(0.92f) - 0.67f * m_grain;
                here += std::clamp(0.5f * (seen - sky), smooth ? -kSlope : -kSlopeDown, smooth ? kSlope : kSlopeUp);
                if (clearly && smooth) clear = here;
                else here = std::clamp(here, std::min(sky, clear - kFollowDown), std::max(sky, clear + kFollowUp));
            }
            else
            {
                gap = kGap + 1;
                for (auto const& [i, j] : kSides)
                    if (Inside(x + i, y + j) && m_state[At(x + i, y + j)]) gap = std::min(gap, m_gap[At(x + i, y + j)] + 1);
                if (gap > kGap) return false;
            }
            m_state[At(x, y)] = Grown;
            m_sky[At(x, y)] = here;
            m_clear[At(x, y)] = clear;
            m_gap[At(x, y)] = uint8_t(gap);
            return true;
        }

        // Small pieces that were passed by.
        bool Leftovers()
        {
            bool any = false;
            std::vector<uint8_t> seen(kAll);
            std::vector<size_t> piece;
            std::vector<float> sky;
            for (size_t start = 0; start < kAll; ++start)
            {
                if (m_state[start] || seen[start]) continue;
                piece.assign(1, start);
                seen[start] = 1;
                bool grown = false; // the hole of a found area is the network's, not ours
                for (size_t k = 0; k < piece.size(); ++k)
                    for (auto const& [i, j] : kSides)
                    {
                        int32_t const x = int32_t(piece[k] % n) + i, y = int32_t(piece[k] / n) + j;
                        if (!Inside(x, y)) continue;
                        grown = grown || m_state[At(x, y)] == Grown;
                        if (m_state[At(x, y)] || seen[At(x, y)]) continue;
                        seen[At(x, y)] = 1;
                        piece.push_back(At(x, y));
                    }
                if (!grown || piece.size() > kPiece) continue;
                size_t other = 0;
                for (size_t const at : piece)
                {
                    GrowPhoto::Cell const& cell = m_photo.m_cells[at];
                    float const beside = Around(m_sky, int32_t(at % n), int32_t(at / n));
                    other += beside >= 0 && cell.deviation < Smooth(m_grain) && std::abs(cell.mean - beside) > kThing + 0.5f * m_grain;
                }
                if (piece.size() >= kThingCells && 2 * other > piece.size()) continue;
                for (bool more = true; more;) // from its edge to its middle
                {
                    more = false;
                    sky.clear();
                    for (size_t const at : piece) sky.push_back(m_state[at] ? -1 : Around(m_sky, int32_t(at % n), int32_t(at / n)));
                    for (size_t k = 0; k < piece.size(); ++k)
                        if (sky[k] >= 0)
                        {
                            m_state[piece[k]] = Grown;
                            m_sky[piece[k]] = sky[k];
                            any = more = true;
                        }
                }
            }
            return any;
        }

        // How much of a grown cell is filled. A twig is thinner than a cell, and its color hardly shows on it: the sky beside it has to be even,
        // so a cell with 0.4 of sky is full. What is dark for the most part stays out.
        uint8_t LevelOf(int32_t x, int32_t y) const
        {
            float const sky = m_sky[At(x, y)];
            float sum = 0;
            int32_t count = 0;
            ForPixels(x, y, [&](uint8_t v) {
                sum += std::clamp((float(v) - (sky - kEdgeFrom)) / (kEdgeFrom - kEdgeTo), 0.0f, 1.0f);
                ++count;
            });
            return uint8_t(7 * std::clamp((sum / float(count) - 0.1f) / 0.3f, 0.0f, 1.0f) + 0.5f);
        }
        static constexpr float kEdgeFrom = 60, kEdgeTo = 20; // darker than the sky by this much: nothing of a pixel is sky, and all of it

        FillMap const& m_map;
        GrowPhoto const& m_photo;
        float m_grain = 0, m_dim = 0;
        std::vector<uint8_t> m_state;
        std::vector<float> m_sky;   // how light the sky is there, also behind a branch
        std::vector<float> m_clear; // how light it was where it was seen clearly for the last time
        std::vector<uint8_t> m_gap; // cells in a row without any
    };

    std::shared_ptr<FillMap const> GrownFill(std::shared_ptr<FillMap const> const& map, GrowPhoto const& photo)
    {
        if (!map || photo.Empty()) return map;
        auto grown = Growing(*map, photo).Run();
        return grown ? grown : map;
    }

    void GrowAreas(std::shared_ptr<FillMap const>* areas, size_t count, GrowPhoto const& photo)
    {
        std::shared_ptr<FillMap const> found = count ? areas[0] : nullptr; // the area before, as it was
        for (size_t i = 1; i < count; ++i)
        {
            std::shared_ptr<FillMap const> const before = std::exchange(found, areas[i]);
            areas[i] = GrownFill(areas[i], photo);
            if (!areas[i] || !before || areas[i - 1] == before) continue;
            size_t inside = 0, common = 0;
            for (size_t k = 0; k < kAll; ++k)
            {
                inside += (*before)[k] >= 4;
                common += (*before)[k] >= 4 && (*found)[k] >= 4;
            }
            if (common * 20 < inside * 19) continue; // another thing
            auto both = std::make_shared<FillMap>(*areas[i]);
            for (size_t k = 0; k < kAll; ++k) (*both)[k] = std::max((*both)[k], (*areas[i - 1])[k]);
            areas[i] = std::move(both);
        }
    }
}
