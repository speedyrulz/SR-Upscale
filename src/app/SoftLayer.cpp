#include "SoftLayer.h"
#include "TileJoin.h"

#include <algorithm>
#include <bit>
#include <utility>

namespace srup_app
{
    namespace
    {
        constexpr int32_t kPart = 512;       // pixels of the 4x result, and ...
        constexpr int32_t kCells = kPart / 8; // ... cells
        constexpr int32_t kPiece = 1024;     // that is laid at once: what srup_soft_apply takes in one go
        constexpr int32_t kReach = 64;       // more than the blend of the 2x tiles reads around a pixel, with the two for the enlarging

        srup_rect Both(srup_rect const& a, srup_rect const& b)
        {
            int32_t const x0 = std::max(a.x, b.x), y0 = std::max(a.y, b.y), x1 = std::min(a.x + a.width, b.x + b.width), y1 = std::min(a.y + a.height, b.y + b.height);
            return x0 < x1 && y0 < y1 ? srup_rect{x0, y0, x1 - x0, y1 - y0} : srup_rect{};
        }
        srup_rect Around(srup_rect const& a, srup_rect const& b)
        {
            if (!a.width) return b;
            int32_t const x0 = std::min(a.x, b.x), y0 = std::min(a.y, b.y), x1 = std::max(a.x + a.width, b.x + b.width), y1 = std::max(a.y + a.height, b.y + b.height);
            return {x0, y0, x1 - x0, y1 - y0};
        }

        struct Hash
        {
            uint64_t h = 0xcbf29ce484222325;
            void Add(uint64_t v)
            {
                h = (h ^ v) * 0x9e3779b97f4a7c15;
                h ^= h >> 32;
            }
            void Add(float const* v, size_t n)
            {
                for (size_t i = 0; i < n; ++i) Add(std::bit_cast<uint32_t>(v[i]));
            }
        };
    }

    std::vector<SoftLayer::Part> SoftLayer::PartsOf(Sheet const& sheet, PixelSize input)
    {
        std::vector<Part> out;
        SoftMap const& map = sheet.map;
        PixelRect const& c = map.cells;
        if (c.w <= 0) return out;
        srup_rect const all{0, 0, int32_t(input.w) * 4, int32_t(input.h) * 4};
        int32_t const wide = (SoftGrid(input).w + kCells - 1) / kCells;
        for (int32_t j = c.y / kCells; j <= (c.y + c.h - 1) / kCells; ++j)
            for (int32_t i = c.x / kCells; i <= (c.x + c.w - 1) / kCells; ++i)
            {
                // A cell counts up to the middles of those beside it: 4 pixels to the left of it, and 12 from there on to the right.
                int32_t const x0 = std::max(c.x, i * kCells - 1), y0 = std::max(c.y, j * kCells - 1), x1 = std::min(c.x + c.w, (i + 1) * kCells + 1),
                              y1 = std::min(c.y + c.h, (j + 1) * kCells + 1);
                srup_rect cells{}; // with a weight
                for (int32_t y = y0; y < y1; ++y)
                {
                    float const* const row = map.mask.data() + size_t(y - c.y) * c.w - c.x;
                    int32_t a = x0, b = x1;
                    while (a < b && !(row[a] > 0)) ++a;
                    while (b > a && !(row[b - 1] > 0)) --b;
                    if (a < b) cells = Around(cells, {a, y, b - a, 1});
                }
                if (!cells.width) continue;
                Part p;
                p.place = int64_t(j) * wide + i;
                p.at = Both(Both({cells.x * 8 - 4, cells.y * 8 - 4, cells.width * 8 + 8, cells.height * 8 + 8}, {i * kPart, j * kPart, kPart, kPart}), all);
                if (!p.at.width) continue;
                Hash h;
                srup_rect const read = Both({cells.x - 1, cells.y - 1, cells.width + 2, cells.height + 2}, {c.x, c.y, c.w, c.h});
                for (int32_t v : {read.x, read.y, read.width, read.height}) h.Add(uint64_t(uint32_t(v)));
                for (int32_t y = read.y; y < read.y + read.height; ++y)
                {
                    size_t const at = size_t(y - c.y) * c.w + size_t(read.x - c.x);
                    h.Add(map.mask.data() + at, size_t(read.width));
                    h.Add(map.grain.data() + at, size_t(read.width));
                    h.Add(map.tone.data() + at * 3, size_t(read.width) * 3);
                }
                srup_rect const twice{p.at.x / 2 - kReach, p.at.y / 2 - kReach, p.at.width / 2 + 2 * kReach, p.at.height / 2 + 2 * kReach};
                for (size_t t = 0; t < sheet.tiles.size(); ++t)
                    if (PixelRect const& r = sheet.tilesAt.at(t); Both({r.x * 2, r.y * 2, r.w * 2, r.h * 2}, twice).width) h.Add(uint64_t(uint32_t(sheet.tiles[t])));
                p.hash = h.h;
                out.push_back(p);
            }
        return out;
    }

    SoftLayer::SoftLayer(Of of) : m_job(of.job)
    {
        auto in = std::make_shared<In>();
        in->of = std::move(of);
        for (Sheet const& s : in->of.sheets)
        {
            m_parts.push_back(PartsOf(s, in->of.input));
            std::vector<Part> const &a = m_all, &b = m_parts.back();
            std::vector<Part> joined;
            for (size_t i = 0, k = 0; i < a.size() || k < b.size();)
                if (k == b.size() || (i < a.size() && a[i].place < b[k].place)) joined.push_back(a[i++]);
                else if (i == a.size() || b[k].place < a[i].place) joined.push_back(b[k++]);
                else
                {
                    Hash h;
                    h.Add(a[i].hash), h.Add(b[k].hash);
                    joined.push_back({a[i].place, Around(a[i].at, b[k].at), h.h}); // (one place: still 512 at most)
                    ++i, ++k;
                }
            m_all = std::move(joined);
        }
        if (in->of.sheets.size() > 1)
        {
            srup_rect box{};
            for (Sheet const& s : in->of.sheets) box = Around(box, {s.map.cells.x, s.map.cells.y, s.map.cells.w, s.map.cells.h});
            in->both.cells = {box.x, box.y, box.width, box.height};
            in->both.mask.resize(size_t(box.width) * box.height);
            for (Sheet const& s : in->of.sheets)
                for (int32_t y = 0; y < s.map.cells.h; ++y)
                    for (int32_t x = 0; x < s.map.cells.w; ++x)
                    {
                        float& v = in->both.mask[size_t(s.map.cells.y + y - box.y) * box.width + size_t(s.map.cells.x + x - box.x)];
                        v += (1 - v) * s.map.mask[size_t(y) * s.map.cells.w + x]; // of what the one under it has left
                    }
        }
        m_in = std::move(in);
    }

    SoftLayer::SoftLayer(SoftLayer const& of, uint64_t job, std::vector<srup_rect> const& without)
        : m_in(of.m_in), m_parts(of.m_parts), m_all(of.m_all), m_job(job), m_borrowed(true)
    {
        auto const gone = [&](Part const& p) { return std::any_of(without.begin(), without.end(), [&](srup_rect const& r) { return Both(p.at, r).width > 0; }); };
        for (std::vector<Part>& parts : m_parts) std::erase_if(parts, gone);
        std::erase_if(m_all, gone);
    }

    uint64_t SoftLayer::MapBytes() const
    {
        uint64_t bytes = m_in->both.mask.capacity() * sizeof(float) + m_all.capacity() * sizeof(Part);
        for (Sheet const& s : m_in->of.sheets) bytes += (s.map.mask.capacity() + s.map.grain.capacity() + s.map.tone.capacity()) * sizeof(float);
        for (auto const& p : m_parts) bytes += p.capacity() * sizeof(Part);
        return bytes;
    }

    std::vector<srup_rect> SoftLayer::Changes(srup_rect const& region) const
    {
        std::vector<srup_rect> out;
        for (Part const& p : m_all)
            if (srup_rect const r = Both(p.at, region); r.width) out.push_back(r);
        return out;
    }

    std::vector<srup_rect> SoftLayer::Differ(SoftLayer const* before, SoftLayer const* now)
    {
        std::vector<srup_rect> out;
        if (before == now) return out;
        static std::vector<Part> const none;
        std::vector<Part> const &a = before ? before->m_all : none, &b = now ? now->m_all : none;
        bool const one = before && now && before->JobId() == now->JobId() && (before->m_in == now->m_in || !(before->m_borrowed || now->m_borrowed)); // the hash knows no job
        for (size_t i = 0, k = 0; i < a.size() || k < b.size();)
        {
            if (k == b.size() || (i < a.size() && a[i].place < b[k].place)) out.push_back(a[i++].at);
            else if (i == a.size() || b[k].place < a[i].place) out.push_back(b[k++].at);
            else
            {
                if (!one || a[i].hash != b[k].hash) out.push_back(Around(a[i].at, b[k].at)); // (one place: still 512 at most)
                ++i, ++k;
            }
        }
        return out;
    }

    EngineError SoftLayer::Apply(SoftCard& card, uint64_t job, srup_rect const& region, float* rgb, size_t stride, srup_cancel* cancel) const
    {
        if (job != m_job) return {};
        for (size_t i = 0; i < Sheets().size(); ++i)
            if (EngineError const e = LayOn(card, Sheets()[i], m_parts[i], region, rgb, stride, cancel); !e.Ok()) return e;
        return {};
    }

    EngineError SoftLayer::LayOn(SoftCard& card, Sheet const& sheet, std::vector<Part> const& parts, srup_rect const& region, float* rgb, size_t stride, srup_cancel* cancel) const
    {
        return SoftGuarded([&]() -> EngineError {
            srup_rect const all{0, 0, int32_t(Size().w), int32_t(Size().h)};
            SoftMap const& map = sheet.map;
            PixelRect const grid = SoftGrid(m_in->of.input), &c = map.cells;
            std::vector<srup_rect> pieces; // the parts that lie in one square of kPiece, together
            std::vector<int64_t> squares;
            for (Part const& p : parts)
            {
                srup_rect const r = Both(Both(p.at, region), all);
                if (!r.width) continue;
                int64_t const square = int64_t(p.at.y / kPiece) << 32 | (p.at.x / kPiece);
                auto const it = std::find(squares.begin(), squares.end(), square);
                if (it == squares.end()) squares.push_back(square), pieces.push_back(r);
                else pieces[size_t(it - squares.begin())] = Around(pieces[size_t(it - squares.begin())], r);
            }
            std::vector<float> twice, mask, grain, tone;
            for (srup_rect const& r : pieces)
            {
                srup_soft_layer l{};
                srup_soft_layer_init(&l);
                l.full_width = all.width / 2, l.full_height = all.height / 2;
                srup_rect const px = Both({r.x / 2 - 2, r.y / 2 - 2, (r.x + r.width + 1) / 2 + 2 - (r.x / 2 - 2), (r.y + r.height + 1) / 2 + 2 - (r.y / 2 - 2)},
                                          {0, 0, l.full_width, l.full_height});
                twice.assign(size_t(px.width) * px.height * 3, 0.0f);
                srup_blend_options o{};
                srup_blend_options_init(&o);
                o.region = px;
                o.mode = SRUP_BLEND_PARTIAL; // (where a tile is missing the weight is 0, and so it is for some cells before)
                o.layer = SRUP_LAYER_MODEL;
                o.format = SRUP_FORMAT_RGB_F32;
                o.pixels = twice.data();
                o.stride = size_t(px.width) * 12;
                if (srup_status const s = JoinTiles(sheet.laid.get(), &o, cancel); s != SRUP_OK) return SoftError(s);
                l.twice = twice.data(), l.x = px.x, l.y = px.y, l.width = px.width, l.height = px.height;

                // Its cells and one more on each side; outside the map's rectangle all is 0.
                srup_rect const at = Both({r.x / 8 - 1, r.y / 8 - 1, (r.x + r.width + 7) / 8 + 1 - (r.x / 8 - 1), (r.y + r.height + 7) / 8 + 1 - (r.y / 8 - 1)},
                                          {0, 0, grid.w, grid.h});
                size_t const n = size_t(at.width) * at.height;
                mask.assign(n, 0.0f), grain.assign(n, 0.0f), tone.assign(n * 3, 0.0f);
                srup_rect const there = Both(at, {c.x, c.y, c.w, c.h});
                for (int32_t y = there.y; y < there.y + there.height; ++y)
                {
                    size_t const from = size_t(y - c.y) * c.w + size_t(there.x - c.x), to = size_t(y - at.y) * at.width + size_t(there.x - at.x), w = size_t(there.width);
                    std::copy_n(map.mask.data() + from, w, mask.data() + to);
                    std::copy_n(map.grain.data() + from, w, grain.data() + to);
                    std::copy_n(map.tone.data() + from * 3, w * 3, tone.data() + to * 3);
                }
                l.mask = mask.data(), l.grain = grain.data(), l.tone = tone.data();
                l.cell_x = at.x, l.cell_y = at.y, l.cells_wide = at.width, l.cells_high = at.height;
                float* const first = rgb + size_t(r.y - region.y) * stride + size_t(r.x - region.x) * 3;
                if (EngineError const e = card.Apply(l, first, r.width, r.height, int64_t(stride), r.x, r.y); !e.Ok()) return e;
            }
            return {};
        });
    }

    EngineError MakeSoftLayer(SoftOf const& of, SoftTurn const& turn, SoftTiles const& tiles, SoftLayer const* before, srup_cancel* cancel,
                              std::shared_ptr<SoftLayer const>& out)
    {
        return SoftGuarded([&]() -> EngineError {
            out = nullptr;
            SoftLayer::Of l;
            l.job = of.id;
            l.input = of.ground.input;
            for (SoftSheet const& sheet : SoftSheetsOf(turn.state))
            {
                SoftLayer::Sheet s;
                s.tiles = sheet.tiles;
                for (int32_t const t : s.tiles) s.tilesAt.push_back(of.ground.tiles.at(size_t(t)).at);
                if (before && before->JobId() == of.id)
                    for (SoftLayer::Sheet const& b : before->Sheets())
                        if (b.tiles == s.tiles) s.laid = b.laid;
                if (!s.laid)
                    if (EngineError const e = LaidSoftJob(of, tiles, s.tiles, s.laid); !e.Ok()) return e;
                SoftMeans means;
                if (EngineError const e = SoftMeansOf(of, *s.laid, s.tiles, cancel, means); !e.Ok()) return e;
                s.map = SoftMapOf(of.wish, of.ground.tiles, turn.known, turn.state, sheet, means, l.sheets.empty() ? nullptr : &l.sheets.back().map);
                if (s.map.cells.w > 0) l.sheets.push_back(std::move(s));
            }
            if (l.sheets.empty()) return {};
            l.flagged = turn.state.flagged;
            l.strokes = turn.state.strokes;
            out = std::make_shared<SoftLayer const>(std::move(l));
            return {};
        });
    }
}
