#include "ObjectFinder.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <utility>

#include "FillSky.h"
#include "Grey.h"
#include "SelectionModel.h"

namespace srup_app
{
    namespace
    {
        constexpr int32_t kLooksAt = 1024; // the side of the picture that the network sees
        static_assert(kFillSide == SRUP_SELECTION_SIDE);

        // On the 26 clicks of the research these take nothing away that was right.
        constexpr double kSpeck = 0.01; // of the area: a smaller piece that is not with the click, and not the largest, goes
        constexpr double kHole = 0.002; // a smaller hole is closed,
        constexpr int32_t kHoleMost = 24; // but in a large area, such as the sky, no larger one than this: things there that the network has left out are faint
        constexpr float kNoSkyThere = -20; // of the sky model's values, on a border: surer than it ever is
        constexpr float kSure = 3;      // only when no value in it is this far from 0 (2.8 and 2.5 were the most there): a bird in the sky stays

        // Pieces of cells that are all inside or all outside and touch: with a side, or with a corner over which the outline leaves them
        // together. (A thin thing that lies aslant touches only so.)
        struct Pieces
        {
            std::vector<int32_t> of;   // each cell's piece
            std::vector<int32_t> size; // of each piece, in cells
            std::vector<float> sure;   // the value furthest from 0
        };
        Pieces PiecesOf(std::vector<float> const& v, std::vector<uint8_t> const& inside, uint8_t which)
        {
            constexpr int32_t n = kFillSide;
            Pieces p;
            p.of.assign(inside.size(), -1);
            std::vector<int32_t> next;
            for (int32_t start = 0; start < n * n; ++start)
            {
                if (inside[start] != which || p.of[start] >= 0) continue;
                int32_t const piece = int32_t(p.size.size());
                p.size.push_back(0);
                p.sure.push_back(0);
                p.of[start] = piece;
                next.assign(1, start);
                while (!next.empty())
                {
                    int32_t const at = next.back(), x = at % n, y = at / n;
                    next.pop_back();
                    ++p.size[piece];
                    p.sure[piece] = std::max(p.sure[piece], std::abs(v[at]));
                    auto const visit = [&](bool there, int32_t to) {
                        if (!there || inside[to] != which || p.of[to] >= 0) return;
                        p.of[to] = piece;
                        next.push_back(to);
                    };
                    visit(x > 0, at - 1);
                    visit(x + 1 < n, at + 1);
                    visit(y > 0, at - n);
                    visit(y + 1 < n, at + n);
                    for (int32_t const dx : {-1, 1})
                        for (int32_t const dy : {-n, n})
                            if (x + dx >= 0 && x + dx < n && at + dy >= 0 && at + dy < n * n)
                                visit((v[at] + v[at + dx] + v[at + dy] + v[at + dx + dy] > 0) == (which != 0), at + dx + dy);
                }
            }
            return p;
        }
    }

    std::shared_ptr<FillMap const> FillMapOf(float const* values, float x, float y)
    {
        constexpr int32_t n = kFillSide;
        std::vector<float> v(values, values + size_t(n) * n);
        std::vector<uint8_t> inside(v.size());
        int32_t area = 0;
        for (size_t i = 0; i < v.size(); ++i)
        {
            if (!std::isfinite(v[i])) v[i] = -1;
            inside[i] = v[i] > 0;
            area += inside[i];
        }
        if (!area) return nullptr;

        auto const cell = [](float t) { return std::clamp(int32_t(t * n), 0, n - 1); };
        Pieces const in = PiecesOf(v, inside, 1);
        int32_t const largest = *std::max_element(in.size.begin(), in.size.end()), clicked = in.of[size_t(cell(y)) * n + cell(x)];
        for (size_t i = 0; i < v.size(); ++i)
            if (int32_t const p = in.of[i]; p >= 0 && p != clicked && in.size[p] < largest && in.size[p] < kSpeck * area && in.sure[p] < kSure) v[i] = -v[i], inside[i] = 0;
        Pieces const out = PiecesOf(v, inside, 0);
        for (size_t i = 0; i < v.size(); ++i)
            if (int32_t const p = out.of[i]; p >= 0 && out.size[p] < std::min<double>(kHole * area, kHoleMost) && out.sure[p] < kSure) v[i] = std::max(-v[i], 1e-3f);

        // Between the middles of the cells the values run in straight lines, and the outline is where they pass 0: 8 x 8 points of a cell tell
        // how much of it is inside.
        constexpr int32_t kPoints = 8;
        auto map = std::make_shared<FillMap>();
        for (int32_t cy = 0; cy < n; ++cy)
            for (int32_t cx = 0; cx < n; ++cx)
            {
                int32_t const xs[3] = {std::max(cx - 1, 0), cx, std::min(cx + 1, n - 1)}, ys[3] = {std::max(cy - 1, 0), cy, std::min(cy + 1, n - 1)};
                float at[3][3];
                int32_t positive = 0;
                for (int32_t j = 0; j < 3; ++j)
                    for (int32_t i = 0; i < 3; ++i)
                    {
                        at[j][i] = v[size_t(ys[j]) * n + xs[i]];
                        positive += at[j][i] > 0;
                    }
                int32_t hits = positive == 9 ? kPoints * kPoints : 0;
                if (positive > 0 && positive < 9)
                    for (int32_t j = 0; j < kPoints; ++j)
                        for (int32_t i = 0; i < kPoints; ++i)
                        {
                            float const px = (i + 0.5f) / kPoints + 0.5f, py = (j + 0.5f) / kPoints + 0.5f; // from the middle of the cell before
                            int32_t const x0 = px >= 1, y0 = py >= 1;
                            float const fx = px - x0, fy = py - y0;
                            float const above = at[y0][x0] + (at[y0][x0 + 1] - at[y0][x0]) * fx, below = at[y0 + 1][x0] + (at[y0 + 1][x0 + 1] - at[y0 + 1][x0]) * fx;
                            hits += above + (below - above) * fy > 0;
                        }
                uint8_t const level = uint8_t((hits * 7 + kPoints * kPoints / 2) / (kPoints * kPoints));
                (*map)[size_t(cy) * n + cx] = level;
            }
        // Drawn, it is softened with 1 6 1 both ways, and what stays below a quarter is cut off (TouchUp.cpp): something much smaller than a
        // cell would be a step that nobody sees.
        for (int32_t cy = 0; cy < n; ++cy)
            for (int32_t cx = 0; cx < n; ++cx)
            {
                if (!(*map)[size_t(cy) * n + cx]) continue;
                int32_t sum = 0;
                for (int32_t j = -1; j <= 1; ++j)
                    for (int32_t i = -1; i <= 1; ++i)
                        sum += (*map)[size_t(std::clamp(cy + j, 0, n - 1)) * n + std::clamp(cx + i, 0, n - 1)] * (j ? 1 : 6) * (i ? 1 : 6);
                if (2 * sum >= 7 * 64) return map;
            }
        return nullptr;
    }

    RgbPhoto PhotoForFinder(ImagePyramid const& photo)
    {
        RgbPhoto out;
        if (photo.levels.empty()) return out;
        size_t level = 0;
        while (level + 1 < photo.levels.size() && std::min(photo.levels[level + 1].w, photo.levels[level + 1].h) >= uint32_t(kLooksAt)) ++level;
        HostImage const& from = photo.levels[level];
        out.w = int32_t(from.w);
        out.h = int32_t(from.h);
        out.px.resize(size_t(from.w) * from.h * 3);
        for (uint32_t y = 0; y < from.h; ++y)
        {
            uint8_t const* p = from.Row(y);
            uint8_t* to = out.px.data() + size_t(y) * from.w * 3;
            for (uint32_t x = 0; x < from.w; ++x, p += 4, to += 3)
                for (int c = 0; c < 3; ++c) to[c] = uint8_t(std::min(p[2 - c] + 255 - p[3], 255)); // premultiplied
        }
        return out;
    }

    // ---- the network -------------------------------------------------------------------------------------------

    EngineError ObjectFinder::Load(Where const& where)
    {
        EngineError e;
        if (where.device < 0)
        {
            e.status = SRUP_E_NO_DEVICE;
            e.message = "no graphics card can be used";
            return e;
        }
        if (m_model && (m_where.device != where.device || m_where.file != where.file)) Free();
        if (!m_model)
        {
            if (std::find(m_used.begin(), m_used.end(), where.device) == m_used.end()) m_used.push_back(where.device); // also when it fails: a context may be there
            e = CaptureError(m_api, m_api.srup_selection_model_load(where.file.c_str(), where.device, &m_model));
            if (!e.Ok())
            {
                m_model = nullptr;
                return e;
            }
            m_where = where;
        }
        return e;
    }

    EngineError ObjectFinder::Ready(Where const& where, std::shared_ptr<ImagePyramid const> const& photo)
    {
        EngineError e;
        if (!photo || photo->levels.empty())
        {
            e.status = SRUP_E_INVALID_ARGUMENT;
            e.message = "no photo";
            return e;
        }
        if (e = Load(where); !e.Ok()) return e;
        if (m_seen && m_photo.lock() == photo && m_seenBy == where.file)
        {
            // The upscaler may have given its memory back since. While it has not, the network alone is good enough for a click.
            if (m_skyDue)
                try
                {
                    m_sky = SkyOf(where, PhotoForFinder(*photo));
                }
                catch (std::bad_alloc const&) // still due
                {
                }
            return e;
        }
        m_seen.reset();
        m_sky.clear();
        RgbPhoto const rgb = PhotoForFinder(*photo);
        m_light = GrowPhoto(rgb.px.data(), rgb.w, rgb.h); // first: without memory for it the photo has not been seen yet
        // Without its tone, as the network was tested: a tone is no color of the things.
        bool const grey = IsBlackAndWhite(rgb.px.data(), rgb.w, rgb.h, size_t(rgb.w) * 3);
        srup_selection_photo* seen = nullptr;
        e = CaptureError(m_api, m_api.srup_selection_prepare(m_model, rgb.px.data(), rgb.w, rgb.h, 0, grey, &seen));
        if (!e.Ok()) return e;
        m_seen = {seen, m_api.srup_selection_photo_destroy};
        m_photo = photo;
        m_seenBy = where.file;
        m_sky = SkyOf(where, rgb);
        return e;
    }

    // Nothing that goes wrong here is told: the click works without it. What a later try may mend is due; a missing or a wrong file is not.
    std::vector<float> ObjectFinder::SkyOf(Where const& where, RgbPhoto photo)
    try
    {
        auto const passes = [](srup_status s) { return s == SRUP_E_DEVICE_OUT_OF_MEMORY || s == SRUP_E_HOST_OUT_OF_MEMORY; };
        m_skyDue = false;
        std::wstring const file = FindSkyModel(std::filesystem::path(where.file).parent_path().wstring());
        if (file.empty()) return {};
        StretchForSky(photo.px, m_light);
        std::vector<float> map(size_t(kFillSide) * kFillSide);
        srup_sky_model* model = nullptr;
        srup_status status = m_api.srup_sky_model_load(file.c_str(), where.device, &model);
        if (status != SRUP_OK)
        {
            m_skyDue = passes(status);
            return {};
        }
        PhotoBorder const& in = m_light.Border(); // the model takes a border for sky, and then little else
        size_t const row = size_t(photo.w) * 3;
        status = m_api.srup_sky_find(model, photo.px.data() + size_t(in.y) * row + size_t(in.x) * 3, in.w, in.h, in.cells.empty() ? 0 : int64_t(row), map.data(), map.size());
        m_api.srup_sky_model_destroy(model);
        m_skyDue = passes(status);
        if (status != SRUP_OK) return {};
        return InsideBorder(map, in, photo.w, photo.h, kNoSkyThere);
    }
    catch (std::bad_alloc const&)
    {
        m_skyDue = true;
        return {};
    }
    catch (std::exception const&)
    {
        return {};
    }

    EngineError ObjectFinder::Look(Where const& where, std::shared_ptr<ImagePyramid const> const& photo)
    {
        std::lock_guard<std::mutex> guard(m_lock);
        m_stays = true;
        return Ready(where, photo);
    }

    EngineError ObjectFinder::Keep(Where const& where)
    {
        std::lock_guard<std::mutex> guard(m_lock);
        m_stays = true;
        return Load(where);
    }

    EngineError ObjectFinder::Find(Where const& where, std::shared_ptr<ImagePyramid const> const& photo, float x, float y, FoundAreas& out)
    {
        out = {};
        std::lock_guard<std::mutex> guard(m_lock);
        EngineError e = Ready(where, photo);
        if (!e.Ok()) return e;
        constexpr size_t kArea = size_t(kFillSide) * kFillSide;
        std::vector<float> maps(SRUP_SELECTION_AREAS * kArea);
        srup_selection found{};
        m_api.srup_selection_init(&found);
        e = CaptureError(m_api, m_api.srup_selection_click(m_model, m_seen.get(), x, y, &found, maps.data(), maps.size()));
        if (!e.Ok()) return e;
        bool const sky = !m_sky.empty() && JoinSky(maps.data(), m_sky.data(), m_light, x, y);
        for (size_t i = 0; i < out.size(); ++i) out[i] = FillMapOf(maps.data() + i * kArea, x, y);
        if (sky) GrowJoined(out.data(), out.size(), m_light, m_sky.data());
        else GrowAreas(out.data(), out.size(), m_light);
        return e;
    }

    EngineError ObjectFinder::Whole(Where const& where, srup_image const& picture, std::shared_ptr<srup_selection_photo>& seen, std::vector<PiecePoints> const& points,
                                    std::vector<PieceArea>& areas, StopAsked const& stop, bool sizes)
    {
        areas.clear();
        std::lock_guard<std::mutex> guard(m_lock);
        EngineError cancelled;
        cancelled.status = SRUP_CANCELLED;
        if (Stopped(stop)) return cancelled;
        bool const stays = m_stays || m_model;
        auto const look = [&]() -> EngineError {
            EngineError e = Load(where);
            if (!e.Ok()) return e;
            if (!seen)
            {
                srup_selection_photo* made = nullptr;
                uint8_t const* const rgb = m_api.srup_image_rgb8(&picture);
                int32_t const w = m_api.srup_image_width(&picture), h = m_api.srup_image_height(&picture);
                int32_t const gray = !sizes || IsBlackAndWhite(rgb, w, h, size_t(w) * 3) ? 1 : 0;
                e = CaptureError(m_api, m_api.srup_selection_prepare(m_model, rgb, w, h, 0, gray, &made));
                if (!e.Ok()) return e;
                seen = {made, m_api.srup_selection_photo_destroy};
            }
            constexpr size_t kArea = size_t(kFillSide) * kFillSide;
            std::vector<float> maps(SRUP_SELECTION_AREAS * kArea);
            size_t const count = sizes ? SRUP_SELECTION_AREAS : 1;
            float const* const from = maps.data() + (SRUP_SELECTION_AREAS - count) * kArea;
            for (PiecePoints const& of : points)
            {
                PieceArea said(count * kArea);
                for (size_t k = 0; k < of.size(); ++k)
                {
                    auto const& at = of[k];
                    if (Stopped(stop)) return cancelled;
                    srup_selection found{};
                    m_api.srup_selection_init(&found);
                    e = CaptureError(m_api, m_api.srup_selection_click(m_model, seen.get(), at[0], at[1], &found, maps.data(), maps.size()));
                    if (!e.Ok()) return e;
                    for (size_t i = 0; i < said.size(); ++i) said[i] |= uint16_t((from[i] > 0) << k);
                }
                areas.push_back(std::move(said));
            }
            return e;
        };
        try
        {
            EngineError const e = look();
            if (!stays || e.status == SRUP_E_DEVICE_OUT_OF_MEMORY) Free();
            return e;
        }
        catch (...)
        {
            if (!stays) Free();
            throw;
        }
    }

    void ObjectFinder::Free()
    {
        if (m_model) m_api.srup_selection_model_destroy(m_model);
        m_model = nullptr;
    }

    void ObjectFinder::Release()
    {
        std::lock_guard<std::mutex> guard(m_lock);
        m_stays = false;
        Free();
    }

    void ObjectFinder::ReleaseAround(std::function<void(std::vector<int32_t> const& used)> const& fn)
    {
        std::lock_guard<std::mutex> guard(m_lock);
        Free();
        fn(std::exchange(m_used, {}));
    }
}
