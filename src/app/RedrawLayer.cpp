#include "RedrawLayer.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <optional>
#include <utility>

#include "FaceFinish.h"

namespace srup_app
{
    namespace
    {
        srup_rect Both(srup_rect const& a, srup_rect const& b)
        {
            int32_t const x0 = std::max(a.x, b.x), y0 = std::max(a.y, b.y), x1 = std::min(a.x + a.width, b.x + b.width), y1 = std::min(a.y + a.height, b.y + b.height);
            return x0 < x1 && y0 < y1 ? srup_rect{x0, y0, x1 - x0, y1 - y0} : srup_rect{};
        }
        srup_rect RectOf(PixelRect const& r) { return {r.x, r.y, r.w, r.h}; }
        srup_rect Around(srup_rect const& a, srup_rect const& b)
        {
            int32_t const x0 = std::min(a.x, b.x), y0 = std::min(a.y, b.y), x1 = std::max(a.x + a.width, b.x + b.width), y1 = std::max(a.y + a.height, b.y + b.height);
            return {x0, y0, x1 - x0, y1 - y0};
        }
        int64_t AreaOf(srup_rect const& r) { return int64_t(r.width) * r.height; }
        constexpr int32_t kPart = 512; // so large at most is what is composed at once: several threads share a picture then

        // So far around a pixel lie tiles that it depends on (srup.h: srup_job_blend, srup_job_hold_colors, srup_job_hold_hints). More than it needs in
        // some jobs: a drawing is seen a little later then.
        int32_t ReachOf(EngineJob const& job)
        {
            constexpr int32_t kSeams = 4 + 20, kFlash = 31, kHints = 84;
            return kSeams + kFlash + (job.Hints() ? kHints : 0) + job.HoldReach();
        }

        bool SameMask(RedrawMask const& a, RedrawMask const& b) { return a.at == b.at && a.weight == b.weight; }

        // Whether two places are laid on alike, given the same drawing.
        bool SamePlace(RedrawPlace const& a, RedrawPlace const& b)
        {
            return &a == &b || (a.cut == b.cut && a.method == b.method && a.sigma == b.sigma && a.crowd == b.crowd && a.upscaled == b.upscaled && SameMask(a.mask, b.mask) &&
                                std::equal(a.heads.begin(), a.heads.end(), b.heads.begin(), b.heads.end(),
                                           [](HeadBox const& p, HeadBox const& q) { return p.x0 == q.x0 && p.y0 == q.y0 && p.x1 == q.x1 && p.y1 == q.y1; }) &&
                                std::equal(a.above.begin(), a.above.end(), b.above.begin(), b.above.end(), SameMask));
        }
    }

    std::vector<srup_rect> Joined(std::vector<srup_rect> rects, int32_t most)
    {
        constexpr int64_t kSlack = 128 * 128; // each one costs something of its own
        std::vector<srup_rect> joined;
        while (!rects.empty())
        {
            srup_rect r = rects.back();
            rects.pop_back();
            if (r.width <= 0 || r.height <= 0) continue;
            for (size_t i = 0; i < joined.size();)
            {
                srup_rect const both = Around(r, joined[i]);
                if (AreaOf(both) > AreaOf(r) + AreaOf(joined[i]) + kSlack)
                {
                    ++i;
                    continue;
                }
                r = both; // larger now: those before it are asked again
                joined[i] = joined.back();
                joined.pop_back();
                i = 0;
            }
            joined.push_back(r);
        }
        std::vector<srup_rect> out;
        for (srup_rect const& r : joined)
        {
            int32_t const nx = (r.width + most - 1) / most, ny = (r.height + most - 1) / most;
            auto const cut = [](int32_t n, int32_t of, int32_t at) { return int32_t(int64_t(n) * at / of); };
            for (int32_t j = 0; j < ny; ++j)
                for (int32_t i = 0; i < nx; ++i)
                {
                    int32_t const x0 = cut(r.width, nx, i), y0 = cut(r.height, ny, j);
                    out.push_back({r.x + x0, r.y + y0, cut(r.width, nx, i + 1) - x0, cut(r.height, ny, j + 1) - y0});
                }
        }
        return out;
    }

    RedrawLayer::RedrawLayer(EngineJob const& job, std::vector<Piece> pieces, Of of, RedrawLayer const* before)
        : m_job(job.Id()), m_scale(job.Grid().scale), m_size{uint32_t(job.Grid().output_width), uint32_t(job.Grid().output_height)}, m_of(std::move(of)),
          m_pieces(std::move(pieces))
    {
        if (m_of.soft && m_of.soft->JobId() != m_job) m_of.soft = nullptr;
        if (m_of.soft && !m_of.card) m_of.card = std::make_shared<SoftCard>(); // (never opened)
        srup_grid const& g = job.Grid();
        std::vector<srup_rect> tiles;
        for (int32_t i = 0; i < g.tile_count; ++i)
        {
            srup_tile_info info{};
            info.size = sizeof(info);
            tiles.push_back(job.Api().srup_grid_tile(&g, i, 0, &info) == SRUP_OK ? info.visible : srup_rect{});
        }
        int32_t const reach = ReachOf(job);
        if (before && before->m_job != m_job) before = nullptr;
        for (Piece const& p : m_pieces)
        {
            size_t same = 0;
            while (before && same < before->m_pieces.size() && !(p.drawn && before->m_pieces[same].drawn == p.drawn && SamePlace(*before->m_pieces[same].place, *p.place))) ++same;
            if (before && same < before->m_pieces.size())
            {
                m_slots.push_back(before->m_slots[same]);
                continue;
            }
            auto slot = std::make_shared<Slot>();
            PixelRect const at = FinishPart(*p.place, m_scale, m_size); // (what the drawing itself is cut from lies in it)
            srup_rect const seen{at.x - reach, at.y - reach, at.w + 2 * reach, at.h + 2 * reach};
            for (size_t i = 0; i < tiles.size() && !p.place->covered; ++i)
                if (Both(tiles[i], seen).width > 0) slot->tiles.push_back(int32_t(i));
            m_slots.push_back(std::move(slot));
        }
    }

    RedrawLayer::RedrawLayer(RedrawLayer const& before, size_t piece, RedrawnCutPtr drawn)
        : m_job(before.m_job), m_scale(before.m_scale), m_size(before.m_size), m_of(before.m_of), m_pieces(before.m_pieces), m_slots(before.m_slots)
    {
        if (piece >= m_pieces.size() || m_pieces[piece].place->covered) return; // (asked for before that was known)
        m_pieces[piece].failed = !drawn;
        m_pieces[piece].drawn = std::move(drawn);
        auto slot = std::make_shared<Slot>(); // the fit was of the other drawing
        slot->tiles = m_slots[piece]->tiles;
        m_slots[piece] = std::move(slot);
    }

    size_t RedrawLayer::Done() const
    {
        return size_t(std::count_if(m_pieces.begin(), m_pieces.end(), [](Piece const& p) { return !p.Missing(); }));
    }

    size_t RedrawLayer::Failed() const
    {
        return size_t(std::count_if(m_pieces.begin(), m_pieces.end(), [](Piece const& p) { return p.failed; }));
    }

    bool RedrawLayer::SoftWaits(uint64_t stroke) const
    {
        return std::any_of(m_of.softStrokes.begin(), m_of.softStrokes.end(), [&](SoftOne const& s) { return s.stroke == stroke && !s.laid; });
    }

    std::vector<RedrawnCutPtr> RedrawLayer::Faces() const
    {
        std::vector<RedrawnCutPtr> out;
        for (Piece const& p : m_pieces)
            if (p.place->Found()) out.push_back(p.drawn);
        return out;
    }

    std::vector<bool> RedrawLayer::Covered() const
    {
        std::vector<bool> out;
        for (Piece const& p : m_pieces)
            if (p.place->Found()) out.push_back(p.place->covered);
        return out;
    }

    std::optional<SmallFaces> RedrawLayer::FacesSettled() const
    {
        if (!m_of.faces || !m_of.faces->searched || !Whole()) return std::nullopt;
        std::vector<bool> const laid = LaidOf(*m_of.faces, Faces());
        return laid.size() == m_of.faces->windows.size() ? Settled(*m_of.faces, laid) : std::nullopt;
    }

    size_t RedrawLayer::FacesRebuilt() const
    {
        size_t n = 0;
        for (Piece const& p : m_pieces)
            if (p.place->Found() && p.drawn && p.drawn->LiesOn(p.place->crowd)) n += p.place->heads.size();
        return n;
    }

    size_t RedrawLayer::FacesLeft() const
    {
        size_t n = 0;
        for (Piece const& p : m_pieces)
            if (p.place->Found() && p.drawn && !p.drawn->LiesOn(p.place->crowd)) n += p.place->heads.size();
        return n;
    }

    bool RedrawLayer::OfCrowd(bool rebuilt) const
    {
        return std::any_of(m_pieces.begin(), m_pieces.end(), [&](Piece const& p) { return p.place->crowd && !p.place->heads.empty() && p.drawn && p.drawn->LiesOn(true) == rebuilt; });
    }

    size_t RedrawLayer::PlacesDrawn() const
    {
        return size_t(std::count_if(m_pieces.begin(), m_pieces.end(), [](Piece const& p) { return !p.place->Found() && p.drawn; }));
    }

    size_t RedrawLayer::PlacesOutOfFocus() const
    {
        // (Under a later stroke only the soft edges are left of a place, where both count: w * (1 - w), never more than a fourth.)
        auto const shows = [](RedrawMask const& m) { return std::any_of(m.weight.begin(), m.weight.end(), [](float w) { return w > 0.5f; }); };
        return size_t(std::count_if(m_pieces.begin(), m_pieces.end(), [&](Piece const& p) { return !p.place->Found() && p.drawn && p.drawn->haze && shows(p.place->mask); }));
    }

    std::optional<SmallFaces> RedrawLayer::FacesDrawn() const
    {
        SmallFaces out;
        out.input = {m_size.w / uint32_t(m_scale), m_size.h / uint32_t(m_scale)};
        out.searched = true;
        if (m_of.faces) out.upscaled = m_of.faces->upscaled;
        if (!m_of.faces) return SoftHeads() ? std::optional(std::move(out)) : std::nullopt;
        SmallFaces const& all = *m_of.faces;
        std::vector<bool> drawn, in(all.heads.size());
        for (Piece const& p : m_pieces)
            if (p.place->Found()) drawn.push_back(p.drawn || p.place->covered);
        for (size_t i = 0; i < std::min(drawn.size(), all.windows.size()); ++i)
            for (uint32_t const head : all.windows[i].heads) in[head] = drawn[i];
        out.input = all.input;
        out.soft = all.soft;
        for (size_t i = 0; i < in.size(); ++i)
        {
            if (!in[i]) continue;
            out.heads.push_back(all.heads[i]);
            out.first += i < all.first;
            out.crowd += i < all.crowd;
        }
        return out.heads.empty() && !SoftHeads() ? std::nullopt : std::optional(std::move(out));
    }

    bool RedrawLayer::Ready(EngineJob const& job, size_t i) const
    {
        if (job.Id() != m_job || i >= m_pieces.size() || !m_pieces[i].drawn) return false;
        Slot& s = *m_slots[i];
        if (s.there) return true;
        if (!std::all_of(s.tiles.begin(), s.tiles.end(), [&](int32_t t) { return job.TileDone(t); })) return false;
        s.there = true; // a job never loses a tile
        return true;
    }

    srup_rect RedrawLayer::Reach(size_t i) const
    {
        RedrawPlace const& p = *m_pieces[i].place;
        PixelRect const& m = p.Found() ? p.cut : p.mask.at;
        return Both({m.x * m_scale, m.y * m_scale, m.w * m_scale, m.h * m_scale}, {0, 0, int32_t(m_size.w), int32_t(m_size.h)});
    }

    std::vector<srup_rect> RedrawLayer::ReadyWith(EngineJob const& job, int32_t tile) const
    {
        std::vector<srup_rect> out;
        for (size_t i = 0; i < m_pieces.size(); ++i)
            if (auto const& t = m_slots[i]->tiles; std::find(t.begin(), t.end(), tile) != t.end() && Ready(job, i)) AddChanges(i, {0, 0, int32_t(m_size.w), int32_t(m_size.h)}, out);
        return Joined(std::move(out), kPart);
    }

    void RedrawLayer::AddChanges(size_t i, srup_rect const& within, std::vector<srup_rect>& to) const
    {
        srup_rect const at = Both(Reach(i), within);
        if (at.width == 0) return;
        RedrawPlace const& p = *m_pieces[i].place;
        if (!p.Found()) return to.push_back(at);
        if (m_pieces[i].drawn && !m_pieces[i].drawn->LiesOn(p.crowd)) return; // the upscale stays
        for (HeadBox const& h : p.heads) // (LayHeads; what a stroke takes away only makes it less)
        {
            LayMask const m = HeadMask(h.x0 * m_scale, h.y0 * m_scale, h.x1 * m_scale, h.y1 * m_scale);
            double const w = m.rx * m.none, t = m.ry * m.none;
            int32_t const x0 = int32_t(std::floor(m.cx - w)), y0 = int32_t(std::floor(m.cy - t));
            srup_rect const r = Both({x0, y0, int32_t(std::ceil(m.cx + w)) - x0, int32_t(std::ceil(m.cy + t)) - y0}, at);
            if (r.width > 0) to.push_back(r);
        }
    }

    std::vector<srup_rect> RedrawLayer::In(EngineJob const& job, srup_rect const& region) const
    {
        std::vector<srup_rect> out;
        if (m_of.soft && job.Id() == m_job) out = m_of.soft->Changes(region); // (it is made once all tiles under it are there)
        for (size_t i = 0; i < m_pieces.size(); ++i)
            if (Both(Reach(i), region).width > 0 && Ready(job, i)) AddChanges(i, region, out);
        return Joined(std::move(out), kPart);
    }

    EngineError RedrawLayer::Fit(EngineJob const& job, size_t i, srup_cancel* cancel) const
    {
        Slot& s = *m_slots[i];
        std::lock_guard<std::mutex> guard(s.lock);
        if (s.made) return {};
        Piece const& p = m_pieces[i];
        PixelRect const at = FinishPart(*p.place, m_scale, m_size);
        std::vector<float> normal(size_t(at.w) * at.h * 3);
        srup_blend_options o{};
        job.Api().srup_blend_options_init(&o);
        o.region = RectOf(at);
        o.mode = SRUP_BLEND_PARTIAL; // other tiles may be missing; these pixels are the final ones all the same
        o.layer = SRUP_LAYER_MODEL;
        o.format = SRUP_FORMAT_RGB_F32;
        o.pixels = normal.data();
        o.stride = size_t(at.w) * 12;
        if (EngineError const e = job.Blend(o, cancel); !e.Ok()) return e;
        if (p.place->Found() || p.place->upscaled)
        {
            if (auto fit = FitFaces(*p.place, p.drawn, m_scale, m_size, {at, normal.data(), size_t(at.w) * 3})) s.fit.push_back(std::move(*fit));
        }
        else if (auto const window = WindowOf(*p.place, p.drawn, m_scale)) s.fit.push_back(FitWindow(*window, normal.data(), size_t(at.w) * 3));
        s.made = true;
        return {};
    }

    EngineError RedrawLayer::LayOnto(EngineJob const& job, srup_rect const& region, float* rgb, size_t stride, srup_cancel* cancel) const
    {
        if (m_of.soft && job.Id() == m_job)
            if (EngineError e = m_of.soft->Apply(*m_of.card, m_job, region, rgb, stride, cancel); !e.Ok())
            {
                e.soft = !e.Cancelled();
                return e;
            }
        std::vector<LayFit> fits; // (they share their pixels)
        for (size_t i = 0; i < m_pieces.size(); ++i)
        {
            std::vector<srup_rect> here;
            if (Both(Reach(i), region).width > 0 && Ready(job, i)) AddChanges(i, region, here);
            if (here.empty()) continue;
            if (EngineError const e = Fit(job, i, cancel); !e.Ok()) return e;
            fits.insert(fits.end(), m_slots[i]->fit.begin(), m_slots[i]->fit.end());
        }
        if (!fits.empty()) LayOn(rgb, stride, {region.x, region.y, region.width, region.height}, m_size, fits);
        return {};
    }

    std::vector<srup_rect> RedrawLayer::Differ(RedrawLayer const* before, RedrawLayer const* now, EngineJob const& job)
    {
        std::vector<srup_rect> out;
        if (before == now) return out;
        srup_rect const all{0, 0, job.Grid().output_width, job.Grid().output_height};
        bool const one = before && now && before->m_job == now->m_job;
        auto const add = [&](RedrawLayer const& from, RedrawLayer const* other) {
            for (size_t i = 0; i < from.m_pieces.size(); ++i)
            {
                Piece const& p = from.m_pieces[i];
                if (!p.drawn || (&from == now && !from.Ready(job, i))) continue; // (its last tile brings it: ReadyWith)
                if (one && std::any_of(other->m_pieces.begin(), other->m_pieces.end(), [&](Piece const& q) { return q.drawn == p.drawn && SamePlace(*p.place, *q.place); })) continue;
                from.AddChanges(i, all, out); // all of its heads, also when only one came or went: how the others are laid on goes by them all
            }
        };
        if (before) add(*before, now);
        if (now) add(*now, before);
        auto const soft = SoftLayer::Differ(before ? before->m_of.soft.get() : nullptr, now && now->m_job == job.Id() ? now->m_of.soft.get() : nullptr);
        out.insert(out.end(), soft.begin(), soft.end());
        return Joined(std::move(out), kPart);
    }

    std::shared_ptr<RedrawLayer const> LayerFor(EngineJob const& job, RedrawAsk const& ask, RedrawLayer const* before, RedrawStore& store,
                                                std::vector<TouchActionPtr>* tooLarge)
    {
        int32_t const scale = job.Grid().scale;
        std::vector<RedrawWish> wishes = RedrawWishesOf(ask.actions);
        int32_t const wanted = ask.asked ? ask.asked : scale;
        for (RedrawWish& w : wishes) w.off = (w.method == RedrawMethod::Soft && !SoftAt(wanted)) || (w.method == RedrawMethod::Clear && !ClearAt(wanted));
        std::vector<size_t> large;
        std::vector<RedrawSoft> soft;
        std::vector<RedrawPlace> places = PlacesOf(wishes, ask.place, scale, &large, &soft);
        RedrawLayer::Of of;
        of.wish = ask.wish, of.faces = ask.faces, of.card = ask.card;
        of.off = size_t(std::count_if(wishes.begin(), wishes.end(), [](RedrawWish const& w) { return w.off; }));

        SoftOutcome const* const known = ask.soft && ask.soft->job == job.Id() ? ask.soft.get() : nullptr;
        if (known) of.soft = known->layer;
        if (ask.look && ask.look->JobId() == job.Id() && !(known && known->failed)) of.soft = ask.look;
        auto const has = [](std::vector<uint64_t> const& hashes, uint64_t h) { return std::find(hashes.begin(), hashes.end(), h) != hashes.end(); };
        PixelSize const input{uint32_t(ask.place.input.w), uint32_t(ask.place.input.h)};
        bool all = true; // what is known is of all these strokes
        for (RedrawSoft const& s : soft)
        {
            auto cells = std::make_shared<SoftStroke const>(SoftStrokeOf(s.mask, input));
            bool const asked = known && has(known->strokes, cells->hash), laid = (of.soft && has(of.soft->Strokes(), cells->hash)) || (asked && known->settled);
            all = all && asked;
            of.softStrokes.push_back({wishes[s.wish].stroke->hash, std::move(cells), laid});
        }
        if (known && known->failed && all) // the picture is that without any soft part: those strokes take nothing away
        {
            of.softFailed = true;
            for (RedrawLayer::SoftOne& s : of.softStrokes) s.laid = true;
            if (!soft.empty())
            {
                for (RedrawWish& w : wishes) w.off = w.off || w.method == RedrawMethod::Soft;
                large.clear(), soft.clear();
                places = PlacesOf(wishes, ask.place, scale, &large);
            }
        }
        if (ask.faces)
        {
            std::vector<RedrawPlace> faces = PlacesOf(*ask.faces, places, soft); // the last: the user waits for the strokes
            if (of.soft) LeaveCovered(faces, *ask.faces, of.soft->Map(), scale);
            places.insert(places.end(), std::make_move_iterator(faces.begin()), std::make_move_iterator(faces.end()));
        }
        for (size_t i = 0; i < wishes.size(); ++i)
        {
            if (wishes[i].off || wishes[i].method == RedrawMethod::Soft) continue;
            bool const none = std::find(large.begin(), large.end(), i) != large.end();
            if (!none) of.strokes.push_back(wishes[i].stroke->hash);
            else
            {
                ++of.tooLarge;
                if (tooLarge) tooLarge->push_back(wishes[i].stroke);
            }
        }
        std::vector<RedrawLayer::Piece> pieces;
        for (RedrawPlace& place : places)
        {
            RedrawLayer::Piece p;
            bool const ofJob = place.upscaled && scale == kSourceScale; // a drawing of this job's own result
            p.key = KeyOf(job, {.cut = place.cut, .method = place.method, .found = place.Found(), .upscaled = place.upscaled}, ask.settings);
            p.stroke = place.Found() ? 0 : wishes[place.wish].stroke->hash;
            if (before && !place.covered)
                for (RedrawLayer::Piece const& q : before->Pieces())
                    if ((q.drawn || q.failed) && q.key == p.key) p.drawn = q.drawn, p.failed = q.failed;
            if (!p.drawn && !place.covered && !ofJob) p.drawn = store.Find(p.key);
            if (!p.drawn && !place.covered && ofJob && !store.Empty()) // after a stroke somewhere else the upscale is another, and mostly the same here
                if (auto const key = SourceKeyOf(job, place.cut, UpscaledSettings(ask.settings, place.Found()))) p.drawn = store.Find(*key);
            if (p.drawn) p.failed = false;
            p.place = std::make_shared<RedrawPlace const>(std::move(place));
            pieces.push_back(std::move(p));
        }
        return std::make_shared<RedrawLayer const>(job, std::move(pieces), std::move(of), before);
    }
}
