#include "SoftSteps.h"
#include "TileJoin.h"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <utility>

namespace srup_app
{
    namespace
    {
        constexpr int32_t kReach = 4 + 20 + 31; // pixels around a part of a result in which lie tiles that its blend reads (srup_job_blend)

        EngineError Status(srup_status s) // of what fails here, not in the engine
        {
            EngineError e;
            e.status = s;
            return e;
        }
        EngineError Asked(srup_cancel* cancel) { return Status(cancel && srup_cancel_requested(cancel) ? SRUP_CANCELLED : SRUP_OK); }

        size_t Count(PixelRect const& r) { return size_t(r.w) * r.h; }
        PixelRect WholeOf(SoftOf const& of, int32_t tile) { return SoftWhole(of.ground.tiles.at(size_t(tile)).at, of.ground.input); }

        EngineError Blended(srup_job const& job, srup_rect region, srup_blend_mode mode, float* rgb, srup_cancel* cancel)
        {
            srup_blend_options o{};
            srup_blend_options_init(&o);
            o.region = region;
            o.mode = mode;
            o.layer = SRUP_LAYER_MODEL;
            o.format = SRUP_FORMAT_RGB_F32;
            o.pixels = rgb;
            o.stride = size_t(region.width) * 12;
            return SoftError(JoinTiles(&job, &o, cancel));
        }

        // What the cells of `painted` have more than those of `plain`, both of 8 x 8 pixels; 0 to the bit where the pixels are the same
        std::vector<float> PaintOn(std::vector<float> const& painted, std::vector<float> const& plain, PixelRect const& cells)
        {
            std::vector<double> sum(Count(cells) * 3);
            size_t i = 0;
            for (int32_t y = 0; y < cells.h * 8; ++y)
                for (int32_t x = 0; x < cells.w * 8; ++x)
                    for (size_t k = 0; k < 3; ++k, ++i) sum[(size_t(y / 8) * cells.w + size_t(x / 8)) * 3 + k] += double(painted[i]) - plain[i];
            std::vector<float> out;
            for (double const v : sum) out.push_back(float(v / 64));
            return out;
        }
    }

    EngineError SoftGroundOf(srup_job const& large, uint32_t adapterScales, int32_t more, SoftGround& out)
    {
        return SoftGuarded([&]() -> EngineError {
            SoftGround g;
            srup_grid four{};
            four.size = sizeof(four);
            if (srup_status const s = srup_job_get_grid(&large, &four); s != SRUP_OK) return SoftError(s);
            g.settings.size = sizeof(g.settings);
            if (srup_status const s = srup_job_get_settings(&large, &g.settings); s != SRUP_OK) return SoftError(s);
            if (four.scale != 4) return Status(SRUP_E_INVALID_ARGUMENT);
            g.input = {uint32_t(four.width), uint32_t(four.height)};
            // As the 4x upscale, in fitted tiles, with the timestep that its Creativity has at 2x
            g.settings.scale = 2;
            g.settings.timestep = 0;
            g.settings.tiling = SRUP_TILING_AREA;
            if (!(adapterScales & SRUP_SCALE_X2)) std::fill(std::begin(g.settings.upscale_adapter), std::end(g.settings.upscale_adapter), '\0');
            g.twice.size = sizeof(g.twice);
            if (srup_status const s = srup_grid_compute_ex(four.width, four.height, 2, g.settings.overlap, SRUP_TILING_AREA, &g.twice); s != SRUP_OK) return SoftError(s);

            std::vector<srup_rect> above; // the 4x tiles
            for (int32_t i = 0; i < four.tile_count; ++i)
            {
                srup_tile_info t{};
                t.size = sizeof(t);
                if (srup_status const s = srup_grid_tile(&four, i, g.settings.seed, &t); s != SRUP_OK) return SoftError(s);
                above.push_back(t.output);
            }
            for (int32_t i = 0; i < g.twice.tile_count; ++i)
            {
                srup_tile_info t{};
                t.size = sizeof(t);
                if (srup_status const s = srup_grid_tile(&g.twice, i, g.settings.seed, &t); s != SRUP_OK) return SoftError(s);
                // (tiles begin and end on whole pixels of the photo)
                SoftTile const tile{{t.visible.x / 2, t.visible.y / 2, t.visible.width / 2, t.visible.height / 2}, false};
                PixelRect const c = SoftWhole(tile.at, g.input);
                int32_t const by = kReach + more, x0 = c.x * 8 - by, y0 = c.y * 8 - by, x1 = (c.x + c.w) * 8 + by, y1 = (c.y + c.h) * 8 + by;
                std::vector<int32_t> under;
                for (int32_t k = 0; c.w && k < four.tile_count; ++k)
                    if (srup_rect const& r = above[size_t(k)]; r.x < x1 && r.x + r.width > x0 && r.y < y1 && r.y + r.height > y0) under.push_back(k);
                g.tiles.push_back(tile);
                g.under.push_back(std::move(under));
            }
            out = std::move(g);
            return {};
        });
    }

    std::vector<SoftTile> SoftReady(SoftGround const& ground, srup_job const& large)
    {
        std::vector<SoftTile> out = ground.tiles;
        for (size_t i = 0; i < out.size(); ++i)
            out[i].ready = std::all_of(ground.under[i].begin(), ground.under[i].end(), [&](int32_t t) { return srup_job_tile_done(&large, t) != 0; });
        return out;
    }

    EngineError SoftBlurIn(SoftCard& card, SoftOf const& of, int32_t tile, std::shared_ptr<SoftBlur const>& out)
    {
        return SoftGuarded([&]() -> EngineError {
            PixelRect const c = WholeOf(of, tile);
            srup_image const* const image = of.picture.get();
            PixelSize const& photo = of.ground.input;
            if (!image || srup_image_width(image) != int32_t(photo.w) || srup_image_height(image) != int32_t(photo.h) || !c.w) return Status(SRUP_E_INVALID_ARGUMENT);
            uint8_t const* const px = srup_image_rgb8(image);
            size_t const row = size_t(c.w) * 2 * 3;
            std::vector<float> rgb, sigma(Count(c));
            rgb.reserve(row * c.h * 2);
            for (int32_t y = c.y * 2; y < (c.y + c.h) * 2; ++y)
            {
                uint8_t const* const from = px + (size_t(y) * photo.w + size_t(c.x) * 2) * 3;
                std::transform(from, from + row, std::back_inserter(rgb), [](uint8_t v) { return v / 255.0f; });
            }
            if (EngineError const e = card.Blur(rgb.data(), c.w * 2, c.h * 2, 0, 1, sigma.data(), sigma.size()); !e.Ok()) return e;
            out = std::make_shared<SoftBlur const>(SoftBlurOf(of.ground.tiles[size_t(tile)].at, photo, std::move(sigma)));
            return {};
        });
    }

    EngineError SoftSeenIn(SoftCard& card, SoftOf const& of, int32_t tile, srup_job const& twice, srup_cancel* cancel, std::shared_ptr<SoftSeen const>& out)
    {
        return SoftGuarded([&]() -> EngineError {
            PixelRect const c = WholeOf(of, tile);
            if (!c.w) return Status(SRUP_E_INVALID_ARGUMENT);
            // The tile's own pixels, without its neighbors: so it does not matter which of those are there. They begin at `output`, which can be outside
            // the picture: a little in most, and by hundreds of pixels when the photo is smaller than a tile.
            srup_tile_info t{};
            t.size = sizeof(t);
            if (srup_status const s = srup_grid_tile(&of.ground.twice, tile, of.ground.settings.seed, &t); s != SRUP_OK) return SoftError(s);
            size_t const stride = size_t(t.output.width) * 3;
            std::vector<float> own(stride * t.output.height), large(Count(c) * 64 * 3);
            if (srup_status const s = srup_job_tile_pixels(&twice, tile, SRUP_FORMAT_RGB_F32, own.data(), stride * sizeof(float)); s != SRUP_OK) return SoftError(s);
            SoftSeen m;
            srup_rect const at{c.x * 8, c.y * 8, c.w * 8, c.h * 8};
            if (EngineError const e = Blended(of.plain ? *of.plain : *of.large, at, SRUP_BLEND_FINAL, large.data(), cancel); !e.Ok()) return e;
            if (of.plain)
            {
                std::vector<float> painted(large.size());
                if (EngineError const e = Blended(*of.large, at, SRUP_BLEND_FINAL, painted.data(), cancel); !e.Ok()) return e;
                if (painted != large) m.paint = PaintOn(painted, large, c);
            }
            for (auto* v : {&m.mask, &m.blurTwice, &m.blurLarge, &m.detail}) v->resize(Count(c));
            m.means.resize(Count(c) * 3);
            srup_soft_seen seen{};
            srup_soft_seen_init(&seen);
            seen.mask = m.mask.data(), seen.blur_twice = m.blurTwice.data(), seen.blur_large = m.blurLarge.data(), seen.detail = m.detail.data(), seen.means = m.means.data();
            float const* const first = own.data() + size_t(c.y * 4 - t.output.y) * stride + size_t(c.x * 4 - t.output.x) * 3;
            if (EngineError const e = card.Compare(first, int64_t(stride), large.data(), 0, c.w * 4, c.h * 4, seen); !e.Ok()) return e;
            m.grain = seen.grain;
            out = std::make_shared<SoftSeen const>(SoftSeenOf(of.ground.tiles[size_t(tile)].at, of.ground.input, std::move(m)));
            return {};
        });
    }

    EngineError NextSoftTurn(SoftCard& card, SoftOf const& of, SoftKnown known, srup_job const* twice, srup_cancel* cancel, SoftTurn& out,
                             std::function<EngineError()> const& open)
    {
        return SoftGuarded([&]() -> EngineError {
            for (bool opened = !open;;)
            {
                if (EngineError const e = Asked(cancel); !e.Ok()) return e;
                SoftState state = SoftNext(of.wish, SoftReady(of.ground, *of.large), known);
                std::vector<int32_t> run, plain;
                if (bool const measures = !state.wantPhoto.empty() || !state.wantTiles.empty(); measures && !std::exchange(opened, true))
                    if (EngineError const e = open(); !e.Ok()) return e;
                for (int32_t const t : state.wantPhoto)
                {
                    if (EngineError const e = Asked(cancel); !e.Ok()) return e;
                    if (EngineError const e = SoftBlurIn(card, of, t, known.photo[t]); !e.Ok()) return e;
                }
                if (!state.wantPhoto.empty()) continue; // that may call for more 2x tiles: all of them in one run
                for (int32_t const t : of.plain ? state.wantTiles : std::vector<int32_t>{})
                    for (int32_t const k : of.ground.under[size_t(t)])
                        if (!srup_job_tile_done(of.plain.get(), k) && std::find(plain.begin(), plain.end(), k) == plain.end()) plain.push_back(k);
                for (int32_t const t : state.wantTiles)
                {
                    if (!plain.empty()) break;
                    if (EngineError const e = Asked(cancel); !e.Ok()) return e;
                    if (!twice || !srup_job_tile_done(twice, t)) run.push_back(t);
                    else if (EngineError const e = SoftSeenIn(card, of, t, *twice, cancel, known.tiles[t]); !e.Ok()) return e;
                }
                if (run.empty() && plain.empty() && !state.wantTiles.empty()) continue;
                out.known = std::move(known);
                out.state = std::move(state);
                out.run = std::move(run);
                out.runPlain = std::move(plain);
                return {};
            }
        });
    }

    EngineError NewSoftJob(SoftOf const& of, std::shared_ptr<srup_job>& out)
    {
        srup_job* made = nullptr;
        if (srup_status const s = srup_job_create(of.picture.get(), &of.ground.settings, &made); s != SRUP_OK) return SoftError(s);
        out.reset(made, [](srup_job* j) { srup_job_destroy(j); });
        return {};
    }

    EngineError ShareSoftTiles(srup_job const& twice, SoftTiles& to)
    {
        return SoftGuarded([&]() -> EngineError {
            srup_grid g{};
            g.size = sizeof(g);
            if (srup_status const s = srup_job_get_grid(&twice, &g); s != SRUP_OK) return SoftError(s);
            for (int32_t i = 0; i < g.tile_count; ++i)
            {
                if (!srup_job_tile_done(&twice, i) || to.contains(i)) continue;
                srup_tile* tile = nullptr;
                if (srup_status const s = srup_job_share_tile(&twice, i, &tile); s != SRUP_OK) return SoftError(s);
                to[i] = std::shared_ptr<srup_tile const>(tile, [](srup_tile const* t) { srup_tile_destroy(const_cast<srup_tile*>(t)); });
            }
            return {};
        });
    }

    EngineError TakeSoftTiles(srup_job& twice, SoftTiles const& from)
    {
        srup_grid g{};
        g.size = sizeof(g);
        if (srup_status const s = srup_job_get_grid(&twice, &g); s != SRUP_OK) return SoftError(s);
        for (auto const& [i, tile] : from)
        {
            if (!tile || i < 0 || i >= g.tile_count) continue;
            if (srup_status const s = srup_job_take_tile(&twice, i, tile.get()); s != SRUP_OK && s != SRUP_E_MISMATCH) return SoftError(s);
        }
        return {};
    }

    EngineError LaidSoftJob(SoftOf const& of, SoftTiles const& tiles, std::vector<int32_t> const& laid, SoftJob& out)
    {
        std::shared_ptr<srup_job> job;
        if (EngineError const e = NewSoftJob(of, job); !e.Ok()) return e;
        for (int32_t const t : laid)
        {
            auto const it = tiles.find(t);
            if (it == tiles.end() || !it->second) return Status(SRUP_E_TILES_MISSING);
            if (srup_status const s = srup_job_take_tile(job.get(), t, it->second.get()); s != SRUP_OK) return SoftError(s);
        }
        out = std::move(job);
        return {};
    }

    EngineError SoftMeansOf(SoftOf const& of, srup_job const& laidJob, std::vector<int32_t> const& laid, srup_cancel* cancel, SoftMeans& out)
    {
        return SoftGuarded([&]() -> EngineError {
            constexpr int32_t kStrip = 64; // rows of cells
            int32_t x0 = INT32_MAX, y0 = INT32_MAX, x1 = 0, y1 = 0;
            for (int32_t const t : laid)
                if (PixelRect const c = WholeOf(of, t); c.w) x0 = std::min(x0, c.x), y0 = std::min(y0, c.y), x1 = std::max(x1, c.x + c.w), y1 = std::max(y1, c.y + c.h);
            SoftMeans m;
            if (x0 < x1) m.cells = {x0, y0, x1 - x0, y1 - y0};
            m.rgb.resize(Count(m.cells) * 3);
            size_t const row = size_t(m.cells.w) * 4 * 3;
            std::vector<float> px;
            std::vector<double> sum;
            for (int32_t y = 0; y < m.cells.h; y += kStrip)
            {
                int32_t const n = std::min(kStrip, m.cells.h - y);
                px.assign(row * n * 4, 0.0f); // (what no laid tile covers stays 0, and nobody reads it)
                if (EngineError const e = Blended(laidJob, {m.cells.x * 4, (m.cells.y + y) * 4, m.cells.w * 4, n * 4}, SRUP_BLEND_PARTIAL, px.data(), cancel); !e.Ok()) return e;
                for (int32_t j = 0; j < n; ++j)
                {
                    sum.assign(size_t(m.cells.w) * 3, 0.0);
                    for (int32_t k = 0; k < 4; ++k)
                    {
                        float const* p = px.data() + row * (size_t(j) * 4 + k);
                        for (int32_t x = 0; x < m.cells.w * 4; ++x, p += 3)
                            for (int32_t c = 0; c < 3; ++c) sum[size_t(x / 4) * 3 + c] += p[c];
                    }
                    std::transform(sum.begin(), sum.end(), m.rgb.begin() + ptrdiff_t((size_t(y) + j) * m.cells.w * 3), [](double v) { return float(v / 16); });
                }
            }
            out = std::move(m);
            return {};
        });
    }
}
