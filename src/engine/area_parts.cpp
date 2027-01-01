#include "area_parts.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <thread>

#include "api_internal.h"
#include "area_plan.h"
#include "common.h"
#include "job.h"
#include "merge_tile.h"
#include "parallel.h"
#include "tile_tones.h"

namespace srup {

namespace {

int threads() { return static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u)); }
bool meet(const Rect& a, const Rect& b) { return a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h; }

}  // namespace

AreaParts Job::area_parts(int variant, bool make) const {
    AreaParts a;
    if (!outside_ || finer_ || grid_.tiling != Tiling::Area || grid_.count() < 2 || grid_.shrink != 1) return a;
    const Job& below = *outside_->before;
    if (below.imported()) return a;  // it has no tiles, whatever has() says
    std::vector<char> tiles(grid_.count());
    uint64_t whole = 0;
    bool ring = false;
    PartCells on(grid_);
    const PartCells in = cells_of_mask(grid_, outside_->mask, outside_->w, outside_->h);
    for (int i = 0; i < grid_.count(); ++i) {
        if (has(i) || !touched(i) || !below.has(i)) continue;
        tiles[i] = 1, whole += grid_.pixels(i);
        const Rect o = grid_.visible_rect(i);
        const bool from = base(i).pixels != nullptr;  // then only what differs from that, and a step to it
        ring = ring || from;
        for (int y = o.y / kPartCell; y <= (o.y + o.h - 1) / kPartCell; ++y)
            for (int x = o.x / kPartCell; x <= (o.x + o.w - 1) / kPartCell; ++x)
                if (const size_t k = static_cast<size_t>(y) * on.cols + x; in.on[k] && (!from || outside_->apart.on[k])) on.on[k] = 1;
    }
    if (whole == 0) return a;
    std::vector<WholePart> parts = ring ? area_boxes(grid_, with_ring(on), kAreaPartRingMargin) : area_boxes(grid_, on, kAreaPartMargin);
    uint64_t sum = 0;
    for (const WholePart& p : parts)
        sum += shared_grid(p.region.w / grid_.scale, p.region.h / grid_.scale, grid_.scale, set_.overlap, Tiling::Area)->total_pixels();
    if (static_cast<double>(sum) > kAreaPartsMost * static_cast<double>(whole)) return a;
    a.share = static_cast<double>(sum) / static_cast<double>(whole);
    a.parts = std::move(parts), a.apart = std::move(on), a.tiles = std::move(tiles);
    if (!make) return a;
    a.made.resize(a.parts.size());
    const size_t plane = static_cast<size_t>(grid_.Hp) * grid_.Wp;
    for (const WholePart& p : a.parts) {
        const int x = p.region.x / grid_.scale + grid_.padX, y = p.region.y / grid_.scale + grid_.padY, w = p.region.w / grid_.scale, h = p.region.h / grid_.scale;
        std::vector<uint8_t> rgb(3 * static_cast<size_t>(w) * h);  // (the job's own pixels were 8 bits)
        for (int j = 0; j < h; ++j)
            for (int i = 0; i < w; ++i)
                for (size_t c = 0; c < 3; ++c)
                    rgb[(static_cast<size_t>(j) * w + i) * 3 + c] = static_cast<uint8_t>(std::lround(padded_[c * plane + static_cast<size_t>(y + j) * grid_.Wp + x + i] * 255.0f));
        auto job = std::make_shared<Job>(rgb.data(), w, h, set_);
        job->signal_share = signal_share, job->signal_light = signal_light;
        job->one_evened = evens_tones(variant);
        a.jobs.push_back(std::move(job));
    }
    return a;
}

std::vector<int> Job::area_needs(const AreaParts& a, int i) const {
    std::vector<int> v;
    for (size_t k = 0; k < a.parts.size(); ++k)
        if (a.jobs[k] && meet(a.parts[k].core, grid_.visible_rect(i))) v.push_back(static_cast<int>(k));
    return v;
}

void Job::area_made(AreaParts& a, int k, CancelFlag cancel) const {
    const Rect &c = a.parts[k].core, &r = a.parts[k].region;
    std::vector<float> px(3 * static_cast<size_t>(c.w) * c.h);
    a.jobs[k]->blend_rows({c.x - r.x, c.y - r.y, c.w, c.h}, false, false, cancel, [&](int y, const float* rgb, const uint8_t*) {
        std::copy_n(rgb, 3 * static_cast<size_t>(c.w), px.data() + 3 * static_cast<size_t>(y - (c.y - r.y)) * c.w);
    });
    a.made[k] = std::move(px);
    a.jobs[k].reset();
}

void Job::store_of_areas(const AreaParts& a, int i) {
    const Job& below = *outside_->before;
    const Rect o = grid_.output_rect(i), seen = grid_.visible_rect(i);
    const size_t n = grid_.pixels(i);
    const bool f16 = tiles_f16(), even = evens_tones();
    const TilePixels was = below.pixels(i);
    const SharedTile from = base(i);
    std::shared_ptr<const TileTones> light = even ? below.tones({i})[i] : nullptr, theirs = even ? from.tones : nullptr;
    if (from.pixels && theirs && theirs->now == light->now && !theirs->was) theirs = light;  // it was laid together like this one
    auto out = std::make_unique_for_overwrite<uint16_t[]>(3 * n);
    std::memcpy(out.get(), was.get(), 3 * n * sizeof(uint16_t));
    const MaskPart p = mask_part(grid_, o, outside_->w, outside_->h);
    const std::vector<float> mask = cut_mask(outside_->mask, p);
    auto value = [f16](uint16_t b) { return f16 ? f16_to_f32(b) : bf16_to_f32(b); };
    auto bits = [f16](float v) { return f16 ? f32_to_f16(v) : f32_to_bf16(v); };
    std::vector<int> here;
    for (size_t k = 0; k < a.parts.size(); ++k)
        if (!a.made[k].empty() && meet(a.parts[k].core, seen)) here.push_back(static_cast<int>(k));
    parallel_strided(seen.h, threads(), [&](int row) {
        const int y = seen.y + row, ty = y - o.y;
        std::vector<float> add(o.w, 0.0f), added(o.w, 0.0f);
        bool lit = false;
        for (int x = seen.x; x < seen.x + seen.w; ++x) {
            const int tx = x - o.x;
            const float w = std::min(mask_weight(p, mask.data(), tx, ty), 1.0f);
            if (w <= 0) continue;
            if (even && !lit) {
                lit = true;
                light->row(ty, 0, o.w, add.data());
                if (from.pixels) (theirs ? theirs : light)->row(ty, 0, o.w, added.data());
            }
            const size_t e = static_cast<size_t>(ty) * o.w + tx;
            const float* made = nullptr;
            for (const int k : here)
                if (const Rect& c = a.parts[k].core; x >= c.x && x < c.x + c.w && y >= c.y && y < c.y + c.h)
                    made = a.made[k].data() + 3 * (static_cast<size_t>(y - c.y) * c.w + (x - c.x));
            if (!made && !from.pixels) continue;
            const float fresh = !made ? 0.0f : from.pixels ? part_weight(a.apart, x, y) : 1.0f;
            for (size_t c = 0; c < 3; ++c) {
                uint16_t& to = out[c * n + e];
                float v = 0;
                if (from.pixels) {
                    if (fresh <= 0 && theirs == light) {  // as it is there, to the last bit
                        to = from.pixels.get()[c * n + e];
                        continue;
                    }
                    v = value(from.pixels.get()[c * n + e]) + 2 * (added[tx] - add[tx]);
                }
                if (fresh > 0) {
                    const float below_it = value(to), now = 2 * (made[c] - add[tx]) - 1;
                    const float mixed = w >= 1 ? now : below_it + (now - below_it) * w;
                    v = fresh >= 1 ? mixed : v + (mixed - v) * fresh;
                }
                to = bits(v);
            }
        }
    });
    if (even) {
        std::lock_guard lk(tones_m_);
        tones_[i] = light;
    }
    if (from.drift) set_drift(i, from.drift);
    store(i, TilePixels(std::move(out)));
}

}  // namespace srup
