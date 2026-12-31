#include "whole_parts.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

#include "common.h"
#include "area_parts.h"
#include "job.h"
#include "merge_tile.h"
#include "parallel.h"

namespace srup {

namespace {

struct Around {
    int margin, least;  // least: of a region's side, where the picture has it
};
constexpr Around kInWhole{kPartMargin, 512};             // the model pads what is under 496
constexpr int kOnTokens = 16;
constexpr long long kEach = 400 * 400;  // what a part costs besides its pixels

long long area(const Rect& r) { return static_cast<long long>(r.w) * r.h; }

void around(const Around& a, int at, int length, int all, int& from, int& size) {
    const int margin = std::max(a.margin, (a.least - length + 1) / 2);
    from = std::max(at - margin, 0) / kOnTokens * kOnTokens;
    size = std::min((at + length + margin + kOnTokens - 1) / kOnTokens * kOnTokens, all) - from;
    if (size >= a.least) return;
    const int end = from + size;  // at the picture's edge: more on the other side
    from = std::max(std::min(from, (all - a.least) / kOnTokens * kOnTokens), 0);
    size = std::min(std::max(end - from, a.least), all - from);
}

struct Box {  // cells
    int x0, y0, x1, y1;
};
WholePart part_of(const Grid& g, const Around& a, const Box& b) {
    const int x = b.x0 * kPartCell, y = b.y0 * kPartCell;
    WholePart p{{x, y, std::min(b.x1 * kPartCell, g.outW) - x, std::min(b.y1 * kPartCell, g.outH) - y}, {}};
    around(a, p.core.x, p.core.w, g.outW, p.region.x, p.region.w);
    around(a, p.core.y, p.core.h, g.outH, p.region.y, p.region.h);
    return p;
}

struct Splitter {
    const Grid& g;
    const PartCells& c;
    const Around& a;
    std::vector<int> sums;  // of the cells above and left of a corner
    std::vector<WholePart> out;

    Splitter(const Grid& grid, const PartCells& cells, const Around& how) : g(grid), c(cells), a(how), sums(static_cast<size_t>(cells.cols + 1) * (cells.rows + 1)) {
        const int n = c.cols + 1;
        for (int y = 0; y < c.rows; ++y)
            for (int x = 0; x < c.cols; ++x) {
                const size_t k = static_cast<size_t>(y + 1) * n + x + 1;
                sums[k] = sums[k - 1] + sums[k - n] - sums[k - n - 1] + (c.at(x, y) ? 1 : 0);
            }
    }
    int count(const Box& b) const {
        const int n = c.cols + 1;
        auto at = [&](int x, int y) { return sums[static_cast<size_t>(y) * n + x]; };
        return at(b.x1, b.y1) - at(b.x0, b.y1) - at(b.x1, b.y0) + at(b.x0, b.y0);
    }
    std::optional<Box> tight(Box b) const {
        if (count(b) == 0) return std::nullopt;
        while (count({b.x0, b.y0, b.x0 + 1, b.y1}) == 0) ++b.x0;
        while (count({b.x1 - 1, b.y0, b.x1, b.y1}) == 0) --b.x1;
        while (count({b.x0, b.y0, b.x1, b.y0 + 1}) == 0) ++b.y0;
        while (count({b.x0, b.y1 - 1, b.x1, b.y1}) == 0) --b.y1;
        return b;
    }
    long long cost(const std::optional<Box>& b) const { return b ? area(part_of(g, a, *b).region) + kEach : 0; }
    // In two where that is less to compute, again and again. b: tight.
    void split(const Box& b) {
        long long best = cost(b);
        std::pair<std::optional<Box>, std::optional<Box>> halves;
        auto look = [&](const Box& one, const Box& two) {
            const auto y = tight(one), z = tight(two);
            if (const long long k = cost(y) + cost(z); k < best) best = k, halves = {y, z};
        };
        for (int x = b.x0 + 1; x < b.x1; ++x) look({b.x0, b.y0, x, b.y1}, {x, b.y0, b.x1, b.y1});
        for (int y = b.y0 + 1; y < b.y1; ++y) look({b.x0, b.y0, b.x1, y}, {b.x0, y, b.x1, b.y1});
        if (!halves.first && !halves.second) return out.push_back(part_of(g, a, b));
        if (halves.first) split(*halves.first);
        if (halves.second) split(*halves.second);
    }
};

}  // namespace

PartCells cells_of_mask(const Grid& g, const std::vector<float>& mask, int w, int h) {
    PartCells c(g);
    for (int y = 0; y < c.rows; ++y)
        for (int x = 0; x < c.cols; ++x) {
            const Rect cell{x * kPartCell, y * kPartCell, std::min(kPartCell, g.outW - x * kPartCell), std::min(kPartCell, g.outH - y * kPartCell)};
            c.on[static_cast<size_t>(y) * c.cols + x] = mask_touches(mask, mask_part(g, cell, w, h));
        }
    return c;
}

PartCells with_ring(const PartCells& c) {
    PartCells r = c;
    for (int y = 0; y < c.rows; ++y)
        for (int x = 0; x < c.cols; ++x)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                    if (c.at(x + dx, y + dy)) r.on[static_cast<size_t>(y) * c.cols + x] = 1;
    return r;
}

double parts_share(const Grid& g, const std::vector<WholePart>& parts) {
    if (parts.empty()) return 1;
    long long sum = 0;
    for (const WholePart& p : parts) sum += area(p.region);
    return static_cast<double>(sum) / (static_cast<double>(g.outW) * g.outH);
}

std::vector<WholePart> whole_parts(const Grid& g, const PartCells& c) {
    if (g.tiling != Tiling::Whole) return {};
    Splitter s(g, c, kInWhole);
    if (const auto all = s.tight({0, 0, c.cols, c.rows})) s.split(*all);
    if (parts_share(g, s.out) > kPartsMost) s.out.clear();
    return std::move(s.out);
}

std::vector<WholePart> area_boxes(const Grid& g, const PartCells& c, int margin) {
    const Around in_tiles{margin, kFitFloor};  // as every tile is
    Splitter s(g, c, in_tiles);
    if (const auto all = s.tight({0, 0, c.cols, c.rows})) s.split(*all);
    return std::move(s.out);
}

float part_weight(const PartCells& c, int x, int y) {
    const int cx = x / kPartCell, cy = y / kPartCell;
    if (c.at(cx, cy)) return 1;
    auto corner = [&](int i, int j) { return c.at(i - 1, j - 1) || c.at(i, j - 1) || c.at(i - 1, j) || c.at(i, j) ? 1.0f : 0.0f; };
    const float u = (static_cast<float>(x - cx * kPartCell) + 0.5f) / kPartCell, v = (static_cast<float>(y - cy * kPartCell) + 0.5f) / kPartCell;
    const float top = corner(cx, cy) * (1 - u) + corner(cx + 1, cy) * u, bottom = corner(cx, cy + 1) * (1 - u) + corner(cx + 1, cy + 1) * u;
    return top * (1 - v) + bottom * v;
}

// ---- a job that goes on from another (Job::go_on)

int Job::go_on(const Job& earlier) {
    if (!outside_ || !earlier.outside_ || finer_ || earlier.finer_ || imported() || earlier.imported() || grid_.scale < 1) return 0;
    const Outside& is = *outside_;
    const Outside& was = *earlier.outside_;
    if (is.before->imported() || was.before->imported()) return 0;  // no tiles to compare (Job::check_before)
    const bool same_photo = is.before == was.before || is.before->padded_ == was.before->padded_;
    if (!same_plan(earlier) || !same_photo || is.w != was.w || is.h != was.h || padded_.size() != earlier.padded_.size()) return 0;
    bool any = false;
    for (int i = 0; i < grid_.count() && !any; ++i) any = !has(i) && touched(i) && earlier.has(i);
    if (!any) return 0;
    const bool whole = grid_.tiling == Tiling::Whole;

    // how far the two are from each other, cell by cell
    PartCells apart(grid_);
    const size_t cells = apart.on.size(), plane = static_cast<size_t>(grid_.Hp) * grid_.Wp;
    PartDrift d{std::vector<float>(cells), std::vector<float>(cells)};
    const int step = kPartCell / grid_.scale;
    parallel_strided(apart.rows, static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u)), [&](int cy) {
        for (int cx = 0; cx < apart.cols; ++cx) {
            const int x0 = cx * step, x1 = std::min(x0 + step, grid_.W), y0 = cy * step, y1 = std::min(y0 + step, grid_.H);
            double sum = 0;
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x) {
                    const size_t k = static_cast<size_t>(grid_.padY + y) * grid_.Wp + grid_.padX + x;
                    float most = 0;
                    for (size_t c = 0; c < 3; ++c) most = std::max(most, std::fabs(padded_[c * plane + k] - earlier.padded_[c * plane + k]));
                    sum += most;
                }
            const size_t at = static_cast<size_t>(cy) * apart.cols + cx;
            d.color[at] = static_cast<float>(255 * sum / (static_cast<double>(x1 - x0) * (y1 - y0)));
            const int mx0 = static_cast<int>(static_cast<int64_t>(x0) * is.w / grid_.W), mx1 = std::max(static_cast<int>(static_cast<int64_t>(x1) * is.w / grid_.W), mx0 + 1);
            const int my0 = static_cast<int>(static_cast<int64_t>(y0) * is.h / grid_.H), my1 = std::max(static_cast<int>(static_cast<int64_t>(y1) * is.h / grid_.H), my0 + 1);
            double m = 0;
            for (int y = my0; y < my1; ++y)
                for (int x = mx0; x < mx1; ++x) m += std::fabs(is.mask[static_cast<size_t>(y) * is.w + x] - was.mask[static_cast<size_t>(y) * is.w + x]);
            d.mask[at] = static_cast<float>(m / (static_cast<double>(mx1 - mx0) * (my1 - my0)));
        }
    });
    auto add = [&](PartDrift& to, const PartDrift& more) {
        for (size_t k = 0; k < cells && !more.color.empty(); ++k) to.color[k] += more.color[k], to.mask[k] += more.mask[k];
    };
    auto shows = [&](const PartDrift& p, size_t k) { return p.color[k] > kDriftColor || p.mask[k] > kDriftMask; };
    auto bind = [&] {
        ModelBinding theirs;
        {
            std::lock_guard lk(earlier.binding_mutex);
            theirs = earlier.binding;
        }
        std::lock_guard lk(binding_mutex);
        if (!binding.bound) binding = std::move(theirs);
        else if (!same_model(binding, theirs)) return false;
        return true;
    };

    const PartCells in = cells_of_mask(grid_, is.mask, is.w, is.h), was_in = cells_of_mask(grid_, was.mask, was.w, was.h);
    if (!whole) {  // the tiles in which nothing shows; of others, what does (area_parts.h)
        int taken = 0;
        std::vector<std::pair<int, PartDrift>> others;
        for (int i = 0; i < grid_.count(); ++i) {
            if (has(i) || !touched(i) || !earlier.has(i)) continue;
            PartDrift all = d;
            if (const auto& more = earlier.drift(i)) add(all, *more);
            const Rect o = grid_.visible_rect(i);
            bool same = true;
            for (int y = o.y / kPartCell; same && y <= (o.y + o.h - 1) / kPartCell; ++y)
                for (int x = o.x / kPartCell; same && x <= (o.x + o.w - 1) / kPartCell; ++x) {
                    const size_t k = static_cast<size_t>(y) * apart.cols + x;
                    same = in.on[k] ? !shows(all, k) : !was_in.on[k];
                }
            if (!same) {
                for (size_t k = 0; k < cells; ++k)
                    if (const int x = static_cast<int>(k) % apart.cols * kPartCell, y = static_cast<int>(k) / apart.cols * kPartCell;
                        in.on[k] && x < o.x + o.w && x + kPartCell > o.x && y < o.y + o.h && y + kPartCell > o.y && shows(all, k))
                        apart.on[k] = 1;
                others.emplace_back(i, std::move(all));
                continue;
            }
            SharedTile t = earlier.share(i);
            t.key = tile_key(i);
            t.drift = std::make_shared<const PartDrift>(std::move(all));
            take(i, t);
            ++taken;
        }
        if (!others.empty() && bind()) {
            for (auto& [i, all] : others) {
                for (size_t k = 0; k < cells; ++k)
                    if (apart.on[k]) all.color[k] = all.mask[k] = 0;
                SharedTile t = earlier.share(i);
                t.drift = std::make_shared<const PartDrift>(std::move(all));
                std::lock_guard lk(tones_m_);
                bases_[i] = std::move(t);
            }
            auto o = std::make_unique<Outside>(is);
            o->apart = std::move(apart);
            outside_ = std::move(o);
        }
        return taken;
    }

    if (const auto& more = earlier.drift(0)) add(d, *more);
    for (size_t k = 0; k < cells; ++k) apart.on[k] = in.on[k] && shows(d, k);
    std::vector<WholePart> parts = whole_parts(grid_, with_ring(apart));
    const bool nothing = std::none_of(apart.on.begin(), apart.on.end(), [](char v) { return v != 0; });
    if (!nothing && (parts.empty() || parts_share(grid_, parts) >= parts_share(grid_, is.parts))) return 0;
    const TilePixels from = earlier.pixels(0);
    if (!from || !bind()) return 0;
    for (size_t k = 0; k < cells; ++k)
        if (apart.on[k]) d.color[k] = d.mask[k] = 0;
    auto o = std::make_unique<Outside>(is);
    o->parts = std::move(parts), o->from = from, o->apart = std::move(apart);
    outside_ = std::move(o);
    set_drift(0, std::make_shared<const PartDrift>(std::move(d)));
    return 1;
}

std::unique_ptr<uint16_t[]> Job::as_before_parts() const {
    const size_t n = 3 * grid_.pixels(0);
    const TilePixels was = outside_->before->pixels(0);
    if (!was) throw std::logic_error("the tile before the change is not there");
    auto out = std::make_unique_for_overwrite<uint16_t[]>(n);
    std::memcpy(out.get(), (outside_->from ? outside_->from : was).get(), n * sizeof(uint16_t));
    if (!outside_->from) return out;
    // where nothing is painted any more it is the picture without it, to the last bit
    const Outside& o = *outside_;
    const MaskPart p = mask_part(grid_, grid_.output_rect(0), o.w, o.h);
    const std::vector<float> mask = cut_mask(o.mask, p);
    const size_t plane = grid_.pixels(0);
    parallel_strided(grid_.outH, static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u)), [&](int y) {
        const int row = std::min(static_cast<int>(static_cast<int64_t>(y) * o.h / grid_.outH), o.h - 1);
        // (most rows of a cell have nothing of the mask at all)
        const float *a = o.mask.data() + static_cast<size_t>(std::max(row - 1, 0)) * o.w, *end = o.mask.data() + static_cast<size_t>(std::min(row + 2, o.h)) * o.w;
        const bool none = std::all_of(a, end, [](float v) { return v <= 0; });
        for (int x = 0; x < grid_.outW;) {
            int to = x;
            while (to < grid_.outW && (none || mask_weight(p, mask.data(), to, y) <= 0)) ++to;
            for (size_t c = 0; c < 3 && to > x; ++c)
                std::copy_n(was.get() + c * plane + static_cast<size_t>(y) * grid_.outW + x, to - x, out.get() + c * plane + static_cast<size_t>(y) * grid_.outW + x);
            for (x = to; x < grid_.outW && mask_weight(p, mask.data(), x, y) > 0;) ++x;
        }
    });
    return out;
}

void Job::lay_part(const WholePart& part, const uint16_t* made, bool f16, uint16_t* out) const {
    const Outside& o = *outside_;
    const TilePixels was = o.before->pixels(0);
    const MaskPart p = mask_part(grid_, grid_.output_rect(0), o.w, o.h);
    const std::vector<float> mask = cut_mask(o.mask, p);
    const Rect &c = part.core, &r = part.region;
    const size_t plane = grid_.pixels(0), own = static_cast<size_t>(r.w) * r.h;
    auto value = [f16](uint16_t b) { return f16 ? f16_to_f32(b) : bf16_to_f32(b); };
    parallel_strided(c.h, static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u)), [&](int row) {
        const int y = c.y + row;
        for (int x = c.x; x < c.x + c.w; ++x) {
            const float w = mask_weight(p, mask.data(), x, y), n = o.from ? part_weight(o.apart, x, y) : 1.0f;
            if (w <= 0 || n <= 0) continue;  // it is as it was, or as in the job before
            const size_t to = static_cast<size_t>(y) * grid_.outW + x, from = static_cast<size_t>(y - r.y) * r.w + (x - r.x);
            for (size_t k = 0; k < 3; ++k) {
                uint16_t& v = out[k * plane + to];
                if (w >= 1 && n >= 1) {
                    v = made[k * own + from];
                    continue;
                }
                const float below = value(was[k * plane + to]), fresh = below + (value(made[k * own + from]) - below) * std::min(w, 1.0f), there = value(v);
                const float mixed = n >= 1 ? fresh : there + (fresh - there) * n;
                v = f16 ? f32_to_f16(mixed) : f32_to_bf16(mixed);
            }
        }
    });
}

}  // namespace srup
