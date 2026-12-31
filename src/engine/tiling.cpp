#include "tiling.h"

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>

#include "area_plan.h"
#include "upscaler.h"

namespace srup {

namespace {
constexpr int64_t kMaxTiles = 1000000;  // far more than any image needs (20000 x 20000 pixels at x4 and overlap 0.25 is about 11000)

// The tiles of a plain grid, from the origins of its columns and rows in input pixels.
void fill_grid(Grid& g, const std::vector<int>& lefts, const std::vector<int>& tops, int w, int h) {
    g.rows = static_cast<int>(tops.size()), g.cols = static_cast<int>(lefts.size());
    g.tile_w = w, g.tile_h = h;
    g.tiles.reserve(tops.size() * lefts.size());
    // the overlap of two neighbours i and i + 1
    auto shared = [&](const std::vector<int>& pos, int i, int side) {
        return i < 0 || i + 1 >= static_cast<int>(pos.size()) ? 0 : (pos[i] - pos[i + 1]) * g.scale + side;
    };
    for (int r = 0; r < g.rows; ++r)
        for (int c = 0; c < g.cols; ++c)
            g.tiles.push_back({{lefts[c] * g.scale, tops[r] * g.scale, w, h}, r, c, shared(tops, r - 1, h), shared(tops, r, h),
                               shared(lefts, c - 1, w), shared(lefts, c, w)});
}

// align: every tile lies at a multiple of so many output pixels; a multiple of the scale.
void fill_area(Grid& g, int align) {
    if (static_cast<double>(g.outW) * g.outH / kAreaMax > static_cast<double>(kMaxTiles)) throw std::invalid_argument("too many tiles");
    const AreaPlan plan = plan_area(g.outW, g.outH, g.overlap);
    int64_t count = 0;
    std::vector<int> thickness;
    for (const AreaStrip& s : plan.strips) count += s.count, thickness.push_back(s.thickness), g.cols = std::max(g.cols, s.count);
    if (count > kMaxTiles) throw std::invalid_argument("too many tiles; lower the overlap");
    g.rows = static_cast<int>(plan.strips.size());
    g.tiles.reserve(static_cast<size_t>(count));
    const auto up = [align](int length) { return (length + align - 1) / align * align; };
    const int along = up(plan.columns ? g.outH : g.outW), across = up(plan.columns ? g.outW : g.outH);
    const int seam = area_min_overlap(g.overlap);
    const std::vector<int> begin = area_origins(across, thickness, align, seam);
    int64_t largest = 0;
    int step = 0;  // the largest between two origins, output pixels
    for (int i = 0; i < g.rows; ++i) {
        const AreaStrip& s = plan.strips[i];
        const std::vector<int> pos = area_origins(along, std::vector<int>(static_cast<size_t>(s.count), s.length), align, seam);
        const int before = i > 0 ? begin[i - 1] + thickness[i - 1] - begin[i] : 0;
        const int after = i + 1 < g.rows ? begin[i] + s.thickness - begin[i + 1] : 0;
        if (i > 0) step = std::max(step, begin[i] - begin[i - 1]);
        for (int k = 0; k < s.count; ++k) {
            const int prev = k > 0 ? pos[k - 1] + s.length - pos[k] : 0, next = k + 1 < s.count ? pos[k] + s.length - pos[k + 1] : 0;
            if (k > 0) step = std::max(step, pos[k] - pos[k - 1]);
            if (plan.columns) g.tiles.push_back({{begin[i], pos[k], s.thickness, s.length}, i, k, prev, next, before, after});
            else g.tiles.push_back({{pos[k], begin[i], s.length, s.thickness}, i, k, before, after, prev, next});
        }
        if (const int64_t area = static_cast<int64_t>(s.thickness) * s.length; area > largest) {
            largest = area;
            g.tile_w = g.tiles.back().out.w, g.tile_h = g.tiles.back().out.h;
        }
    }
    g.stride = step / g.scale;
    int right = g.W, bottom = g.H;
    for (const Tile& t : g.tiles) {
        g.padX = std::max(g.padX, -t.out.x / g.scale), g.padY = std::max(g.padY, -t.out.y / g.scale);
        right = std::max(right, (t.out.x + t.out.w) / g.scale), bottom = std::max(bottom, (t.out.y + t.out.h) / g.scale);
    }
    g.Wp = g.padX + right, g.Hp = g.padY + bottom;
}
}  // namespace

const char* tiling_name(const Grid& g) {
    switch (g.tiling) {
        case Tiling::Fitted: return "fitted-896-1152";
        case Tiling::Whole: return "whole";
        case Tiling::Area: return "fitted-area-2";
        case Tiling::Grid1024: break;
    }
    return "grid1024";
}

int fitted_min_overlap(double overlap) { return std::max(1, static_cast<int>(overlap * 1024.0 + 0.5)); }

AxisPlan fit_axis(int L, int scale, int min_overlap, int floor, int ceiling) {
    AxisPlan a;
    const int64_t Lo = static_cast<int64_t>(L) * scale;
    if (Lo <= ceiling) {
        const int64_t side = std::max<int64_t>(floor, (Lo + kFitStep - 1) / kFitStep * kFitStep);
        a.tile = static_cast<int>(side / scale);
        a.pos = {0};
        a.padded = std::max(L, a.tile);
        return a;
    }
    const int ov_in = (min_overlap + scale - 1) / scale;
    for (int64_t n = 2;; ++n) {
        for (int side = floor; side <= ceiling; side += kFitStep) {
            const int t = side / scale;
            if (t >= L) break;
            const int64_t step = (L - t + n - 2) / (n - 1);
            if (step <= t - ov_in) {
                a.tile = t;
                a.padded = L;
                a.pos.resize(static_cast<size_t>(n));
                for (int64_t i = 0; i < n; ++i)
                    a.pos[static_cast<size_t>(i)] =
                        static_cast<int>((2 * i * (L - t) + (n - 1)) / (2 * (n - 1)));  // rounded half up
                return a;
            }
        }
        // the ceiling's tile less the overlap is at least 32 input pixels (min_overlap <= 1024), so some n fits
        if (n > L) throw std::invalid_argument("overlap too large for fitted tiles");
    }
}

namespace {
Grid plan_grid(int W, int H, int scale, double overlap, Tiling tiling, int align = 0) {
    // Not 0: tiles that only touch leave a seam, because the blend weight of a tile's first row and column is 0.
    if (!(overlap > 0.0 && overlap < 1.0)) throw std::invalid_argument("overlap must lie in (0, 1)");
    if (W < 1 || H < 1) throw std::invalid_argument("image size must be at least 1 x 1");
    // pixel coordinates are 32-bit
    if (static_cast<int64_t>(std::max(W, kTileOut)) * scale > (int64_t(1) << 30) ||
        static_cast<int64_t>(std::max(H, kTileOut)) * scale > (int64_t(1) << 30))
        throw std::invalid_argument("image too large (" + std::to_string(W) + " x " + std::to_string(H) + ")");
    Grid g;
    g.W = W, g.H = H, g.scale = scale, g.overlap = overlap;
    g.tiling = tiling;
    g.outW = W * scale, g.outH = H * scale;
    if (tiling == Tiling::Whole) {
        // one tile: the picture is its input and the result its output (no padding here: the Flash pipeline pads
        // its own copy); a flat window on all four sides
        g.Wp = W, g.Hp = H;
        fill_grid(g, {0}, {0}, g.outW, g.outH);
        return g;
    }
    if (tiling == Tiling::Area) {
        g.overlap = std::max(overlap, kAreaMinOverlap);
        fill_area(g, align ? align : scale);
        return g;
    }
    if (tiling == Tiling::Fitted) {
        const int ov = fitted_min_overlap(overlap);
        // tile count first, from the ceiling: as for the grid, an overlap near 1 would mean billions of tiles
        auto count = [&](int L) -> int64_t {
            const int64_t Lo = static_cast<int64_t>(L) * scale;
            if (Lo <= kFitCeiling) return 1;
            const int64_t step = kFitCeiling / scale - (ov + scale - 1) / scale;  // >= 32 (ov <= 1024)
            return 1 + (L - kFitCeiling / scale + step - 1) / step;               // a lower bound
        };
        if (count(W) * count(H) > kMaxTiles) throw std::invalid_argument("too many tiles; lower the overlap");
        AxisPlan ax = fit_axis(W, scale, ov), ay = fit_axis(H, scale, ov);
        g.Wp = ax.padded, g.Hp = ay.padded;
        g.stride = 1;
        for (const auto* p : {&ax.pos, &ay.pos})
            for (size_t i = 1; i < p->size(); ++i) g.stride = std::max(g.stride, (*p)[i] - (*p)[i - 1]);
        fill_grid(g, ax.pos, ay.pos, ax.tile * scale, ay.tile * scale);
        return g;
    }
    const int lq = kTileOut / scale;
    // as Upscaler::run: int(lq * (1 - overlap)), at least 1
    g.stride = std::max(1, static_cast<int>(lq * (1.0 - overlap)));
    // A tiny overlap can round 1 - overlap to 1: the tiles would only touch, which leaves a seam.
    if (g.stride >= lq)
        throw std::invalid_argument("overlap too small: neighbouring tiles must share at least one pixel");
    g.Wp = std::max(W, lq);
    g.Hp = std::max(H, lq);
    // Count the tiles (as tile_positions does) before building the positions: an overlap near 1 gives a stride of
    // 1 input pixel, which on a large image is billions of tiles.
    auto per_side = [&](int length) -> int64_t {
        if (length <= lq) return 1;
        const int64_t span = length - lq;
        const int64_t n = (span + g.stride - 1) / g.stride;  // origins 0, stride, ... below span
        return n + ((n - 1) * g.stride + lq < length ? 1 : 0);
    };
    if (per_side(g.Hp) * per_side(g.Wp) > kMaxTiles) throw std::invalid_argument("too many tiles; lower the overlap");
    fill_grid(g, tile_positions(g.Wp, lq, g.stride), tile_positions(g.Hp, lq, g.stride), kTileOut, kTileOut);
    return g;
}
}  // namespace

Grid make_grid(int W, int H, int scale, double overlap, Tiling tiling) {
    if (scale != 1 && scale != 2 && scale != 4) throw std::invalid_argument("scale must be 1, 2 or 4");
    return plan_grid(W, H, scale, overlap, tiling);
}

Grid finer_grid(int W, int H, int by, double overlap) { return plan_grid(W, H, by, overlap, Tiling::Area, 8); }

Grid shrunk_grid(const Grid& from) {
    Grid g = from;
    const int by = g.scale;
    for (Tile& t : g.tiles) {
        t.out = {t.out.x / by, t.out.y / by, t.out.w / by, t.out.h / by};
        t.top /= by, t.bottom /= by, t.left /= by, t.right /= by;
    }
    g.tile_w /= by, g.tile_h /= by;
    g.scale = 1, g.shrink = by;
    g.outW = g.W, g.outH = g.H;
    return g;
}

std::shared_ptr<const Grid> shared_grid(int W, int H, int scale, double overlap, Tiling tiling, int shrink) {
    using Key = std::tuple<int, int, int, double, Tiling, int>;
    static std::mutex m;
    static std::vector<std::pair<Key, std::shared_ptr<const Grid>>> kept;  // the latest first
    constexpr size_t kKept = 4;
    const Key key{W, H, scale, overlap, tiling, shrink};
    std::lock_guard lk(m);
    auto it = std::find_if(kept.begin(), kept.end(), [&](const auto& k) { return k.first == key; });
    if (it == kept.end()) {
        auto g = std::make_shared<const Grid>(shrink > 1 ? shrunk_grid(finer_grid(W, H, shrink, overlap)) : make_grid(W, H, scale, overlap, tiling));
        if (kept.size() == kKept) kept.pop_back();
        it = kept.insert(kept.begin(), {key, std::move(g)});
    }
    std::rotate(kept.begin(), it, it + 1);
    return kept.front().second;
}

Rect Grid::input_rect(int index) const {
    const Rect& o = output_rect(index);
    return Rect{o.x / scale + padX, o.y / scale + padY, o.w / scale, o.h / scale};
}

size_t Grid::pixels(int index) const {
    const Rect& o = output_rect(index);
    return static_cast<size_t>(o.w) * o.h;
}

uint64_t Grid::total_pixels() const {
    uint64_t n = 0;
    for (const Tile& t : tiles) n += static_cast<uint64_t>(t.out.w) * t.out.h;
    return n;
}

std::vector<std::pair<int, int>> Grid::shapes() const {
    std::vector<std::pair<int, int>> v;
    for (const Tile& t : tiles)
        if (const std::pair s(t.out.w, t.out.h); std::find(v.begin(), v.end(), s) == v.end()) v.push_back(s);
    return v;
}

Rect Grid::visible_rect(int index) const {
    const Rect& o = output_rect(index);
    const int x0 = std::max(o.x, 0), y0 = std::max(o.y, 0), x1 = std::min(o.x + o.w, outW), y1 = std::min(o.y + o.h, outH);
    return Rect{x0, y0, std::max(0, x1 - x0), std::max(0, y1 - y0)};
}

unsigned Grid::border(int index) const {
    const Tile& t = tiles[static_cast<size_t>(index)];
    return (t.top == 0 ? 1u : 0u) | (t.bottom == 0 ? 2u : 0u) | (t.left == 0 ? 4u : 0u) | (t.right == 0 ? 8u : 0u);
}

namespace {
uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
}  // namespace

uint64_t tile_seed(int64_t job_seed, int strip, int place) {
    const uint64_t pos = (static_cast<uint64_t>(static_cast<uint32_t>(strip)) << 32) | static_cast<uint32_t>(place);
    return splitmix64(splitmix64(static_cast<uint64_t>(job_seed)) ^ pos);
}

}  // namespace srup
