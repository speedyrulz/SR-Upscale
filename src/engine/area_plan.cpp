#include "area_plan.h"

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <tuple>

namespace srup {

namespace {

constexpr int64_t Q = kAreaStep;
// Prices, in hundredths of a pixel: 100 for a computed pixel, 104 in a tile above kBigTile (the 4B model slows down
// there: 4352 tokens are the most its attention takes in four rounds on a card with 170 units), and 25 more for a pixel
// of padding, which is computed and thrown away.
constexpr int64_t kBigTile = 1088 * 1024;

int64_t tile_price(int64_t w, int64_t h, int64_t padded) { return w * h * (w * h > kBigTile ? 104 : 100) + 25 * padded; }
int64_t div_up(int64_t a, int64_t b) { return (a + b - 1) / b; }  // a >= 0
int64_t round_up(int64_t v) { return div_up(v, Q) * Q; }

using Row = std::tuple<int64_t, int64_t, int64_t>;  // price, tiles, tile length

// The cheapest way to cover a strip of length L and thickness h with equal tiles.
std::optional<Row> best_row(int64_t L, int64_t h, int64_t seam) {
    const int64_t longest = std::min<int64_t>(kAreaMaxSide, kAreaMax / h / Q * Q);
    const int64_t shortest = round_up(div_up(kAreaMin, h));
    if (h > kAreaMaxSide || longest < shortest) return {};
    int64_t first;
    if (L <= longest) first = 1;
    else if (longest > seam) first = std::max<int64_t>(2, div_up(L - seam, longest - seam));
    else return {};
    std::optional<Row> best;
    for (int64_t n = first; n < first + 4; ++n) {
        const int64_t w = std::max(shortest, round_up(div_up(L + (n - 1) * seam, n)));
        if (w > longest || (n > 1 && (w <= seam || w >= L))) continue;
        const Row r{n * tile_price(w, h, n == 1 ? std::max<int64_t>(0, w - L) * h : 0), n, w};
        if (!best || r < *best) best = r;
    }
    return best;
}

struct Strips {
    int64_t price = 0;
    std::vector<AreaStrip> strips;
    int64_t tiles() const {
        int64_t n = 0;
        for (const AreaStrip& s : strips) n += s.count;
        return n;
    }
};

// The cheapest strips over length L and depth D: for every depth in steps of 16 the cheapest set that ends there, made
// of the best set for a smaller depth and one more strip.
std::optional<Strips> best_strips(int64_t L, int64_t D, int64_t seam) {
    constexpr int kSteps = kAreaMaxSide / kAreaStep;
    std::array<std::optional<Row>, kSteps + 1> rows;  // by thickness / 16
    bool any = false;
    for (int k = 1; k <= kSteps; ++k) rows[k] = best_row(L, k * Q, seam), any = any || rows[k];
    if (!any) return {};
    using Cell = std::tuple<int64_t, int64_t, int64_t, int64_t>;  // price, strips, last thickness, where the one before ends
    const int64_t end = round_up(D);
    std::vector<std::optional<Cell>> f(static_cast<size_t>(end / Q + 1));
    for (int64_t c = Q; c <= end; c += Q) {
        std::optional<Cell>& best = f[c / Q];
        for (int k = 1; k <= kSteps; ++k) {
            if (!rows[k]) continue;
            const auto [price, n, w] = *rows[k];
            const int64_t h = k * Q;
            Cell cell;
            if (h >= c) {  // one strip; what lies below the picture is padding
                cell = {price + (c == end ? 25 * n * std::min(w, L) * std::max<int64_t>(0, h - D) : 0), 1, h, 0};
            } else {
                const int64_t before = c - h + seam;
                if (h <= seam || !f[before / Q]) continue;
                cell = {std::get<0>(*f[before / Q]) + price, std::get<1>(*f[before / Q]) + 1, h, before};
            }
            if (!best || cell < *best) best = cell;
        }
    }
    if (!f.back()) return {};
    Strips s;
    s.price = std::get<0>(*f.back());
    for (int64_t c = end; c > 0; c = std::get<3>(*f[c / Q])) {
        const int64_t h = std::get<2>(*f[c / Q]);
        const auto [price, n, w] = *rows[h / Q];
        s.strips.push_back({static_cast<int>(h), static_cast<int>(n), static_cast<int>(w)});
    }
    std::reverse(s.strips.begin(), s.strips.end());
    return s;
}

using Equal = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;  // price, tiles, longer side, columns, rows, width, height

// The cheapest grid of equal tiles.
std::optional<Equal> best_grid(int64_t W, int64_t H, int64_t seam) {
    auto sides = [&](int64_t L) {
        std::vector<std::pair<int64_t, int64_t>> o;  // tiles along the side, their length
        for (int64_t n = 1; n < 400; ++n) {
            const int64_t v = round_up(div_up(L + (n - 1) * seam, n));
            if (n > 1 && v <= seam + Q && !o.empty()) break;
            if (v <= kAreaMaxSide && (n == 1 || (seam < v && v < L))) o.emplace_back(n, v);
        }
        return o;
    };
    std::optional<Equal> best;
    auto take = [&](int64_t nx, int64_t ny, int64_t w, int64_t h) {
        if (w * h > kAreaMax || std::max(w, h) > kAreaMaxSide || (nx > 1 && w >= W) || (ny > 1 && h >= H)) return;
        const int64_t pad = w * h - (nx == 1 ? std::min(w, W) : w) * (ny == 1 ? std::min(h, H) : h);
        const Equal e{nx * ny * tile_price(w, h, pad), nx * ny, std::max(w, h), nx, ny, w, h};
        if (!best || e < *best) best = e;
    };
    const auto across = sides(W), down = sides(H);
    for (const auto& [nx, w0] : across)
        for (const auto& [ny, h0] : down) {
            if (w0 * h0 > kAreaMax) continue;
            if (w0 * h0 >= kAreaMin) {
                take(nx, ny, w0, h0);
            } else {  // too small: made longer one way or the other, for wider overlaps
                take(nx, ny, w0, round_up(div_up(kAreaMin, w0)));
                take(nx, ny, round_up(div_up(kAreaMin, h0)), h0);
            }
        }
    return best;
}

}  // namespace

int area_min_overlap(double overlap) { return static_cast<int>(std::max(overlap, kAreaMinOverlap) * 64.0 + 0.5) * kAreaStep; }

AreaPlan plan_area(int64_t W, int64_t H, double overlap) {
    if (W < 1 || H < 1 || W > kAreaMaxResult || H > kAreaMaxResult) throw std::invalid_argument("image too large for fitted tiles");
    const int64_t seam = area_min_overlap(overlap);
    const std::optional<Strips> rows = best_strips(W, H, seam), columns = best_strips(H, W, seam);
    AreaPlan p;
    const std::optional<Equal> grid = best_grid(W, H, seam);
    if (!rows && !columns) throw std::invalid_argument("overlap too large for fitted tiles");
    p.columns = !rows || (columns && std::pair(columns->price, columns->tiles()) < std::pair(rows->price, rows->tiles()));
    const Strips& best = p.columns ? *columns : *rows;
    if (grid && std::get<0>(*grid) * 50 <= best.price * 51) {  // equal tiles, unless strips are more than 2 % cheaper
        const auto [price, tiles, side, nx, ny, w, h] = *grid;
        p.equal = true, p.columns = false;
        p.strips.assign(static_cast<size_t>(ny), {static_cast<int>(h), static_cast<int>(nx), static_cast<int>(w)});
    } else {
        p.strips = best.strips;
    }
    return p;
}

std::vector<int> area_origins(int64_t length, const std::vector<int>& sizes, int scale, int seam) {
    const int64_t n = static_cast<int64_t>(sizes.size());
    int64_t sum = 0;  // input pixels from here on
    for (const int v : sizes) sum += v / scale;
    const int64_t excess = sum - (n - 1) * (seam / scale) - length / scale, half = excess / 2;
    if (n == 1) return {static_cast<int>(-half * scale)};
    const int64_t over = kAreaOver / scale, before = std::min(half, over), after = std::min(excess - before, over);
    const int64_t shared = sum - (length / scale + before + after);  // what the overlaps have together
    std::vector<int> pos{static_cast<int>(-before * scale)};
    int64_t end = 0;
    for (int64_t i = 1; i < n; ++i) {
        end += sizes[static_cast<size_t>(i - 1)] / scale;
        pos.push_back(static_cast<int>((end - (2 * shared * i + n - 1) / (2 * (n - 1)) - before) * scale));
    }
    return pos;
}

}  // namespace srup
