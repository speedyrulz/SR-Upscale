// The tile plan "fitted-area-2": tiles limited by their area instead of each side. A picture is cut into strips (rows,
// or columns); every strip has tiles of one size, and strips may differ in thickness, in tile length and in how many
// tiles they hold. The search looks for the cheapest plan by a small price list (area_plan.cpp). Whole numbers only, and
// every tie has a rule, so a plan is the same on every machine: a parameter record leads back to it. Any change to what
// comes out of here needs a new name in the record (tiling_name).
#pragma once

#include <cstdint>
#include <vector>

namespace srup {

constexpr int kAreaStep = 16;                  // tile sides are multiples of it: one token of the model
constexpr int kAreaMin = 896 * 896;            // below, the 4B model's overall tone drifts
constexpr int kAreaMax = 1152 * 1152;          // the largest tile measured, and what the buffers hold
constexpr int kAreaMaxSide = 1456;
constexpr double kAreaMinOverlap = 0.10;       // 96 output pixels: a smaller setting counts as this
constexpr int kAreaOver = 16;                  // the most output pixels two or more tiles in a row reach past an end

struct AreaStrip {
    int thickness = 0;  // across the strip: the height of a row's tiles, the width of a column's
    int count = 0;      // tiles
    int length = 0;     // of one tile, along the strip
    bool operator==(const AreaStrip&) const = default;
};

struct AreaPlan {
    bool equal = false;    // a plain grid of equal tiles (always in rows)
    bool columns = false;  // the strips stand
    std::vector<AreaStrip> strips;
};

// The least overlap of neighbouring tiles in output pixels: overlap * 1024 to the nearest multiple of 16, at least 96.
int area_min_overlap(double overlap);

// W, H: the result's size in pixels, up to kAreaMaxResult a side. overlap in (0, 1).
constexpr int64_t kAreaMaxResult = int64_t(1) << 22;
AreaPlan plan_area(int64_t W, int64_t H, double overlap);

// Where the tiles of a row, or the strips of a plan, begin, in output pixels, all on whole input pixels. What they are
// longer than the picture, with overlaps of `seam`, goes over its two ends evenly: a model's worst pixels are those at a
// tile's edge. Two or more reach at most kAreaOver past an end, and the rest widens the overlaps. So the first begins at
// 0 or before it.
std::vector<int> area_origins(int64_t length, const std::vector<int>& sizes, int scale, int seam);

}  // namespace srup
