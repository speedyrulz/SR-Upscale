// The tiles of an upscale (CPU only): fitted to the picture by their area (area_plan.h) or, as earlier versions had them,
// with sides from 896 to 1152; the reference pipeline's 1024 grid; or the whole picture at once.
#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace srup {

constexpr int kTileOut = 1024;  // output tile edge of the 1024 grid (128 x 128 latent)
// Fitted tiles: sides from kFitFloor to kFitCeiling output pixels in steps of kFitStep. The floor is where the 4B
// model's overall tone stays within one level of its 1024 tile (assessment MT1b); 1152 is the measured ceiling.
constexpr int kFitFloor = 896;
constexpr int kFitCeiling = 1152;
constexpr int kFitStep = 32;  // even latent token sides, the VAE's rule
constexpr int kMaxTileOut = kFitCeiling;  // no tile is larger than its square (buffers are sized for it)

struct Rect {
    int x = 0, y = 0, w = 0, h = 0;
};

// Whole: one tile, the whole picture (Flash only, flash_pipeline.h): the engine takes it for a fitted job when the
// picture fits the card (api_memory.h), or when it is asked for. Fitted: the fitted tiles of version 0.4.0 and earlier;
// Area: today's.
enum class Tiling { Fitted = 0, Grid1024 = 1, Whole = 2, Area = 3 };  // srup_tiling

struct Tile {
    Rect out;                  // output pixels, on whole input pixels; may reach past the picture (Area: on all sides)
    int strip = 0, place = 0;  // the grids' row and column; Area: the strip (a row or a column) and the place in it
    // the overlap with the neighbour on each side, in output pixels; 0: the picture's edge
    int top = 0, bottom = 0, left = 0, right = 0;
};

struct Grid {
    Tiling tiling = Tiling::Grid1024;  // the plan this grid was made with
    // Every tile in the order of its index: the grids' row by row, Area's strip by strip. Their sizes differ with Area.
    std::vector<Tile> tiles;
    int rows = 0, cols = 0;  // Area: the strips, and the most tiles of one
    int tile_w = kTileOut, tile_h = kTileOut;  // the tile with the largest area (output pixels)
    int W = 0, H = 0;  // input size
    int scale = 0;
    double overlap = 0;    // Area: at least kAreaMinOverlap
    int stride = 0;  // input pixels between tile origins (fitted: the largest step of either axis)
    int Wp = 0, Hp = 0;          // input padded to hold every tile
    int padX = 0, padY = 0;      // of it, input pixels left of the picture and above it (Area only)
    int outW = 0, outH = 0;      // W * scale, H * scale (the result)
    int shrink = 1;              // above 1: the model has the tiles so many times larger, in its own grid (finer.h), and here is what is kept of them
    int count() const { return static_cast<int>(tiles.size()); }

    Rect input_rect(int index) const;    // crop of the padded input
    const Rect& output_rect(int index) const { return tiles[static_cast<size_t>(index)].out; }
    Rect visible_rect(int index) const;  // output_rect clipped to the result
    size_t pixels(int index) const;      // output_rect's
    uint64_t total_pixels() const;       // of all tiles
    // the sizes that occur (width, height), each once, in the order of the tiles
    std::vector<std::pair<int, int>> shapes() const;
    // border sides of a tile: bit 0 top, 1 bottom, 2 left, 3 right (its blend weight is flat there)
    unsigned border(int index) const;
};

// One axis of a fitted plan: tile origins in input pixels, the tile length in input pixels and the padded input
// length. L: input length; min_overlap: output pixels. The fewest tiles of a side from floor to ceiling (multiples of
// kFitStep) whose neighbours overlap by at least min_overlap, the smallest such side, origins spread evenly (rounded
// half up) with the last tile flush with the end; a length that fits one tile is padded up to max(floor, the length
// rounded up to kFitStep).
struct AxisPlan {
    std::vector<int> pos;
    int tile = 0;    // input pixels
    int padded = 0;  // input pixels
};
AxisPlan fit_axis(int L, int scale, int min_overlap, int floor = kFitFloor, int ceiling = kFitCeiling);
// The minimum overlap of fitted tiles in output pixels for an overlap setting: overlap * 1024, rounded.
int fitted_min_overlap(double overlap);

// Throws std::invalid_argument on a bad size, scale or overlap.
Grid make_grid(int W, int H, int scale, double overlap, Tiling tiling);
// That of a picture worked on `by` times larger, with Tiling::Area (finer.h): 2, 4 or 8, and the same tiles whichever it is, so that a smaller result is
// the larger one made smaller.
Grid finer_grid(int W, int H, int by, double overlap);
// A grid of Tiling::Area seen at the size of its input: scale 1, and every tile smaller by what the scale was (finer.h).
Grid shrunk_grid(const Grid& g);
// The same, shared: the last few plans are kept, for callers that ask about one tile after the other. Thread-safe.
std::shared_ptr<const Grid> shared_grid(int W, int H, int scale, double overlap, Tiling tiling, int shrink = 1);
// The plan's name in the record: "fitted-area-2", "fitted-896-1152", "grid1024" or "whole". (Versions up to 0.4.0 read
// every name that begins with "fitted" as their own fitted tiles.)
const char* tiling_name(const Grid& g);

// Per-tile seed from a job seed and the tile's strip and place in it (splitmix64); reserved for per-tile noise.
uint64_t tile_seed(int64_t job_seed, int strip, int place);

}  // namespace srup
