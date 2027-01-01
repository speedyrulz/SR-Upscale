// What of an upscale is computed again after a change that stays inside a mask (Job::keep_outside): as little as shows.
//
// Of a picture that is one tile (Tiling::Whole) only the places that change, each with a margin. Flash sees no further than a few windows of 496
// pixels around a point. Measured on three photos at 4x: a part differs from the same part of the whole picture by 3 of 255 on average with this
// margin, which is its texture; the broad tones by about 1.
//
// And of a job that follows another one with the same photo below (Job::go_on), the next stroke, only what differs from that one: the colors of all
// the painted things are made anew with each stroke, and where they come out the same but for a level or two, the pixels stay as they are.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "tiling.h"

namespace srup {

struct WholePart {
    Rect core;    // what is taken of it, in output pixels; they do not overlap
    Rect region;  // what the model gets: the core and the margin, on multiples of 16 or at the picture's edge
};
constexpr int kPartMargin = 128;
constexpr double kPartsMost = 0.75;  // of the picture's area, all regions together: above it, the picture is computed whole
constexpr int kPartCell = 64;        // output pixels: whole input pixels at every scale

// The result in cells of kPartCell, those at its right and lower end smaller.
struct PartCells {
    int cols = 0, rows = 0;
    std::vector<char> on;
    PartCells() = default;
    explicit PartCells(const Grid& g) : cols((g.outW + kPartCell - 1) / kPartCell), rows((g.outH + kPartCell - 1) / kPartCell), on(static_cast<size_t>(cols) * rows) {}
    bool at(int x, int y) const { return x >= 0 && y >= 0 && x < cols && y < rows && on[static_cast<size_t>(y) * cols + x]; }
};
PartCells cells_of_mask(const Grid& g, const std::vector<float>& mask, int w, int h);  // where it is more than 0
PartCells with_ring(const PartCells& c);                                               // and their neighbors

// Boxes around all the cells that are on, so that there is little to compute. Empty: too much of the picture, compute it whole; or nothing is on.
std::vector<WholePart> whole_parts(const Grid& g, const PartCells& c);
// The same for areas that are tiled themselves (area_parts.h), however much it is.
std::vector<WholePart> area_boxes(const Grid& g, const PartCells& c, int margin);
// The regions' share of the picture's area; 1 without parts.
double parts_share(const Grid& g, const std::vector<WholePart>& parts);

// 1 in the cells that are on, and from there to 0 over the next ones.
float part_weight(const PartCells& c, int x, int y);

// How far a job's picture and mask are from those that its pixels were made of, at most: a mean for each cell, 0..255 and 0..1, over all jobs since.
struct PartDrift {
    std::vector<float> color, mask;
};
constexpr float kDriftColor = 2.0f, kDriftMask = 0.1f;  // more than this shows, and is computed

}  // namespace srup
