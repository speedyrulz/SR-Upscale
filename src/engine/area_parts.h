// The painted places of a tiled upscale as small upscales of their own (Job::keep_outside with Tiling::Area).
//
// A stroke seldom lies in the middle of a tile: a thing across a corner costs four of them. So the places that change are taken out of the photo, each
// with a margin and in tiles of its own, and what comes out is laid into the tiles that it reaches, as the mask says.
//
// Its brightness. The model gives every tile broad tones that are a little off, and the join adds to each what it lacks of the photo's (tile_tones.h). An
// area is joined with that, so it has the photo's broad tones; it is then stored less by what the join adds to the tile that it is laid into, which is
// the same as without the paint. Under the join both are right, and there is no step between them.
#pragma once

#include <memory>
#include <vector>

#include "tiling.h"
#include "whole_parts.h"

namespace srup {

class Job;

constexpr int kAreaPartMargin = 64;      // about as far from a tile's edge as two tiles of the plan meet
constexpr int kAreaPartRingMargin = 32;  // around cells of which the outer ones fade out
constexpr double kAreaPartsMost = 0.9;   // of the pixels of the tiles: above it, those are computed

// What of a job a run computes in areas. The areas of one plan are of one photo, and are made when the first tile asks for them.
struct AreaParts {
    std::vector<WholePart> parts;  // cores that do not overlap; the regions on whole input pixels
    std::vector<std::shared_ptr<Job>> jobs;  // one for each: its region as a picture, until it is made
    std::vector<std::vector<float>> made;  // and then its core, 0..1, interleaved, with the photo's broad tones
    std::vector<char> tiles;       // which tiles of the job are made of them
    PartCells apart;               // the cells that the model is asked for
    double share = 1;              // of the pixels that the model would make for those tiles without this
    bool any() const { return !tiles.empty(); }
};

}  // namespace srup
