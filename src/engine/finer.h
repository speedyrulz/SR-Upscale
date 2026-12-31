// A finished picture drawn once more (srup_job_create_finer): the model gets it at twice its size, and what it makes of a tile is at once reduced to
// the picture's size, matched to it there (match_tile.h), and reduced to that of the result, which can be smaller. Neither the enlarged picture nor
// its tiles are ever whole in memory.
//
// The enlargement is bicubic (a = -0.5) and in 8 bits, as Pillow does it, and a tile's part is the same as that of the whole. The reductions
// are Lanczos over 3 of their pixels to each side, of the tile alone; what that lacks at a tile's edge lies outside the blend's band.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "image_io.h"
#include "resize8.h"
#include "tiling.h"

namespace srup {

// Of which pixels of a side one of the smaller picture is made: from `first` on, by these weights.
struct ReduceTaps {
    int first = 0;
    std::vector<float> w;
};
// What it takes to finish a tile (finish_tile.h): where it lies in the picture and its size there, that part of the picture (RGB, beyond its edge mirrored), and
// the two reductions: from what the model made, twice that size, and to 1 / by of it.
struct FinerTile {
    int x, y, w, h, by;
    std::vector<uint8_t> rgb;
    std::vector<ReduceTaps> across, down, less_across, less_down;
    size_t kept() const { return static_cast<size_t>(w / by) * (h / by); }  // pixels
};

class FinerPicture {
public:
    // The result is width x height, and the picture shrink / 2 times that; shrink: 2, 4 or 8.
    FinerPicture(std::shared_ptr<const RgbImage> from, int width, int height, int shrink, double overlap);

    const Grid& work() const { return work_; }  // the tiles as the model has them
    int shrink() const { return shrink_; }
    const RgbImage& from() const { return *from_; }

    // The model's input for a tile: planar [3, h, w] of work()'s, 0..1.
    void tile(int i, float* out) const;
    // The rectangle of from() that this depends on.
    Rect reads(int i) const;
    // What is kept of what the model made of it (planar, -1..1, FP16 or BF16): the same at the result's size, m pixels, then the grain for each of them,
    // one signed byte in steps of kKeptGrainStep: stored(m) values.
    std::unique_ptr<uint16_t[]> finished(int i, const uint16_t* made, bool f16) const;
    FinerTile to_finish(int i) const;  // for finish_tile.h, which does that work
    static size_t stored(size_t m) { return 3 * m + (m + 1) / 2; }
    static const int8_t* grain(const uint16_t* kept, size_t m) { return reinterpret_cast<const int8_t*>(kept + 3 * m); }

private:
    struct Axis {
        std::vector<resize8::Window> windows;  // empty: the same size
        int size = 0;                          // of the enlarged picture
        int at(int i) const;                   // its pixel that lies at i, which may be outside: mirrored, as far as tiles reach
    };
    void span(const Axis& a, int from, int n, int& first, int& last) const;

    std::shared_ptr<const RgbImage> from_;
    int shrink_;
    Grid work_;
    Axis x_, y_;
};

}  // namespace srup
