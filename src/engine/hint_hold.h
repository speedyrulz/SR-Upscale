// The colors laid on by hand in the photo before its upscale (srup.h, srup_job_hold_hints), held at what they were there. The model lets a
// small patch of color fade or spread, and the hold on the broad colors (color_hold.h) averages over 128 pixels, so mostly over what is not
// the patch. This one follows it and averages over the hints alone. On cells of 4 x 4 pixels of the result, of 2 x 2 for less than 4x, with
//   w  the hint's mean weight, m its lowest in 3 x 3 cells, u = m^4 + 1e-3 w: the inside counts, the border next to nothing,
//      but a thin line, which has no inside, still more than the unlike colors of a wide hint beside it (r),
//   t  the mean a*, b* of the job's own input there, which is what the model was given, and x that of the blend after the other hold,
//   e = sum(g r u (t - x)) / sum(g r u),  first across, then down, over the cells with a hint,
//   g  a Gaussian of the distance with sigma 32 pixels, r = exp(-|t - t'|^2 / 200): hints of another color do not count,
// each pixel gets ab += min(1, 2 w) e, with e enlarged bilinearly and w at the pixel. The lightness stays.
//
// Evenly, and by the inside, because the model also pulls a rough stroke in to the borders of things, which is welcome: a correction pixel by
// pixel would bring the color back that it has trimmed there.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "color_hold.h"
#include "tiling.h"

namespace srup {

// A plane of w x h places with C values each, kept in squares of kSide x kSide of them, only where there is something. Elsewhere: 0.
template <typename T, int C>
class Squares {
public:
    static constexpr int kSide = 64;
    using Square = std::array<T, static_cast<size_t>(kSide) * kSide * C>;
    Squares() = default;
    Squares(int w_, int h_) : w(w_), h(h_), across((w_ + kSide - 1) / kSide), down((h_ + kSide - 1) / kSide), at(static_cast<size_t>(across) * down) {}
    // The places x0 .. x0 + n of row y; those outside the plane are 0.
    void row(int y, int x0, int n, T* out) const {
        std::fill_n(out, static_cast<size_t>(n) * C, T(0));
        if (y < 0 || y >= h) return;
        const int x1 = std::min(w, x0 + n);
        for (int x = std::max(0, x0); x < x1;) {
            const int end = std::min(x1, (x / kSide + 1) * kSide);
            if (const Square* s = at[static_cast<size_t>(y / kSide) * across + x / kSide].get())
                std::copy_n(s->data() + (static_cast<size_t>(y % kSide) * kSide + x % kSide) * C, static_cast<size_t>(end - x) * C, out + static_cast<size_t>(x - x0) * C);
            x = end;
        }
    }

    int w = 0, h = 0, across = 0, down = 0;  // across, down: squares
    std::vector<std::shared_ptr<Square>> at;
};

// As ColorHold: for an upscale whose tiles come one after the other. A cell counts once every tile that has a part in it is there, and with
// every tile the result does not depend on their order. Thread-safe.
class HintHold {
public:
    // A rectangle of the weights' picture, at.w x at.h values, 0..65535 for 0..1.
    struct Part {
        Rect at;
        const uint16_t* weight = nullptr;
    };
    // The picture that the weights are of, map_w x map_h, lies over the whole result. `input`: the job's, planar r, g, b with `stride`
    // values from row to row and `plane` from color to color.
    HintHold(int map_w, int map_h, const std::vector<Part>& parts, const Grid& g, const float* input, size_t stride, size_t plane);
    // `picture`: the input at whatever size, interleaved r, g, b in 8 bits, in the place of the other (finer.h).
    struct Picture {
        const uint8_t* rgb = nullptr;
        int w = 0, h = 0;
    };
    HintHold(int map_w, int map_h, const std::vector<Part>& parts, const Grid& g, const Picture& picture);

    using RowSink = ColorHold::RowSink;
    using Blend = ColorHold::Blend;
    // Takes in what the tiles that came since the last call have made whole. tiles: the rectangles of all in the result; has(i): it is there;
    // reach: so many pixels around a cell have a part in it. blend: the rows as they are before any hold.
    void measure(const std::vector<Rect>& tiles, const std::function<bool(int)>& has, int reach, const Blend& blend);

    // What was measured no longer holds: the blend is to be another.
    void forget();

    // e for the cells that a rectangle of the result needs, by what measure() knows by now. `broad`: the other hold, or nullptr, and what it
    // knows.
    using Now = Squares<int16_t, 2>;
    std::shared_ptr<const Now> now(const Rect& r, const ColorHold* broad, const std::shared_ptr<const ColorHold::Now>& known);
    // What the pixels x0 .. x0 + n of row y get, a* and b* in turn. false: nothing.
    bool row(const Now& now, int y, int x0, int n, float* add) const;

private:
    HintHold(int map_w, int map_h, const std::vector<Part>& parts, const Grid& g, const float* input, size_t stride, size_t plane, const Picture& picture);
    static constexpr int kSide = Now::kSide;
    static constexpr int kSigma = 32;  // pixels of the result
    std::shared_ptr<Now::Square> even(int sx, int sy, const ColorHold* broad, const ColorHold::Now* known) const;

    int W_, H_;
    int cell_;                     // a cell's side in pixels of the result. With 4 at 2x too, a small dot has hardly an inside
    int reach_;                    // 2.5 sigma, in cells
    std::vector<float> gauss_;     // g for a distance of -reach_ .. reach_ cells
    Squares<uint16_t, 1> weight_;  // of the picture that the weights are of
    Squares<float, 1> share_;      // of the cells: u; above 0 wherever there is a hint
    Squares<int16_t, 2> want_, have_;  // t; and the blend's mean a*, b* before any hold, or kOpen: not measured
    std::vector<int> open_;            // cells of each square that are not
    std::mutex m_;
    int tiles_ = 0;                                // those that were there at the last measure
    uint64_t measured_ = 0;                        // goes up when cells have been measured
    std::shared_ptr<const ColorHold::Now> known_;  // what last_ is made with, with measured_ of then
    uint64_t made_ = 0;
    std::shared_ptr<Now> last_;
};

}  // namespace srup
