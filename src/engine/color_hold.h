// The colours of a photo that was painted small and then went through tiles: what is broader than sigma pixels comes
// from the paint, the detail from the tiles, which come out a little paler than what they were given:
//
//   ab = gain * ab + blur(paint - gain * ab)
//
// The colouring adapters' last stage (adapter_colorize.cpp) and that of an upscale of a painted photo (Job::hold_colors)
// share the arithmetic here. Without the paint's own large areas back in, the two steps of the model lose a fifth of
// the colour and tiles differ from each other.
#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "parallel.h"
#include "tiling.h"
#include "upscaler.h"

namespace srup {

namespace hold {

template <typename F>
void rows(int n, F&& fn) {
    parallel_strided(n, static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u)), fn);
}

struct Plane {
    int w = 0, h = 0;
    std::vector<float> v;
    Plane() = default;
    Plane(int w_, int h_) : w(w_), h(h_), v(static_cast<size_t>(w_) * h_) {}
    float* row(int y) { return v.data() + static_cast<size_t>(y) * w; }
    const float* row(int y) const { return v.data() + static_cast<size_t>(y) * w; }
};

// The bicubic enlargement (cubic_taps: A = -0.75, pixel centres aligned) of a small plane, any row of it on demand.
class Enlarged {
public:
    Enlarged(const Plane& s, int w, int h) : s_(s), tx_(cubic_taps(s.w, w)), ty_(cubic_taps(s.h, h)) {}
    void row(int y, int x0, int n, float* out) const {
        for (int i = 0; i < 4; ++i) {
            const float* r = s_.row(ty_[y].idx[i]);
            for (int x = 0; x < n; ++x) {
                const CubicTaps& t = tx_[x0 + x];
                const float v = r[t.idx[0]] * t.w[0] + r[t.idx[1]] * t.w[1] + r[t.idx[2]] * t.w[2] + r[t.idx[3]] * t.w[3];
                out[x] = i == 0 ? v * ty_[y].w[0] : out[x] + v * ty_[y].w[i];
            }
        }
    }

private:
    const Plane& s_;
    std::vector<CubicTaps> tx_, ty_;
};

// The Gaussian works on averages of this many pixels squared. (blur_cells: whole rows at a time, for a processor does many values of a row at once.)
inline int cell_side(double sigma) { return std::max(1, static_cast<int>(std::nearbyint(sigma / 8.0))); }

inline int blur_radius(double sigma, int k) { return std::max(1, static_cast<int>(std::nearbyint(2.5 * sigma / k))); }

inline void blur_cells(Plane& cells, double sigma, int k) {
    Plane mid(cells.w, cells.h);
    const double sc = sigma / k;
    const int r = blur_radius(sigma, k);
    std::vector<float> g(2 * r + 1);
    double total = 0;
    for (int i = -r; i <= r; ++i) total += std::exp(-(i / sc) * (i / sc) / 2);
    for (int i = -r; i <= r; ++i) g[i + r] = static_cast<float>(std::exp(-(i / sc) * (i / sc) / 2) / total);
    rows(cells.h, [&](int y) {
        float* const to = mid.row(y);  // (0 so far)
        for (int i = -r; i <= r; ++i) {
            const float *const from = cells.row(std::clamp(y + i, 0, cells.h - 1)), by = g[i + r];
            for (int x = 0; x < cells.w; ++x) to[x] += from[x] * by;
        }
    });
    rows(cells.h, [&](int y) {
        const float* const row = mid.row(y);
        std::vector<float> line(static_cast<size_t>(cells.w) + 2 * static_cast<size_t>(r), row[0]);  // the row, its ends going on
        std::copy_n(row, cells.w, line.begin() + r);
        std::fill_n(line.begin() + r + cells.w, r, row[cells.w - 1]);
        float* const to = cells.row(y);
        std::fill_n(to, cells.w, 0.0f);
        for (int i = 0; i <= 2 * r; ++i) {
            const float *const from = line.data() + i, by = g[i];
            for (int x = 0; x < cells.w; ++x) to[x] += from[x] * by;
        }
    });
}

// Bilinear enlargement, pixel centres aligned: pixel i of `out` lies between i0 and i1 of `in`.
inline void bilinear_at(int i, int in, int out, int& i0, int& i1, float& f) {
    const float s = std::max(0.0f, static_cast<float>(in) / static_cast<float>(out) * (static_cast<float>(i) + 0.5f) - 0.5f);
    i0 = std::min(static_cast<int>(s), in - 1);
    i1 = std::min(i0 + 1, in - 1);
    f = s - static_cast<float>(i0);
}

}  // namespace hold

// The hold on an upscale whose tiles come one after the other: where there is no tile yet, nothing is known of how far its
// colours will be from the paint, and the picture around it is a little off until it is there. With every tile there the
// result does not depend on their order. Thread-safe.
class ColorHold {
public:
    // ab: the paint, a* then b*, w x h each, over the whole result of out_w x out_h.
    ColorHold(const float* ab, int w, int h, int out_w, int out_h, double sigma, double gain);

    // Blended rows of a rectangle of the result as far as there are tiles: calls sink(y, rgb, any) as Job::blend_rows.
    using RowSink = std::function<void(int y, const float* rgb, const uint8_t* any)>;
    using Blend = std::function<void(const Rect& r, const RowSink& sink)>;
    // Takes in the tiles that came since the last call. tiles: the output rectangles of all; has(i): it is there.
    void measure(const std::vector<Rect>& tiles, const std::function<bool(int)>& has, const Blend& blend);

    // What measure() knows by now, for any number of rows.
    struct Now {
        hold::Plane a, b;  // the blurred difference, one value for a cell
    };
    std::shared_ptr<const Now> now();
    // One row of the result (x0 .. x0 + n, row y), interleaved RGB, in place: where `any` is set. more: a* and b* in turn for each pixel,
    // to be added too (hint_hold.h), or nullptr.
    void row(const Now& now, int y, int x0, int n, const uint8_t* any, float* rgb, const float* more = nullptr) const;
    // The same for the means a, b of k x k pixels from x, y on: what row makes of them, as long as nothing is cut to 0..1.
    void mean(const Now& now, int x, int y, int k, float& a, float& b) const;

    double sigma() const { return sigma_; }
    float gain() const { return gain_; }

private:
    int W_, H_;
    double sigma_;
    float gain_;
    int k_;  // the side of a cell
    hold::Plane paint_a_, paint_b_;
    hold::Enlarged big_a_, big_b_;
    std::mutex m_;
    hold::Plane cells_a_, cells_b_;  // paint - gain * ab, averaged; 0 where no tile is
    std::vector<char> measured_;     // tiles
    std::shared_ptr<const Now> now_;
};

}  // namespace srup
