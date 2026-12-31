#include "finer.h"

#include <algorithm>
#include <cmath>
#include <thread>

#include "area_plan.h"
#include "common.h"
#include "finish_tile.h"
#include "parallel.h"

#pragma fp_contract(off)

namespace srup {

namespace {

template <typename F>
void rows(int n, F&& fn) {
    parallel_strided(n, static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u)), fn);
}

// The weights of a reduction for the pixels of one side of a tile: n pixels of the result, the first at `at` of its `size`.
std::vector<ReduceTaps> reduce_windows(int at, int n, int size, int by) {
    std::vector<ReduceTaps> r(n);
    for (int i = 0; i < n; ++i) {
        // in pixels of the tile; those beyond the picture's edge do not count for a pixel inside
        const bool inside = at + i >= 0 && at + i < size;
        const int lo = inside ? std::max(0, -at * by) : 0, hi = inside ? std::min(n, size - at) * by : n * by;
        const double centre = (i + 0.5) * by, support = 3.0 * by;
        const int a = std::max(lo, static_cast<int>(std::floor(centre - support + 0.5))), b = std::min(hi, static_cast<int>(std::floor(centre + support + 0.5)));
        std::vector<double> w;
        double sum = 0;
        for (int x = a; x < b; ++x) sum += w.emplace_back(resize8::lanczos3((x - centre + 0.5) / by));
        r[i].first = a;
        for (const double v : w) r[i].w.push_back(static_cast<float>(v / sum));
    }
    return r;
}

}  // namespace

FinerPicture::FinerPicture(std::shared_ptr<const RgbImage> from, int width, int height, int shrink, double overlap)
    : from_(std::move(from)), shrink_(shrink), work_(finer_grid(width, height, shrink, overlap)) {
    x_.size = work_.outW, y_.size = work_.outH;
    if (from_->width != x_.size) x_.windows = resize8::windows(from_->width, x_.size, true);
    if (from_->height != y_.size) y_.windows = resize8::windows(from_->height, y_.size, true);
}

int FinerPicture::Axis::at(int i) const {
    int k = std::clamp(i, -kAreaOver, size - 1 + kAreaOver) % (2 * size);
    if (k < 0) k += 2 * size;
    return k < size ? k : 2 * size - 1 - k;
}

void FinerPicture::span(const Axis& a, int from, int n, int& first, int& last) const {
    first = INT32_MAX, last = 0;
    for (int i = from; i < from + n; ++i) {
        const int k = a.at(i);
        const int lo = a.windows.empty() ? k : a.windows[k].first, hi = a.windows.empty() ? k + 1 : lo + static_cast<int>(a.windows[k].k.size());
        first = std::min(first, lo), last = std::max(last, hi);
    }
}

Rect FinerPicture::reads(int i) const {
    const Rect& o = work_.output_rect(i);
    int x0, x1, y0, y1;
    span(x_, o.x, o.w, x0, x1), span(y_, o.y, o.h, y0, y1);
    return {x0, y0, x1 - x0, y1 - y0};
}

void FinerPicture::tile(int i, float* out) const {
    using resize8::kBits;
    const Rect& o = work_.output_rect(i);
    const Rect in = reads(i);
    const size_t n = static_cast<size_t>(o.w) * o.h;
    // the width first, then the height, each rounded to 8 bits
    std::vector<uint8_t> mid(static_cast<size_t>(in.h) * o.w * 3);
    rows(in.h, [&](int y) {
        const uint8_t* s = from_->rgb.data() + static_cast<size_t>(in.y + y) * from_->width * 3;
        uint8_t* d = mid.data() + static_cast<size_t>(y) * o.w * 3;
        for (int x = 0; x < o.w; ++x, d += 3) {
            const int at = x_.at(o.x + x);
            if (x_.windows.empty()) {
                std::copy_n(s + static_cast<size_t>(at) * 3, 3, d);
                continue;
            }
            const resize8::Window& w = x_.windows[at];
            int acc[3] = {1 << (kBits - 1), 1 << (kBits - 1), 1 << (kBits - 1)};
            const uint8_t* p = s + static_cast<size_t>(w.first) * 3;
            for (const int k : w.k) {
                acc[0] += p[0] * k, acc[1] += p[1] * k, acc[2] += p[2] * k;
                p += 3;
            }
            for (int c = 0; c < 3; ++c) d[c] = resize8::clip8(acc[c]);
        }
    });
    rows(o.h, [&](int y) {
        const int at = y_.at(o.y + y);
        std::vector<uint8_t> made;
        const uint8_t* s;
        if (y_.windows.empty()) s = mid.data() + static_cast<size_t>(at - in.y) * o.w * 3;
        else {
            const resize8::Window& w = y_.windows[at];
            std::vector<int> acc(static_cast<size_t>(o.w) * 3, 1 << (kBits - 1));
            for (size_t j = 0; j < w.k.size(); ++j) {
                const uint8_t* p = mid.data() + (w.first - in.y + j) * o.w * 3;
                const int k = w.k[j];
                for (int x = 0; x < o.w * 3; ++x) acc[x] += p[x] * k;
            }
            made.resize(acc.size());
            for (int x = 0; x < o.w * 3; ++x) made[x] = resize8::clip8(acc[x]);
            s = made.data();
        }
        for (int c = 0; c < 3; ++c) {
            float* d = out + c * n + static_cast<size_t>(y) * o.w;
            for (int x = 0; x < o.w; ++x) d[x] = static_cast<float>(s[3 * x + c]) / 255.0f;
        }
    });
}

FinerTile FinerPicture::to_finish(int i) const {
    const Rect& o = work_.output_rect(i);
    const int by = shrink_ / 2;
    FinerTile t{o.x / 2, o.y / 2, o.w / 2, o.h / 2, by};
    t.across = reduce_windows(t.x, t.w, from_->width, 2), t.down = reduce_windows(t.y, t.h, from_->height, 2);
    if (by > 1) t.less_across = reduce_windows(o.x / shrink_, t.w / by, work_.W, by), t.less_down = reduce_windows(o.y / shrink_, t.h / by, work_.H, by);
    const auto place = [](int k, int size) {
        while (k < 0 || k >= size) k = k < 0 ? -1 - k : 2 * size - 1 - k;
        return k;
    };
    t.rgb.resize(static_cast<size_t>(t.w) * t.h * 3);
    for (int y = 0; y < t.h; ++y) {
        const uint8_t* const s = from_->rgb.data() + static_cast<size_t>(place(t.y + y, from_->height)) * from_->width * 3;
        uint8_t* const d = t.rgb.data() + static_cast<size_t>(y) * t.w * 3;
        const int inside = std::max(0, std::min(t.x + t.w, from_->width) - std::max(t.x, 0)), first = std::max(0, -t.x);
        if (inside > 0) std::copy_n(s + static_cast<size_t>(t.x + first) * 3, static_cast<size_t>(inside) * 3, d + static_cast<size_t>(first) * 3);
        for (int x = 0; x < t.w; ++x)
            if (inside <= 0 || x < first || x >= first + inside) std::copy_n(s + static_cast<size_t>(place(t.x + x, from_->width)) * 3, 3, d + static_cast<size_t>(x) * 3);
    }
    return t;
}

std::unique_ptr<uint16_t[]> FinerPicture::finished(int i, const uint16_t* made, bool f16) const {
    const FinerTile t = to_finish(i);
    auto out = std::make_unique<uint16_t[]>(stored(t.kept()));
    finish_tile(t, made, f16, out.get());
    return out;
}

}  // namespace srup
