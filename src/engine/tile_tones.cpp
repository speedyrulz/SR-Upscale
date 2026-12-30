#include "tile_tones.h"

#include <algorithm>
#include <cmath>

#include "color_hold.h"
#include "common.h"

// The same bytes on every machine, as the join of the tiles (job.cpp).
#pragma fp_contract(off)

namespace srup {

namespace {

constexpr float kLuma[3] = {0.2126f, 0.7152f, 0.0722f};

void field_row(const ToneField& f, int y, int x0, int n, float* out) {
    int i0, i1, j0, j1;
    float fy, fx;
    hold::bilinear_at(y, f.h, f.h * kToneCell, i0, i1, fy);
    const float *a = f.v.data() + static_cast<size_t>(i0) * f.w, *b = f.v.data() + static_cast<size_t>(i1) * f.w;
    static_assert(kToneCell == 8);
    for (int x = 0; x < n;) {
        hold::bilinear_at(x0 + x, f.w, f.w * kToneCell, j0, j1, fx);
        const float a0 = a[j0], da = a[j1] - a0, b0 = b[j0], db = b[j1] - b0;
        // From the middle of a cell to that of the next one these stay the same, and fx goes up by 1/8: exactly, in float too.
        const int m = (x0 + x) % kToneCell == kToneCell / 2 && n - x >= kToneCell ? kToneCell : 1;
        float line[kToneCell];
        for (int k = 0; k < kToneCell; ++k) {
            const float fk = fx + static_cast<float>(k) * 0.125f;
            const float top = a0 + da * fk, bottom = b0 + db * fk;
            line[k] = top + (bottom - top) * fy;
        }
        std::copy_n(line, m, out + x);
        x += m;
    }
}

}  // namespace

void tone_difference(const uint16_t* tile, bool f16, const Rect& out, const float* picture, size_t plane, int row, const Rect& in, int scale, int cell_row,
                     ToneField& f) {
    const int side = kToneCell / scale;  // of a cell in the picture
    const size_t n = static_cast<size_t>(out.w) * out.h;
    float* const d = f.v.data() + static_cast<size_t>(cell_row) * f.w;
    std::vector<float> made(f.w), given(f.w);
    for (int c = 0; c < 3; ++c) {
        std::fill(made.begin(), made.end(), 0.0f), std::fill(given.begin(), given.end(), 0.0f);
        for (int y = cell_row * kToneCell; y < (cell_row + 1) * kToneCell; ++y) {
            const uint16_t* t = tile + c * n + static_cast<size_t>(y) * out.w;
            for (int x = 0; x < f.w; ++x, t += kToneCell)
                for (int k = 0; k < kToneCell; ++k) made[x] += f16 ? f16_to_f32(t[k]) : bf16_to_f32(t[k]);
        }
        for (int y = cell_row * side; y < (cell_row + 1) * side; ++y) {
            const float* p = picture + c * plane + static_cast<size_t>(in.y + y) * row + in.x;
            for (int x = 0; x < f.w; ++x, p += side)
                for (int k = 0; k < side; ++k) given[x] += p[k];
        }
        for (int x = 0; x < f.w; ++x)
            d[x] += kLuma[c] * (given[x] / static_cast<float>(side * side) - (made[x] / static_cast<float>(kToneCell * kToneCell) + 1.0f) * 0.5f);
    }
}

void tone_blur(ToneField& f) {
    static const std::vector<float> g = [] {
        const double s = kToneSigma / kToneCell;
        const int r = hold::blur_radius(kToneSigma, kToneCell);
        std::vector<double> v(2 * static_cast<size_t>(r) + 1);
        double total = 0;
        for (int i = -r; i <= r; ++i) total += v[i + r] = std::exp(-(i / s) * (i / s) / 2);
        std::vector<float> w;
        for (const double k : v) w.push_back(static_cast<float>(k / total));
        return w;
    }();
    const int r = static_cast<int>(g.size() / 2);
    std::vector<float> mid(f.v.size(), 0.0f), line(static_cast<size_t>(f.w) + 2 * static_cast<size_t>(r));
    for (int y = 0; y < f.h; ++y) {  // beyond the tile's edge its last value goes on
        const float* s = f.v.data() + static_cast<size_t>(y) * f.w;
        for (int x = -r; x < f.w + r; ++x) line[x + r] = s[std::clamp(x, 0, f.w - 1)];
        float* o = mid.data() + static_cast<size_t>(y) * f.w;
        for (int i = 0; i <= 2 * r; ++i)
            for (int x = 0; x < f.w; ++x) o[x] += line[x + i] * g[i];
    }
    std::fill(f.v.begin(), f.v.end(), 0.0f);
    for (int y = 0; y < f.h; ++y) {
        float* o = f.v.data() + static_cast<size_t>(y) * f.w;
        for (int i = -r; i <= r; ++i) {
            const float* s = mid.data() + static_cast<size_t>(std::clamp(y + i, 0, f.h - 1)) * f.w;
            for (int x = 0; x < f.w; ++x) o[x] += s[x] * g[i + r];
        }
    }
}

void TileTones::row(int y, int x0, int n, float* out) const {
    field_row(*now, y, x0, n, out);
    if (!was || n <= 0) return;
    std::vector<float> old(n);
    field_row(*was, y, x0, n, old.data());
    for (int x = 0; x < n; ++x) {
        const float w = mask_weight(part, mask.data(), x0 + x, y);
        out[x] = w <= 0.0f ? old[x] : w >= 1.0f ? out[x] : old[x] + (out[x] - old[x]) * w;
    }
}

}  // namespace srup
