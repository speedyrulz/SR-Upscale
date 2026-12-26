#include "seam_texture.h"

#include <emmintrin.h>

#include <algorithm>
#include <cmath>

#pragma fp_contract(off)  // as job.cpp: no fused multiply-add

namespace srup {

namespace {

// exp(-i^2 / (2 sigma^2)) for i = 0..r, the sum over -r..r being 1
constexpr int kFine = 5, kWide = 15;
constexpr float kFineTaps[kFine + 1] = {0.266011745f, 0.213005543f, 0.109360695f, 0.0360007733f, 0.00759875868f, 0.00102838024f};
constexpr float kWideTaps[kWide + 1] = {0.0799404755f, 0.0783575475f, 0.0737943575f, 0.0667718947f, 0.0580486953f, 0.0484863482f,
                                        0.0389112048f, 0.0300025474f, 0.0222264342f, 0.0158201158f, 0.0108187664f, 0.00710843597f,
                                        0.00448743952f, 0.00272176974f, 0.00158610661f, 0.00088805845f};
static_assert(kFine + kWide == kTextureReach);
constexpr float kSmall = 2e-5f, kMostGain = 1.6f;

// out[x] = k[0] * mid[x] + k[1] * (up[1][x] + down[1][x]) + ... + k[r] * (up[r][x] + down[r][x]), summed in this order
void taps(const float* const* up, const float* const* down, const float* mid, const float* k, int r, int n, float* out) {
    int x = 0;
    for (; x + 8 <= n; x += 8) {
        const __m128 k0 = _mm_set1_ps(k[0]);
        __m128 a = _mm_mul_ps(_mm_loadu_ps(mid + x), k0), b = _mm_mul_ps(_mm_loadu_ps(mid + x + 4), k0);
        for (int i = 1; i <= r; ++i) {
            const __m128 ki = _mm_set1_ps(k[i]);
            a = _mm_add_ps(a, _mm_mul_ps(_mm_add_ps(_mm_loadu_ps(up[i] + x), _mm_loadu_ps(down[i] + x)), ki));
            b = _mm_add_ps(b, _mm_mul_ps(_mm_add_ps(_mm_loadu_ps(up[i] + x + 4), _mm_loadu_ps(down[i] + x + 4)), ki));
        }
        _mm_storeu_ps(out + x, a);
        _mm_storeu_ps(out + x + 4, b);
    }
    for (; x < n; ++x) {
        float a = mid[x] * k[0];
        for (int i = 1; i <= r; ++i) {
            const float two = up[i][x] + down[i][x];
            const float part = two * k[i];
            a = a + part;
        }
        out[x] = a;
    }
}

// The Gauss filter over `to` of the picture `whole`; src holds `from`, which has all it reads.
void blur(const float* src, const Rect& from, const Rect& whole, const Rect& to, const float* k, int r, std::vector<float>& out) {
    out.resize(static_cast<size_t>(to.w) * to.h);
    const int x0 = std::max(to.x - r, whole.x), x1 = std::min(to.x + to.w + r, whole.x + whole.w);
    std::vector<float> line(static_cast<size_t>(to.w) + 2 * r);  // from to.x - r on
    float* const in = line.data() + (x0 - (to.x - r));
    const float *up[kWide + 1], *down[kWide + 1];
    auto row = [&](int y) {
        return src + static_cast<size_t>(std::clamp(y, whole.y, whole.y + whole.h - 1) - from.y) * from.w + (x0 - from.x);
    };
    for (int y = to.y; y < to.y + to.h; ++y) {
        for (int i = 1; i <= r; ++i) up[i] = row(y - i), down[i] = row(y + i);
        taps(up, down, row(y), k, r, x1 - x0, in);
        std::fill(line.data(), in, in[0]);
        std::fill(in + (x1 - x0), line.data() + line.size(), in[x1 - x0 - 1]);
        const float* const mid = line.data() + r;
        for (int i = 1; i <= r; ++i) up[i] = mid - i, down[i] = mid + i;
        taps(up, down, mid, k, r, to.w, out.data() + static_cast<size_t>(y - to.y) * to.w);
    }
}

}  // namespace

Rect grown(const Rect& r, int by) { return {r.x - by, r.y - by, r.w + 2 * by, r.h + 2 * by}; }

Rect common(const Rect& a, const Rect& b) {
    const int x0 = std::max(a.x, b.x), y0 = std::max(a.y, b.y), x1 = std::min(a.x + a.w, b.x + b.w), y1 = std::min(a.y + a.h, b.y + b.h);
    return {x0, y0, std::max(0, x1 - x0), std::max(0, y1 - y0)};
}

void texture_energy(const Planes& p, const Rect& whole, const Rect& to, std::vector<float>& out) {
    // luma(fine(p)) = fine(luma(p)): one plane to blur
    std::vector<float> luma(p.plane()), low;
    const float *r = p.v.data(), *g = r + p.plane(), *b = g + p.plane();
    for (size_t i = 0; i < luma.size(); ++i) luma[i] = r[i] * 0.299f + g[i] * 0.587f + b[i] * 0.114f;
    const Rect mid = common(grown(to, kWide), whole);
    blur(luma.data(), p.at, whole, mid, kFineTaps, kFine, low);
    for (int y = 0; y < mid.h; ++y) {
        const float* l = luma.data() + static_cast<size_t>(mid.y + y - p.at.y) * p.at.w + (mid.x - p.at.x);
        float* s = low.data() + static_cast<size_t>(y) * mid.w;
        for (int x = 0; x < mid.w; ++x) {
            const float fine = l[x] - s[x];
            s[x] = fine * fine;
        }
    }
    blur(low.data(), mid, whole, to, kWideTaps, kWide, out);
}

void raise_texture(const Planes& sum, const Rect& whole, const Rect& to, const std::vector<float>& wanted, float* rgb) {
    std::vector<float> gain, low;
    texture_energy(sum, whole, to, gain);
    for (size_t i = 0; i < gain.size(); ++i) {
        const float root = std::sqrt((wanted[i] + kSmall) / (gain[i] + kSmall));
        gain[i] = std::min(std::max(root, 1.0f), kMostGain);
    }
    for (int c = 0; c < 3; ++c) {
        blur(sum.v.data() + c * sum.plane(), sum.at, whole, to, kFineTaps, kFine, low);
        for (int y = 0; y < to.h; ++y) {
            const float* s = sum.row(c, to.y + y) + (to.x - sum.at.x);
            const size_t at = static_cast<size_t>(y) * to.w;
            for (int x = 0; x < to.w; ++x) {
                const float l = low[at + x], fine = s[x] - l;
                const float v = l + fine * gain[at + x];
                rgb[3 * (at + x) + c] = std::min(std::max(v, 0.0f), 1.0f);
            }
        }
    }
}

}  // namespace srup
