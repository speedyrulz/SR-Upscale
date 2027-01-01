// The arithmetic of the final adjustments on a card (srup.h, srup_finish_apply): that of the application's ImageOps.cpp, operation by operation, so the
// same bits. As between_math.h: every step is a struct with an operator()(x, y). Pictures have three floats for a pixel, rows of w pixels without a gap.
#pragma once

#include <cstddef>

#include "soft_math.h"

namespace srup::finish {

using soft::add;
using soft::mul;
using soft::over;
using soft::sub;

constexpr int kTaps = 6;  // of a filter to one side, at most
constexpr int kSide = 7;  // of the bilateral filter
constexpr int kReach = kSide / 2;
constexpr int kRange = 4096;

SOFT_BOTH int held(int i, int n) { return i < 0 ? 0 : i >= n ? n - 1 : i; }
SOFT_BOTH float luma(const float* p) { return add(add(mul(0.299f, p[0]), mul(0.587f, p[1])), mul(0.114f, p[2])); }

struct Filter {  // one way; beyond the edge its last pixel goes on
    const float* in;
    float* out;
    int w, h, reach, apart;
    bool down;
    float k[kTaps + 1];  // the middle one first
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = (static_cast<size_t>(y) * w + x) * 3;
        float v[3] = {mul(in[i], k[0]), mul(in[i + 1], k[0]), mul(in[i + 2], k[0])};
        for (int t = 1; t <= reach; ++t) {
            const size_t a = down ? static_cast<size_t>(held(y - t * apart, h)) * w + x : static_cast<size_t>(y) * w + held(x - t * apart, w);
            const size_t b = down ? static_cast<size_t>(held(y + t * apart, h)) * w + x : static_cast<size_t>(y) * w + held(x + t * apart, w);
            for (int c = 0; c < 3; ++c) v[c] = add(v[c], mul(k[t], add(in[3 * a + c], in[3 * b + c])));
        }
        for (int c = 0; c < 3; ++c) out[i + c] = v[c];
    }
};
struct Grey {  // all three the lightness; in place too
    const float* in;
    float* out;
    int w;
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = (static_cast<size_t>(y) * w + x) * 3;
        out[i] = out[i + 1] = out[i + 2] = luma(in + i);
    }
};
struct Without {  // a - b
    float* a;
    const float* b;
    int w;
    SOFT_BOTH void operator()(int x, int y) const {
        for (size_t i = (static_cast<size_t>(y) * w + x) * 3, e = i + 3; i < e; ++i) a[i] = sub(a[i], b[i]);
    }
};
struct With {  // a + b
    float* a;
    const float* b;
    int w;
    SOFT_BOTH void operator()(int x, int y) const {
        for (size_t i = (static_cast<size_t>(y) * w + x) * 3, e = i + 3; i < e; ++i) a[i] = add(a[i], b[i]);
    }
};
struct Shift {
    float* a;
    int w;
    float scale[3], shift[3];
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = (static_cast<size_t>(y) * w + x) * 3;
        for (int c = 0; c < 3; ++c) a[i + c] = add(mul(a[i + c], scale[c]), shift[c]);
    }
};
struct Mix {
    float* a;
    const float* b;
    int w;
    float own, other;
    SOFT_BOTH void operator()(int x, int y) const {
        for (size_t i = (static_cast<size_t>(y) * w + x) * 3, e = i + 3; i < e; ++i) a[i] = add(mul(a[i], own), mul(b[i], other));
    }
};
struct Detail {  // a += by * (from - base)
    float* a;
    const float *from, *base;
    int w;
    float by;
    SOFT_BOTH void operator()(int x, int y) const {
        for (size_t i = (static_cast<size_t>(y) * w + x) * 3, e = i + 3; i < e; ++i) a[i] = add(a[i], mul(by, sub(from[i], base[i])));
    }
};
struct Layer {  // sum += by * (fine - broad), or the first of them
    float* sum;
    const float *fine, *broad;
    int w;
    float by;
    bool first;
    SOFT_BOTH void operator()(int x, int y) const {
        for (size_t i = (static_cast<size_t>(y) * w + x) * 3, e = i + 3; i < e; ++i) {
            const float d = sub(fine[i], broad[i]);
            sum[i] = first ? d : add(sum[i], mul(by, d));
        }
    }
};
struct Lay {  // a += by * sum
    float* a;
    const float* sum;
    int w;
    float by;
    SOFT_BOTH void operator()(int x, int y) const {
        for (size_t i = (static_cast<size_t>(y) * w + x) * 3, e = i + 3; i < e; ++i) a[i] = add(a[i], mul(by, sum[i]));
    }
};
struct Bilateral {
    const float* in;
    float* out;
    const float* range;  // kRange values, by the square of the difference
    int w, h;
    float place[kSide * kSide];
    SOFT_BOTH void operator()(int x, int y) const {
        const size_t i = (static_cast<size_t>(y) * w + x) * 3;
        const float own = luma(in + i);
        float v[3] = {0, 0, 0}, sum = 0;
        for (int dy = -kReach; dy <= kReach; ++dy) {
            const float* const row = in + static_cast<size_t>(held(y + dy, h)) * w * 3;
            for (int dx = -kReach; dx <= kReach; ++dx) {
                const float* const p = row + held(x + dx, w) * 3;
                const float d = sub(luma(p), own);
                const int at = static_cast<int>(mul(mul(d, d), static_cast<float>(kRange)));
                const float k = mul(place[(dy + kReach) * kSide + dx + kReach], range[at < kRange - 1 ? at : kRange - 1]);
                for (int c = 0; c < 3; ++c) v[c] = add(v[c], mul(k, p[c]));
                sum = add(sum, k);
            }
        }
        for (int c = 0; c < 3; ++c) out[i + c] = over(v[c], sum);
    }
};

}  // namespace srup::finish
