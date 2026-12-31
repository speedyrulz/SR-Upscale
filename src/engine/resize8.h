// The windows of Pillow's resizing in 8 bits (Resample.c, precompute_coeffs and normalize_coeffs_8bpc). Its sums are integers, so the result
// does not depend on how a compiler treats floats.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace srup::resize8 {

constexpr int kBits = 32 - 8 - 2;

// One output pixel's window: the first input pixel of it, and the coefficients in fixed point.
struct Window {
    int first = 0;
    std::vector<int> k;
};

inline double lanczos3(double x) {
    constexpr double pi = 3.14159265358979323846;
    auto sinc = [](double v) {
        if (v == 0.0) return 1.0;
        v *= pi;
        return std::sin(v) / v;
    };
    return -3.0 <= x && x < 3.0 ? sinc(x) * sinc(x / 3.0) : 0.0;
}
inline double bicubic(double x) {
    constexpr double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

// cubic: bicubic, else Lanczos; either is as much wider as the picture becomes smaller.
inline std::vector<Window> windows(int in, int out, bool cubic) {
    const double scale = static_cast<double>(in) / out, wide = std::max(scale, 1.0), support = (cubic ? 2.0 : 3.0) * wide;
    std::vector<Window> r(out);
    std::vector<double> w;
    for (int i = 0; i < out; ++i) {
        const double centre = (i + 0.5) * scale;
        const int a = std::max(0, static_cast<int>(centre - support + 0.5));
        const int b = std::min(in, static_cast<int>(centre + support + 0.5));
        w.assign(b - a, 0.0);
        double sum = 0.0;
        for (int x = 0; x < b - a; ++x) {
            const double at = (x + a - centre + 0.5) * (1.0 / wide);
            sum += w[x] = cubic ? bicubic(at) : lanczos3(at);
        }
        r[i].first = a;
        for (double v : w) {
            if (sum != 0.0) v /= sum;
            r[i].k.push_back(static_cast<int>((v < 0 ? -0.5 : 0.5) + v * (1 << kBits)));
        }
    }
    return r;
}

inline uint8_t clip8(int v) { return static_cast<uint8_t>(std::clamp(v >> kBits, 0, 255)); }

}  // namespace srup::resize8
