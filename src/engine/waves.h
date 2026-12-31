// The Fourier transform of a square, for the engine and the app. Plain float in a fixed order: the same numbers on every machine.
#pragma once

#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace srup {

struct Wave {
    float re, im;
};

class Waves {  // of a square with n x n values, n a power of two
public:
    explicit Waves(size_t n) : n_(n), turn_(n / 2), from_(n) {
        for (size_t i = 0; i < n / 2; ++i) {
            const double a = -2 * 3.14159265358979323846 * double(i) / double(n);
            turn_[i] = {float(std::cos(a)), float(std::sin(a))};
        }
        for (size_t i = 1; i < n; ++i) from_[i] = from_[i / 2] / 2 + (i % 2 ? n / 2 : 0);
    }
    // Rows, then columns. `back`: to values, n * n times too large.
    void turn(std::vector<Wave>& a, bool back) const {
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t y = 0; y < n_; ++y) line(a.data() + y * n_, back);
            for (size_t y = 0; y < n_; ++y)
                for (size_t x = 0; x < y; ++x) std::swap(a[y * n_ + x], a[x * n_ + y]);
        }
    }

private:
    void line(Wave* a, bool back) const {
        for (size_t i = 0; i < n_; ++i)
            if (from_[i] > i) std::swap(a[i], a[from_[i]]);
        for (size_t half = 1; half < n_; half *= 2)
            for (size_t at = 0; at < n_; at += 2 * half)
                for (size_t i = 0; i < half; ++i) {
                    const Wave t = turn_[i * (n_ / 2 / half)];
                    const float im = back ? -t.im : t.im;
                    Wave &p = a[at + i], &q = a[at + i + half];
                    const Wave v{q.re * t.re - q.im * im, q.re * im + q.im * t.re};
                    q = {p.re - v.re, p.im - v.im}, p = {p.re + v.re, p.im + v.im};
                }
    }
    size_t n_;
    std::vector<Wave> turn_;
    std::vector<size_t> from_;
};

}  // namespace srup
