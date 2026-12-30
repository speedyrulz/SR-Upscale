#include "wavelet.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

#include "parallel.h"

namespace srup {

namespace {

constexpr int kStrip = 512;  // columns

int threads_for(int n) {
    return std::max(1, std::min<int>({static_cast<int>(std::thread::hardware_concurrency()), 16, n}));
}

// One 3-tap pass along a row: o[x] = (s[x - r] + 2 s[x] + s[x + r]) / 4 with the indices clamped to [0, w), as
// 0.25 a + 0.5 b + 0.25 c in float32; the columns away from the edges in a loop of their own, which vectorizes.
void row_pass(const float* __restrict s, float* __restrict o, int w, int r) {
    const int lo = std::min(r, w), hi = std::max(lo, w - r);
    for (int x = 0; x < lo; ++x)
        o[x] = 0.25f * s[0] + 0.5f * s[x] + 0.25f * s[std::min(x + r, w - 1)];
    for (int x = lo; x < hi; ++x) o[x] = 0.25f * s[x - r] + 0.5f * s[x] + 0.25f * s[x + r];
    for (int x = hi; x < w; ++x)
        o[x] = 0.25f * s[std::max(x - r, 0)] + 0.5f * s[x] + 0.25f * s[w - 1];
}

// ref = ref - sr along a row
void diff_row(const float* __restrict sr, float* __restrict ref, int w) {
    for (int x = 0; x < w; ++x) ref[x] = ref[x] - sr[x];
}

// One 3-tap pass down the columns: o[x] = 0.25 a[x] + 0.5 b[x] + 0.25 e[x] (a and e the rows r above and below, clamped)
void col_pass(const float* __restrict a, const float* __restrict b, const float* __restrict e, float* __restrict o,
              int w) {
    for (int x = 0; x < w; ++x) o[x] = 0.25f * a[x] + 0.5f * b[x] + 0.25f * e[x];
}

// The last pass down the columns, added to the result and clamped to [0, 1]
void col_pass_add(const float* __restrict a, const float* __restrict b, const float* __restrict e,
                  float* __restrict sr, int w) {
    for (int x = 0; x < w; ++x) {
        const float v = sr[x] + (0.25f * a[x] + 0.5f * b[x] + 0.25f * e[x]);
        const float lo = v < 0.0f ? 0.0f : v;  // std::min(std::max(v, 0.0f), 1.0f), written out so that it vectorizes
        sr[x] = 1.0f < lo ? 1.0f : lo;
    }
}

// The five passes over one upright strip of a plane, row by row: of each pass only the 2 r + 1 rows that it still needs are kept,
// so that all of it stays in the processor's cache.
class Strip {
public:
    // d: ref - sr, `stride` apart. The strip gives sr the columns [x0, x1); it reads kWaveletReach more on both sides.
    Strip(const float* d, float* sr, int w, int h, int x0, int x1)
        : sr_(sr), stride_(w), h_(h), x0_(x0), x1_(x1), left_(std::max(0, x0 - kWaveletReach)), n_(std::min(w, x1 + kWaveletReach) - left_) {
        size_t rows = 0;
        for (const int r : kDilations) rows += 2 * static_cast<size_t>(r) + 2;
        memory_.resize(rows * n_);
        float* at = memory_.data();
        for (int p = 0; p < kPasses; ++p) {
            ring_[p] = at, at += (2 * static_cast<size_t>(kDilations[p]) + 1) * n_;
            out_[p] = at, at += n_;
        }
        for (int y = 0; y < h; ++y) take(0, y, d + static_cast<size_t>(y) * w + left_);
    }

private:
    static constexpr int kPasses = 5, kDilations[kPasses] = {1, 2, 4, 8, 16};

    float* kept(int p, int y) const { return ring_[p] + static_cast<size_t>(y % (2 * kDilations[p] + 1)) * n_; }
    // Row y of what pass p works on: filtered along the row and kept; then the rows that have all they read go to the next pass.
    void take(int p, int y, const float* row) {
        const int r = kDilations[p];
        row_pass(row, kept(p, y), n_, r);
        if (y >= r) give(p, y - r);
        if (y == h_ - 1)
            for (int o = std::max(0, h_ - r); o < h_; ++o) give(p, o);
    }
    void give(int p, int y) {
        const int r = kDilations[p];
        const float *a = kept(p, std::max(y - r, 0)), *b = kept(p, y), *e = kept(p, std::min(y + r, h_ - 1));
        if (p + 1 == kPasses) {
            const int in = x0_ - left_;
            col_pass_add(a + in, b + in, e + in, sr_ + static_cast<size_t>(y) * stride_ + x0_, x1_ - x0_);
        } else {
            col_pass(a, b, e, out_[p], n_);
            take(p + 1, y, out_[p]);
        }
    }

    float* const sr_;
    const int stride_, h_, x0_, x1_, left_, n_;  // left_: the first column it reads, n_: how many
    std::vector<float> memory_;
    float *ring_[kPasses], *out_[kPasses];  // the kept rows of each pass, and the row it has just made
};

}  // namespace

void wavelet_correct(float* sr, float* ref, int w, int h) {
    if (w <= 0 || h <= 0) return;
    const size_t plane = static_cast<size_t>(w) * h;
    const int rows = 3 * h;  // (channel, row) pairs
    const int strips = (w + kStrip - 1) / kStrip;
    const int nt = threads_for(rows);
    std::atomic<int> next{0};
    parallel_team(nt, [&](int tid, auto&& sync) {
        // First the differences of the whole, for a strip reads those beside it, where another one writes sr.
        const int k0 = static_cast<int>(static_cast<int64_t>(rows) * tid / nt);
        const int k1 = static_cast<int>(static_cast<int64_t>(rows) * (tid + 1) / nt);
        for (int k = k0; k < k1; ++k) diff_row(sr + static_cast<size_t>(k) * w, ref + static_cast<size_t>(k) * w, w);
        if (!sync()) return;
        for (int i; (i = next.fetch_add(1)) < 3 * strips;) {
            const int c = i / strips, k = i % strips;
            const int x0 = static_cast<int>(static_cast<int64_t>(w) * k / strips), x1 = static_cast<int>(static_cast<int64_t>(w) * (k + 1) / strips);
            Strip(ref + c * plane, sr + c * plane, w, h, x0, x1);
        }
    });
}

}  // namespace srup
