// Going over the steps of between_math.h and finer_math.h: on the card, or on the processor. The filters have a second form there, a row at a time, which the
// processor's compiler makes short work of: the same sums in the same order.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "between_kernels.h"
#include "common.h"
#include "finer_kernels.h"
#include "parallel.h"

#pragma fp_contract(off)

namespace srup::ways {

using soft::add;
using soft::mul;

inline int reach_of(double sigma) { return std::max(1, static_cast<int>(4.0 * sigma + 0.5)); }
// A Gaussian, and its second derivative times `factor`.
inline between_passes::Half half_of(double sigma, double factor = 0) {
    between_passes::Half k{};
    k.reach = reach_of(sigma);
    SRUP_REQUIRE(k.reach <= between_passes::kMostReach, "a filter too wide");
    double v[between_passes::kMostReach + 1], sum = 0;
    for (int i = 0; i <= k.reach; ++i) v[i] = std::exp(-0.5 * i * i / (sigma * sigma)), sum += i ? 2 * v[i] : v[i];
    const double s2 = sigma * sigma;
    for (int i = 0; i <= k.reach; ++i) k.g[i] = static_cast<float>(v[i] / sum), k.d[i] = static_cast<float>(v[i] / sum * (i * i / (s2 * s2) - 1 / s2) * factor);
    return k;
}
inline finer_steps::Filter filter_of(double sigma) {
    finer_steps::Filter f{};
    f.reach = reach_of(sigma);
    SRUP_REQUIRE(f.reach <= finer_steps::kReach, "a filter too wide");
    double v[finer_steps::kReach + 1], sum = 0;
    for (int i = 0; i <= f.reach; ++i) v[i] = std::exp(-0.5 * i * i / (sigma * sigma)), sum += i ? 2 * v[i] : v[i];
    for (int i = 0; i <= f.reach; ++i) f.k[i] = static_cast<float>(v[i] / sum);
    return f;
}

struct OnCard {
    cudaStream_t s;
    template <typename Step>
    void each(const Step& step, int w, int h) { run(step, w, h, s); }
    void up(void* to, const void* from, size_t bytes) { SRUP_CUDA(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, s)); }
    void down(void* to, const void* from, size_t bytes) {
        SRUP_CUDA(cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToHost, s));
        SRUP_CUDA(cudaStreamSynchronize(s));
    }
    void zero(void* p, size_t bytes) { SRUP_CUDA(cudaMemsetAsync(p, 0, bytes, s)); }
    // The largest of n values, at most `limit`: the card does not wait to know it.
    float largest(const float*, size_t, float limit) { return limit; }
    void rings(const float* values, const int* list, const int* starts, const int* rank, const float* part, float* out, int squares) {
        finer_steps::ring_quantiles(values, list, starts, rank, part, out, squares, s);
    }
};

struct OnProcessor {
    static int threads() { return std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 16); }
    template <typename Row>
    void rows(int h, Row&& row) { parallel_strided(h, h < 16 ? 1 : threads(), row); }
    template <typename Step>
    void each(const Step& step, int w, int h) {
        rows(h, [&](int y) {
            for (int x = 0; x < w; ++x) step(x, y);
        });
    }
    // A row with what lies beyond its ends.
    struct Row {
        std::unique_ptr<float[]> room;
        float* at;
        Row(const float* from, int w, int reach) : room(new float[static_cast<size_t>(w) + 2 * reach]), at(room.get() + reach) {
            std::copy_n(from, w, at);
            for (int i = 1; i <= reach; ++i) at[-i] = at[between_passes::mirrored(-i, w)], at[w - 1 + i] = at[between_passes::mirrored(w - 1 + i, w)];
        }
    };
    void each(const between_passes::Across& t, int w, int h) {
        rows(h, [&](int y) {
            const Row row(t.in + static_cast<size_t>(y) * w, w, t.k.reach);
            float* const __restrict a = t.g + static_cast<size_t>(y) * w;
            float* const __restrict b = t.d + static_cast<size_t>(y) * w;
            for (int x = 0; x < w; ++x) a[x] = mul(t.k.g[0], row.at[x]), b[x] = mul(t.k.d[0], row.at[x]);
            for (int i = 1; i <= t.k.reach; ++i) {
                const float g = t.k.g[i], d = t.k.d[i];
                const float *left = row.at - i, *right = row.at + i;
                for (int x = 0; x < w; ++x) {
                    const float two = add(left[x], right[x]);
                    a[x] = add(a[x], mul(g, two)), b[x] = add(b[x], mul(d, two));
                }
            }
        });
    }
    void each(const between_passes::Down& t, int w, int h) {
        rows(h, [&](int y) {
            const int at = t.from + y;
            float* const __restrict s = t.out + static_cast<size_t>(y) * w;
            const float *g = t.row(t.g, at), *d = t.row(t.d, at);
            for (int x = 0; x < w; ++x) s[x] = add(mul(t.k.d[0], g[x]), mul(t.k.g[0], d[x]));
            for (int i = 1; i <= t.k.reach; ++i) {
                const float kd = t.k.d[i], kg = t.k.g[i];
                const float *g0 = t.row(t.g, at - i), *g1 = t.row(t.g, at + i), *d0 = t.row(t.d, at - i), *d1 = t.row(t.d, at + i);
                for (int x = 0; x < w; ++x) s[x] = add(s[x], add(mul(kd, add(g0[x], g1[x])), mul(kg, add(d0[x], d1[x]))));
            }
        });
    }
    void each(const finer_steps::FilterAcross& t, int w, int h) {
        rows(h, [&](int y) {
            const Row row(t.in + static_cast<size_t>(y) * w, w, t.f.reach);
            float* const __restrict s = t.out + static_cast<size_t>(y) * w;
            for (int x = 0; x < w; ++x) s[x] = mul(t.f.k[0], row.at[x]);
            for (int i = 1; i <= t.f.reach; ++i) {
                const float k = t.f.k[i];
                const float *left = row.at - i, *right = row.at + i;
                for (int x = 0; x < w; ++x) s[x] = add(s[x], mul(k, add(left[x], right[x])));
            }
        });
    }
    void each(const finer_steps::FilterDown& t, int w, int h) {
        rows(h, [&](int y) {
            float* const __restrict s = t.out + static_cast<size_t>(y) * w;
            const float* p = t.row(y);
            for (int x = 0; x < w; ++x) s[x] = mul(t.f.k[0], p[x]);
            for (int i = 1; i <= t.f.reach; ++i) {
                const float k = t.f.k[i];
                const float *a = t.row(y - i), *b = t.row(y + i);
                for (int x = 0; x < w; ++x) s[x] = add(s[x], mul(k, add(a[x], b[x])));
            }
        });
    }
    void each(const finer_steps::LessDown& t, int w, int h) {
        rows(h, [&](int y) {
            float* const __restrict s = t.out + static_cast<size_t>(y) * w;
            std::fill_n(s, w, 0.0f);
            for (int i = 0; i < t.taps.count[y]; ++i) {
                const float k = t.taps.weight[static_cast<size_t>(y) * t.taps.width + i];
                const float* p = t.in + static_cast<size_t>(t.taps.first[y] + i) * w;
                for (int x = 0; x < w; ++x) s[x] = add(s[x], mul(p[x], k));
            }
        });
    }
    void up(void* to, const void* from, size_t bytes) { std::memcpy(to, from, bytes); }
    void down(void* to, const void* from, size_t bytes) { std::memcpy(to, from, bytes); }
    void zero(void* p, size_t bytes) { std::memset(p, 0, bytes); }
    float largest(const float* v, size_t n, float limit) { return std::min(*std::max_element(v, v + n), limit); }
    void rings(const float* values, const int* list, const int* starts, const int* rank, const float* part, float* out, int squares) {
        using namespace finer_steps;
        rows(squares, [&](int s) {
            std::vector<float> v;
            for (int r = 0; r < kRings; ++r) {
                v.clear();
                for (int i = starts[r]; i < starts[r + 1]; ++i) v.push_back(values[static_cast<size_t>(s) * kSide * kHalf + list[i]]);
                const auto k = v.begin() + rank[r];
                std::nth_element(v.begin(), k, v.end());
                out[s * kRings + r] = soft::between(*k, k + 1 < v.end() ? *std::min_element(k + 1, v.end()) : *k, part[r]);
            }
        });
    }
};

}  // namespace srup::ways
