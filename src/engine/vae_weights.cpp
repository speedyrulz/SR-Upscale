#include "vae_weights.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "device.h"
#include "parallel.h"

namespace srup {

namespace {

int threads() { return std::clamp(static_cast<int>(std::thread::hardware_concurrency()) / 2, 1, 8); }

// Nearest BF16 value (ties to even) of a double, rounded once.
float round_double_to_bf16(double v) {
    if (v == 0.0 || !std::isfinite(v)) return static_cast<float>(v);
    int e = 0;
    const double m = std::frexp(v, &e);  // 0.5 <= |m| < 1: 8 significant bits are m * 2^8
    return static_cast<float>(std::ldexp(std::nearbyint(std::ldexp(m, 8)), e - 8));
}

}  // namespace

Weights16 conv_weights(const SafeTensors& st, const TensorInfo& t, bool f16) {
    const auto side = [&](size_t i) { return i < t.shape.size() ? static_cast<size_t>(t.shape[i]) : size_t{1}; };
    const size_t K = side(0), C = side(1), taps = side(2) * side(3), Cpad = (C + 7) / 8 * 8, Kpad = (K + 7) / 8 * 8;
    const size_t in = C * taps, row = taps * Cpad;
    Weights16 out{std::make_unique_for_overwrite<uint16_t[]>(Kpad * row), Kpad * row};
    const int nt = threads();
    parallel_strided(nt, nt, [&](int first) {
        std::vector<float> w(in), turned(row, 0.0f);
        for (size_t k = static_cast<size_t>(first); k < Kpad; k += static_cast<size_t>(nt)) {
            uint16_t* const to = out.v.get() + k * row;
            if (k >= K) {
                std::fill_n(to, row, uint16_t{0});
                continue;
            }
            st.read_f32(t, k * in, in, w.data());
            if (!f16)
                for (float& x : w) x = round_bf16(x);
            for (size_t c = 0; c < C; ++c)
                for (size_t i = 0; i < taps; ++i) turned[i * Cpad + c] = w[c * taps + i];
            if (f16) to_f16_host(turned.data(), row, to);
            else to_bf16_host(turned.data(), row, to);
        }
    });
    return out;
}

Weights16 upconv_weights(const float* w, int K, int C, bool f16, const CancelFlag& cancel) {
    static const int taps[4][2] = {{2, -1}, {1, 2}, {0, 1}, {0, -1}};
    const size_t n = static_cast<size_t>(C) * 16 * K;
    Weights16 out{std::make_unique_for_overwrite<uint16_t[]>(n), n};
    parallel_strided(C, threads(), [&](int c) {
        check_cancel(cancel);
        for (int r = 0; r < 4; ++r)
            for (int s = 0; s < 4; ++s)
                for (int k = 0; k < K; ++k) {
                    double sum = 0;
                    for (int r0 : taps[r])
                        for (int s0 : taps[s])
                            if (r0 >= 0 && s0 >= 0) sum += w[((static_cast<size_t>(k) * C + c) * 3 + r0) * 3 + s0];
                    out.v[((static_cast<size_t>(c) * 4 + r) * 4 + s) * K + k] = f16 ? f64_to_f16(sum) : f32_to_bf16(round_double_to_bf16(sum));
                }
    });
    return out;
}

}  // namespace srup
