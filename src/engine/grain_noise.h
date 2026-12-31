// Grain for what is drawn anew, and the filter that its bands are made with. The application's Small face fix (src/app/LayBack.h) and the engine's
// matching of a picture drawn again (match_tile.h) have the same. Plain float32 in a fixed order: the same on every machine.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace srup {

// Bands of fineness, each what is between two of these blurs (the first one from the picture itself), in pixels of the result.
inline constexpr size_t kGrainBands = 3;
inline constexpr double kGrainBlurs[kGrainBands] = {0.7, 1.4, 2.8};
constexpr int32_t kNoiseSide = 512;  // the noise repeats after so many pixels, far more than a head has

// A Gauss filter over `channels` values for each of w x h pixels, up to four sigma; beyond the edge the picture is mirrored. across_order,
// down_order: 0, or 2 for the second derivative that way.
inline std::vector<float> gauss_filtered(const std::vector<float>& from, int32_t w, int32_t h, double sigma, int32_t channels, int across_order, int down_order) {
    const int32_t reach = std::max(1, static_cast<int32_t>(4 * sigma + 0.5));
    const auto kernel = [&](int order) {
        std::vector<double> k;
        double sum = 0;
        for (int32_t i = -reach; i <= reach; ++i) sum += k.emplace_back(std::exp(-0.5 * i * i / (sigma * sigma)));
        std::vector<float> out;
        for (int32_t i = -reach; i <= reach; ++i)
            out.push_back(static_cast<float>(k[size_t(i + reach)] / sum * (order == 2 ? i * i / (sigma * sigma * sigma * sigma) - 1 / (sigma * sigma) : 1)));
        return out;
    };
    const auto mirror = [](int32_t i, int32_t n) {
        while (i < 0 || i >= n) i = i < 0 ? -1 - i : 2 * n - 1 - i;
        return i;
    };
    const std::vector<float> across = kernel(across_order), down = kernel(down_order);
    const size_t c = size_t(channels), row = size_t(w) * c, taps = across.size();
    std::vector<float> between(from.size()), out(from.size()), line((size_t(w) + 2 * size_t(reach)) * c);
    for (int32_t y = 0; y < h; ++y) {
        for (int32_t x = -reach; x < w + reach; ++x) std::copy_n(from.data() + size_t(y) * row + size_t(mirror(x, w)) * c, c, line.data() + size_t(x + reach) * c);
        float* const to = between.data() + size_t(y) * row;
        for (size_t k = 0; k < taps; ++k) {
            const float *const p = line.data() + k * c, v = across[k];
            for (size_t i = 0; i < row; ++i) to[i] += v * p[i];
        }
    }
    for (int32_t y = 0; y < h; ++y) {
        float* const to = out.data() + size_t(y) * row;
        for (int32_t k = -reach; k <= reach; ++k) {
            const float *const p = between.data() + size_t(mirror(y + k, h)) * row, v = down[size_t(k + reach)];
            for (size_t i = 0; i < row; ++i) to[i] += v * p[i];
        }
    }
    return out;
}

// kNoiseSide x kNoiseSide of each band.
inline const std::array<std::vector<float>, kGrainBands>& noise_bands() {
    static const std::array<std::vector<float>, kGrainBands> bands = [] {
        constexpr int32_t kAround = 24, kWide = kNoiseSide + 2 * kAround;
        std::vector<float> white(size_t(kWide) * kWide);
        for (int32_t y = 0; y < kWide; ++y)
            for (int32_t x = 0; x < kWide; ++x) {
                // Twelve even numbers together are as good as normal ones here, and are the same on every processor.
                uint64_t state = uint64_t((y + kNoiseSide - kAround) % kNoiseSide) * kNoiseSide + uint64_t((x + kNoiseSide - kAround) % kNoiseSide);
                state *= 12 * 0x9E3779B97F4A7C15ull;  // twelve of the sequence for each pixel: no two may share one
                int64_t sum = 0;
                for (int i = 0; i < 12; ++i) {
                    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
                    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull, z = (z ^ (z >> 27)) * 0x94D049BB133111EBull, z ^= z >> 31;
                    sum += int64_t(z >> 44);
                }
                white[size_t(y) * kWide + x] = static_cast<float>(double(sum) / (1 << 20) - 6);
            }
        std::array<std::vector<float>, kGrainBands> out;
        std::vector<float> fine = white;
        for (size_t b = 0; b < kGrainBands; ++b) {
            std::vector<float> broad = gauss_filtered(white, kWide, kWide, kGrainBlurs[b], 1, 0, 0);
            for (int32_t y = 0; y < kNoiseSide; ++y)
                for (int32_t x = 0; x < kNoiseSide; ++x) {
                    const size_t i = size_t(y + kAround) * kWide + size_t(x + kAround);
                    out[b].push_back(fine[i] - broad[i]);
                }
            fine = std::move(broad);
        }
        return out;
    }();
    return bands;
}

// It depends on the pixel's place in the result alone, so that any piece, tile or run has the same.
inline float grain_noise(size_t band, int32_t x, int32_t y) { return noise_bands()[band][size_t(y & (kNoiseSide - 1)) * kNoiseSide + size_t(x & (kNoiseSide - 1))]; }

}  // namespace srup
