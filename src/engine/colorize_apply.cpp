#include "colorize_apply.h"

#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>

#include "adapter_fields.h"
#include "cielab.h"
#include "parallel.h"

namespace srup {

namespace {

// PyTorch's source index for bilinear resizing without corner alignment
inline void src_index(int dst, float scale, int in, int& i0, int& i1, float& lam) {
    float s = scale * (static_cast<float>(dst) + 0.5f) - 0.5f;
    if (s < 0) s = 0;
    i0 = static_cast<int>(s);
    i1 = i0 < in - 1 ? i0 + 1 : i0;
    lam = s - static_cast<float>(i0);
}

}  // namespace

void colorize_apply(const float* ab, int aw, int ah, float strength, float* rgb, int width, int height, int x0, int y0,
                    int full_width, int full_height, const RestoreCurve* curve) {
    if (width <= 0 || height <= 0) return;
    const float sx = static_cast<float>(aw) / static_cast<float>(full_width);
    const float sy = static_cast<float>(ah) / static_cast<float>(full_height);
    const float* A = ab;
    const float* B = ab + static_cast<size_t>(aw) * ah;
    std::vector<int> xi0(width), xi1(width);
    std::vector<float> xl(width);
    for (int x = 0; x < width; ++x) src_index(x0 + x, sx, aw, xi0[x], xi1[x], xl[x]);
    const unsigned hc = std::thread::hardware_concurrency();
    const int nt = static_cast<int>(std::min(hc == 0 ? 4u : hc, 32u));
    parallel_strided(height, nt, [&](int y) {
        int r0, r1;
        float ly;
        src_index(y0 + y, sy, ah, r0, r1, ly);
        float* p = rgb + static_cast<size_t>(y) * width * 3;
        for (int x = 0; x < width; ++x, p += 3) {
            const float r = std::min(std::max(p[0], 0.0f), 1.0f), g = std::min(std::max(p[1], 0.0f), 1.0f),
                        b = std::min(std::max(p[2], 0.0f), 1.0f);
            const float Y = 0.212671f * srgb_lin(r) + 0.715160f * srgb_lin(g) + 0.072169f * srgb_lin(b);
            float fy = Y > 0.008856f ? std::cbrt(std::max(Y, 1e-12f)) : 7.787f * Y + 16.0f / 116.0f;
            if (curve) fy = curve_fy(*curve, fy);
            const float lx = xl[x];
            const size_t i00 = static_cast<size_t>(r0) * aw + xi0[x], i01 = static_cast<size_t>(r0) * aw + xi1[x];
            const size_t i10 = static_cast<size_t>(r1) * aw + xi0[x], i11 = static_cast<size_t>(r1) * aw + xi1[x];
            const float a = (1 - ly) * ((1 - lx) * A[i00] + lx * A[i01]) + ly * ((1 - lx) * A[i10] + lx * A[i11]);
            const float bb = (1 - ly) * ((1 - lx) * B[i00] + lx * B[i01]) + ly * ((1 - lx) * B[i10] + lx * B[i11]);
            // L = 116 fy - 16, so the Lab -> XYZ step starts from fy itself
            const float X = lab_finv(fy + strength * a / 500.0f) * 0.95047f;
            const float Yv = lab_finv(fy);
            const float Z = lab_finv(fy - strength * bb / 200.0f) * 1.08883f;
            for (int c = 0; c < 3; ++c) {
                const float lin = kLab.minv[3 * c] * X + kLab.minv[3 * c + 1] * Yv + kLab.minv[3 * c + 2] * Z;
                p[c] = std::min(std::max(lin_srgb(lin), 0.0f), 1.0f);
            }
        }
    });
}

}  // namespace srup
