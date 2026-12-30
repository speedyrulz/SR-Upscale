// CIELAB (D65, the sRGB curve) on the CPU, with the constants scikit-image, DDColor and the adapters' training use.
// The lightness is carried as fy = f(Y) (L* = 116 fy - 16), the value both directions of the conversion start from.
#pragma once

#include <algorithm>
#include <cmath>

namespace srup {

struct LabCpu {
    float minv[9];
    LabCpu() {
        const double a[9] = {0.412453, 0.357580, 0.180423, 0.212671, 0.715160, 0.072169, 0.019334, 0.119193, 0.950227};
        const double det = a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) +
                           a[2] * (a[3] * a[7] - a[4] * a[6]);
        const double c[9] = {a[4] * a[8] - a[5] * a[7], a[2] * a[7] - a[1] * a[8], a[1] * a[5] - a[2] * a[4],
                             a[5] * a[6] - a[3] * a[8], a[0] * a[8] - a[2] * a[6], a[2] * a[3] - a[0] * a[5],
                             a[3] * a[7] - a[4] * a[6], a[1] * a[6] - a[0] * a[7], a[0] * a[4] - a[1] * a[3]};
        for (int i = 0; i < 9; ++i) minv[i] = static_cast<float>(c[i] / det);
    }
};
inline const LabCpu kLab;

inline float srgb_lin(float c) { return c > 0.04045f ? std::pow((c + 0.055f) / 1.055f, 2.4f) : c / 12.92f; }
inline float lin_srgb(float l) {
    return l > 0.0031308f ? 1.055f * std::pow(std::max(l, 1e-12f), 1.0f / 2.4f) - 0.055f : 12.92f * l;
}
inline float lab_finv(float f) { return f > 0.206893f ? f * f * f : (f - 16.0f / 116.0f) / 7.787f; }
inline float lab_f(float v) { return v > 0.008856f ? std::cbrt(std::max(v, 1e-12f)) : 7.787f * v + 16.0f / 116.0f; }

// sRGB 0..1 -> fy and the chroma a*, b*
inline void lab_from_srgb(float r, float g, float b, float& fy, float& ca, float& cb) {
    const float R = srgb_lin(r), G = srgb_lin(g), B = srgb_lin(b);
    const float fx = lab_f((0.412453f * R + 0.357580f * G + 0.180423f * B) / 0.95047f);
    fy = lab_f(0.212671f * R + 0.715160f * G + 0.072169f * B);
    const float fz = lab_f((0.019334f * R + 0.119193f * G + 0.950227f * B) / 1.08883f);
    ca = 500.0f * (fx - fy);
    cb = 200.0f * (fy - fz);
}

// fy with the chroma a*, b* -> sRGB, below 0 and above 1 where the color lies outside
inline void srgb_from_lab_open(float fy, float ca, float cb, float rgb[3]) {
    const float X = lab_finv(fy + ca / 500.0f) * 0.95047f;
    const float Y = lab_finv(fy);
    const float Z = lab_finv(fy - cb / 200.0f) * 1.08883f;
    for (int c = 0; c < 3; ++c) rgb[c] = lin_srgb(kLab.minv[3 * c] * X + kLab.minv[3 * c + 1] * Y + kLab.minv[3 * c + 2] * Z);
}

// fy with the chroma a*, b* -> sRGB clamped to 0..1
inline void srgb_from_lab(float fy, float ca, float cb, float rgb[3]) {
    srgb_from_lab_open(fy, ca, cb, rgb);
    for (int c = 0; c < 3; ++c) rgb[c] = std::min(std::max(rgb[c], 0.0f), 1.0f);
}

}  // namespace srup
