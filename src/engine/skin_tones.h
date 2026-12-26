// Skin tones: where a finished picture has skin that is too strong in colour, that skin alone is made calmer. A small
// network (skin_finder.h) finds the skin once per picture, in a copy of kSkinSide pixels on the long side; its colour is
// measured on such a copy as well; the correction is plain arithmetic per pixel at any size. CIELAB a* and b* are scaled
// down, L* never changes, and pixels away from skin stay as they are, bit for bit.
//
// The numbers (how the natural chroma of skin goes with lightness, where it is too much) are measured on photographs.
// No CUDA headers: the CPU unit tests include this.
#pragma once

#include <cstdint>
#include <vector>

namespace srup {

constexpr int kSkinSide = 1024;    // the long side of the copy the finder and the measurement see
constexpr int kSkinLeast = 250;    // skin pixels in it, at least: fewer are no skin
constexpr float kSkinFace = 0.6f;  // what Auto asks for: the surest face pixel, and the agreement of the two window sizes
constexpr float kSkinAgree = 0.6f;

enum class SkinLevel { Off = 0, Auto = 1, Low = 2, Medium = 3, High = 4 };
enum class SkinState { NoSkin = 0, NoFace = 1, NotNeeded = 2, Corrected = 3 };

// What the finder says of a picture: w x h bytes each (0..255).
struct SkinMap {
    int w = 0, h = 0;
    std::vector<uint8_t> skin;   // how sure it is of skin, the mean over the window sizes
    std::vector<uint8_t> reach;  // the correction's share per pixel: from unsure to sure, a little wider, soft at its edge
    float surest_face = 0.0f;    // the highest value of face skin
    float agreement = 0.0f;      // of the window sizes over the skin (1: the same)
};

// A picture's correction, from its colours and its map.
struct SkinCorrection {
    SkinLevel level = SkinLevel::Off;
    SkinState state = SkinState::NoSkin;
    int pixels = 0;  // of skin, measured
    float lightness = 0.0f, hue = 0.0f, chroma = 0.0f;  // their medians
    float factor = 1.0f;  // Auto: what the chroma is multiplied with (before its own ceiling)
};

// The size of the copy for a picture of w x h.
void skin_copy_size(int w, int h, int* mw, int* mh);
// The copy: area average when smaller, bicubic when larger; clamped to 0..1. rgb: interleaved float32.
std::vector<float> skin_copy(const float* rgb, int w, int h, int mw, int mh);

// The window positions along one side of n pixels: evenly spread, at most 60 % of the window apart.
std::vector<int> skin_windows(int n, int side);

// The map from the two window sizes' own maps (skin and face, w * h values 0..1 each).
SkinMap skin_make_map(int w, int h, const float* const skin[2], const float* const face[2]);

// rgb: the picture (any size) as it is before the correction.
SkinCorrection skin_measure(const SkinMap& map, const float* rgb, int w, int h, SkinLevel level);

// Applies c to a rectangle of w x h pixels at (x, y) of a picture of full_w x full_h, in place. Nothing unless c.state is
// Corrected.
void skin_apply(const SkinMap& map, const SkinCorrection& c, float* rgb, int w, int h, int x, int y, int full_w, int full_h);

}  // namespace srup
