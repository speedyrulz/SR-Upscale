// Black-and-white sources and greyscale results (Settings > Output, "Save black-and-white sources as greyscale").
// Plain C++ with no WinRT dependency, so it can be tested on its own.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace srup_app
{
    // A source is black-and-white when the colour left after taking out its tint is small. The picture is reduced by
    // whole-number box averaging (k = max(1, floor(min(W, H) / kBwReduceTo)), partial blocks at the right and bottom
    // edges left out); per pixel Y = 0.299 R + 0.587 G + 0.114 B, Cb = 0.564 (B - Y), Cr = 0.713 (R - Y); the pixels
    // are put in 32 brightness bands (band = min(31, floor(Y / 8))) and each band's mean Cb and Cr is its tint; the
    // measure is the mean, over the pixels, of the length of (Cb, Cr) minus its band's tint. A neutral grey picture
    // and a toned print (sepia, cyanotype: the tint follows the brightness) measure near 0; a colour photograph has
    // colours that differ at the same brightness and measures several units.
    //
    // A toned print whose tone is uneven (patchy toning, stains, faded edges) has more or less of its tone at the same
    // brightness, and the band measure counts that as colour: a strong sepia measured up to 4.9. So a second measure
    // looks at the colour's direction instead: the picture's mean tint is the tone's direction; per pixel, the length
    // of its colour across that direction plus kBwFarSideWeight times how far it lies on the far side of grey (a toned
    // print has more or less of one tone, never the opposite hue; a colour photograph has colours both ways). The
    // residue is the smaller of the two. On PastVu scans (2026-12-20, 248 toned and 5,752 neutral black-and-white, 4,395
    // colour): toned prints at 2.0 or less 86% -> 95%, at 2.6 or more 7.3% -> 2.4%; neutral ones unchanged; colour
    // photographs at 2.0 or less 0.2% -> 0.8%, mostly faded prints, but also a vivid photograph of mostly one hue (blue
    // sea and sky with a small red lighthouse: 3.14 -> 1.48). Black-and-white at or below kBwResidueMax.
    inline constexpr double kBwResidueMax = 2.0;
    // Whether there is nothing left of a photo's colours that could tell a model anything (a signal, Adapters.h, which
    // is then shown the photo in grey): black-and-white by the residue, and by the first measure alone nearly so. On 250
    // old photos (2026-12-25) black-and-white and toned prints were at 2.3 or less there, and faded colour prints that
    // the second measure takes for toned ones at 3.3 or more. A print toned so unevenly that it is above is shown as it is.
    inline constexpr double kBwBandMax = 2.75;
    // Nothing that anybody could see as color, anywhere: the largest colour of a reduced pixel. Of 1200 black-and-white scans (2026-12-27) 76 % have none
    // at all and 85 % at most this, the noise of a JPEG file; of 1200 color photos none is below 8.
    inline constexpr double kBwNeutralMax = 3.0;
    inline constexpr int32_t kBwReduceTo = 384;
    inline constexpr double kBwFarSideWeight = 4.0;

    struct BwMeasure
    {
        double residue = 0.0;       // min(bandResidue, toneResidue)
        double bandResidue = 0.0;   // colour left after each brightness band's tint
        double toneResidue = 0.0;   // colour across the mean tint plus kBwFarSideWeight x colour on its far side
        bool blackAndWhite = false; // residue <= kBwResidueMax
        bool colourless = false;    // and bandResidue <= kBwBandMax
        bool neutral = false;       // no color at all, not even a tone (kBwNeutralMax)
    };

    // Interleaved 8-bit RGB (stride in bytes). An empty image is not black-and-white. `leftOut`: width x height values, not 0 for a pixel that
    // is not to be looked at; a block with one of those does not count.
    BwMeasure MeasureBlackAndWhite(uint8_t const* rgb, int32_t width, int32_t height, size_t stride, uint8_t const* leftOut = nullptr);

    // The decision alone: decoded RGB in, yes or no out.
    inline bool IsBlackAndWhite(uint8_t const* rgb, int32_t width, int32_t height, size_t stride)
    {
        return MeasureBlackAndWhite(rgb, width, height, stride).blackAndWhite;
    }

    // One channel from interleaved RGB with the Rec. 601 luma weights: Y = (299 R + 587 G + 114 B + 500) / 1000,
    // rounded to nearest. `out` gets width * height bytes, rows packed. A toned source loses its tone on purpose.
    void LumaFromRgb(uint8_t const* rgb, int32_t width, int32_t height, size_t stride, std::vector<uint8_t>& out);
}
