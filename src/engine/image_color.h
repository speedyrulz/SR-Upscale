// What every system's picture decoder shares (image_io.cpp for Windows, image_io_linux.cpp): from the pixels of a file to upright sRGB, by the
// file's own colour profile. A decoder gives the pixels as they are in the file, and the system's colour engine applies the profiles with tables.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "image_io.h"

namespace srup {

// The first picture of a file, as decoded.
struct RawImage {
    int width = 0, height = 0;
    std::vector<uint8_t> px;   // R, G, B, also of a gray picture; or C, M, Y, K (0 = no ink)
    std::vector<uint8_t> icc;  // the embedded colour profile, empty without one
    int orientation = 1;       // of EXIF, 1..8
    bool gray = false;         // the file's pixels have one colour channel
    bool cmyk = false;
    bool deep = false;  // more than 8 bits for a channel
};

// Pixels through any profile to sRGB, relative colorimetric, with the system's colour engine: `px` holds R, G, B or C, M, Y, K (0 = no ink), `out`
// gets R, G, B. False if the engine refuses the profile. The second one: 16 bits, in place.
bool tables_to_srgb(const std::vector<uint8_t>& icc, const uint8_t* px, bool cmyk, int w, int h, std::vector<uint8_t>& out);
bool tables_to_srgb(const std::vector<uint8_t>& icc, RgbImage16& img);
extern const char* const kColorEngine;       // its name, for the notes: "the Windows colour system"
extern const char* const kColorEngineCmyk;   // what else a note about a CMYK picture says of it, or ""

RgbImage raw_to_srgb(RawImage&& raw, const std::string& name);
// The way that raw_to_srgb went for the same file. Throws when the profile cannot be applied.
void raw_to_srgb16(RgbImage16& img, const std::vector<uint8_t>& icc, int orientation, const std::string& name, ColorWay way);

}  // namespace srup
