// The colors that an adapter's file proposes for Touch-up's strokes: typical of its look, chosen by whoever made it. In the
// metadata, key "palette": {"version": 1, "colors": [[L*, a*, b*, "name"], ...]}, CIELAB (D65) in whole numbers.
#pragma once

#include <string>
#include <vector>

namespace srup {

struct PaletteColor {
    int l = 0, a = 0, b = 0;  // a* and b* are the color; L* only says how light it is shown in a list of colors
    std::string name;         // UTF-8
};

inline constexpr size_t kPaletteColors = 11;     // at most
inline constexpr size_t kPaletteNameLength = 24;  // characters, of up to 4 bytes

// Empty for a text that is none, is damaged or of a later version: an adapter runs without a palette too, so this is no error.
std::vector<PaletteColor> read_palette(const std::string& text);

}  // namespace srup
