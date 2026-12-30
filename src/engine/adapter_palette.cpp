#include "adapter_palette.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "json.h"

namespace srup {
namespace {

int whole(const Json& v, int low, int high) {
    const double n = v.number();
    if (!(n >= low && n <= high) || n != std::floor(n)) throw std::runtime_error("not a whole number of its range");
    return static_cast<int>(n);
}

// 1 to 24 characters that can be shown, not blanks alone; and really UTF-8: it goes to the user's screen.
bool good_name(const std::string& s) {
    size_t count = 0;
    bool seen = false;
    for (size_t i = 0; i < s.size(); ++count) {
        const auto byte = [&](size_t at) { return at < s.size() ? static_cast<uint8_t>(s[at]) : uint8_t{0}; };
        const uint8_t first = byte(i);
        const int more = first < 0x80 ? 0 : first >= 0xC2 && first < 0xE0 ? 1 : first >= 0xE0 && first < 0xF0 ? 2 : first >= 0xF0 && first < 0xF5 ? 3 : -1;
        if (more < 0) return false;
        uint32_t c = more ? first & (0x3F >> more) : first;
        for (int k = 1; k <= more; ++k) {
            if ((byte(i + k) & 0xC0) != 0x80) return false;
            c = c << 6 | (byte(i + k) & 0x3F);
        }
        if ((more == 2 && c < 0x800) || (more == 3 && c < 0x10000) || c > 0x10FFFF || (c >= 0xD800 && c < 0xE000)) return false;
        if (c < 0x20 || (c >= 0x7F && c < 0xA0)) return false;
        seen = seen || (c != ' ' && c != 0xA0);
        i += 1 + more;
    }
    return seen && count <= kPaletteNameLength;
}

}  // namespace

std::vector<PaletteColor> read_palette(const std::string& text) {
    if (text.empty()) return {};
    try {
        const Json j = Json::parse(text);
        if (j["version"].number() != 1) return {};
        const std::vector<Json>& colors = j["colors"].array();
        if (colors.empty() || colors.size() > kPaletteColors) return {};
        std::vector<PaletteColor> out;
        for (const Json& c : colors) {
            if (c.array().size() != 4 || !good_name(c.array()[3].str())) return {};
            out.push_back({whole(c.array()[0], 0, 100), whole(c.array()[1], -128, 127), whole(c.array()[2], -128, 127), c.array()[3].str()});
        }
        return out;
    } catch (const std::runtime_error&) {
        return {};
    }
}

}  // namespace srup
