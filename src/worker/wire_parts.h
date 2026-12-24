// How pictures and results travel: the grid of parts, the result's fixed point, and the two codecs. Portable C++.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace srup::wire {

constexpr int kPartSide = 2048;

struct PartRect {
    int x = 0, y = 0, w = 0, h = 0;
    size_t pixels() const { return static_cast<size_t>(w) * static_cast<size_t>(h); }
};

// The parts of a picture of width x height pixels (both at least 1).
struct PartGrid {
    int width = 0, height = 0;
    int columns() const { return (width - 1) / kPartSide + 1; }
    int rows() const { return (height - 1) / kPartSide + 1; }
    int count() const { return columns() * rows(); }
    PartRect rect(int index) const;  // index in [0, count())
};

/* ---- the result's fixed point ---- */

constexpr bool valid_low_bits(int64_t l) { return l == 0 || l == 4 || l == 8; }
// Bytes of the low parts of `samples` values (three to a pixel).
constexpr size_t low_bytes(size_t samples, int low_bits) {
    return low_bits == 8 ? samples : low_bits == 4 ? samples / 2 + samples % 2 : 0;
}
// values -> hi (samples bytes) and lo (low_bytes). hi is what the engine's 8-bit formats hold.
void to_fixed(const float* values, size_t samples, int low_bits, uint8_t* hi, uint8_t* lo);
// The reader's side: the values in [0, 1].
void from_fixed(const uint8_t* hi, const uint8_t* lo, size_t samples, int low_bits, float* values);

/* ---- codecs ---- */

enum class Codec { Raw, Webp };
std::optional<Codec> codec_from_name(std::string_view name);
const char* codec_name(Codec c);

// Interleaved RGB without padding, as lossless WebP (libwebp's fastest setting). Nothing if that fails.
std::optional<std::vector<uint8_t>> encode_webp(const uint8_t* rgb, int w, int h);
// One part's data into its place in a picture. False, with the place possibly half written, when the data is not
// exactly a part of w x h pixels: another length (raw), or not a still, lossless WebP of that size.
bool decode_part(Codec codec, const uint8_t* data, size_t bytes, int w, int h, uint8_t* rgb, size_t stride);

std::string sha256_hex(const void* data, size_t bytes);
bool is_sha256_hex(std::string_view s);

}  // namespace srup::wire
