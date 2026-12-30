// The JPEG decoder of the parts of a result (wire_parts.h, which also declares the encoder). Portable C++.
#pragma once

#include <cstddef>
#include <cstdint>

namespace srup::wire {

// decode_part for Codec::Jpeg.
bool decode_jpeg(const uint8_t* data, size_t bytes, int w, int h, uint8_t* rgb, size_t stride);

}  // namespace srup::wire
