// A finished picture in the form it is sent in: blended, in fixed point, in parts, compressed and hashed.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "backend.h"

namespace srup {

struct ResultPart {
    wire::Codec codec = wire::Codec::Raw;
    size_t hi_bytes = 0;
    std::string sha256;
    std::vector<uint8_t> data;  // hi, then lo
};

struct Result {
    int width = 0, height = 0, low_bits = 0;
    double seconds = 0;
    wire::Json binding;
    std::vector<ResultPart> parts;
    uint64_t bytes = 0;  // of all parts
};

// Several parts at once, one on each processor core. on_part: called after each, from any of their threads. Throws
// std::bad_alloc.
Status encode_result(Rendered& r, const PictureSettings& s, Cancel& cancel, const std::function<void()>& on_part,
                     Result* out);

}  // namespace srup
