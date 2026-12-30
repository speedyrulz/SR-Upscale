#include "wire_parts.h"

#include <algorithm>
#include <cstring>

#include <webp/decode.h>
#include <webp/encode.h>

#include "hash.h"
#include "wire_jpeg.h"

namespace srup::wire {

PartRect PartGrid::rect(int index) const {
    PartRect r;
    r.x = index % columns() * kPartSide;
    r.y = index / columns() * kPartSide;
    r.w = std::min(kPartSide, width - r.x);
    r.h = std::min(kPartSide, height - r.y);
    return r;
}

namespace {

// v * 255 clamped as the engine's to_u8 does (job.cpp), and not a number as 0.
inline float scaled(float v) {
    const float f = std::min(std::max(v * 255.0f, 0.0f), 255.0f);
    return f >= 0.0f ? f : 0.0f;
}

}  // namespace

void to_fixed(const float* values, size_t samples, int low_bits, uint8_t* hi, uint8_t* lo) {
    if (low_bits == 0) {
        for (size_t i = 0; i < samples; ++i) hi[i] = static_cast<uint8_t>(static_cast<int>(scaled(values[i])));
        return;
    }
    // f - floor(f) and its product with a power of two are exact, and below that power
    const float steps = static_cast<float>(1 << low_bits);
    const auto low = [&](size_t i) {
        const float f = scaled(values[i]);
        const int h = static_cast<int>(f);
        hi[i] = static_cast<uint8_t>(h);
        return static_cast<uint8_t>(static_cast<int>((f - static_cast<float>(h)) * steps));
    };
    if (low_bits == 8) {
        for (size_t i = 0; i < samples; ++i) lo[i] = low(i);
        return;
    }
    size_t i = 0;
    for (; i + 1 < samples; i += 2) {
        const uint8_t a = low(i), b = low(i + 1);
        lo[i / 2] = static_cast<uint8_t>(a | b << 4);
    }
    if (i < samples) lo[i / 2] = low(i);
}

void from_fixed(const uint8_t* hi, const uint8_t* lo, size_t samples, int low_bits, float* values) {
    for (size_t i = 0; i < samples; ++i) {
        float v = static_cast<float>(hi[i]);
        if (low_bits == 8) v += (static_cast<float>(lo[i]) + 0.5f) / 256.0f;
        if (low_bits == 4) v += (static_cast<float>(lo[i / 2] >> (i % 2 * 4) & 15) + 0.5f) / 16.0f;
        values[i] = v / 255.0f;
    }
}

std::optional<Codec> codec_from_name(std::string_view name) {
    if (name == "raw") return Codec::Raw;
    if (name == "webp") return Codec::Webp;
    if (name == "jpeg") return Codec::Jpeg;
    return std::nullopt;
}

const char* codec_name(Codec c) { return c == Codec::Raw ? "raw" : c == Codec::Webp ? "webp" : "jpeg"; }

std::optional<std::vector<uint8_t>> encode_webp(const uint8_t* rgb, int w, int h) {
    WebPConfig config;
    WebPPicture pic;
    if (!WebPConfigInit(&config) || !WebPConfigLosslessPreset(&config, 0) || !WebPPictureInit(&pic))
        return std::nullopt;
    WebPMemoryWriter writer;
    WebPMemoryWriterInit(&writer);
    pic.use_argb = 1;
    pic.width = w, pic.height = h;
    pic.writer = WebPMemoryWrite;
    pic.custom_ptr = &writer;
    std::optional<std::vector<uint8_t>> out;
    if (WebPPictureImportRGB(&pic, rgb, 3 * w) && WebPEncode(&config, &pic))
        out.emplace(writer.mem, writer.mem + writer.size);
    WebPPictureFree(&pic);
    WebPMemoryWriterClear(&writer);
    return out;
}

bool decode_part(Codec codec, const uint8_t* data, size_t bytes, int w, int h, uint8_t* rgb, size_t stride) {
    const size_t row = static_cast<size_t>(3) * static_cast<size_t>(w);
    if (codec == Codec::Raw) {
        if (bytes != row * static_cast<size_t>(h)) return false;
        for (int y = 0; y < h; ++y)
            std::memcpy(rgb + static_cast<size_t>(y) * stride, data + static_cast<size_t>(y) * row, row);
        return true;
    }
    if (codec == Codec::Jpeg) return decode_jpeg(data, bytes, w, h, rgb, stride);
    WebPBitstreamFeatures f;
    if (WebPGetFeatures(data, bytes, &f) != VP8_STATUS_OK) return false;
    if (f.width != w || f.height != h || f.has_animation || f.format != 2) return false;  // 2: lossless
    if (stride > static_cast<size_t>(INT32_MAX)) return false;
    return WebPDecodeRGBInto(data, bytes, rgb, stride * static_cast<size_t>(h - 1) + row, static_cast<int>(stride)) !=
           nullptr;
}

std::string sha256_hex(const void* data, size_t bytes) {
    Sha256 h;
    h.update(data, bytes);
    return h.hex();
}

bool is_sha256_hex(std::string_view s) {
    return s.size() == 64 && s.find_first_not_of("0123456789abcdef") == std::string_view::npos;
}

}  // namespace srup::wire
