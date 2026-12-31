// The parts of writing a result that every system shares: the metadata of a JPEG, and lossless WebP. See image_write.h.
#include "image_write.h"

#include <webp/encode.h>

#include <algorithm>
#include <cstring>

#include "api_internal.h"

namespace srup {

namespace {

// libwebp's lossless preset (0 fastest .. 9 smallest). Level 0 (method 0, quality 0): on upscaled photographs about
// 30 ms per megapixel against about 300 ms at level 6 (libwebp's default, what `cwebp -lossless` uses), for files
// about 5 to 7 % larger; the pixels are the same at every level.
constexpr int kWebpLosslessLevel = 0;

void put_be16(std::vector<uint8_t>& v, size_t x) {
    v.push_back(static_cast<uint8_t>(x >> 8));
    v.push_back(static_cast<uint8_t>(x));
}
void put_le32(std::vector<uint8_t>& v, size_t x) {
    for (int k = 0; k < 4; ++k) v.push_back(static_cast<uint8_t>(x >> (8 * k)));
}
void put_le24(std::vector<uint8_t>& v, size_t x) {
    for (int k = 0; k < 3; ++k) v.push_back(static_cast<uint8_t>(x >> (8 * k)));
}

// APP1 segments for the EXIF block and the XMP packet; a block that does not fit one segment is left out, but for the
// record's extension, which has several.
std::vector<uint8_t> jpeg_metadata_segments(const ResultMetadata& m) {
    std::vector<uint8_t> out;
    static const char kExif[6] = {'E', 'x', 'i', 'f', 0, 0};
    static const char kXmpNs[] = "http://ns.adobe.com/xap/1.0/";  // with its NUL: 29 bytes
    if (!m.exif.empty() && 2 + sizeof kExif + m.exif.size() <= 0xFFFF) {
        out.push_back(0xFF), out.push_back(0xE1);
        put_be16(out, 2 + sizeof kExif + m.exif.size());
        out.insert(out.end(), kExif, kExif + sizeof kExif);
        out.insert(out.end(), m.exif.begin(), m.exif.end());
    }
    if (!m.xmp.empty() && 2 + sizeof kXmpNs + m.xmp.size() <= 0xFFFF) {
        out.push_back(0xFF), out.push_back(0xE1);
        put_be16(out, 2 + sizeof kXmpNs + m.xmp.size());
        out.insert(out.end(), kXmpNs, kXmpNs + sizeof kXmpNs);
        out.insert(out.end(), m.xmp.begin(), m.xmp.end());
    }
    static const char kExtensionNs[] = "http://ns.adobe.com/xmp/extension/";  // with its NUL: 35 bytes
    constexpr size_t kPart = 65400;                                             // the XMP standard's advice
    if (!m.xmp_extension.empty() && m.xmp_extension_name.size() == 32)
        for (size_t at = 0; at < m.xmp_extension.size(); at += kPart) {  // name, length of all, place of this part, part
            const size_t n = std::min(kPart, m.xmp_extension.size() - at);
            out.push_back(0xFF), out.push_back(0xE1);
            put_be16(out, 2 + sizeof kExtensionNs + 40 + n);
            out.insert(out.end(), kExtensionNs, kExtensionNs + sizeof kExtensionNs);
            out.insert(out.end(), m.xmp_extension_name.begin(), m.xmp_extension_name.end());
            for (const size_t v : {m.xmp_extension.size(), at}) put_be16(out, v >> 16 & 0xFFFF), put_be16(out, v & 0xFFFF);
            out.insert(out.end(), m.xmp_extension.begin() + static_cast<ptrdiff_t>(at), m.xmp_extension.begin() + static_cast<ptrdiff_t>(at + n));
        }
    return out;
}

const char* webp_error_text(WebPEncodingError e) {
    switch (e) {
        case VP8_ENC_ERROR_OUT_OF_MEMORY: return "out of memory";
        case VP8_ENC_ERROR_BITSTREAM_OUT_OF_MEMORY: return "out of memory for the encoded data";
        case VP8_ENC_ERROR_NULL_PARAMETER: return "null parameter";
        case VP8_ENC_ERROR_INVALID_CONFIGURATION: return "invalid configuration";
        case VP8_ENC_ERROR_BAD_DIMENSION: return "image size not supported";
        case VP8_ENC_ERROR_PARTITION0_OVERFLOW: return "partition 0 overflow";
        case VP8_ENC_ERROR_PARTITION_OVERFLOW: return "partition overflow";
        case VP8_ENC_ERROR_BAD_WRITE: return "write error";
        case VP8_ENC_ERROR_FILE_TOO_BIG: return "file too big";
        case VP8_ENC_ERROR_USER_ABORT: return "aborted";
        default: return "unknown error";
    }
}

}  // namespace

// An encoder's file starts with SOI and a JFIF APP0; the metadata segments go right after the APP0.
std::vector<uint8_t> jpeg_with_metadata(const uint8_t* p, size_t size, const ResultMetadata* meta) {
    if (size < 4 || p[0] != 0xFF || p[1] != 0xD8) throw ApiError(SRUP_E_INTERNAL, "JPEG: encoder output has no SOI");
    const std::vector<uint8_t> segs = meta ? jpeg_metadata_segments(*meta) : std::vector<uint8_t>{};
    size_t at = 2;  // after SOI, or after the JFIF APP0 when there is one
    if (p[2] == 0xFF && p[3] == 0xE0 && size >= 6) at = std::min(size, 4 + ((size_t(p[4]) << 8) | p[5]));
    std::vector<uint8_t> out;
    out.reserve(size + segs.size());
    out.insert(out.end(), p, p + at);
    out.insert(out.end(), segs.begin(), segs.end());
    out.insert(out.end(), p + at, p + size);
    return out;
}

// libwebp's lossless encoder with exact pixels; with metadata, the extended format (VP8X, then the VP8L image, EXIF
// and XMP chunks, the order of the WebP container specification).
std::vector<uint8_t> encode_webp_lossless(const EncodePixels& px, const ResultMetadata* meta) {
    if (px.width > kWebpMaxDimension || px.height > kWebpMaxDimension)
        throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "WebP holds at most 16383 x 16383 pixels");
    if (px.stride > 0x7fffffffu) throw ApiError(SRUP_E_INVALID_ARGUMENT, "stride too large for WebP");
    WebPConfig config;
    if (!WebPConfigInit(&config) || !WebPConfigLosslessPreset(&config, kWebpLosslessLevel))
        throw ApiError(SRUP_E_INTERNAL, "WebP: libwebp version mismatch");
    config.exact = 1;  // keep RGB exactly (matters only under transparent alpha, which this image has none of)
    config.thread_level = 1;
    if (!WebPValidateConfig(&config)) throw ApiError(SRUP_E_INTERNAL, "WebP: invalid configuration");
    WebPPicture pic;
    if (!WebPPictureInit(&pic)) throw ApiError(SRUP_E_INTERNAL, "WebP: libwebp version mismatch");
    pic.use_argb = 1;
    pic.width = px.width;
    pic.height = px.height;
    WebPMemoryWriter writer;
    WebPMemoryWriterInit(&writer);
    struct Cleanup {
        WebPPicture* pic;
        WebPMemoryWriter* w;
        ~Cleanup() {
            WebPPictureFree(pic);
            WebPMemoryWriterClear(w);
        }
    } cleanup{&pic, &writer};
    const int stride = static_cast<int>(px.stride);
    int imported = 0;
    if (px.format == SRUP_FORMAT_GRAY8) {
        // WebP has no grey mode: R = G = B, written straight into the encoder's ARGB picture
        imported = WebPPictureAlloc(&pic);
        for (int y = 0; imported && y < px.height; ++y) {
            const uint8_t* s = px.data + static_cast<size_t>(y) * px.stride;
            uint32_t* d = pic.argb + static_cast<size_t>(y) * pic.argb_stride;
            for (int x = 0; x < px.width; ++x) d[x] = 0xFF000000u | (uint32_t(s[x]) * 0x010101u);
        }
    } else {
        imported = px.format == SRUP_FORMAT_BGRA8 ? WebPPictureImportBGRX(&pic, px.data, stride)
                                                  : WebPPictureImportRGB(&pic, px.data, stride);
    }
    if (!imported) throw ApiError(SRUP_E_HOST_OUT_OF_MEMORY, "WebP: out of memory for the picture");
    pic.writer = WebPMemoryWrite;
    pic.custom_ptr = &writer;
    if (!WebPEncode(&config, &pic)) {
        const WebPEncodingError e = pic.error_code;
        const srup_status s = (e == VP8_ENC_ERROR_OUT_OF_MEMORY || e == VP8_ENC_ERROR_BITSTREAM_OUT_OF_MEMORY)
                                  ? SRUP_E_HOST_OUT_OF_MEMORY
                              : e == VP8_ENC_ERROR_BAD_DIMENSION ? SRUP_E_UNSUPPORTED_SETTING
                                                                 : SRUP_E_INTERNAL;
        throw ApiError(s, std::string("WebP: ") + webp_error_text(e));
    }
    const uint8_t* p = writer.mem;
    const size_t size = writer.size;
    if (size < 20 || std::memcmp(p, "RIFF", 4) || std::memcmp(p + 8, "WEBPVP8L", 8))
        throw ApiError(SRUP_E_INTERNAL, "WebP: encoder output is not a lossless WebP file");
    const bool exif = meta && !meta->exif.empty(), xmp = meta && !meta->xmp.empty();
    if (!exif && !xmp) return std::vector<uint8_t>(p, p + size);
    std::vector<uint8_t> out;
    out.reserve(size + 64 + (exif ? meta->exif.size() : 0) + (xmp ? meta->xmp.size() : 0));
    out.insert(out.end(), {'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'E', 'B', 'P', 'V', 'P', '8', 'X'});
    put_le32(out, 10);
    out.push_back(static_cast<uint8_t>((exif ? 0x08 : 0) | (xmp ? 0x04 : 0)));
    out.insert(out.end(), {0, 0, 0});
    put_le24(out, static_cast<size_t>(px.width) - 1);
    put_le24(out, static_cast<size_t>(px.height) - 1);
    out.insert(out.end(), p + 12, p + size);  // the VP8L chunk as the encoder wrote it
    auto chunk = [&out](const char* fourcc, const uint8_t* d, size_t n) {
        out.insert(out.end(), fourcc, fourcc + 4);
        put_le32(out, n);
        out.insert(out.end(), d, d + n);
        if (n & 1) out.push_back(0);
    };
    if (exif) chunk("EXIF", meta->exif.data(), meta->exif.size());
    if (xmp) chunk("XMP ", reinterpret_cast<const uint8_t*>(meta->xmp.data()), meta->xmp.size());
    if (out.size() - 8 > 0xFFFFFFF0u) throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "WebP: file over 4 GiB");
    const size_t riff = out.size() - 8;
    for (int k = 0; k < 4; ++k) out[4 + k] = static_cast<uint8_t>(riff >> (8 * k));
    return out;
}

}  // namespace srup
