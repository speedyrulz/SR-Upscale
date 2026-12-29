#include "image_write.h"

#include <windows.h>
#include <objidl.h>
#include <wincodec.h>
#include <wrl/client.h>

#include <webp/encode.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>

#include "api_internal.h"
#include "image_io.h"

using Microsoft::WRL::ComPtr;

namespace srup {

namespace {

// libwebp's lossless preset (0 fastest .. 9 smallest). Level 0 (method 0, quality 0): on upscaled photographs about
// 30 ms per megapixel against about 300 ms at level 6 (libwebp's default, what `cwebp -lossless` uses), for files
// about 5 to 7 % larger; the pixels are the same at every level.
constexpr int kWebpLosslessLevel = 0;

void hr_ok(HRESULT hr, const char* what) {
    if (FAILED(hr)) {
        char buf[96];
        std::snprintf(buf, sizeof buf, "JPEG: %s (HRESULT 0x%08lX)", what, static_cast<unsigned long>(hr));
        throw ApiError(hr == E_OUTOFMEMORY ? SRUP_E_HOST_OUT_OF_MEMORY : SRUP_E_IO, buf);
    }
}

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

// One row of the caller's pixels as B, G, R (WIC's 24-bit BGR), or as they are for GRAY8 (WIC's 8-bit grey).
void row_to_bgr(const EncodePixels& px, int y, uint8_t* d) {
    const uint8_t* s = px.data + static_cast<size_t>(y) * px.stride;
    if (px.format == SRUP_FORMAT_GRAY8) {
        std::memcpy(d, s, static_cast<size_t>(px.width));
    } else if (px.format == SRUP_FORMAT_BGRA8) {
        for (int x = 0; x < px.width; ++x) d[3 * x] = s[4 * x], d[3 * x + 1] = s[4 * x + 1], d[3 * x + 2] = s[4 * x + 2];
    } else {
        for (int x = 0; x < px.width; ++x) d[3 * x] = s[3 * x + 2], d[3 * x + 1] = s[3 * x + 1], d[3 * x + 2] = s[3 * x];
    }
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

std::wstring temp_name_beside(const std::filesystem::path& target) {
    std::random_device rd;
    wchar_t buf[40];
    std::swprintf(buf, 40, L".%08x%08x.srup-tmp", rd(), rd());
    return (target.parent_path() / buf).wstring();  // not the target's name with an ending: that can pass 255 characters
}

std::string why_failed(unsigned long win32_error) {
    if (win32_error == ERROR_DISK_FULL || win32_error == ERROR_HANDLE_DISK_FULL) return ": the disk is full";
    wchar_t buf[256];
    DWORD n = FormatMessageW(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, win32_error, 0, buf, 256, nullptr);
    while (n > 0 && (buf[n - 1] == L'\r' || buf[n - 1] == L'\n' || buf[n - 1] == L' ' || buf[n - 1] == L'.')) --n;
    return n ? ": " + utf8_from_wide(std::wstring(buf, n)) : ": Windows error " + std::to_string(win32_error);
}

void check_target_free(const std::filesystem::path& target, bool overwrite) {
    if (!overwrite && GetFileAttributesW(target.c_str()) != INVALID_FILE_ATTRIBUTES)
        throw ApiError(SRUP_E_EXISTS, utf8_from_wide(target.filename().wstring()) + " exists");
}

void write_file_via_temp(const std::filesystem::path& target, bool overwrite, const std::vector<uint8_t>& bytes) {
    check_target_free(target, overwrite);
    const std::wstring tmp = temp_name_beside(target);
    HANDLE h = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD e = GetLastError();
        throw ApiError(e == ERROR_PATH_NOT_FOUND ? SRUP_E_NOT_FOUND : SRUP_E_IO,
                       "cannot create a file in the folder of " + utf8_from_wide(target.wstring()) + why_failed(e));
    }
    bool ok = true;
    for (size_t done = 0; ok && done < bytes.size();) {
        const DWORD n = static_cast<DWORD>(std::min<size_t>(bytes.size() - done, 1u << 30));
        DWORD w = 0;
        ok = WriteFile(h, bytes.data() + done, n, &w, nullptr) != 0;
        if (ok && w != n) ok = false, SetLastError(ERROR_DISK_FULL);
        done += n;
    }
    ok = ok && FlushFileBuffers(h);
    const DWORD err = GetLastError();
    CloseHandle(h);
    if (!ok) {
        DeleteFileW(tmp.c_str());
        throw ApiError(SRUP_E_IO, "cannot write " + utf8_from_wide(target.wstring()) + why_failed(err));
    }
    if (!MoveFileExW(tmp.c_str(), target.c_str(), (overwrite ? MOVEFILE_REPLACE_EXISTING : 0) | MOVEFILE_WRITE_THROUGH)) {
        const DWORD e = GetLastError();
        DeleteFileW(tmp.c_str());
        if (e == ERROR_ALREADY_EXISTS || e == ERROR_FILE_EXISTS)
            throw ApiError(SRUP_E_EXISTS, utf8_from_wide(target.filename().wstring()) + " exists");
        throw ApiError(SRUP_E_IO, "cannot rename the written file to " + utf8_from_wide(target.wstring()) + why_failed(e));
    }
}

// Windows' JPEG encoder: 24-bit BGR in, baseline Huffman, the quality as its ImageQuality option (quality / 100) and
// no chroma subsampling; 8-bit grey in for GRAY8, which gives a one-component file (the subsampling option does not
// apply to it). Its file starts with SOI and a JFIF APP0; the metadata segments go right after the APP0.
std::vector<uint8_t> encode_jpeg(const EncodePixels& px, int quality, const ResultMetadata* meta) {
    if (px.width > kJpegMaxDimension || px.height > kJpegMaxDimension)
        throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "JPEG holds at most 65535 x 65535 pixels");
    WicScope com;
    IWICImagingFactory* f = wic_factory();
    ComPtr<IStream> mem;
    hr_ok(CreateStreamOnHGlobal(nullptr, TRUE, &mem), "memory stream");
    ComPtr<IWICBitmapEncoder> enc;
    hr_ok(f->CreateEncoder(GUID_ContainerFormatJpeg, nullptr, &enc), "encoder");
    hr_ok(enc->Initialize(mem.Get(), WICBitmapEncoderNoCache), "encoder init");
    ComPtr<IWICBitmapFrameEncode> frame;
    ComPtr<IPropertyBag2> props;
    hr_ok(enc->CreateNewFrame(&frame, &props), "frame");
    const bool grey = px.format == SRUP_FORMAT_GRAY8;
    PROPBAG2 opt[2] = {};
    VARIANT val[2];
    opt[0].pstrName = const_cast<LPOLESTR>(L"ImageQuality");
    VariantInit(&val[0]);
    val[0].vt = VT_R4;
    val[0].fltVal = static_cast<float>(quality) / 100.0f;
    opt[1].pstrName = const_cast<LPOLESTR>(L"JpegYCrCbSubsampling");
    VariantInit(&val[1]);
    val[1].vt = VT_UI1;
    val[1].bVal = static_cast<BYTE>(WICJpegYCrCbSubsampling444);
    hr_ok(props->Write(grey ? 1 : 2, opt, val), "encoder options");
    hr_ok(frame->Initialize(props.Get()), "frame init");
    hr_ok(frame->SetSize(static_cast<UINT>(px.width), static_cast<UINT>(px.height)), "frame size");
    const WICPixelFormatGUID want = grey ? GUID_WICPixelFormat8bppGray : GUID_WICPixelFormat24bppBGR;
    WICPixelFormatGUID fmt = want;
    hr_ok(frame->SetPixelFormat(&fmt), "pixel format");
    if (!IsEqualGUID(fmt, want))
        throw ApiError(SRUP_E_INTERNAL, grey ? "JPEG encoder does not take 8-bit grey" : "JPEG encoder does not take 24-bit BGR");
    // in bands of rows, so that no second copy of a large image is made
    const size_t row = static_cast<size_t>(px.width) * (grey ? 1 : 3);
    const int band = static_cast<int>(std::max<size_t>(1, std::min<size_t>(256, (16u << 20) / row)));
    std::vector<uint8_t> bgr(row * static_cast<size_t>(std::min(band, px.height)));
    for (int y0 = 0; y0 < px.height; y0 += band) {
        const int n = std::min(band, px.height - y0);
        for (int y = 0; y < n; ++y) row_to_bgr(px, y0 + y, bgr.data() + row * y);
        hr_ok(frame->WritePixels(static_cast<UINT>(n), static_cast<UINT>(row), static_cast<UINT>(row * n), bgr.data()),
              "write pixels");
    }
    hr_ok(frame->Commit(), "frame commit");
    hr_ok(enc->Commit(), "encoder commit");
    STATSTG st{};
    hr_ok(mem->Stat(&st, STATFLAG_NONAME), "stream size");
    HGLOBAL hg = nullptr;
    hr_ok(GetHGlobalFromStream(mem.Get(), &hg), "stream memory");
    const size_t size = static_cast<size_t>(st.cbSize.QuadPart);
    const uint8_t* p = static_cast<const uint8_t*>(GlobalLock(hg));
    if (!p) throw ApiError(SRUP_E_HOST_OUT_OF_MEMORY, "JPEG: cannot read the encoded data");
    std::vector<uint8_t> out;
    try {
        if (size < 4 || p[0] != 0xFF || p[1] != 0xD8) throw ApiError(SRUP_E_INTERNAL, "JPEG: encoder output has no SOI");
        const std::vector<uint8_t> segs = meta ? jpeg_metadata_segments(*meta) : std::vector<uint8_t>{};
        size_t at = 2;  // after SOI, or after the JFIF APP0 when there is one
        if (p[2] == 0xFF && p[3] == 0xE0 && size >= 6) at = std::min(size, 4 + ((size_t(p[4]) << 8) | p[5]));
        out.reserve(size + segs.size());
        out.insert(out.end(), p, p + at);
        out.insert(out.end(), segs.begin(), segs.end());
        out.insert(out.end(), p + at, p + size);
    } catch (...) {
        GlobalUnlock(hg);
        throw;
    }
    GlobalUnlock(hg);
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
