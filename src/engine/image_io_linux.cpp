// Linux: see image_io.h. PNG through libpng, JPEG through libjpeg-turbo, WebP through libwebp, TIFF through libtiff; colour profiles with tables
// through LittleCMS. The first picture of a file, as on Windows.
//
// libpng and libjpeg report an error by a call that must not return: longjmp, to the function that called them. No destructor may be skipped by
// that, so each function with a setjmp holds plain values only; what needs freeing belongs to its caller.
#include "image_io.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <csetjmp>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <thread>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <lcms2.h>
#include <png.h>
#include <tiffio.h>
#include <webp/decode.h>
#include <zlib.h>

#include <jpeglib.h>  // after <cstdio>
#include <jerror.h>

#include "common.h"
#include "image_color.h"
#include "image_write.h"
#include "metadata.h"
#include "parallel.h"

namespace srup {

const char* const kColorEngine = "LittleCMS";
const char* const kColorEngineCmyk = "";

namespace {

constexpr const char* kTypes = "PNG, JPEG, WebP or TIFF";

[[noreturn]] void damaged(const char* type, const std::string& why) { throw ImageDecodeError(std::string("not a readable ") + type + " file (" + why + ")"); }

uint8_t to_8(uint32_t v) { return static_cast<uint8_t>((v * 255 + 32895) >> 16); }  // 16 bits to 8, rounded (as libpng does it)

int decode_threads() { return static_cast<int>(std::clamp(std::thread::hardware_concurrency() / 2, 1u, 16u)); }

// ---- colour profiles with tables ------------------------------------------------------------------------------------

// fn(transform) with a transform from the profile's pixels to sRGB, relative colorimetric, for any number of threads. False if LittleCMS refuses it.
template <class Fn>
bool with_lcms(const std::vector<uint8_t>& icc, cmsUInt32Number in, cmsUInt32Number out, Fn&& fn) {
    struct Close {
        void operator()(void* p) const { cmsCloseProfile(p); }
    };
    if (icc.size() > UINT32_MAX) return false;
    const std::unique_ptr<void, Close> src(cmsOpenProfileFromMem(icc.data(), static_cast<cmsUInt32Number>(icc.size())));
    const std::unique_ptr<void, Close> dst(cmsCreate_sRGBProfile());
    if (!src || !dst) return false;
    struct Delete {
        void operator()(void* p) const { cmsDeleteTransform(p); }
    };
    const std::unique_ptr<void, Delete> xf(cmsCreateTransform(src.get(), in, dst.get(), out, INTENT_RELATIVE_COLORIMETRIC, cmsFLAGS_NOCACHE));
    if (!xf) return false;
    fn(xf.get());
    return true;
}

}  // namespace

bool tables_to_srgb(const std::vector<uint8_t>& icc, const uint8_t* px, bool cmyk, int w, int h, std::vector<uint8_t>& out) {
    return with_lcms(icc, cmyk ? TYPE_CMYK_8 : TYPE_RGB_8, TYPE_RGB_8, [&](cmsHTRANSFORM xf) {
        out.assign(static_cast<size_t>(w) * h * 3, 0);
        parallel_strided(h, decode_threads(), [&](int y) {
            cmsDoTransform(xf, px + static_cast<size_t>(y) * w * (cmyk ? 4 : 3), out.data() + static_cast<size_t>(y) * w * 3, static_cast<cmsUInt32Number>(w));
        });
    });
}

bool tables_to_srgb(const std::vector<uint8_t>& icc, RgbImage16& img) {
    return with_lcms(icc, TYPE_RGB_16, TYPE_RGB_16, [&](cmsHTRANSFORM xf) {
        parallel_strided(img.height, decode_threads(), [&](int y) {
            uint16_t* const row = img.rgb.data() + static_cast<size_t>(y) * img.width * 3;
            cmsDoTransform(xf, row, row, static_cast<cmsUInt32Number>(img.width));
        });
    });
}

namespace {

// What a decoder was asked for and found. With `deep` the pixels go into px16, if the file has more than 8 bits (raw.deep).
struct Decoded {
    RawImage raw;
    std::vector<uint16_t> px16;
    bool incomplete = false;  // damaged, but it has a picture
};

// ---- PNG ----

struct PngReader {
    png_structp png = nullptr;
    png_infop info = nullptr;
    const uint8_t* at;
    size_t left;
    char why[160] = "";
    PngReader(const uint8_t* data, size_t size) : at(data), left(size) {
        png = png_create_read_struct(PNG_LIBPNG_VER_STRING, this, on_error, [](png_structp, png_const_charp) {});
        if (!png || !(info = png_create_info_struct(png))) {
            png_destroy_read_struct(&png, nullptr, nullptr);
            throw std::bad_alloc();
        }
        png_set_read_fn(png, this, [](png_structp p, png_bytep to, size_t n) {
            PngReader& r = *static_cast<PngReader*>(png_get_io_ptr(p));
            if (n > r.left) png_error(p, "the file is cut off");
            std::memcpy(to, r.at, n);
            r.at += n, r.left -= n;
        });
        png_set_chunk_malloc_max(png, 64u << 20);
    }
    ~PngReader() { png_destroy_read_struct(&png, &info, nullptr); }
    PngReader(const PngReader&) = delete;
    PngReader& operator=(const PngReader&) = delete;
    [[noreturn]] static void on_error(png_structp p, png_const_charp what) {
        PngReader& r = *static_cast<PngReader*>(png_get_error_ptr(p));
        std::snprintf(r.why, sizeof r.why, "%s", what);
        png_longjmp(p, 1);
    }
};

// R, G, B of 8 or 16 bits from every kind of PNG; transparency is left out, not mixed with a background, as on Windows.
bool png_head(PngReader& r, bool deep) {
    if (setjmp(png_jmpbuf(r.png))) return false;
    png_read_info(r.png, r.info);
    png_set_expand(r.png);
    if (!deep) png_set_scale_16(r.png);
    else png_set_swap(r.png);
    png_set_strip_alpha(r.png);
    png_set_gray_to_rgb(r.png);
    return true;
}

bool png_rows(PngReader& r, uint8_t* px, size_t row, int h) {
    if (setjmp(png_jmpbuf(r.png))) return false;
    const int passes = png_set_interlace_handling(r.png);
    png_read_update_info(r.png, r.info);
    if (png_get_rowbytes(r.png, r.info) != row) png_error(r.png, "unexpected size of a row");
    for (int pass = 0; pass < passes; ++pass)
        for (int y = 0; y < h; ++y) png_read_row(r.png, px + static_cast<size_t>(y) * row, nullptr);
    return true;
}

// The profile of the iCCP chunk. Not through libpng, which refuses some that are of use.
std::vector<uint8_t> png_profile(const uint8_t* d, size_t n) {
    constexpr size_t kMost = 64u << 20;
    for (size_t p = 8; n - p >= 12;) {
        const size_t len = (size_t(d[p]) << 24) | (size_t(d[p + 1]) << 16) | (size_t(d[p + 2]) << 8) | d[p + 3];
        if (len > n - p - 12 || !std::memcmp(d + p + 4, "IDAT", 4)) break;
        if (!std::memcmp(d + p + 4, "iCCP", 4)) {
            const uint8_t* s = d + p + 8;
            const void* nul = std::memchr(s, 0, std::min<size_t>(len, 80));
            const size_t from = nul ? static_cast<size_t>(static_cast<const uint8_t*>(nul) - s) + 2 : len;  // the name's NUL, the method
            if (from >= len) break;
            z_stream z{};
            if (inflateInit(&z) != Z_OK) throw std::bad_alloc();
            z.next_in = const_cast<Bytef*>(s + from), z.avail_in = static_cast<uInt>(len - from);
            std::vector<uint8_t> out;
            int rc = Z_OK;
            try {
                while (rc == Z_OK && out.size() < kMost) {
                    const size_t done = out.size();
                    out.resize(done + (256u << 10));
                    z.next_out = out.data() + done, z.avail_out = 256u << 10;
                    rc = inflate(&z, Z_NO_FLUSH);
                    out.resize(out.size() - z.avail_out);
                }
            } catch (...) {
                inflateEnd(&z);
                throw;
            }
            inflateEnd(&z);
            if (rc != Z_STREAM_END) out.clear();
            return out;
        }
        p += 12 + len;
    }
    return {};
}

void read_png(const uint8_t* data, size_t size, bool deep, Decoded& out) {
    PngReader r(data, size);
    if (!png_head(r, deep)) damaged("PNG", r.why);
    RawImage& raw = out.raw;
    raw.width = static_cast<int>(png_get_image_width(r.png, r.info));
    raw.height = static_cast<int>(png_get_image_height(r.png, r.info));
    raw.deep = png_get_bit_depth(r.png, r.info) == 16;
    raw.gray = png_get_color_type(r.png, r.info) == PNG_COLOR_TYPE_GRAY;
    raw.icc = png_profile(data, size);
    const size_t values = static_cast<size_t>(raw.width) * 3;
    uint8_t* px;
    if (deep) out.px16.resize(values * raw.height), px = reinterpret_cast<uint8_t*>(out.px16.data());
    else raw.px.resize(values * raw.height), px = raw.px.data();
    if (!png_rows(r, px, values * (deep ? 2 : 1), raw.height)) damaged("PNG", r.why);
}

// ---- JPEG ----

struct JpegReader {
    struct Errors {
        jpeg_error_mgr base;  // the first member: libjpeg knows only this
        std::jmp_buf back;
    } errors;
    jpeg_decompress_struct c;
    JOCTET* icc = nullptr;  // of malloc
    unsigned icc_bytes = 0;
    char why[JMSG_LENGTH_MAX] = "";
    bool no_memory = false;
    bool incomplete = false;  // the picture's data end too early; libjpeg fills the rest with grey
    JpegReader() {
        c.err = jpeg_std_error(&errors.base);
        errors.base.error_exit = [](j_common_ptr p) {
            auto& r = *reinterpret_cast<JpegReader*>(p->client_data);
            p->err->format_message(p, r.why);
            r.no_memory = p->err->msg_code == JERR_OUT_OF_MEMORY;
            std::longjmp(r.errors.back, 1);
        };
        errors.base.emit_message = [](j_common_ptr p, int level) {  // other warnings are of no consequence (stray bytes between two parts)
            if (level < 0 && (p->err->msg_code == JWRN_JPEG_EOF || p->err->msg_code == JWRN_HIT_MARKER)) reinterpret_cast<JpegReader*>(p->client_data)->incomplete = true;
        };
        c.client_data = this;
    }
    ~JpegReader() {
        jpeg_destroy_decompress(&c);
        std::free(icc);
    }
    JpegReader(const JpegReader&) = delete;
    JpegReader& operator=(const JpegReader&) = delete;
};

bool jpeg_head(JpegReader& r, const uint8_t* data, size_t size) {
    if (setjmp(r.errors.back)) return false;
    jpeg_create_decompress(&r.c);  // (keeps err and client_data)
    jpeg_mem_src(&r.c, data, static_cast<unsigned long>(size));
    jpeg_save_markers(&r.c, JPEG_APP0 + 2, 0xFFFF);
    jpeg_read_header(&r.c, TRUE);
    jpeg_read_icc_profile(&r.c, &r.icc, &r.icc_bytes);
    r.c.out_color_space = r.c.num_components == 4 ? JCS_CMYK : JCS_RGB;
    return true;
}

bool jpeg_rows(JpegReader& r, uint8_t* px, size_t row) {
    if (setjmp(r.errors.back)) return false;
    jpeg_start_decompress(&r.c);
    while (r.c.output_scanline < r.c.output_height) {
        JSAMPROW to = px + static_cast<size_t>(r.c.output_scanline) * row;
        jpeg_read_scanlines(&r.c, &to, 1);
    }
    jpeg_finish_decompress(&r.c);
    return true;
}

void read_jpeg(const uint8_t* data, size_t size, Decoded& out) {
    const auto r = std::make_unique<JpegReader>();
    std::memset(&r->c, 0, offsetof(jpeg_decompress_struct, err));
    const auto failed = [&] {
        if (r->no_memory) throw std::bad_alloc();
        damaged("JPEG", r->why);
    };
    if (!jpeg_head(*r, data, size)) failed();
    RawImage& raw = out.raw;
    raw.width = static_cast<int>(r->c.image_width);
    raw.height = static_cast<int>(r->c.image_height);
    raw.gray = r->c.num_components == 1;
    raw.cmyk = r->c.num_components == 4;
    if (r->icc) raw.icc.assign(r->icc, r->icc + r->icc_bytes);
    const size_t row = static_cast<size_t>(raw.width) * (raw.cmyk ? 4 : 3);
    raw.px.resize(row * raw.height);
    if (!jpeg_rows(*r, raw.px.data(), row)) failed();
    if (raw.cmyk && r->c.saw_Adobe_marker)  // Adobe's programs write 255 for no ink
        for (uint8_t& v : raw.px) v = static_cast<uint8_t>(255 - v);
    out.incomplete = r->incomplete;
}

// ---- WebP ----

void read_webp(const uint8_t* data, size_t size, Decoded& out) {
    WebPBitstreamFeatures f;
    if (WebPGetFeatures(data, size, &f) != VP8_STATUS_OK) damaged("WebP", "its header is damaged");
    if (f.has_animation) damaged("WebP", "it is an animation");
    RawImage& raw = out.raw;
    raw.width = f.width, raw.height = f.height;
    const size_t row = static_cast<size_t>(f.width) * 3;
    raw.px.resize(row * f.height);
    if (!WebPDecodeRGBInto(data, size, raw.px.data(), raw.px.size(), static_cast<int>(row))) damaged("WebP", "the file is damaged or cut off");
    for (size_t p = 12; size - p >= 8;) {
        const size_t len = size_t(data[p + 4]) | (size_t(data[p + 5]) << 8) | (size_t(data[p + 6]) << 16) | (size_t(data[p + 7]) << 24);
        if (len > size - p - 8) break;
        if (!std::memcmp(data + p, "ICCP", 4)) {
            raw.icc.assign(data + p + 8, data + p + 8 + len);
            break;
        }
        p += 8 + len;
        if ((len & 1) && p < size) ++p;
    }
}

// ---- TIFF ----

struct TiffReader {
    const uint8_t* data;
    uint64_t size, at = 0;
    std::string why;
    TIFF* tif = nullptr;
    TiffReader(const uint8_t* d, size_t n) : data(d), size(n) {
        static std::once_flag once;
        std::call_once(once, [] {  // for the whole process: nothing on the console, and the message where it belongs
            TIFFSetWarningHandler(nullptr);
            TIFFSetErrorHandler(nullptr);
            TIFFSetErrorHandlerExt([](thandle_t h, const char*, const char* format, va_list args) {
                char buf[256];
                std::vsnprintf(buf, sizeof buf, format, args);
                const char* const text = buf + std::strspn(buf, ": ");  // (some begin with the file's name, which is empty here)
                if (h && static_cast<TiffReader*>(h)->why.empty()) static_cast<TiffReader*>(h)->why = text;
            });
        });
        tif = TIFFClientOpen(
            "", "rm", this,
            [](thandle_t h, void* to, tmsize_t n) -> tmsize_t {
                TiffReader& r = *static_cast<TiffReader*>(h);
                const uint64_t some = r.at < r.size && n > 0 ? std::min<uint64_t>(static_cast<uint64_t>(n), r.size - r.at) : 0;
                if (some) std::memcpy(to, r.data + r.at, some);
                r.at += some;
                return static_cast<tmsize_t>(some);
            },
            [](thandle_t, void*, tmsize_t) -> tmsize_t { return 0; },
            [](thandle_t h, toff_t to, int whence) -> toff_t {
                TiffReader& r = *static_cast<TiffReader*>(h);
                r.at = whence == SEEK_SET ? to : whence == SEEK_CUR ? r.at + to : r.size + to;
                return r.at;
            },
            [](thandle_t) { return 0; }, [](thandle_t h) -> toff_t { return static_cast<TiffReader*>(h)->size; },
            [](thandle_t, void**, toff_t*) { return 0; }, [](thandle_t, void*, toff_t) {});
    }
    ~TiffReader() {
        if (tif) TIFFClose(tif);
    }
    TiffReader(const TiffReader&) = delete;
    TiffReader& operator=(const TiffReader&) = delete;
    [[noreturn]] void fail(const char* otherwise) const { damaged("TIFF", why.empty() ? otherwise : why); }
    uint16_t get(uint32_t tag, uint16_t usual) const {
        uint16_t v = usual;
        return TIFFGetFieldDefaulted(tif, tag, &v) ? v : usual;
    }
};

// Gray, R, G, B and C, M, Y, K with 8 or 16 bits, in strips or tiles, interleaved or in planes: put(x, y, channel, value) for the first `channels`.
template <class T, class Put>
void tiff_values(TiffReader& r, int w, int h, int channels, int samples, bool planes, Put&& put) {
    const bool tiled = TIFFIsTiled(r.tif) != 0;
    uint32_t block_w = static_cast<uint32_t>(w), block_h = 1;
    if (tiled) {
        block_w = block_h = 0;
        TIFFGetField(r.tif, TIFFTAG_TILEWIDTH, &block_w);
        TIFFGetField(r.tif, TIFFTAG_TILELENGTH, &block_h);
    }
    const int step = planes ? 1 : samples;
    const tmsize_t bytes = tiled ? TIFFTileSize(r.tif) : TIFFScanlineSize(r.tif);
    if (!block_w || !block_h || bytes <= 0 || static_cast<uint64_t>(bytes) < static_cast<uint64_t>(block_w) * block_h * step * sizeof(T)) r.fail("its layout is damaged");
    std::vector<T> block(static_cast<size_t>(bytes) / sizeof(T) + 1);
    for (int plane = 0; plane < (planes ? channels : 1); ++plane)
        for (int64_t y0 = 0; y0 < h; y0 += block_h)
            for (int64_t x0 = 0; x0 < w; x0 += block_w) {
                const tmsize_t ok = tiled ? TIFFReadTile(r.tif, block.data(), static_cast<uint32_t>(x0), static_cast<uint32_t>(y0), 0, static_cast<uint16_t>(plane))
                                          : TIFFReadScanline(r.tif, block.data(), static_cast<uint32_t>(y0), static_cast<uint16_t>(plane));
                if (ok < 0) r.fail("the file is damaged or cut off");
                const int bw = static_cast<int>(std::min<int64_t>(block_w, w - x0)), bh = static_cast<int>(std::min<int64_t>(block_h, h - y0));
                for (int y = 0; y < bh; ++y)
                    for (int x = 0; x < bw; ++x) {
                        const T* v = block.data() + (static_cast<size_t>(y) * block_w + x) * step;
                        const int px = static_cast<int>(x0) + x, py = static_cast<int>(y0) + y;
                        if (planes) put(px, py, plane, v[0]);
                        else
                            for (int c = 0; c < channels; ++c) put(px, py, c, v[c]);
                    }
            }
}

void read_tiff(const uint8_t* data, size_t size, bool deep, Decoded& out) {
    TiffReader r(data, size);
    if (!r.tif) r.fail("its header is damaged");
    uint32_t w = 0, h = 0;
    TIFFGetField(r.tif, TIFFTAG_IMAGEWIDTH, &w);
    TIFFGetField(r.tif, TIFFTAG_IMAGELENGTH, &h);
    if (w < 1 || h < 1 || w > INT_MAX / 8 || h > INT_MAX) r.fail("it has no usable size");
    RawImage& raw = out.raw;
    raw.width = static_cast<int>(w), raw.height = static_cast<int>(h);
    const int bits = r.get(TIFFTAG_BITSPERSAMPLE, 1), samples = r.get(TIFFTAG_SAMPLESPERPIXEL, 1);
    int light = r.get(TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    const bool planes = r.get(TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG) == PLANARCONFIG_SEPARATE;
    const int orientation = r.get(TIFFTAG_ORIENTATION, 1);
    raw.orientation = orientation >= 1 && orientation <= 8 ? orientation : 1;
    if (r.get(TIFFTAG_COMPRESSION, COMPRESSION_NONE) == COMPRESSION_JPEG && light == PHOTOMETRIC_YCBCR && !planes) {
        TIFFSetField(r.tif, TIFFTAG_JPEGCOLORMODE, JPEGCOLORMODE_RGB);
        light = PHOTOMETRIC_RGB;
    }
    uint32_t icc_bytes = 0;
    const void* icc = nullptr;
    if (TIFFGetField(r.tif, TIFFTAG_ICCPROFILE, &icc_bytes, &icc) && icc && icc_bytes) raw.icc.assign(static_cast<const uint8_t*>(icc), static_cast<const uint8_t*>(icc) + icc_bytes);
    raw.gray = light == PHOTOMETRIC_MINISBLACK || light == PHOTOMETRIC_MINISWHITE;
    raw.cmyk = light == PHOTOMETRIC_SEPARATED && samples >= 4;
    const int channels = raw.gray ? 1 : raw.cmyk ? 4 : 3;
    const bool plain = (raw.gray || raw.cmyk || light == PHOTOMETRIC_RGB) && samples >= channels && (bits == 8 || bits == 16) &&
                       r.get(TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_UINT) == SAMPLEFORMAT_UINT;
    raw.deep = plain && bits == 16 && !raw.cmyk;
    const size_t row = static_cast<size_t>(w) * (raw.cmyk ? 4 : 3);
    if (deep && raw.deep) out.px16.resize(row * h);
    else raw.px.resize(row * h);
    if (plain) {
        const uint32_t flip = light == PHOTOMETRIC_MINISWHITE ? (bits == 8 ? 0xFFu : 0xFFFFu) : 0;
        const int out_channels = raw.cmyk ? 4 : 3;
        const auto lay = [&](auto* px, auto&& made) {
            return [&, px, made](int x, int y, int c, uint32_t v) {
                auto* const at = px + static_cast<size_t>(y) * row + static_cast<size_t>(x) * out_channels;
                if (raw.gray) at[0] = at[1] = at[2] = made(v ^ flip);
                else at[c] = made(v);
            };
        };
        if (bits == 8) tiff_values<uint8_t>(r, raw.width, raw.height, channels, samples, planes, lay(raw.px.data(), [](uint32_t v) { return static_cast<uint8_t>(v); }));
        else if (deep && raw.deep) tiff_values<uint16_t>(r, raw.width, raw.height, channels, samples, planes, lay(out.px16.data(), [](uint32_t v) { return static_cast<uint16_t>(v); }));
        else tiff_values<uint16_t>(r, raw.width, raw.height, channels, samples, planes, lay(raw.px.data(), to_8));
        return;
    }
    // palettes, few bits, YCbCr and the rarer kinds: libtiff makes R, G, B of them
    char why[1024] = "";
    if (raw.cmyk || !TIFFRGBAImageOK(r.tif, why)) damaged("TIFF", why[0] ? why : "this kind is not supported");
    std::vector<uint32_t> px(static_cast<size_t>(w) * h);
    if (!TIFFReadRGBAImageOriented(r.tif, w, h, px.data(), raw.orientation, 1)) r.fail("the file is damaged or cut off");  // (its own orientation: left as it lies)
    for (size_t i = 0; i < px.size(); ++i) raw.px[3 * i] = TIFFGetR(px[i]), raw.px[3 * i + 1] = TIFFGetG(px[i]), raw.px[3 * i + 2] = TIFFGetB(px[i]);
}

// ---- all of them ----

Decoded decode(const uint8_t* data, size_t size, const std::string& name, bool deep) {
    if (size == 0) throw ImageDecodeError(name + ": the file is empty (0 bytes)");
    SRUP_REQUIRE(size <= kMaxImageFileBytes, "image: file larger than 4 GiB");
    const auto begins = [&](const char* s, size_t n, size_t at = 0) { return size >= at + n && std::memcmp(data + at, s, n) == 0; };
    Decoded d;
    try {
        if (begins("\x89PNG\r\n\x1a\n", 8)) read_png(data, size, deep, d);
        else if (begins("\xFF\xD8\xFF", 3)) read_jpeg(data, size, d);
        else if (begins("RIFF", 4) && begins("WEBP", 4, 8)) read_webp(data, size, d);
        else if (begins("II*\0", 4) || begins("MM\0*", 4) || begins("II+\0", 4) || begins("MM\0+", 4)) read_tiff(data, size, deep, d);
        else throw ImageDecodeError(std::string("not a ") + kTypes + " file");
    } catch (const ImageDecodeError& e) {
        throw ImageDecodeError(name + ": " + e.what());
    }
    if (d.raw.orientation == 1)  // a TIFF has said it; the others in their EXIF block
        if (const int o = exif_block_orientation(extract_metadata(data, size).exif)) d.raw.orientation = o;
    return d;
}

}  // namespace

std::vector<uint8_t> read_file_bytes(const std::filesystem::path& path, uint64_t max_bytes) {
    const std::string name = utf8_from_wide(path.wstring());
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        const int e = errno;
        throw FileError(e == ENOENT || e == ENOTDIR, "cannot open " + name + why_failed(static_cast<unsigned long>(e)));
    }
    struct Close {
        int fd;
        ~Close() { ::close(fd); }
    } close{fd};
    struct stat st {};
    if (fstat(fd, &st) != 0) throw FileError(false, "cannot read " + name + why_failed(static_cast<unsigned long>(errno)));
    if (!S_ISREG(st.st_mode)) throw FileError(false, "cannot read " + name + ": it is not a file");
    const uint64_t size = static_cast<uint64_t>(st.st_size);
    if (size > max_bytes)
        throw FileTooLarge(utf8_from_wide(path.filename().wstring()) + ": file larger than " + std::to_string((max_bytes + 1) >> 30) + " GiB");
    std::vector<uint8_t> data(static_cast<size_t>(size));
    for (size_t done = 0; done < data.size();) {
        const ssize_t got = ::read(fd, data.data() + done, std::min<size_t>(data.size() - done, 1u << 30));
        if (got < 0 && errno == EINTR) continue;
        if (got < 0) throw FileError(false, "cannot read " + name + why_failed(static_cast<unsigned long>(errno)));
        if (got == 0) throw FileError(false, "cannot read " + name + ": it has become shorter");
        done += static_cast<size_t>(got);
    }
    return data;
}

RgbImage load_image_srgb(const std::filesystem::path& path) {
    const std::vector<uint8_t> bytes = read_file_bytes(path, kMaxImageFileBytes);
    return load_image_srgb_memory(bytes.data(), bytes.size(), utf8_from_wide(path.filename().wstring()));
}

RgbImage load_image_srgb_memory(const uint8_t* data, size_t size, const std::string& name) {
    Decoded d = decode(data, size, name, false);
    RgbImage img = raw_to_srgb(std::move(d.raw), name);
    if (d.incomplete) img.notes.push_back(name + ": the file is damaged; a part of the picture may be missing");
    return img;
}

RgbImage16 load_image_srgb16_memory(const uint8_t* data, size_t size, const std::string& name, ColorWay way) {
    Decoded d = decode(data, size, name, true);
    if (d.px16.empty()) throw std::runtime_error(name + ": it has 8 bits a channel");
    RgbImage16 img;
    img.width = d.raw.width, img.height = d.raw.height;
    img.rgb = std::move(d.px16);
    raw_to_srgb16(img, d.raw.icc, d.raw.orientation, name, way);
    return img;
}

void save_png(const std::filesystem::path& path, const RgbImage& image) {
    EncodePixels px;
    px.width = image.width, px.height = image.height;
    px.data = image.rgb.data();
    px.stride = static_cast<size_t>(image.width) * 3;
    write_png(path, true, px, {});
}

}  // namespace srup
