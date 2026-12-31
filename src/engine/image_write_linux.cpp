// Linux: see image_write.h. PNG through libpng, JPEG through libjpeg-turbo. An error of theirs comes by longjmp: see image_io_linux.cpp.
#include "image_write.h"

#include <algorithm>
#include <cerrno>
#include <csetjmp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <random>
#include <utility>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <png.h>
#include <zlib.h>

#include <jpeglib.h>  // after <cstdio>
#include <jerror.h>

#include "api_internal.h"

namespace srup {

namespace {

// libpng's usual level, 6, takes three times as long and makes the file of a photo 5% smaller.
constexpr int kPngLevel = 3;

// The result under its temporary name: renamed by `finish`, gone without it.
class NewFile {
public:
    NewFile(const std::filesystem::path& target, bool overwrite) : target_(target), overwrite_(overwrite) {
        check_target_free(target, overwrite);
        tmp_ = temp_name_beside(target);
        fd_ = ::open(tmp_.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
        if (fd_ < 0) {
            const int e = errno;
            throw ApiError(e == ENOENT || e == ENOTDIR ? SRUP_E_NOT_FOUND : SRUP_E_IO,
                           "cannot create a file in the folder of " + utf8_from_wide(target.wstring()) + why_failed(static_cast<unsigned long>(e)));
        }
    }
    ~NewFile() {
        if (fd_ >= 0) ::close(fd_);
        if (!done_) ::unlink(tmp_.c_str());
    }
    NewFile(const NewFile&) = delete;
    NewFile& operator=(const NewFile&) = delete;

    bool write(const uint8_t* p, size_t n) {  // false: `fail` says why
        while (n > 0) {
            const ssize_t w = ::write(fd_, p, std::min<size_t>(n, 1u << 30));
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) {
                error_ = w < 0 ? errno : ENOSPC;
                return false;
            }
            p += w, n -= static_cast<size_t>(w);
        }
        return true;
    }
    int error() const { return error_; }
    [[noreturn]] void fail() const { throw ApiError(SRUP_E_IO, "cannot write " + utf8_from_wide(target_.wstring()) + why_failed(static_cast<unsigned long>(error_))); }

    void finish() {
        bool ok = ::fsync(fd_) == 0 || errno == EINVAL || errno == ENOTSUP;  // (a file system without it)
        if (!ok) error_ = errno;
        if (::close(std::exchange(fd_, -1)) != 0 && ok) ok = false, error_ = errno;  // where a network drive says that it is full
        if (!ok) fail();
        int e = 0;
        if (overwrite_) {
            if (::rename(tmp_.c_str(), target_.c_str()) != 0) e = errno;
        } else if (::link(tmp_.c_str(), target_.c_str()) == 0) {  // unlike rename, it never replaces a file
            ::unlink(tmp_.c_str());
        } else if (errno == EEXIST) {
            throw ApiError(SRUP_E_EXISTS, utf8_from_wide(target_.filename().wstring()) + " exists");
        } else {  // no links there (FAT, some network drives)
            check_target_free(target_, false);
            if (::rename(tmp_.c_str(), target_.c_str()) != 0) e = errno;
        }
        if (e) throw ApiError(SRUP_E_IO, "cannot rename the written file to " + utf8_from_wide(target_.wstring()) + why_failed(static_cast<unsigned long>(e)));
        done_ = true;
    }

private:
    std::filesystem::path target_, tmp_;
    bool overwrite_, done_ = false;
    int fd_ = -1, error_ = 0;
};

// One row of the caller's pixels as R, G, B, or as they are for GRAY8.
const uint8_t* rgb_row(const EncodePixels& px, int y, uint8_t* room) {
    const uint8_t* s = px.data + static_cast<size_t>(y) * px.stride;
    if (px.format != SRUP_FORMAT_BGRA8) return s;
    for (int x = 0; x < px.width; ++x) room[3 * x] = s[4 * x + 2], room[3 * x + 1] = s[4 * x + 1], room[3 * x + 2] = s[4 * x];
    return room;
}

struct PngWriter {
    png_structp png = nullptr;
    png_infop info = nullptr;
    NewFile& file;
    std::vector<uint8_t> buffer;  // what libpng gives in small parts
    char why[160] = "";
    explicit PngWriter(NewFile& f) : file(f) {
        buffer.reserve(kBuffer);
        png = png_create_write_struct(PNG_LIBPNG_VER_STRING, this, on_error, [](png_structp, png_const_charp) {});
        if (!png || !(info = png_create_info_struct(png))) {
            png_destroy_write_struct(&png, nullptr);
            throw std::bad_alloc();
        }
        png_set_write_fn(
            png, this,
            [](png_structp p, png_bytep d, size_t n) {
                if (!static_cast<PngWriter*>(png_get_io_ptr(p))->put(d, n)) png_error(p, "write");
            },
            [](png_structp) {});
    }
    ~PngWriter() { png_destroy_write_struct(&png, &info); }
    PngWriter(const PngWriter&) = delete;
    PngWriter& operator=(const PngWriter&) = delete;
    bool put(const uint8_t* d, size_t n) {
        if (buffer.size() + n > kBuffer && !flush()) return false;
        if (n > kBuffer) return file.write(d, n);
        buffer.insert(buffer.end(), d, d + n);  // (within what is reserved)
        return true;
    }
    bool flush() {
        const bool ok = file.write(buffer.data(), buffer.size());
        buffer.clear();
        return ok;
    }

private:
    static constexpr size_t kBuffer = 1u << 20;
    [[noreturn]] static void on_error(png_structp p, png_const_charp what) {
        PngWriter& w = *static_cast<PngWriter*>(png_get_error_ptr(p));
        std::snprintf(w.why, sizeof w.why, "%s", what);
        png_longjmp(p, 1);
    }
};

bool png_all(PngWriter& w, const EncodePixels& px, const uint8_t* chunks, size_t chunk_bytes, uint8_t* room) {
    if (setjmp(png_jmpbuf(w.png))) return false;
    png_set_user_limits(w.png, 0x7fffffff, 0x7fffffff);
    png_set_compression_level(w.png, kPngLevel);
    png_set_compression_buffer_size(w.png, 256u << 10);
    png_set_IHDR(w.png, w.info, static_cast<png_uint_32>(px.width), static_cast<png_uint_32>(px.height), 8,
                 px.format == SRUP_FORMAT_GRAY8 ? PNG_COLOR_TYPE_GRAY : PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT,
                 PNG_FILTER_TYPE_DEFAULT);
    png_write_info(w.png, w.info);  // the signature and IHDR, nothing else is set
    if (chunk_bytes && !w.put(chunks, chunk_bytes)) png_error(w.png, "write");
    for (int y = 0; y < px.height; ++y) png_write_row(w.png, rgb_row(px, y, room));
    png_write_end(w.png, nullptr);
    if (!w.flush()) png_error(w.png, "write");
    return true;
}

struct JpegWriter {
    struct Errors {
        jpeg_error_mgr base;  // the first member: libjpeg knows only this
        std::jmp_buf back;
    } errors;
    jpeg_compress_struct c;
    unsigned char* mem = nullptr;  // of malloc: the file
    unsigned long bytes = 0;
    char why[JMSG_LENGTH_MAX] = "";
    bool no_memory = false;
    JpegWriter() {
        std::memset(&c, 0, sizeof c);
        c.err = jpeg_std_error(&errors.base);
        errors.base.error_exit = [](j_common_ptr p) {
            auto& w = *reinterpret_cast<JpegWriter*>(p->client_data);
            p->err->format_message(p, w.why);
            w.no_memory = p->err->msg_code == JERR_OUT_OF_MEMORY;
            std::longjmp(w.errors.back, 1);
        };
        errors.base.output_message = [](j_common_ptr) {};
        c.client_data = this;
    }
    ~JpegWriter() {
        jpeg_destroy_compress(&c);
        std::free(mem);
    }
    JpegWriter(const JpegWriter&) = delete;
    JpegWriter& operator=(const JpegWriter&) = delete;
};

bool jpeg_all(JpegWriter& w, const EncodePixels& px, int quality, uint8_t* room) {
    if (setjmp(w.errors.back)) return false;
    jpeg_create_compress(&w.c);
    jpeg_mem_dest(&w.c, &w.mem, &w.bytes);
    const bool gray = px.format == SRUP_FORMAT_GRAY8;
    w.c.image_width = static_cast<JDIMENSION>(px.width), w.c.image_height = static_cast<JDIMENSION>(px.height);
    w.c.input_components = gray ? 1 : 3, w.c.in_color_space = gray ? JCS_GRAYSCALE : JCS_RGB;
    jpeg_set_defaults(&w.c);  // YCbCr or gray, baseline, the exact transform
    jpeg_set_quality(&w.c, quality, TRUE);
    w.c.comp_info[0].h_samp_factor = w.c.comp_info[0].v_samp_factor = 1;  // 4:4:4
    jpeg_start_compress(&w.c, TRUE);
    while (w.c.next_scanline < w.c.image_height) {
        JSAMPROW row = const_cast<JSAMPROW>(rgb_row(px, static_cast<int>(w.c.next_scanline), room));
        jpeg_write_scanlines(&w.c, &row, 1);
    }
    jpeg_finish_compress(&w.c);
    return true;
}

}  // namespace

std::wstring temp_name_beside(const std::filesystem::path& target) {
    std::random_device rd;
    char buf[40];
    std::snprintf(buf, sizeof buf, ".%08x%08x.srup-tmp", rd(), rd());
    return (target.parent_path() / buf).wstring();  // not the target's name with an ending: that can pass 255 bytes
}

std::string why_failed(unsigned long system_error) {
    const int e = static_cast<int>(system_error);
    if (e == ENOSPC || e == EDQUOT) return ": the disk is full";
    return ": " + std::system_category().message(e);
}

void check_target_free(const std::filesystem::path& target, bool overwrite) {
    struct stat st {};
    if (::lstat(target.c_str(), &st) != 0) return;
    if (!overwrite) throw ApiError(SRUP_E_EXISTS, utf8_from_wide(target.filename().wstring()) + " exists");
    // a rename would put the result in the place of a device, too
    if (!S_ISREG(st.st_mode) && !S_ISLNK(st.st_mode)) throw ApiError(SRUP_E_IO, "cannot replace " + utf8_from_wide(target.wstring()) + ": it is not a file");
}

void write_file_via_temp(const std::filesystem::path& target, bool overwrite, const std::vector<uint8_t>& bytes) {
    NewFile f(target, overwrite);
    if (!f.write(bytes.data(), bytes.size())) f.fail();
    f.finish();
}

void write_png(const std::filesystem::path& target, bool overwrite, const EncodePixels& px, std::vector<uint8_t>&& chunks) {
    NewFile f(target, overwrite);
    std::vector<uint8_t> room(px.format == SRUP_FORMAT_BGRA8 ? static_cast<size_t>(px.width) * 3 : 0);
    {
        PngWriter w(f);
        if (!png_all(w, px, chunks.data(), chunks.size(), room.data())) {
            if (f.error()) f.fail();
            throw ApiError(SRUP_E_INTERNAL, std::string("PNG: ") + w.why);
        }
    }
    f.finish();
}

std::vector<uint8_t> encode_jpeg(const EncodePixels& px, int quality, const ResultMetadata* meta) {
    if (px.width > kJpegMaxDimension || px.height > kJpegMaxDimension)
        throw ApiError(SRUP_E_UNSUPPORTED_SETTING, "JPEG holds at most 65535 x 65535 pixels");
    std::vector<uint8_t> room(px.format == SRUP_FORMAT_BGRA8 ? static_cast<size_t>(px.width) * 3 : 0);
    const auto w = std::make_unique<JpegWriter>();
    if (!jpeg_all(*w, px, quality, room.data())) throw ApiError(w->no_memory ? SRUP_E_HOST_OUT_OF_MEMORY : SRUP_E_INTERNAL, std::string("JPEG: ") + w->why);
    return jpeg_with_metadata(w->mem, w->bytes, meta);
}

}  // namespace srup
