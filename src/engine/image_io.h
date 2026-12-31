// Image files: decode with EXIF orientation and embedded ICC profiles converted to sRGB; encode 8-bit RGB PNG. Windows: through the
// Windows Imaging Component (image_io.cpp). Linux: PNG, JPEG, WebP and TIFF through their own libraries (image_io_linux.cpp), in a build with
// SRUP_CLI. What both share is in image_color.cpp.
#pragma once

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
struct IWICImagingFactory;  // wincodec.h
#endif

namespace srup {

// How the colors of a file became sRGB: as they are, or with its profile, which is a gray curve, a matrix with curves, or tables, which
// go through the system's color engine (image_color.h).
enum class ColorWay : uint8_t { Plain, Gray, Matrix, Tables };

struct RgbImage {
    int width = 0, height = 0;
    std::vector<uint8_t> rgb;  // interleaved R, G, B
    // what happened to colours that the user should know about (a profile that could not be applied, CMYK without
    // a profile); empty for ordinary files
    std::vector<std::string> notes;
    bool from_profile = false;  // converted to sRGB with the file's own colour profile
    bool deep = false;  // its file has more than 8 bits for a channel, and is gray or RGB: load_image_srgb16_memory
    ColorWay way = ColorWay::Plain;
};
struct RgbImage16 {
    int width = 0, height = 0;
    std::vector<uint16_t> rgb;
};

// Failures that the C interface reports with their own codes.
class FileError : public std::runtime_error {
public:
    FileError(bool missing, const std::string& msg) : std::runtime_error(msg), missing_(missing) {}
    bool missing() const { return missing_; }  // there is no such file or folder

private:
    bool missing_;
};
class ImageDecodeError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

#ifdef _WIN32
// COM and a WIC factory for the duration of one call on this thread; never changes the caller's COM apartment.
class WicScope {
public:
    WicScope();
    ~WicScope();
    WicScope(const WicScope&) = delete;
    WicScope& operator=(const WicScope&) = delete;

private:
    void* factory_ = nullptr;
    void* prev_ = nullptr;
    bool uninit_ = false;
};

// The WIC factory of the innermost WicScope on this thread; throws outside one.
::IWICImagingFactory* wic_factory();
#endif

// The largest image file Windows Imaging Component can read from memory (a DWORD size); the same limit everywhere.
inline constexpr uint64_t kMaxImageFileBytes = 0xffffffffu;
// Thrown by read_file_bytes before anything is read when the file is larger than its limit.
class FileTooLarge : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};
std::vector<uint8_t> read_file_bytes(const std::filesystem::path& path, uint64_t max_bytes = 1ull << 40);
RgbImage load_image_srgb(const std::filesystem::path& path);
// Decodes an image file held in memory; name (the file name) is used in colour notes.
RgbImage load_image_srgb_memory(const uint8_t* data, size_t size, const std::string& name);
// The same picture with 16 bits for each channel, of a file that load_image_srgb_memory has called deep. The colors go the way that they
// went there, which is not decided anew: with more bits the rules could decide otherwise.
RgbImage16 load_image_srgb16_memory(const uint8_t* data, size_t size, const std::string& name, ColorWay way);
void save_png(const std::filesystem::path& path, const RgbImage& image);

// Planar float32 [3, H, W] with values v / 255 (as the reference's NumPy conversion).
std::vector<float> to_planar_f32(const RgbImage& image);

}  // namespace srup
