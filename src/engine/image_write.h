// Writing a result as JPEG (Windows Imaging Component) or lossless WebP (libwebp), and the temporary-file-then-rename
// step every result file goes through. PNG is written by record.cpp.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "metadata.h"
#include "srup.h"

namespace srup {

// The pixels to encode, as the caller handed them: 8-bit sRGB, RGB8 or BGRA8 (alpha ignored), rows `stride` apart.
// One place to add a single-channel (grey) image later.
struct EncodePixels {
    int width = 0, height = 0;
    srup_pixel_format format = SRUP_FORMAT_RGB8;
    const uint8_t* data = nullptr;
    size_t stride = 0;
};

constexpr int kWebpMaxDimension = 16383;  // the format's limit (14-bit sizes)
constexpr int kJpegMaxDimension = 65535;  // 16-bit sizes in the frame header
// The largest XMP packet one APP1 segment holds: 65535 less the length field (2) and the namespace with its NUL (29).
constexpr size_t kJpegMaxXmpBytes = 0xFFFF - 2 - 29;

// A unique name beside `target` (same folder), for writing before the rename.
std::wstring temp_name_beside(const std::filesystem::path& target);

// What Windows says to a failed file operation (GetLastError), to end a message with: ": the disk is full", ": Access is denied".
std::string why_failed(unsigned long win32_error);

// SRUP_E_EXISTS (ApiError) when the target exists and overwrite is off; checked before any encoding.
void check_target_free(const std::filesystem::path& target, bool overwrite);

// Writes `bytes` under a temporary name in the target's folder, flushes it and renames it to `target` (replacing an
// existing file only with overwrite). No partial file is ever visible under the target's name.
void write_file_via_temp(const std::filesystem::path& target, bool overwrite, const std::vector<uint8_t>& bytes);

// Encoded files in memory. `meta` may be null; its EXIF block and XMP packet go into the file.
// quality: 1..100.
std::vector<uint8_t> encode_jpeg(const EncodePixels& px, int quality, const ResultMetadata* meta);
std::vector<uint8_t> encode_webp_lossless(const EncodePixels& px, const ResultMetadata* meta);

}  // namespace srup
