// Decoding an image file for the viewer (WIC), and the reduced copies the viewer draws from when zoomed out. Safe to
// call from any thread; no WinUI.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct IWICBitmapFrameDecode; // (wincodec.h)

namespace srup_app
{
    // Premultiplied 8-bit BGRA, rows top to bottom.
    struct HostImage
    {
        uint32_t w = 0, h = 0;
        size_t stride = 0;
        std::unique_ptr<uint8_t[]> px;

        uint8_t* Row(uint32_t y) { return px.get() + y * stride; }
        uint8_t const* Row(uint32_t y) const { return px.get() + y * stride; }
        bool Allocate(uint32_t width, uint32_t height);
        bool AllocateClear(uint32_t width, uint32_t height); // all zero: transparent
    };

    // Level 0 is the image; each further level halves the one before (rounding up), down to one viewer tile.
    struct ImagePyramid
    {
        std::vector<HostImage> levels;
        uint32_t Width() const { return levels.empty() ? 0 : levels[0].w; }
        uint32_t Height() const { return levels.empty() ? 0 : levels[0].h; }
    };

    enum class DecodeResult
    {
        Ok,
        Unreadable,  // not an image Windows can decode
        OutOfMemory, // too large for the memory available
        Cancelled,
    };

    // How the frame of a file is to be turned, 1 to 8 as in EXIF, 1: not at all. As the engine reads it: what Windows says,
    // or what a PNG file has in a chunk of its own, of which Windows says nothing.
    uint16_t ReadOrientation(IWICBitmapFrameDecode* frame, std::wstring const& path);

    // Decodes the first frame as displayed: EXIF orientation applied, and colours converted to sRGB when the file
    // carries a colour profile. `cancelled` is polled between bands of rows.
    DecodeResult DecodeImage(std::wstring const& path, std::function<bool()> const& cancelled, HostImage& out);

    // The alpha channel of the first frame, oriented as DecodeImage orients it, one byte a pixel; false when the file's
    // pixel format has no transparency or every pixel is opaque (nothing to do), or it cannot be read.
    bool ReadAlpha(std::wstring const& path, uint32_t& width, uint32_t& height, std::vector<uint8_t>& alpha);

    // Adds the reduced levels below `pyramid.levels[0]`, each down to `smallest` pixels on its longer side. Returns
    // false when cancelled or out of memory (the levels made so far stay).
    bool BuildPyramid(ImagePyramid& pyramid, uint32_t smallest, std::function<bool()> const& cancelled);

    bool CopyPyramid(ImagePyramid const& from, ImagePyramid& to); // false: out of memory
    // A transparent pyramid of the given size, to be filled piece by piece (the upscaled side of the viewer).
    bool AllocatePyramid(ImagePyramid& pyramid, uint32_t width, uint32_t height, uint32_t smallest);
    // After level 0 changed in [x0, x1) x [y0, y1): recomputes that part of every reduced level.
    void UpdatePyramid(ImagePyramid& pyramid, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1);
}
