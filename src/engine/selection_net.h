// The selection network: the object at a point of a photo (srup.h, "selection"). SAM 2.1 in its smallest size (Apache-2.0) without
// its memory for videos: an encoder that looks at a photo of 1024 x 1024 pixels once, and a small decoder that answers a click with
// three areas. Weights in FP16 in the file, arithmetic in float32 on a CUDA device.
//
// Model file: safetensors, kind "selection" format 1. Two convolutions in a row are folded into one matrix there; the position
// encodings, which depend neither on the photo nor on the click, are calculated once, when the file is loaded.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace srup {

class SelectionNet {
public:
    static constexpr int kSide = 256, kAreas = 3;

    // What the network has seen of a photo, in ordinary memory: its maps of 256 x 256 cells of 32 values, 128 x 128 of 64 and
    // 64 x 64 of 256, one after another, each row by row with a cell's values together.
    struct Photo {
        std::vector<float> values;
    };
    struct Click {
        float share[kAreas] = {}, score[kAreas] = {};  // from the smallest area to the largest
        double milliseconds = 0;
    };

    // Reads the file and uploads the weights to `device` (selected by the caller). Throws on another kind of file, before the
    // device is touched.
    SelectionNet(const std::filesystem::path& path, int device);
    ~SelectionNet();
    SelectionNet(const SelectionNet&) = delete;
    SelectionNet& operator=(const SelectionNet&) = delete;

    const std::string& id() const { return id_; }
    int device() const { return device_; }
    size_t weight_bytes() const;

    // rgb: interleaved 8-bit, stride in bytes. gray: looked at without its colors.
    Photo prepare(const uint8_t* rgb, int width, int height, size_t stride, bool gray);
    // x, y: 0..1. maps: kAreas x kSide x kSide values, above 0 inside.
    Click click(const Photo& photo, float x, float y, float* maps);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string id_;
    int device_ = 0;
};

// The photo as the network sees it: `side` x `side` pixels, interleaved RGB; for gray first lightness as in PIL's convert("L"). The
// bytes are those of PIL's resize with Image.BILINEAR: a triangle as wide as the reduction, first along the rows, then along the
// columns, rounded to 8 bits after each. (PIL 13 begins with the columns where a photo is much higher than wide: 1 of 255 at most.)
// The sky model (sky_net.h) asks for the average of the pixels whose middles a new one covers (Image.BOX), and for Image.BICUBIC. (There
// the order matters up to 6 of 255.)
enum class Shrink { Bilinear, Area, Bicubic };
std::vector<uint8_t> selection_copy(const uint8_t* rgb, int width, int height, size_t stride, bool gray, int side = 1024,
                                    Shrink how = Shrink::Bilinear);

}  // namespace srup
