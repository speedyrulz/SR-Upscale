// The sky model: where the sky of a photo is (srup.h, "selection"), for Fill beside what the selection network finds. The small U2-Net
// of Sky-Segmentation-and-Post-processing (MIT), 1.1 million weights: FP16 in the file, arithmetic in float32 on a CUDA device.
//
// It is not steady: the same photo made smaller in another way can lose its whole sky. So it looks three times, at a copy made by area
// average, at one made by the bicubic, and at the first one mirrored, and what any of them calls sky is sky.
//
// Model file: safetensors, kind "sky" format 1. The last step, which adds up the network's six answers by weights, is folded into the
// convolutions that give them.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace srup {

class SkyNet {
public:
    static constexpr int kSide = 256;     // of the answer
    static constexpr int kPicture = 384;  // of what the network sees

    // Reads the file and uploads the weights to `device` (selected by the caller). Throws on another kind of file, before the
    // device is touched.
    SkyNet(const std::filesystem::path& path, int device);
    ~SkyNet();
    SkyNet(const SkyNet&) = delete;
    SkyNet& operator=(const SkyNet&) = delete;

    const std::string& id() const { return id_; }
    int device() const { return device_; }
    size_t weight_bytes() const;

    // rgb: interleaved 8-bit, stride in bytes. map: kSide x kSide values, above 0 where sky is: log(p / (1 - p)) of how sure it is.
    void find(const uint8_t* rgb, int width, int height, size_t stride, float* map);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string id_;
    int device_ = 0;
};

// The last step without the network: its answers for kPicture x kPicture pixels (before the sigmoid) as the map of find().
void sky_map(const std::vector<float>& answers, float* map);

}  // namespace srup
