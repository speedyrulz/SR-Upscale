// The skin finder: Google's MediaPipe "selfie multiclass 256x256" (Apache-2.0; six classes: background, hair, body skin,
// face skin, clothes, others), run over a picture's copy of 1024 pixels in windows of 512 and of 320, so that it finds
// small people too. Weights in FP16, arithmetic in float32 on a CUDA device, a few windows at a time; about 55 MB of
// working memory per window, held only during a call.
//
// Model file: safetensors, kind "skin-finder" format 1. What is linear in the original is folded into fewer matrices.
#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>

#include "skin_tones.h"

namespace srup {

class SkinFinder {
public:
    // Reads the file and uploads the weights to `device` (selected by the caller). Throws on another kind of file.
    SkinFinder(const std::filesystem::path& path, int device);
    ~SkinFinder();
    SkinFinder(const SkinFinder&) = delete;
    SkinFinder& operator=(const SkinFinder&) = delete;

    const std::string& id() const { return id_; }
    const std::string& name() const { return name_; }
    int device() const { return device_; }
    size_t weight_bytes() const;

    // rgb: interleaved float32, the finished picture at any size.
    SkinMap find(const float* rgb, int w, int h);
    struct LastRun {
        int windows = 0, batch = 0;
        size_t working = 0;  // bytes on the card beside the weights
        double milliseconds = 0;
    };
    const LastRun& last() const { return last_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string id_, name_;
    int device_ = 0;
    LastRun last_;
};

}  // namespace srup
