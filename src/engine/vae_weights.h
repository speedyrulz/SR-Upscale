// The VAE's convolution weights in the order and the 16 bits the card takes, a filter at a time on several threads. No CUDA calls.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "common.h"
#include "safetensors.h"

namespace srup {

struct Weights16 {
    std::unique_ptr<uint16_t[]> v;
    size_t n = 0;
};

// [K, C, R, S] (or [K, C]) of the file to [K, R, S, C], K and C filled up with zeros to a multiple of 8. f16: each value rounded once to FP16; else to BF16.
Weights16 conv_weights(const SafeTensors& st, const TensorInfo& t, bool f16);
// A 3x3 convolution after nearest 2x upsampling as the 4x4 kernel of a stride-2 transposed convolution (vae.cpp, upconv): [C, 4, 4, K].
// w: the file's values, already in BF16 unless f16.
Weights16 upconv_weights(const float* w, int K, int C, bool f16, const CancelFlag& cancel);

}  // namespace srup
