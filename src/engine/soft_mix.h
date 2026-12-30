// Soft parts of a 4x result (srup.h, "soft parts"): how blurred a picture is, where a 4x result is much sharper than the 2x one, and the 2x pixels
// laid over it. On a card (SoftCard) and on the processor; the arithmetic of both is soft_math.h's, so they give the same bits.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "soft_math.h"

namespace srup {

// What a comparison finds out: a value for each cell of 4 x 4 pixels of the 2x result.
struct SoftSeen {
    std::vector<float> mask, blur_twice, blur_large, detail, means;  // means: 3 for each cell
    float grain = 0.0f;
};

// The pictures of all calls: RGB 0..1, interleaved, `stride` floats from one row to the next. What the sizes must be, the caller has checked.
std::vector<float> soft_blur(const float* rgb, size_t stride, int w, int h, int unit);
SoftSeen soft_compare(const float* twice, size_t twice_stride, const float* large, size_t large_stride, int w, int h);
// The piece of `lay`, w x h pixels of the 4x result. When it throws, nothing of the piece has changed. Several threads.
void soft_lay(const soft::Lay& lay, int w, int h);

// The same on a card. blur and compare are for one thread at a time and wait for the growth gate; lay is for one thread at a time too, but it may run
// beside them: it has a stream and memory of its own, allocated here, and waits for no gate.
class SoftCard {
public:
    explicit SoftCard(int device);  // the thread's current device
    ~SoftCard();
    int device() const { return device_; }
    std::vector<float> blur(const float* rgb, size_t stride, int w, int h, int unit);
    SoftSeen compare(const float* twice, size_t twice_stride, const float* large, size_t large_stride, int w, int h);
    void lay(const soft::Lay& lay, int w, int h);

private:
    struct Impl;
    int device_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace srup
