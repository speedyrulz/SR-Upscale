// The blur between two passes that follows the photo (srup.h, srup_between_blur), on a card and on the processor; the arithmetic of both is between_math.h's.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace srup {

struct BetweenBlur {
    const uint8_t* photo = nullptr;  // what the first pass got, RGB
    int photo_w = 0, photo_h = 0;
    const uint8_t* bytes = nullptr;  // the first result, 4 * photo_w wide: this, or
    const float* floats = nullptr;   // this, 0..1
    int top = 0, rows = 0;           // its rows that are here
    int from = 0, count = 0;         // those to be made
    uint8_t* out = nullptr;
    float* map = nullptr;  // a row of ceil(photo_w / 2) values for each 8th row of the whole picture among those made; or none
};
constexpr int kBetweenReach = 122;  // rows that are needed above and below those to be made

// In strips, which `cancel` is asked before. When it throws, `out` may hold a part.
void between_blur(const BetweenBlur& b, const std::atomic<int>* cancel);
// On the thread's current device, which is `device`; with a stream and memory of its own during the call. Where there is no room for a strip it takes smaller
// ones; DeviceOutOfMemory: not even for the smallest. `most_bytes`: a strip has no more, for tests; 0: as it likes.
void between_blur_on(int device, const BetweenBlur& b, const std::atomic<int>* cancel, size_t most_bytes = 0);

}  // namespace srup
