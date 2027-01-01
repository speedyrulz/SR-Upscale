// Resizing of 8-bit pictures on the card (srup.h, srup_resize8): the sums of the application's ResampleBox8 in the same whole numbers, so the same bytes.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace srup {

struct PictureResizeSide {  // for each pixel of the result along one side: the pixels it is made of
    int count = 0;
    const int32_t* first = nullptr;
    const int32_t* taps = nullptr;
    const int32_t* weights = nullptr;  // those of all, one after another, in 1 / 2^22
};
struct PictureResize {
    const uint8_t* in = nullptr;
    size_t stride = 0;
    int width = 0, height = 0, channels = 0;
    PictureResizeSide across, down;
    uint8_t* out = nullptr;  // rows without a gap
};

// On the thread's current device, which is `device`, in strips, with a stream and memory of its own during the call. Where there is no room for a strip it
// takes smaller ones; DeviceOutOfMemory: not even for a row. `most_bytes`: a strip has no more unless it is one row; 0: up to about 256 MB.
void picture_resize_on(int device, const PictureResize& r, size_t most_bytes);

namespace picture_resize_steps {
struct Taps {
    const int *first, *count, *start, *weights;  // start: where a pixel's weights begin
};
// in: rows of `row` bytes, w x h pixels are made. Down: `in` begins at the picture's row `from`, and the first row made is `at` of the result.
void across(const uint8_t* in, uint8_t* out, Taps t, int row, int w, int h, int channels, cudaStream_t s);
void down(const uint8_t* in, uint8_t* out, Taps t, int row, int h, int from, int at, cudaStream_t s);
}  // namespace picture_resize_steps

}  // namespace srup
