// What the color steps on the card (finish_colors.h) need beside the picture, and how it gets there.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <vector>

#include "adapter_fields.h"
#include "cielab.h"
#include "common.h"
#include "device.h"
#include "finish_colors.h"

namespace srup::finish {

inline Lab lab_numbers() {
    Lab l;
    std::copy_n(kLab.minv, 9, l.minv);
    return l;
}
inline Curve curve_of(const RestoreCurve& c) {
    Curve r{c.points, {}, {}};
    std::copy_n(c.x, kMaxCurve, r.x), std::copy_n(c.y, kMaxCurve, r.y);
    return r;
}

// Sends what a step needs, one after the other; the next step begins anew.
class Beside {
public:
    Beside(void* at, size_t bytes, cudaStream_t s) : at_(static_cast<char*>(at)), left_(bytes), s_(s) {}
    template <typename T>
    T* room(size_t n) {
        const size_t bytes = (n * sizeof(T) + 255) / 256 * 256;
        if (bytes > left_) throw DeviceOutOfMemory("the final adjustments: a color step needs more", bytes, left_);
        T* const p = reinterpret_cast<T*>(at_);
        at_ += bytes, left_ -= bytes;
        return p;
    }
    // w x h values of a plane with rows of `row`
    template <typename T>
    void send(T* to, const T* from, size_t row, size_t w, size_t h) {
        SRUP_CUDA(cudaMemcpy2DAsync(to, w * sizeof(T), from, row * sizeof(T), w * sizeof(T), h, cudaMemcpyHostToDevice, s_));
    }
    template <typename T>
    const T* sent(const std::vector<T>& v) {
        T* const p = room<T>(v.size());
        send(p, v.data(), v.size(), v.size(), 1);
        return p;
    }
    // The part of `planes` planes that w x h pixels from `x`, `y` of the whole picture on look at.
    Fields fields(const float* v, int fw, int fh, int planes, const FieldRect& r, int w, int h) {
        Side across{fw, r.full_w, r.x, 0}, down{fh, r.full_h, r.y, 0};
        int x0, x1, y0, y1, none;
        float f;
        across(0, x0, none, f), across(w - 1, none, x1, f), down(0, y0, none, f), down(h - 1, none, y1, f);
        across.from = x0, down.from = y0;
        const size_t pw = static_cast<size_t>(x1 - x0) + 1, ph = static_cast<size_t>(y1 - y0) + 1;
        float* const to = room<float>(pw * ph * planes);
        for (int c = 0; c < planes; ++c) send(to + c * pw * ph, v + (static_cast<size_t>(c) * fh + y0) * fw + x0, fw, pw, ph);
        return {to, static_cast<int>(pw), pw * ph, across, down};
    }

private:
    char* at_;
    size_t left_;
    cudaStream_t s_;
};

}  // namespace srup::finish
