// FinishCard::mask (finish_card.h): one step of the masks of strokes.
#include <algorithm>
#include <cmath>

#include "common.h"
#include "finish_beside.h"
#include "finish_card.h"
#include "finish_kernels.h"
#include "match_kernels.h"
#include "with_room.h"

namespace srup {

using namespace finish;

void FinishCard::mask(srup_mask_step& q) {
    const int w = q.width, h = q.height;
    const size_t n = static_cast<size_t>(w) * h;
    const auto need = [](bool there) {
        if (!there) throw std::invalid_argument("srup_mask_do: something is missing");
    };
    Beside b(plane_at(0), room_.bytes() - kTables * sizeof(float), stream_);
    const auto sent = [&](const auto* v, size_t count) {
        auto* const to = b.room<std::remove_const_t<std::remove_pointer_t<decltype(v)>>>(count);
        b.send(to, v, count, count, 1);
        return to;
    };
    const auto each = [&](const auto& step) { run(step, w, h, stream_); };
    const auto fetch = [&](auto* to, const auto* from, size_t count) {
        if (to) SRUP_CUDA(cudaMemcpyAsync(to, from, count * sizeof(*to), cudaMemcpyDeviceToHost, stream_));
    };
    // The square of the way to the nearest pixel that is on, right up to `reach`, larger than its square beyond.
    float* const across = q.kind == SRUP_MASK_FAR || q.kind == SRUP_MASK_CLOSE || q.kind == SRUP_MASK_FADE || q.kind == SRUP_MASK_EDGES ? b.room<float>(n) : nullptr;
    const auto way = [&](const uint8_t* on, float* to, double reach) {
        const int r = static_cast<int>(std::ceil(reach)) + 1;
        match::run(match::AcrossTo{on, across, w, r}, w, h, stream_);
        match::run(match::DownTo{across, to, w, h, r}, w, h, stream_);
    };
    const auto around = [&](uint8_t* on) {  // the steps numbers[0..3]: so many pixels more, or, below 0, less
        uint8_t* other = b.room<uint8_t>(n);
        for (int k = 0; k < 4; ++k)
            for (int i = 0; i < std::abs(static_cast<int>(q.numbers[k])); ++i) each(Around{on, other, w, h, q.numbers[k] < 0}), std::swap(on, other);
        return on;
    };
    try {
        switch (q.kind) {
            case SRUP_MASK_VOTES: {
                constexpr int kSide = 256;
                need(q.plane && q.out_mask);
                uint8_t* const on = b.room<uint8_t>(n);
                each(Votes{sent(q.plane, static_cast<size_t>(kSide) * kSide), on, kSide, w, h, static_cast<float>(q.numbers[4])});
                fetch(q.out_mask, around(on), n);
                break;
            }
            case SRUP_MASK_AROUND: {
                need(q.mask && q.out_mask);
                fetch(q.out_mask, around(sent(q.mask, n)), n);
                break;
            }
            case SRUP_MASK_FAR: {
                need(q.mask && q.out_mask);
                float* const to = b.room<float>(n);
                uint8_t* const out = b.room<uint8_t>(n);
                way(sent(q.mask, n), to, q.numbers[0]);
                each(Beyond{to, out, w, static_cast<float>(q.numbers[0] * q.numbers[0])});
                fetch(q.out_mask, out, n);
                break;
            }
            case SRUP_MASK_CLOSE: {
                need(q.mask && q.out_mask);
                float* const to = b.room<float>(n);
                uint8_t *const out = b.room<uint8_t>(n), *const back = b.room<uint8_t>(n);
                const float r2 = static_cast<float>(q.numbers[0] * q.numbers[0]);
                way(sent(q.mask, n), to, q.numbers[0]), each(Beyond{to, out, w, r2});
                way(out, to, q.numbers[0]), each(Beyond{to, back, w, r2});
                fetch(q.out_mask, back, n);
                break;
            }
            case SRUP_MASK_FADE: {
                need(q.mask && q.out);
                float *const to = b.room<float>(n), *const out = b.room<float>(n);
                way(sent(q.mask, n), to, q.numbers[0]);
                each(Fade{to, out, w, static_cast<float>(q.numbers[0])});
                fetch(q.out, out, n);
                break;
            }
            case SRUP_MASK_CHANGE: {
                need(q.plane && q.out);
                changed_ = 0;
                if (moved_.bytes() < 5 * n * sizeof(float)) {
                    add_other_bytes(device_, -static_cast<long long>(moved_.bytes()));
                    moved_.free();
                    with_room(device_, stream_, [&] { moved_.alloc(5 * n * sizeof(float)); });
                    add_other_bytes(device_, static_cast<long long>(moved_.bytes()));
                }
                float *const v = moved_.as<float>(), *const mid = b.room<float>(n);
                SRUP_CUDA(cudaMemcpyAsync(v, q.plane, 4 * n * sizeof(float), cudaMemcpyHostToDevice, stream_));
                const double sigma = q.numbers[0];
                SmoothTo s{};
                s.w = w, s.h = h, s.reach = std::max(1, static_cast<int>(std::lround(4 * sigma)));
                need(s.reach <= kSmoothTaps);
                double sum = 0;
                for (int i = 0; i <= s.reach; ++i) sum += (i ? 2 : 1) * (s.k[i] = static_cast<float>(std::exp(-0.5 * i * i / (sigma * sigma))));
                for (float& k : s.k) k = static_cast<float>(k / sum);
                for (int i = 0; i < 4; ++i) {
                    s.v = v + i * n, s.out = mid, s.down = true, each(s);
                    s.v = mid, s.out = v + i * n, s.down = false, each(s);
                }
                each(Moved{v, n, w});
                fetch(q.out, v, 5 * n);
                break;
            }
            case SRUP_MASK_COUNTS: {
                need(q.mask && q.other && q.out_mask && q.out_other);
                if (!q.kept || q.kept != changed_ || changed_w_ != w || changed_h_ != h) throw std::invalid_argument("srup_mask_do: that change is not there any more");
                const double* const k = q.numbers;
                const auto f = [&](int i) { return static_cast<float>(k[i]); };
                uint8_t *const same = b.room<uint8_t>(n), *const counts = b.room<uint8_t>(n);
                each(Counts{moved_.as<float>(), n, sent(q.mask, n), sent(q.other, n), same, counts, w, k[0] != 0, k[1], k[2], f(3), f(4), f(5), f(6), f(7), f(8), f(9), f(10), f(11)});
                fetch(q.out_other, same, n), fetch(q.out_mask, counts, n);
                break;
            }
            case SRUP_MASK_SQUARE: {
                need(q.plane && q.out);
                float *const v = sent(q.plane, n), *const mid = b.room<float>(n);
                const int r = static_cast<int>(q.numbers[0]);
                const bool most = q.numbers[1] != 0;
                need(r >= 0 && r <= 64);
                each(SquareTo{v, mid, w, h, r, false, most}), each(SquareTo{mid, v, w, h, r, true, most});
                fetch(q.out, v, n);
                break;
            }
            case SRUP_MASK_EDGES: {
                need(q.plane && q.mask && q.out);
                const int r = static_cast<int>(q.numbers[0]);
                need(r >= 1 && r <= 256);
                const float* const rgb = sent(q.plane, 3 * n);
                const uint8_t* const on = sent(q.mask, n);
                uint8_t* const off = b.room<uint8_t>(n);
                float *const outside = b.room<float>(n), *const inside = b.room<float>(n), *const v = b.room<float>(13 * n), *const mid = b.room<float>(n);
                const auto mean = [&](int planes) {
                    for (int i = 0; i < planes; ++i) each(BoxTo{v + i * n, mid, w, h, r, false}), each(BoxTo{mid, v + i * n, w, h, r, true});
                };
                each(Products{rgb, on, v, n, w}), mean(13), each(Solve{v, n, w}), mean(4);
                match::run(match::Not{on, off, w}, w, h, stream_);
                way(on, outside, r), way(off, inside, r);
                each(Outline{v, rgb, outside, inside, mid, n, w, static_cast<float>(r) * static_cast<float>(r)});
                fetch(q.out, mid, n);
                break;
            }
            default: need(false);
        }
        SRUP_CUDA(cudaStreamSynchronize(stream_));
    } catch (...) {
        cudaStreamSynchronize(stream_);  // nothing may write there any more
        throw;
    }
    if (q.kind == SRUP_MASK_CHANGE) changed_ = q.kept = ++changes_, changed_w_ = w, changed_h_ = h;
}

}  // namespace srup
