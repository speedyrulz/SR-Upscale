// FinishCard::paint (finish_card.h): the photo with its colors on it.
#include <algorithm>
#include <cstring>
#include <thread>

#include "colorize_apply.h"
#include "common.h"
#include "finish_beside.h"
#include "finish_card.h"
#include "finish_kernels.h"
#include "parallel.h"

namespace srup {

using namespace finish;

namespace {

// One pixel as the processor makes it.
void exactly(const PhotoPaint& p, int x, int y, int w, int h, uint8_t* out) {
    const size_t i = (static_cast<size_t>(y) * w + x) * 3;
    float q[3];
    for (int c = 0; c < 3; ++c) q[c] = p.bytes ? p.bytes[i + c] / 255.0f : p.deep ? p.deep[i + c] / 65535.0f : p.values[i + c];
    if (p.grey) PaintPhoto::mean(q);
    if (p.lighter) lighten_step(*p.lighter, {q, 3, 1, 1, x, y, w, h})(0, 0);
    PaintPhoto::mean(q);
    if (p.light) paint_tones_at(p.light, p.fields_w, p.fields_h, p.curve, p.to, q, x, y, w, h);
    colorize_at(p.fields, p.fields_w, p.fields_h, p.strength, q, x, y, w, h);
    for (int c = 0; c < 3; ++c) out[i + c] = static_cast<uint8_t>(std::clamp(q[c] * 255.0f + 0.5f, 0.0f, 255.0f));
}

}  // namespace

void FinishCard::paint(const PhotoPaint& p, int w, int h, uint8_t* out, size_t most_pixels) {
    const size_t value = p.bytes ? 1 : p.deep ? 2 : 4, fields = static_cast<size_t>(p.fields_w) * p.fields_h * (p.light ? 3 : 2) * sizeof(float);
    const size_t light = p.lighter ? p.lighter->cells.size() * sizeof(float) + p.lighter->pieces.size() * sizeof(match::LightPiece) : 0;
    const size_t room = room_.bytes() - kTables * sizeof(float), beside = fields + light + 8192, each = 3 * value + 4;  // of a pixel: in, out, unsure
    if (beside >= room || (room - beside) / each < static_cast<size_t>(w)) throw DeviceOutOfMemory("a photo and its colors: no room", beside + each * w, room);
    size_t pixels = (room - beside) / each;
    if (most_pixels) pixels = std::clamp<size_t>(most_pixels, w, pixels);
    const int rows = static_cast<int>(std::min<size_t>(pixels / w, h));
    const auto strips = [&] {
        for (int y = 0; y < h; y += rows) {
            const int n = std::min(rows, h - y);
            const size_t first = static_cast<size_t>(y) * w * 3, count = static_cast<size_t>(n) * w;
            Beside b(plane_at(0), room, stream_);
            PaintPhoto s{};
            if (p.bytes) {
                uint8_t* const v = b.room<uint8_t>(3 * count);
                b.send(v, p.bytes + first, 3 * count, 3 * count, 1), s.bytes = v;
            } else if (p.deep) {
                uint16_t* const v = b.room<uint16_t>(3 * count);
                b.send(v, p.deep + first, 3 * count, 3 * count, 1), s.deep = v;
            } else {
                float* const v = b.room<float>(3 * count);
                b.send(v, p.values + first, 3 * count, 3 * count, 1), s.values = v;
            }
            s.w = w, s.grey = p.grey, s.strength = p.strength;
            s.out = b.room<uint8_t>(3 * count), s.unsure = b.room<uint8_t>(count);
            const FieldRect r{0, y, w, n, w, h};
            s.ab = b.fields(p.fields, p.fields_w, p.fields_h, 2, r, w, n);
            s.tones.lab = lab_numbers();
            if (p.light && p.to != 0.0f) s.toned = true, s.tones.to = p.to, s.tones.light = b.fields(p.light, p.fields_w, p.fields_h, 1, r, w, n), s.tones.curve = curve_of(p.curve);
            if (p.lighter && !p.lighter->pieces.empty()) {
                s.lighter = true;
                s.light = lighten_step(*p.lighter, {nullptr, 0, w, n, 0, y, w, h});
                s.light.cells = b.sent(p.lighter->cells), s.light.pieces = b.sent(p.lighter->pieces);
            }
            run(s, w, n, stream_);
            if (unsure_.size() < count) unsure_.resize(count);
            SRUP_CUDA(cudaMemcpyAsync(out + first, s.out, 3 * count, cudaMemcpyDeviceToHost, stream_));
            SRUP_CUDA(cudaMemcpyAsync(unsure_.data(), s.unsure, count, cudaMemcpyDeviceToHost, stream_));
            SRUP_CUDA(cudaStreamSynchronize(stream_));
            parallel_strided(n, static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u)), [&](int k) {
                const uint8_t* const row = unsure_.data() + static_cast<size_t>(k) * w;
                for (const uint8_t* at = row; (at = static_cast<const uint8_t*>(std::memchr(at, 1, row + w - at))) != nullptr;)
                    if (exactly(p, static_cast<int>(at - row), y + k, w, h, out); ++at == row + w) break;
            });
        }
    };
    try {
        strips();
    } catch (...) {
        cudaStreamSynchronize(stream_);  // nothing may write there any more
        throw;
    }
}

}  // namespace srup
