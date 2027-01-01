#include "picture_resize.h"

#include <algorithm>
#include <vector>

#include "common.h"
#include "device.h"
#include "with_room.h"

namespace srup {
namespace {

size_t up(size_t n) { return (n + 255) / 256 * 256; }

struct Strip {  // of the result: rows at..at + count, made of the picture's rows from..to
    int at, count, from, to;
    Strip(const PictureResize& r, int at_, int count_) : at(at_), count(count_), from(r.height), to(0) {
        for (int y = at; y < at + count; ++y) from = std::min(from, r.down.first[y]), to = std::max(to, r.down.first[y] + r.down.taps[y]);
    }
    size_t in(const PictureResize& r) const { return up(static_cast<size_t>(to - from) * r.width * r.channels); }
    size_t mid(const PictureResize& r) const { return up(static_cast<size_t>(to - from) * r.across.count * r.channels); }
    size_t all(const PictureResize& r) const { return in(r) + mid(r) + up(static_cast<size_t>(count) * r.across.count * r.channels); }
};

size_t room_for(const PictureResize& r, int rows) {
    size_t most = 0;
    for (int at = 0; at < r.down.count; at += rows) most = std::max(most, Strip(r, at, std::min(rows, r.down.count - at)).all(r));
    return most;
}

void put(std::vector<int>& all, const PictureResizeSide& s) {  // first, taps, start, weights
    all.insert(all.end(), s.first, s.first + s.count);
    all.insert(all.end(), s.taps, s.taps + s.count);
    int start = 0;
    for (int i = 0; i < s.count; ++i) all.push_back(start), start += s.taps[i];
    all.insert(all.end(), s.weights, s.weights + start);
}
picture_resize_steps::Taps at(const int* p, int n) { return {p, p + n, p + 2 * static_cast<size_t>(n), p + 3 * static_cast<size_t>(n)}; }

}  // namespace

void picture_resize_on(int device, const PictureResize& r, size_t most_bytes) {
    struct Stream {
        cudaStream_t s = nullptr;
        ~Stream() {
            if (s) cudaStreamSynchronize(s), cudaStreamDestroy(s);
        }
    };
    struct Noted {  // for the figures of the memory beside the upscaler
        int device;
        long long bytes = 0;
        ~Noted() { add_other_bytes(device, -bytes); }
    } noted{device};
    std::vector<int> taps;
    put(taps, r.across);
    const size_t second = taps.size();
    put(taps, r.down);
    const size_t taps_bytes = up(taps.size() * sizeof(int)), most = most_bytes ? most_bytes : size_t{256} << 20;
    DeviceBuffer room;
    Stream stream;  // ends before the memory goes
    SRUP_CUDA(cudaStreamCreateWithFlags(&stream.s, cudaStreamNonBlocking));
    int rows = r.down.count;
    while (rows > 1 && room_for(r, rows) > most) rows = (rows + 1) / 2;
    for (;; rows = (rows + 1) / 2) {
        try {
            const size_t bytes = taps_bytes + room_for(r, rows);
            with_room(device, stream.s, [&] { room.alloc(bytes); });
            noted.bytes = static_cast<long long>(room.bytes());
            add_other_bytes(device, noted.bytes);
            break;
        } catch (const DeviceOutOfMemory&) {
            if (rows <= 1) throw;
            cudaGetLastError();
        }
    }
    SRUP_CUDA(cudaMemcpyAsync(room.as<int>(), taps.data(), taps.size() * sizeof(int), cudaMemcpyHostToDevice, stream.s));
    const picture_resize_steps::Taps across = at(room.as<int>(), r.across.count), down = at(room.as<int>() + second, r.down.count);
    const size_t row_in = static_cast<size_t>(r.width) * r.channels, row_out = static_cast<size_t>(r.across.count) * r.channels;
    for (int y = 0; y < r.down.count; y += rows) {
        const Strip s(r, y, std::min(rows, r.down.count - y));
        uint8_t *const in = room.as<uint8_t>() + taps_bytes, *const mid = in + s.in(r), *const out = mid + s.mid(r);
        SRUP_CUDA(cudaMemcpy2DAsync(in, row_in, r.in + s.from * r.stride, r.stride, row_in, s.to - s.from, cudaMemcpyHostToDevice, stream.s));
        picture_resize_steps::across(in, mid, across, static_cast<int>(row_in), r.across.count, s.to - s.from, r.channels, stream.s);
        picture_resize_steps::down(mid, out, down, static_cast<int>(row_out), s.count, s.from, y, stream.s);
        SRUP_CUDA(cudaMemcpyAsync(r.out + static_cast<size_t>(y) * row_out, out, row_out * s.count, cudaMemcpyDeviceToHost, stream.s));
        SRUP_CUDA(cudaStreamSynchronize(stream.s));
    }
}

}  // namespace srup
