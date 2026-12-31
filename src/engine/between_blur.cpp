#include "between_blur.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "common.h"
#include "device.h"
#include "step_ways.h"
#include "with_room.h"

#pragma fp_contract(off)

namespace srup {

using namespace between_passes;
using ways::half_of;
using ways::OnCard;
using ways::OnProcessor;
using ways::reach_of;

namespace {

constexpr int kSquare = 40, kPhotoSquare = 20;  // reach of the squares: 81 pixels of the first result, 41 of the photo
constexpr double kMapSigma = 2.0;               // places

// Rows from..to (the last one too) of a picture: those that something needs, cut at the picture. (What is mirrored lies among them.)
struct Rows {
    int from, to;
    int count() const { return to - from + 1; }
    Rows more(int by, int h) const { return {std::max(0, from - by), std::min(h - 1, to + by)}; }
};

// What the rows to be made need.
struct Strip {
    int from, count;
    Rows map, raw;             // places: of the map that is used, and of that before it is made smooth
    Rows spread, filtered;     // pixels of the first result: the squares, and what their filter reaches
    Rows photo_spread, photo_filtered;
    Rows blurred;              // pixels that the blur itself reaches
    Strip(int from_, int count_, int photo_h) : from(from_), count(count_) {
        const int h = 4 * photo_h, places = (photo_h + 1) / 2;
        map = {from / kPlace, std::min(places - 1, (from + count + kPlace - 2) / kPlace)};  // (a row at a place takes nothing of the next one)
        raw = map.more(reach_of(kMapSigma), places);
        spread = Rows{raw.from * kPlace, raw.to * kPlace}.more(kSquare, h);
        filtered = spread.more(kMostReach, h);
        photo_spread = Rows{raw.from * 2, raw.to * 2}.more(kPhotoSquare, photo_h);
        photo_filtered = photo_spread.more(reach_of(2), photo_h);
        blurred = Rows{from, from + count - 1}.more(reach_of(1.6), h);
    }
};

struct Sizes {  // of the memory for a strip, in bytes
    size_t input, work, cells;
    size_t all() const { return input + work + cells; }
};
constexpr size_t kPlanes = kBlurs + 5;  // of cells
Sizes sizes_of(const Strip& s, int photo_w, size_t value) {
    const size_t w = 4 * static_cast<size_t>(photo_w), places = (static_cast<size_t>(photo_w) + 1) / 2, f = sizeof(float), pw = photo_w;
    const auto up = [](size_t n) { return (n + 255) / 256 * 256; };
    Sizes r;
    r.input = up(std::max(w * 3 * value * s.filtered.count(), pw * 3 * s.photo_filtered.count()));
    const size_t looking = (3 * w * s.filtered.count() + (w + 2 * places) * s.spread.count()) * f;
    const size_t at_photo = (3 * pw * s.photo_filtered.count() + (pw + 2 * places) * s.photo_spread.count()) * f;
    r.work = up(std::max({looking, at_photo, 3 * w * (static_cast<size_t>(s.blurred.count()) + s.count) * f}));
    r.cells = up(kPlanes * places * s.raw.count() * f);
    return r;
}

// How sharp a picture is at the places `raw`, had it been blurred by `blur`. light: its rows `filtered`; work: three planes of them.
template <typename Way>
void sharpness(Way& way, const float* light, int w, int h, Rows filtered, Rows spread, Rows raw, int step, int square, double blur, float* work, float* two, float* out) {
    const int places = (w + step - 1) / step;
    const size_t n = static_cast<size_t>(w) * filtered.count(), lines = static_cast<size_t>(places) * spread.count(), cells = static_cast<size_t>(places) * raw.count();
    float *const g = work, *const d = g + n, *const l = d + n, *const sum = l + static_cast<size_t>(w) * spread.count(), *const squares = sum + lines;
    const float share = static_cast<float>(1.0 / ((2.0 * square + 1) * (2.0 * square + 1)));
    for (int i = 0; i < 2; ++i) {
        const double own = i ? 4 : 1;  // sigma 1 and 2, squared
        const Half k = half_of(std::sqrt(own + blur * blur), own);
        way.each(Across{k, light, g, d, w}, w, filtered.count());
        way.each(Down{k, g, d, l, w, h, filtered.from, spread.from}, w, spread.count());
        way.each(Sums{l, sum, squares, w, places, step, square}, places, spread.count());
        way.each(Spread{sum, squares, two + i * cells, places, step, square, h, spread.from, raw.from, share}, places, raw.count());
    }
    way.each(Ratio{two, two + cells, out, places}, places, raw.count());
}

template <typename Way>
void strip_with(Way& way, const BetweenBlur& b, const Strip& s, const Sizes& sizes, char* room) {
    const int w = 4 * b.photo_w, h = 4 * b.photo_h, places = (b.photo_w + 1) / 2, map_h = (b.photo_h + 1) / 2;
    char* const input = room;
    float *const work = reinterpret_cast<float*>(room + sizes.input), *const has = reinterpret_cast<float*>(room + sizes.input + sizes.work);
    const size_t cells = static_cast<size_t>(places) * s.raw.count();
    float *const want = has + kBlurs * cells, *const one = want + cells, *const two = one + cells, *const map = two + 2 * cells;
    {
        const size_t row = static_cast<size_t>(b.photo_w) * 3;
        way.up(input, b.photo + s.photo_filtered.from * row, row * s.photo_filtered.count());
        way.each(Light8{reinterpret_cast<uint8_t*>(input), work, b.photo_w}, b.photo_w, s.photo_filtered.count());
        sharpness(way, work, b.photo_w, b.photo_h, s.photo_filtered, s.photo_spread, s.raw, 2, kPhotoSquare, 0, work + static_cast<size_t>(b.photo_w) * s.photo_filtered.count(), two, want);
    }
    const size_t row = static_cast<size_t>(w) * 3;
    const auto look = [&](const auto* pixels, auto light) {
        way.up(input, pixels + (s.filtered.from - b.top) * row, row * s.filtered.count() * sizeof(*pixels));
        way.each(light, w, s.filtered.count());
    };
    if (b.bytes) look(b.bytes, Light8{reinterpret_cast<uint8_t*>(input), work, w});
    else look(b.floats, LightF{reinterpret_cast<float*>(input), work, w});
    for (int i = 0; i < kBlurs; ++i)
        sharpness(way, work, w, h, s.filtered, s.spread, s.raw, kPlace, kSquare, 1.0 + 0.2 * i, work + static_cast<size_t>(w) * s.filtered.count(), two, has + i * cells);
    way.each(Needed{has, want, one, places, cells}, places, s.raw.count());
    const Half smooth = half_of(kMapSigma);
    way.each(SmoothAcross{smooth, one, two, places}, places, s.raw.count());
    way.each(SmoothDown{smooth, two, map, places, map_h, s.raw.from, s.map.from}, places, s.map.count());

    std::vector<float> here(static_cast<size_t>(places) * s.map.count());
    way.down(here.data(), map, here.size() * sizeof(float));
    if (b.map)
        for (int p = s.map.from; p <= s.map.to; ++p)
            if (const int y = p * kPlace; y >= s.from && y < s.from + s.count)
                std::copy_n(here.data() + static_cast<size_t>(p - s.map.from) * places, places, b.map + static_cast<size_t>(p - (b.from + kPlace - 1) / kPlace) * places);
    const auto [least_, most_] = std::minmax_element(here.begin(), here.end());
    const double lo = (*least_ - 1.0) * 5, hi = (*most_ - 1.0) * 5;

    float *const across = work, *const sum = across + row * s.blurred.count();
    way.zero(sum, row * s.count * sizeof(float));
    const size_t skip = static_cast<size_t>(s.blurred.from - s.filtered.from) * row;
    for (int i = 0; i < kPictures; ++i) {
        if (i > hi + 1.01 || i < lo - 1.01) continue;  // nothing takes any of it
        const Half k = half_of(1.0 + 0.2 * i);
        if (b.bytes) way.each(BlurAcross<uint8_t>{k, reinterpret_cast<uint8_t*>(input) + skip, across, w}, 3 * w, s.blurred.count());
        else way.each(BlurAcross<float>{k, reinterpret_cast<float*>(input) + skip, across, w}, 3 * w, s.blurred.count());
        way.each(BlurDown{k, Take{map, places, map_h, s.map.from, i}, across, sum, w, h, s.blurred.from, s.from}, 3 * w, s.count);
    }
    way.each(Bytes{sum, reinterpret_cast<uint8_t*>(across), 3 * w}, 3 * w, s.count);
    way.down(b.out + (s.from - b.from) * row, across, row * s.count);
}

size_t room_for(const BetweenBlur& b, int rows) {
    size_t most = 0;  // (the strips at the edges need less, but the last one may begin anywhere)
    for (int from = b.from; from < b.from + b.count; from += rows)
        most = std::max(most, sizes_of(Strip(from, std::min(rows, b.from + b.count - from), b.photo_h), b.photo_w, b.bytes ? 1 : 4).all());
    return most;
}

template <typename Way>
void strips_with(Way& way, const BetweenBlur& b, int rows, char* room, const std::atomic<int>* cancel) {
    for (int from = b.from; from < b.from + b.count; from += rows) {
        check_cancel(cancel);
        const Strip s(from, std::min(rows, b.from + b.count - from), b.photo_h);
        strip_with(way, b, s, sizes_of(s, b.photo_w, b.bytes ? 1 : 4), room);
    }
}

constexpr int kLeastRows = 64;  // of a strip on the card

}  // namespace

void between_blur(const BetweenBlur& b, const std::atomic<int>* cancel) {
    constexpr int rows = 512;
    const std::unique_ptr<char[]> room(new char[room_for(b, rows)]);
    OnProcessor way;
    strips_with(way, b, rows, room.get(), cancel);
}

void between_blur_on(int device, const BetweenBlur& b, const std::atomic<int>* cancel, size_t most_bytes) {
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
    DeviceBuffer room;
    Stream stream;  // ends before the memory goes
    SRUP_CUDA(cudaStreamCreateWithFlags(&stream.s, cudaStreamNonBlocking));
    constexpr size_t kLikes = size_t{384} << 20;
    const size_t most = most_bytes ? most_bytes : kLikes;
    int rows = 2048;
    while (rows > kLeastRows && room_for(b, rows) > most) rows /= 2;
    for (;; rows /= 2) {
        try {
            const size_t bytes = room_for(b, rows);
            with_room(device, stream.s, [&] { room.alloc(bytes); });
            noted.bytes = static_cast<long long>(room.bytes());
            add_other_bytes(device, noted.bytes);
            break;
        } catch (const DeviceOutOfMemory&) {
            if (rows <= kLeastRows) throw;
            cudaGetLastError();
        }
    }
    OnCard way{stream.s};
    strips_with(way, b, rows, room.as<char>(), cancel);
}

}  // namespace srup
