#include "soft_mix.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <thread>

#include "common.h"
#include "device.h"
#include "parallel.h"
#include "soft_kernels.h"
#include "with_room.h"

#pragma fp_contract(off)

namespace srup {

using namespace soft;

namespace {

int most_threads() { return std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 8); }

// ---- blur and compare: the same steps in the same order, on the card or on the processor --------------------------------------------------------

struct OnCard {  // up and down return when the copy is done: whatever fails later, no copy goes on in memory of the host that is gone
    cudaStream_t s;
    DeviceBuffer room;
    float* take(size_t n) {
        room.alloc(n * sizeof(float));
        return room.as<float>();
    }
    template <typename Step>
    void each(const Step& step, int w, int h) { run(step, w, h, s); }
    void up(float* to, const float* from, size_t stride, int w, int h) {
        SRUP_CUDA(cudaMemcpy2DAsync(to, static_cast<size_t>(w) * 12, from, stride * 4, static_cast<size_t>(w) * 12, h, cudaMemcpyHostToDevice, s));
        SRUP_CUDA(cudaStreamSynchronize(s));
    }
    void zero(float* p, size_t n) { SRUP_CUDA(cudaMemsetAsync(p, 0, n * sizeof(float), s)); }
    void down(std::vector<float>& to, const float* from, size_t n) {
        to.resize(n);
        if (!n) return;
        SRUP_CUDA(cudaMemcpyAsync(to.data(), from, n * sizeof(float), cudaMemcpyDeviceToHost, s));
        SRUP_CUDA(cudaStreamSynchronize(s));
    }
};

struct OnProcessor {
    std::vector<float> room;
    float* take(size_t n) {
        room.resize(n);
        return room.data();
    }
    template <typename Step>
    void each(const Step& step, int w, int h) {
        const auto row = [&](int y) {
            for (int x = 0; x < w; ++x) step(x, y);
        };
        parallel_strided(h, static_cast<size_t>(w) * h < 8192 ? 1 : most_threads(), row);
    }
    void up(float* to, const float* from, size_t stride, int w, int h) {
        for (int y = 0; y < h; ++y) std::memcpy(to + static_cast<size_t>(y) * w * 3, from + y * stride, static_cast<size_t>(w) * 12);
    }
    void zero(float* p, size_t n) { std::fill_n(p, n, 0.0f); }
    void down(std::vector<float>& to, const float* from, size_t n) { to.assign(from, from + n); }
};

// A Gaussian of `sigma`, or its slope.
Taps taps_of(double sigma, bool slope = false) {
    Taps t;
    t.reach = std::max(1, static_cast<int>(std::ceil(3.5 * sigma)));
    SRUP_REQUIRE(2 * t.reach + 1 <= kMostTaps, "soft parts: a Gaussian too wide");
    double k[kMostTaps], sum = 0.0;
    for (int i = -t.reach; i <= t.reach; ++i) sum += k[i + t.reach] = std::exp(-0.5 * (i / sigma) * (i / sigma));
    for (int i = -t.reach; i <= t.reach; ++i) t.k[i + t.reach] = static_cast<float>(k[i + t.reach] / sum * (slope ? i / (sigma * sigma) : 1.0));
    return t;
}
// `between_` takes the first pass; all pictures w x h, none of them another
template <typename Way>
void blurred(Way& way, const float* in, float* between_, float* out, int w, int h, double sigma, bool nothing = false) {
    const Taps t = taps_of(sigma);
    way.each(Filter{t, in, between_, w, h, false, nothing}, w, h);
    way.each(Filter{t, between_, out, w, h, true, nothing}, w, h);
}
template <typename Way>
void slopes(Way& way, const float* in, float* between_, float* across, float* down, int w, int h, double sigma) {
    const Taps g = taps_of(sigma), d = taps_of(sigma, true);
    way.each(Filter{d, in, between_, w, h, false, false}, w, h);
    way.each(Filter{g, between_, across, w, h, true, false}, w, h);
    way.each(Filter{g, in, between_, w, h, false, false}, w, h);
    way.each(Filter{d, between_, down, w, h, true, false}, w, h);
}

// The median of `spread` over the `count` flattest blocks.
float of_the_flattest(const std::vector<float>& flat, const std::vector<float>& spread, size_t count) {
    std::vector<size_t> order(flat.size());
    std::iota(order.begin(), order.end(), size_t{0});
    const auto steep = [&](size_t i) { return flat[i] == flat[i] ? flat[i] : std::numeric_limits<float>::max(); };  // not a number: last
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return steep(a) < steep(b); });
    std::vector<float> s;
    for (size_t i = 0; i < count; ++i) s.push_back(spread[order[i]] == spread[order[i]] ? spread[order[i]] : 0.0f);
    std::sort(s.begin(), s.end());
    return s[(count - 1) / 2];
}

// The noise of a picture in levels: the spread of its finest detail in the flattest fifth of its blocks. pictures: room for 3, values: for 2 of the blocks.
template <typename Way>
float noise_of(Way& way, const float* light, int w, int h, float* pictures, float* values) {
    constexpr int side = 16;
    const size_t n = static_cast<size_t>(w) * h;
    const int bw = w / side, bh = h / side;
    const size_t blocks = static_cast<size_t>(bw) * bh;
    if (!blocks) return 0.0f;
    float *const a = pictures, *const b = a + n, *const c = b + n;
    blurred(way, light, a, b, w, h, 1.0);
    way.each(Fine{light, b, values, w, side, bw}, bw, bh);
    slopes(way, light, a, b, c, w, h, 2.0);
    way.each(Slope{b, c, b, w}, w, h);
    way.each(Mean{b, values + blocks, w, side, bw}, bw, bh);
    std::vector<float> spread, flat;
    way.down(spread, values, blocks), way.down(flat, values + blocks, blocks);
    return of_the_flattest(flat, spread, std::max<size_t>(1, blocks / 5));
}

// The sigma of the blur at the edges around each cell of 2 * unit pixels. pictures: room for 5, cells: for 6 of the maps.
constexpr int kBlurPictures = 5, kBlurCells = 6;
template <typename Way>
void blur_of(Way& way, const float* light, int w, int h, int unit, float* pictures, float* cells, float* out) {
    const size_t n = static_cast<size_t>(w) * h;
    const int side = 2 * unit, cw = w / side, ch = h / side;
    const size_t k = static_cast<size_t>(cw) * ch;
    const float noise = noise_of(way, light, w, h, pictures, cells);
    const double a = std::clamp(0.8 + 0.12 * std::max(0.0, noise - 1.0), 0.8, 1.4), b = 2.0 * a;  // more noise: wider, so that it makes no edges
    float *const first = pictures, *const once = first + n, *const twice = once + n, *const across = twice + n, *const down = across + n;
    slopes(way, light, first, once, twice, w, h, a);
    way.each(Slope{once, twice, once, w}, w, h);
    slopes(way, light, first, across, down, w, h, b);
    way.each(Slope{across, down, twice, w}, w, h);
    float *const value = cells, *const weight = value + k, *const values = weight + k, *const weights = values + k, *const c1 = weights + k, *const c2 = c1 + k;
    way.each(Edges{once, twice, across, down, value, weight, w, h, side, static_cast<float>(a * a), static_cast<float>(b * b), std::max(noise, 2.0f)}, cw, ch);
    way.zero(values, 2 * k);
    // the nearest edges count, those farther away only where there are none
    const struct {
        double sigma;
        float share;
    } rings[] = {{8.0, 1.0f}, {16.0, 0.15f}, {35.0, 0.01f}};
    for (const auto& r : rings) {
        blurred(way, value, c1, c2, cw, ch, r.sigma, true);
        way.each(Gather{c2, values, cw, r.share}, cw, ch);
        blurred(way, weight, c1, c2, cw, ch, r.sigma, true);
        way.each(Gather{c2, weights, cw, r.share}, cw, ch);
    }
    way.each(Sigma{values, weights, out, cw, static_cast<float>(1e-6 * side * side), static_cast<float>(unit)}, cw, ch);
}

struct Blocks {  // of 32 x 32 pixels of the 4x result
    std::vector<float> spread, flat, light;
};
template <typename Way>
Blocks grain_blocks(Way& way, const float* light, int w, int h, float* pictures, float* values) {
    constexpr int side = 32;
    const size_t n = static_cast<size_t>(w) * h;
    const int bw = w / side, bh = h / side;
    const size_t blocks = static_cast<size_t>(bw) * bh;
    Blocks r;
    float *const a = pictures, *const b = a + n, *const c = b + n;
    blurred(way, light, a, b, w, h, 1.5);
    way.each(Fine{light, b, values, w, side, bw}, bw, bh);
    slopes(way, light, a, b, c, w, h, 3.0);
    way.each(Slope{b, c, b, w}, w, h);
    way.each(Mean{b, values + blocks, w, side, bw}, bw, bh);
    way.each(Mean{light, values + 2 * blocks, w, side, bw}, bw, bh);
    way.down(r.spread, values, blocks), way.down(r.flat, values + blocks, blocks), way.down(r.light, values + 2 * blocks, blocks);
    return r;
}
// The grain in the flattest of the blocks that `take` wants, as it would be in the middle tones; none when there are fewer than 8.
template <typename Take>
std::optional<float> grain_of(const Blocks& all, Take&& take) {
    std::vector<float> spread, flat;
    for (size_t i = 0; i < all.flat.size(); ++i)
        if (all.light[i] > 12.0f && all.light[i] < 243.0f && take(i)) spread.push_back(all.spread[i] / grain_by(all.light[i] / 255.0f)), flat.push_back(all.flat[i]);
    if (flat.size() < 8) return {};
    return of_the_flattest(flat, spread, std::max<size_t>(1, static_cast<size_t>(flat.size() * 0.3)));
}

template <typename Way>
std::vector<float> blur_with(Way& way, const float* rgb, size_t stride, int w, int h, int unit) {
    const size_t n = static_cast<size_t>(w) * h, k = n / (static_cast<size_t>(4) * unit * unit);
    float *const room = way.take(n * (1 + kBlurPictures) + k * (kBlurCells + 1)), *const light = room + n * kBlurPictures, *const cells = light + n;
    way.up(room, rgb, stride, w, h);
    way.each(Luma{room, light, w}, w, h);
    blur_of(way, light, w, h, unit, room, cells, cells + k * kBlurCells);
    std::vector<float> r;
    way.down(r, cells + k * kBlurCells, k);
    return r;
}

template <typename Way>
SoftSeen compare_with(Way& way, const float* twice, size_t twice_stride, const float* large, size_t large_stride, int w, int h) {
    const size_t n = static_cast<size_t>(w) * h, k = n / 16;
    const int cw = w / 4, ch = h / 4;
    // `room` holds the 4x result as it comes, then whatever a step needs; the planes behind it stay
    float *const room = way.take(18 * n + (kBlurCells + 8) * k), *const light4 = room + 12 * n, *const light = light4 + 4 * n, *const halved = light + n;
    float *const cells = halved + n, *const mask = cells + kBlurCells * k, *const soft2 = mask + k, *const soft4 = soft2 + k, *const detail = soft4 + k;
    float *const means = detail + k, *const c1 = cells, *const c2 = c1 + k;
    way.up(room, large, large_stride, 2 * w, 2 * h);
    way.each(Means{room, means, 2 * w}, cw, ch);
    way.each(Luma{room, light4, 2 * w}, 2 * w, 2 * h);
    way.each(Halve{light4, halved, w}, w, h);
    way.up(room, twice, twice_stride, w, h);
    way.each(Luma{room, light, w}, w, h);
    blur_of(way, light, w, h, 2, room, cells, soft2);
    blur_of(way, halved, w, h, 2, room, cells, soft4);
    way.each(Softer{soft2, soft4, mask, cw}, cw, ch);
    blurred(way, mask, c1, c2, cw, ch, 1.5);
    way.each(Grown{c2, soft2, mask, cw, ch}, cw, ch);
    blurred(way, mask, c1, c2, cw, ch, 3.5);
    way.each(Share{c2, cw}, cw, ch);
    SoftSeen r;
    way.down(r.mask, c2, k), way.down(r.blur_twice, soft2, k), way.down(r.blur_large, soft4, k), way.down(r.means, means, 3 * k);
    float* const share = mask;  // of each block that the mask takes
    const int bw = cw / 4, bh = ch / 4;
    way.each(Mean{c2, share, cw, 4, bw}, bw, bh);
    std::vector<float> taken;
    way.down(taken, share, static_cast<size_t>(bw) * bh);
    way.each(Minus{halved, light, room, w}, w, h);
    blurred(way, room, room + n, room + 2 * n, w, h, 4.0);
    way.each(Detail{room, room + 2 * n, detail, w}, cw, ch);
    way.down(r.detail, detail, k);
    if (!taken.empty()) {
        const auto in = [&](size_t i) { return taken[i] > 0.5f; };
        const auto out = [&](size_t i) { return !(taken[i] > 0.5f); };
        const auto any = [](size_t) { return true; };
        const Blocks of_large = grain_blocks(way, light4, 2 * w, 2 * h, room, cells);
        way.each(Double{light, light4, w, h}, 2 * w, 2 * h);
        const Blocks of_twice = grain_blocks(way, light4, 2 * w, 2 * h, room, cells);
        std::optional<float> has = grain_of(of_large, out), had = grain_of(of_twice, in);
        if (!has) has = grain_of(of_large, in);
        if (!has) has = grain_of(of_large, any);
        if (!had) had = grain_of(of_twice, any);  // a Soft stroke needs a grain where the mask has nothing
        if (has && had) {
            const double g = std::min(static_cast<double>(*has), 2.4), e = *had;
            r.grain = static_cast<float>(std::sqrt(std::max(0.0, g * g - e * e)));
        }
    }
    return r;
}

// ---- laying on --------------------------------------------------------------------------------------------------------------------------------

// The columns of the piece, begin to end, that cells with a weight above 0 in the rows of cells from a to b reach.
struct Span {
    int begin = 0, end = 0;
};
Span reached(const Lay& l, int w, int a, int b) {
    const int from = cells_at(l.left, l.grid_w).a, to = cells_at(l.left + w - 1, l.grid_w).b;
    int lo = to + 1, hi = from - 1;
    for (int y = a; y <= b; ++y) {
        const float* m = l.mask + static_cast<size_t>(y - l.cell_y) * l.cell_stride;
        for (int x = from; x < lo; ++x)
            if (m[x - l.cell_x] > 0.0f) lo = x;
        for (int x = to; x > hi; --x)
            if (m[x - l.cell_x] > 0.0f) hi = x;
    }
    if (hi < lo) return {};
    return {std::max(0, lo * kSoftCell - kSoftCell / 2 - l.left), std::min(w, hi * kSoftCell + kSoftCell + kSoftCell / 2 - l.left)};
}

// Lay for some rows between the same two rows of cells: what the pixels have in common is worked out once, in the same order and thus the same bits.
constexpr int kBand = kSoftCell;
struct RowRoom {
    std::vector<float> above, below, lines, large;  // 5 values a pixel: weight, grain, tone; the small rows enlarged across; a row
    std::vector<int> white_row, noise;
    explicit RowRoom(size_t w) : above(5 * w), below(5 * w), lines((kBand / 2 + 4) * 3 * w), large(3 * w), white_row(w + 2), noise((kBand + 2) * w) {}
};
void lay_band(const Lay& l, int w, int first, int last, RowRoom& room) noexcept {
    const Cells v = cells_at(l.top + first, l.grid_h);
    const Span s = reached(l, w, v.a, v.b);
    const int n = s.end - s.begin, left = l.left + s.begin;
    if (n <= 0) return;
    for (int side = 0; side < 2; ++side) {
        const size_t row = static_cast<size_t>((side ? v.b : v.a) - l.cell_y) * l.cell_stride;
        const float *mask = l.mask + row, *grain = l.grain + row, *tone = l.tone + 3 * row;
        float* o = side ? room.below.data() : room.above.data();
        for (int i = 0; i < n; ++i, o += 5) {
            const Cells h = cells_at(left + i, l.grid_w);
            const int a = h.a - l.cell_x, b = h.b - l.cell_x;
            o[0] = between(mask[a], mask[b], h.t), o[1] = between(grain[a], grain[b], h.t);
            for (int c = 0; c < 3; ++c) o[2 + c] = between(tone[3 * a + c], tone[3 * b + c], h.t);
        }
    }
    const int small_from = cubic_first(l.top + first), small_to = cubic_first(l.top + last - 1) + 3;
    for (int y = small_from; y <= small_to; ++y) {
        const float* in = l.twice + static_cast<size_t>(clamped(y, l.full_h) - l.twice_y) * l.twice_stride;
        float* o = room.lines.data() + static_cast<size_t>(y - small_from) * 3 * n;
        for (int i = 0; i < n; ++i, o += 3) {
            const int x = left + i, at = cubic_first(x);
            const float* p[4];
            float k[4];
            for (int j = 0; j < 4; ++j) p[j] = in + static_cast<size_t>(clamped(at + j, l.full_w) - l.twice_x) * 3, k[j] = cubic_weight(x & 1, j);
            for (int c = 0; c < 3; ++c) o[c] = add(add(add(add(0.0f, mul(k[0], p[0][c])), mul(k[1], p[1][c])), mul(k[2], p[2][c])), mul(k[3], p[3][c]));
        }
    }
    for (int y = first - 1; y <= last; ++y) {
        const uint32_t row = grain_row(l.seed, l.top + y);
        int *const q = room.white_row.data(), *const o = room.noise.data() + static_cast<size_t>(y - first + 1) * n;
        for (int i = 0; i < n + 2; ++i) q[i] = white(row, left + i - 1);
        for (int i = 0; i < n; ++i) o[i] = q[i] + 4 * q[i + 1] + q[i + 2];
    }
    for (int y = first; y < last; ++y) {
        const int whole = l.top + y, at = cubic_first(whole) - small_from;
        const float ty = cells_at(whole, l.grid_h).t, k0 = cubic_weight(whole & 1, 0), k1 = cubic_weight(whole & 1, 1), k2 = cubic_weight(whole & 1, 2),
                    k3 = cubic_weight(whole & 1, 3);
        const size_t line = static_cast<size_t>(3) * n;
        const float *r0 = room.lines.data() + at * line, *r1 = r0 + line, *r2 = r1 + line, *r3 = r2 + line;
        float* const large = room.large.data();
        for (size_t i = 0; i < line; ++i) large[i] = add(add(add(add(0.0f, mul(k0, r0[i])), mul(k1, r1[i])), mul(k2, r2[i])), mul(k3, r3[i]));
        const int *n0 = room.noise.data() + static_cast<size_t>(y - first) * n, *n1 = n0 + n, *n2 = n1 + n;
        const float *a = room.above.data(), *b = room.below.data();
        float* p = l.rgb + static_cast<size_t>(y) * l.stride + static_cast<size_t>(s.begin) * 3;
        for (int i = 0; i < n; ++i, a += 5, b += 5, p += 3) {
            const float m = between(a[0], b[0], ty);
            if (!(m >= kLeastWeight)) continue;
            const float noise = mul(static_cast<float>(n0[i] + 4 * n1[i] + n2[i]), mul(between(a[1], b[1], ty), kGrainStep));
            float now[3];
            for (int c = 0; c < 3; ++c) now[c] = add(large[3 * i + c], between(a[2 + c], b[2 + c], ty));
            const float fine = mul(noise, grain_by(light_of(now)));
            for (int c = 0; c < 3; ++c) p[c] = laid(p[c], now[c], fine, m);
        }
    }
}

}  // namespace

std::vector<float> soft_blur(const float* rgb, size_t stride, int w, int h, int unit) {
    OnProcessor way;
    return blur_with(way, rgb, stride, w, h, unit);
}

SoftSeen soft_compare(const float* twice, size_t twice_stride, const float* large, size_t large_stride, int w, int h) {
    OnProcessor way;
    return compare_with(way, twice, twice_stride, large, large_stride, w, h);
}

void soft_lay(const Lay& l, int w, int h) {
    // the bands: rows between the same two rows of cells
    const auto band_of = [&](int y) { return (l.top + y + kSoftCell / 2) / kSoftCell; };
    const int first = band_of(0), bands = band_of(h - 1) - first + 1;
    const int threads = std::clamp(static_cast<int>(static_cast<int64_t>(w) * h / 32768), 1, std::min(most_threads(), bands));
    // All that can fail comes before the first pixel changes; a thread that cannot be started leaves its bands to the others.
    std::vector<RowRoom> rooms;
    rooms.reserve(threads);
    for (int i = 0; i < threads; ++i) rooms.emplace_back(static_cast<size_t>(w));
    std::vector<std::thread> team;
    team.reserve(threads - 1);
    std::atomic<int> next{0};
    const auto work = [&](int who) noexcept {
        for (int b; (b = next.fetch_add(1)) < bands;) {
            const int from = (first + b) * kSoftCell - kSoftCell / 2 - l.top;
            lay_band(l, w, std::max(0, from), std::min(h, from + kSoftCell), rooms[who]);
        }
    };
    try {
        for (int i = 1; i < threads; ++i) team.emplace_back(work, i);
    } catch (...) {
    }
    work(0);
    for (std::thread& t : team) t.join();
}

// ---- the card ---------------------------------------------------------------------------------------------------------------------------------

namespace {
constexpr int kCut = 1024;                                                                                // pixels of a side that go to the card at once
constexpr size_t kCutTwice = kCut / 2 + 4, kCutCells = kCut / kSoftCell + 2;
constexpr size_t kCutFloats = 3 * static_cast<size_t>(kCut) * kCut + 3 * kCutTwice * kCutTwice + 5 * kCutCells * kCutCells;

struct Box {
    int x0, y0, x1, y1;
    size_t pixels() const { return static_cast<size_t>(x1 - x0) * (y1 - y0); }
};
}  // namespace

struct SoftCard::Impl {
    cudaStream_t seeing = nullptr, laying = nullptr;
    DeviceBuffer there;  // for one cut: its pixels, the 2x pixels, the cells
    float* here = nullptr;  // the same in pinned memory
    long long noted = 0;
};

SoftCard::SoftCard(int device) : device_(device), impl_(std::make_unique<Impl>()) {
    Impl& m = *impl_;
    try {
        SRUP_CUDA(cudaStreamCreateWithFlags(&m.seeing, cudaStreamNonBlocking));
        SRUP_CUDA(cudaStreamCreateWithFlags(&m.laying, cudaStreamNonBlocking));
        SRUP_CUDA(cudaMallocHost(reinterpret_cast<void**>(&m.here), kCutFloats * sizeof(float)));
        with_room(device_, m.laying, [&] { m.there.alloc(kCutFloats * sizeof(float)); });
        m.noted = static_cast<long long>(m.there.bytes());
        add_other_bytes(device_, m.noted);
    } catch (...) {
        if (m.here) cudaFreeHost(m.here);
        if (m.laying) cudaStreamDestroy(m.laying);
        if (m.seeing) cudaStreamDestroy(m.seeing);
        cudaGetLastError();
        throw;
    }
}

SoftCard::~SoftCard() {
    Impl& m = *impl_;
    cudaStreamSynchronize(m.seeing), cudaStreamSynchronize(m.laying);
    m.there.free();
    cudaFreeHost(m.here);
    cudaStreamDestroy(m.seeing), cudaStreamDestroy(m.laying);
    add_other_bytes(device_, -m.noted);
}

std::vector<float> SoftCard::blur(const float* rgb, size_t stride, int w, int h, int unit) {
    std::vector<float> r;
    with_room(device_, impl_->seeing, [&] {
        OnCard way{impl_->seeing, {}};
        r = blur_with(way, rgb, stride, w, h, unit);
    });
    return r;
}

SoftSeen SoftCard::compare(const float* twice, size_t twice_stride, const float* large, size_t large_stride, int w, int h) {
    SoftSeen r;
    with_room(device_, impl_->seeing, [&] {
        OnCard way{impl_->seeing, {}};
        r = compare_with(way, twice, twice_stride, large, large_stride, w, h);
    });
    return r;
}

void SoftCard::lay(const Lay& all, int width, int height) {
    // The parts to send: of each cut only the box that the mask reaches.
    std::vector<Box> boxes;
    for (int cy = 0; cy < height; cy += kCut)
        for (int cx = 0; cx < width; cx += kCut) {
            Lay cut = all;
            cut.left += cx, cut.top += cy;
            const int w = std::min(kCut, width - cx), h = std::min(kCut, height - cy);
            const int from = cells_at(cut.top, all.grid_h).a, to = cells_at(cut.top + h - 1, all.grid_h).b;
            Box b{width, height, 0, 0};
            for (int c = from; c <= to; ++c) {
                const Span s = reached(cut, w, c, c);
                if (s.end <= s.begin) continue;
                b.x0 = std::min(b.x0, cx + s.begin), b.x1 = std::max(b.x1, cx + s.end);
                b.y0 = std::min(b.y0, cy + std::max(0, c * kSoftCell - kSoftCell / 2 - cut.top));
                b.y1 = std::max(b.y1, cy + std::min(h, c * kSoftCell + kSoftCell + kSoftCell / 2 - cut.top));
            }
            if (b.x1 > b.x0 && b.y1 > b.y0) boxes.push_back(b);
        }
    Impl& m = *impl_;
    // With more than one of them the results wait here: a failure must leave the whole piece as it was.
    std::vector<std::vector<float>> made(boxes.size());
    for (size_t i = 0; i + 1 < boxes.size(); ++i) made[i].resize(boxes[i].pixels() * 3);
    const auto copy = [](float* to, size_t to_stride, const float* from, size_t from_stride, size_t row, int rows) {
        for (int y = 0; y < rows; ++y) std::memcpy(to + y * to_stride, from + y * from_stride, row * sizeof(float));
    };
    // After a call that failed half way: nothing may still read or write `here`.
    if (!boxes.empty()) SRUP_CUDA(cudaStreamSynchronize(m.laying));
    for (size_t i = 0; i < boxes.size(); ++i) {
        const Box& b = boxes[i];
        const int w = b.x1 - b.x0, h = b.y1 - b.y0;
        const size_t row = static_cast<size_t>(w) * 3;
        Lay l = all;
        l.left += b.x0, l.top += b.y0;
        float* const piece = all.rgb + b.y0 * all.stride + static_cast<size_t>(b.x0) * 3;
        copy(m.here, row, piece, all.stride, row, h);
        l.twice_x = clamped(cubic_first(l.left), l.full_w), l.twice_y = clamped(cubic_first(l.top), l.full_h);
        const int tw = clamped(cubic_first(l.left + w - 1) + 3, l.full_w) - l.twice_x + 1, th = clamped(cubic_first(l.top + h - 1) + 3, l.full_h) - l.twice_y + 1;
        l.cell_x = cells_at(l.left, l.grid_w).a, l.cell_y = cells_at(l.top, l.grid_h).a;
        const int cw = cells_at(l.left + w - 1, l.grid_w).b - l.cell_x + 1, ch = cells_at(l.top + h - 1, l.grid_h).b - l.cell_y + 1;
        const size_t pixels = row * h, enlarged = static_cast<size_t>(tw) * th * 3, cells = static_cast<size_t>(cw) * ch, floats = pixels + enlarged + 5 * cells;
        SRUP_REQUIRE(floats <= kCutFloats, "soft parts: a piece too large");
        l.stride = row, l.twice_stride = static_cast<size_t>(tw) * 3, l.cell_stride = static_cast<size_t>(cw);
        copy(m.here + pixels, l.twice_stride, all.twice + (l.twice_y - all.twice_y) * all.twice_stride + static_cast<size_t>(l.twice_x - all.twice_x) * 3, all.twice_stride,
             l.twice_stride, th);
        const size_t at = (l.cell_y - all.cell_y) * all.cell_stride + (l.cell_x - all.cell_x);
        float* const c = m.here + pixels + enlarged;
        copy(c, cw, all.mask + at, all.cell_stride, cw, ch), copy(c + cells, cw, all.grain + at, all.cell_stride, cw, ch);
        copy(c + 2 * cells, static_cast<size_t>(cw) * 3, all.tone + 3 * at, 3 * all.cell_stride, static_cast<size_t>(cw) * 3, ch);
        l.rgb = m.there.as<float>(), l.twice = l.rgb + pixels, l.mask = l.twice + enlarged, l.grain = l.mask + cells, l.tone = l.grain + cells;
        SRUP_CUDA(cudaMemcpyAsync(l.rgb, m.here, floats * sizeof(float), cudaMemcpyHostToDevice, m.laying));
        run(l, w, h, m.laying);
        SRUP_CUDA(cudaMemcpyAsync(m.here, l.rgb, pixels * sizeof(float), cudaMemcpyDeviceToHost, m.laying));
        SRUP_CUDA(cudaStreamSynchronize(m.laying));
        if (i + 1 < boxes.size())
            std::memcpy(made[i].data(), m.here, pixels * sizeof(float));
        else
            copy(piece, all.stride, m.here, row, row, h);
    }
    for (size_t i = 0; i + 1 < boxes.size(); ++i) {
        const Box& b = boxes[i];
        const size_t row = static_cast<size_t>(b.x1 - b.x0) * 3;
        copy(all.rgb + b.y0 * all.stride + static_cast<size_t>(b.x0) * 3, all.stride, made[i].data(), row, row, b.y1 - b.y0);
    }
}

}  // namespace srup
