#include "match_tile.h"

#include <algorithm>
#include <cmath>
#include <memory>

#include "device.h"
#include "finish_tile.h"
#include "grain_noise.h"
#include "regular_lines.h"
#include "step_ways.h"

#pragma fp_contract(off)

namespace srup {

using namespace finer_steps;
using ways::filter_of;

namespace {

constexpr double kTones = 10, kBlurStep = 0.2, kSoftSmooth = 2, kGrainSmooth = 1;
constexpr int kDetailReach = 40, kBandReach = 3;  // squares of 81 and of 7
static_assert(kBands == static_cast<int>(kGrainBands) && kNoise == kNoiseSide);

size_t up(size_t n, size_t to = 256) { return (n + to - 1) / to * to; }

// Things of several types one after the other, to be copied in one piece.
struct Pack {
    std::vector<char> bytes;
    template <typename T>
    size_t add(const T* p, size_t n) {
        const size_t at = up(bytes.size(), 16);
        bytes.resize(at + n * sizeof(T));
        std::memcpy(bytes.data() + at, p, n * sizeof(T));
        return at;
    }
    template <typename T>
    size_t add(const std::vector<T>& v) { return add(v.data(), v.size()); }
};

// That of plain noise.
float noise_strength(size_t b) {
    std::vector<double> root;
    constexpr int side = 2 * kBandReach + 1;
    for (int y = 0; y < kNoise; y += 2)
        for (int x = 0; x < kNoise; x += 2) {
            double sum = 0;
            for (int j = 0; j < side; ++j)
                for (int i = 0; i < side; ++i) sum += static_cast<double>(grain_noise(b, x + i, y + j)) * grain_noise(b, x + i, y + j);
            root.push_back(std::sqrt(sum / (side * side)));
        }
    const auto nth = root.begin() + static_cast<ptrdiff_t>(0.2 * static_cast<double>(root.size()));
    std::nth_element(root.begin(), nth, root.end());
    return static_cast<float>(*nth);
}

// What is the same for every tile.
struct Fixed {
    Pack pack;
    size_t noise, window, turn, from, ring, list, starts, rank, part;
    float plain[kBands];
    Fixed() {
        std::vector<float> all;
        for (const std::vector<float>& band : noise_bands()) all.insert(all.end(), band.begin(), band.end());
        for (int b = 0; b < kBands; ++b) plain[b] = noise_strength(static_cast<size_t>(b));
        noise = pack.add(all);
        float w[kSide];
        Wave t[kSide / 2];
        std::vector<int> order(kSide);
        constexpr double pi = 3.14159265358979323846;
        for (int i = 0; i < kSide; ++i) w[i] = static_cast<float>(std::sqrt(0.5 - 0.5 * std::cos(2 * pi * (i + 0.5) / kSide)));
        for (int i = 0; i < kSide / 2; ++i) t[i] = {static_cast<float>(std::cos(-2 * pi * i / kSide)), static_cast<float>(std::sin(-2 * pi * i / kSide))};
        for (int i = 1; i < kSide; ++i) order[i] = order[i / 2] / 2 + (i % 2 ? kSide / 2 : 0);
        window = pack.add(w, kSide), turn = pack.add(t, kSide / 2), from = pack.add(order);
        constexpr double kFrom = 0.09, kTo = 0.48, kWide = 0.039, kStrong = 0.8;
        std::vector<int> of(static_cast<size_t>(kSide) * kHalf, -1), places, first(1), ranks;
        std::vector<float> parts;
        for (int y = 0; y < kSide; ++y)
            for (int x = 0; x < kHalf; ++x) {
                const double fy = (y < kSide / 2 ? y : y - kSide) / static_cast<double>(kSide), fx = x / static_cast<double>(kSide), f = std::sqrt(fx * fx + fy * fy);
                if (f >= kFrom && f < kTo) of[static_cast<size_t>(y) * kHalf + x] = std::min(static_cast<int>((f - kFrom) / kWide), kRings - 1);
            }
        for (int r = 0; r < kRings; ++r) {
            for (int i = 0; i < static_cast<int>(of.size()); ++i)
                if (of[i] == r) places.push_back(i);
            const int many = static_cast<int>(places.size()) - first.back();
            SRUP_REQUIRE(many > 1 && many <= kMostInRing, "a ring of frequencies does not fit");
            const double at = kStrong * (many - 1);
            ranks.push_back(static_cast<int>(at)), parts.push_back(static_cast<float>(at - std::floor(at)));
            first.push_back(static_cast<int>(places.size()));
        }
        ring = pack.add(of), list = pack.add(places), starts = pack.add(first), rank = pack.add(ranks), part = pack.add(parts);
    }
    template <typename T>
    static const T* at(const char* base, size_t offset) { return reinterpret_cast<const T*>(base + offset); }
};
const Fixed& fixed() {
    static const Fixed f;
    return f;
}

// The working memory for a tile of w x h.
struct Room {
    static constexpr int kSpare = 6;
    int w, h, places, rows, across, squares;
    size_t plane, cells;
    float *p[3], *u[3], *was, *light, *grain, *some[kSpare], *cell, *a, *b, *qa, *qb;
    Wave *z, *held;
    size_t bytes;
    Room(char* base, int w_, int h_)
        : w(w_), h(h_), places((w + kPlace - 1) / kPlace), rows((h + kPlace - 1) / kPlace), across((w - 1) / kStep + 2), squares(across * ((h - 1) / kStep + 2)),
          plane(up(static_cast<size_t>(w) * h, 64)), cells(static_cast<size_t>(places) * rows) {
        size_t at = 0;
        const auto take = [&](size_t values) {
            float* const to = reinterpret_cast<float*>(base + at);
            at += up(values * sizeof(float));
            return to;
        };
        float* const planes = take(plane * (9 + kSpare));  // (`some` lie one after the other)
        for (int c = 0; c < 3; ++c) p[c] = planes + c * plane, u[c] = planes + (3 + c) * plane;
        was = planes + 6 * plane, light = planes + 7 * plane, grain = planes + 8 * plane;
        for (int i = 0; i < kSpare; ++i) some[i] = planes + (9 + i) * plane;
        cell = take(kCellPlanes * cells);
        z = reinterpret_cast<Wave*>(take(2 * kSquare * squares)), held = reinterpret_cast<Wave*>(take(2 * kSquare * squares));
        const size_t half = static_cast<size_t>(kSide) * kHalf * squares, q = static_cast<size_t>(kRings) * squares;
        a = take(half), b = take(half), qa = take(q), qb = take(q);
        bytes = at;
    }
    static constexpr int kCellPlanes = kBlurs + 1 + 3 + 2 * kBands;
    size_t square_rows() const { return static_cast<size_t>(kSide) * squares; }
};

template <typename Way>
void filtered(Way& way, double sigma, const float* in, float* between_, float* out, int w, int h) {
    const Filter f = filter_of(sigma);
    way.each(FilterAcross{f, in, between_, w}, w, h);
    way.each(FilterDown{f, between_, out, w, h}, w, h);
}

template <typename Way>
void turned(Way& way, Wave* z, const Wave* turn, int rows, bool back) {
    for (const bool down : {false, true})
        for (int half = 1; half < kSide; half *= 2) way.each(Turn{z, turn, half, down, back}, kSide / 2, rows);
}

// regular_lines.h: what is to be added to V.
template <typename Way>
void lines_with(Way& way, const char* tables, const Room& r, const float* P, const float* V, float* out) {
    const Fixed& f = fixed();
    const float* const window = f.at<float>(tables, f.window);
    const Wave* const turn = f.at<Wave>(tables, f.turn);
    const int *const from = f.at<int>(tables, f.from), *const list = f.at<int>(tables, f.list), *const starts = f.at<int>(tables, f.starts), *const rank = f.at<int>(tables, f.rank);
    const float* const part = f.at<float>(tables, f.part);
    const int rows = static_cast<int>(r.square_rows());
    way.each(Gather{P, V, window, from, r.z, {r.across}, r.w, r.h}, kSide, rows);
    turned(way, r.z, turn, rows, false);
    way.each(Amplitudes{r.z, r.a, r.b}, kHalf, rows);
    way.rings(r.a, list, starts, rank, part, r.qa, r.squares);
    way.rings(r.b, list, starts, rank, part, r.qb, r.squares);
    way.zero(r.held, sizeof(Wave) * kSquare * r.squares);
    way.each(Hold{r.z, r.a, r.b, r.qa, r.qb, f.at<int>(tables, f.ring), from, r.held}, kHalf, rows);
    turned(way, r.held, turn, rows, true);
    way.each(Join{r.held, window, out, r.w, r.across}, r.w, r.h);
}

// match_tile.h: r.p, r.u in, r.u and r.grain out. The planes of r change places.
template <typename Way>
void match_with(Way& way, const char* tables, Room& r, int left, int top) {
    const Fixed& f = fixed();
    const int w = r.w, h = r.h, places = r.places, rows = r.rows;
    auto& some = r.some;
    for (int c = 0; c < 3; ++c) {
        way.each(Less{r.p[c], r.u[c], some[0], w}, w, h);
        filtered(way, kTones, some[0], some[1], some[2], w, h);
        way.each(More{r.u[c], some[2], r.u[c], w}, w, h);
    }
    way.each(Light{r.p[0], r.p[1], r.p[2], r.was, w}, w, h);
    way.each(Light{r.u[0], r.u[1], r.u[2], r.light, w}, w, h);

    float *const want = r.cell, *const has = want + r.cells, *const one = has + kBlurs * r.cells, *const two = one + r.cells, *const blur = two + r.cells;
    const auto detail = [&](const float* light, double by, float* out) {
        const between_passes::Half k = ways::half_of(std::sqrt(1 + by * by), 1);
        constexpr float share = 1.0f / ((2 * kDetailReach + 1) * (2 * kDetailReach + 1));
        way.each(between_passes::Across{k, light, some[0], some[1], w}, w, h);
        way.each(between_passes::Down{k, some[0], some[1], some[2], w, h, 0, 0}, w, h);
        way.each(between_passes::Sums{some[2], some[3], some[4], w, places, kPlace, kDetailReach}, places, h);
        way.each(Around{some[3], some[4], out, places, kDetailReach, h, share}, places, rows);
    };
    detail(r.was, 0, want);
    for (int k = 0; k < kBlurs; ++k) detail(r.light, k * kBlurStep, has + k * r.cells);
    way.each(LeastBlur{want, has, one, places, r.cells}, places, rows);
    filtered(way, kSoftSmooth, one, two, blur, places, rows);
    const Even even{blur, places, rows};
    if (const float most = way.largest(blur, r.cells, static_cast<float>(kBlurs - 1)); most > 0) {
        const int steps = static_cast<int>(std::ceil(most));
        for (int c = 0; c < 3; ++c) {
            for (int k = 0; k < steps; ++k) {
                filtered(way, (k + 1) * kBlurStep, r.u[c], some[2], some[1], w, h);
                way.each(Soften{even, k ? some[0] : r.u[c], some[1], some[3], w, k, steps - 1}, w, h);
                std::swap(some[0], some[1]);
            }
            std::swap(r.u[c], some[3]);
        }
        way.each(Light{r.u[0], r.u[1], r.u[2], r.light, w}, w, h);
    }

    float *const theirs = r.cell, *const mine = theirs + kBands * r.cells, *const square = mine + kBands * r.cells, *const missing = square + r.cells, *const mid = missing + r.cells;
    static_assert(2 * kBands + 3 <= Room::kCellPlanes);
    for (const bool own : {false, true}) {
        const float* finer = own ? r.light : r.was;
        for (int b = 0; b < kBands; ++b) {
            float* const broad = some[b % 2];
            constexpr float share = 1.0f / ((2 * kBandReach + 1) * (2 * kBandReach + 1));
            filtered(way, kGrainBlurs[b], own ? r.light : r.was, some[2], broad, w, h);
            way.each(Less{finer, broad, some[3], w}, w, h);
            way.each(between_passes::Sums{some[3], some[4], some[5], w, places, kPlace, kBandReach}, places, h);
            way.each(Around{nullptr, some[5], square, places, kBandReach, h, share}, places, rows);
            way.each(Calm{square, (own ? mine : theirs) + b * r.cells, places, rows}, places, rows);
            finer = broad;
        }
    }
    Grain g{{}, f.at<float>(tables, f.noise), r.light, r.grain, w, left, top};
    for (int b = 0; b < kBands; ++b) {
        float* const strength = theirs + b * r.cells;
        way.each(Missing{strength, mine + b * r.cells, missing, places, f.plain[b]}, places, rows);
        filtered(way, kGrainSmooth, missing, mid, strength, places, rows);
        g.strength[b] = {strength, places, rows};
    }
    way.each(g, w, h);

    way.each(More{r.light, r.grain, some[0], w}, w, h);  // with its grain
    lines_with(way, tables, r, r.was, some[0], some[1]);
    for (int c = 0; c < 3; ++c) way.each(More{r.u[c], some[1], r.u[c], w}, w, h);
}

// `n` values of a side made smaller.
struct Side {
    size_t first, count, weight;
    int width;
    Side(Pack& to, const std::vector<ReduceTaps>& r) : width(0) {
        for (const ReduceTaps& t : r) width = std::max(width, static_cast<int>(t.w.size()));
        std::vector<int> a, n;
        std::vector<float> k(r.size() * width);
        for (size_t i = 0; i < r.size(); ++i) a.push_back(r[i].first), n.push_back(static_cast<int>(r[i].w.size())), std::copy(r[i].w.begin(), r[i].w.end(), k.begin() + static_cast<ptrdiff_t>(i * width));
        first = to.add(a), count = to.add(n), weight = to.add(k);
    }
    Taps at(const char* base) const { return {Fixed::at<int>(base, first), Fixed::at<int>(base, count), Fixed::at<float>(base, weight), width}; }
};

// What a tile needs beside what was drawn.
struct Inputs {
    const FinerTile& t;
    Pack pack;
    size_t rgb;
    Side across, down, less_across, less_down;
    explicit Inputs(const FinerTile& tile)
        : t(tile), rgb(pack.add(t.rgb)), across(pack, t.across), down(pack, t.down), less_across(pack, t.less_across), less_down(pack, t.less_down) {}
};

template <typename Way>
void finish_with(Way& way, const char* tables, const Inputs& in, const char* here, Room& r, const uint16_t* made, bool f16, uint16_t* kept) {
    const int w = r.w, h = r.h, W = 2 * w, H = 2 * h;
    for (int c = 0; c < 3; ++c) {
        way.each(LessAcross<Made>{{made + static_cast<size_t>(c) * W * H, f16}, in.across.at(here), r.some[0], W, w}, w, H);
        way.each(LessDown{r.some[0], in.down.at(here), r.u[c], w}, w, h);
        way.each(Clip{r.u[c], w}, w, h);
    }
    way.each(Bytes3{Fixed::at<uint8_t>(here, in.rgb), r.p[0], r.p[1], r.p[2], w}, w, h);
    match_with(way, tables, r, in.t.x, in.t.y);
    const float* last[4] = {r.u[0], r.u[1], r.u[2], r.grain};
    const int by = in.t.by, lw = w / by, lh = h / by;
    const size_t m = static_cast<size_t>(lw) * lh;
    if (by > 1)
        for (int i = 0; i < 4; ++i) {
            float* const out = r.some[1] + i * m;
            way.each(LessAcross<Plain>{{last[i]}, in.less_across.at(here), r.some[0], w, lw}, lw, h);
            way.each(LessDown{r.some[0], in.less_down.at(here), out, lw}, lw, lh);
            last[i] = out;
        }
    way.each(Keep{last[0], last[1], last[2], last[3], kept, lw, m, kKeptGrainStep, f16}, lw, lh);
}

std::unique_ptr<char[]> room_of(size_t bytes) { return std::unique_ptr<char[]>(new char[bytes]); }

}  // namespace

void match_tile(const std::vector<float>& picture, std::vector<float>& made, int w, int h, int left, int top, std::vector<float>& grain) {
    const auto base = room_of(Room(nullptr, w, h).bytes);
    Room r(base.get(), w, h);
    const size_t n = static_cast<size_t>(w) * h;
    for (int c = 0; c < 3; ++c) std::copy_n(picture.data() + c * n, n, r.p[c]), std::copy_n(made.data() + c * n, n, r.u[c]);
    ways::OnProcessor way;
    match_with(way, fixed().pack.bytes.data(), r, left, top);
    for (int c = 0; c < 3; ++c) std::copy_n(r.u[c], n, made.data() + c * n);
    grain.assign(r.grain, r.grain + n);
}

std::vector<float> without_lines(const std::vector<float>& P, const std::vector<float>& V, int w, int h) {
    const auto base = room_of(Room(nullptr, w, h).bytes);
    const Room r(base.get(), w, h);
    std::vector<float> out(static_cast<size_t>(w) * h);
    ways::OnProcessor way;
    lines_with(way, fixed().pack.bytes.data(), r, P.data(), V.data(), out.data());
    return out;
}

void finish_tile(const FinerTile& t, const uint16_t* made, bool f16, uint16_t* kept) {
    const Inputs in(t);
    const auto base = room_of(Room(nullptr, t.w, t.h).bytes);
    Room r(base.get(), t.w, t.h);
    ways::OnProcessor way;
    finish_with(way, fixed().pack.bytes.data(), in, in.pack.bytes.data(), r, made, f16, kept);
}

// ---- on the card -------------------------------------------------------------------------------------------------------------------------------

FinisherOnCard::~FinisherOnCard() { free(); }

void FinisherOnCard::free() {
    tables_.free();
    for (int k = 0; k < 2; ++k) {
        if (up_[k]) cudaFreeHost(up_[k]);
        up_[k] = nullptr, up_bytes_[k] = 0;
    }
}

size_t FinisherOnCard::table_bytes() { return sizeof(float) * kBands * kNoise * kNoise + (size_t{256} << 10); }

void FinisherOnCard::finish(const FinerTile& t, const uint16_t* made, bool f16, uint16_t* kept, int k, SharedArena& arena, cudaStream_t s) {
    ways::OnCard way{s};
    const std::vector<char>& all = fixed().pack.bytes;
    if (!tables_) {
        DeviceBuffer to(all.size());
        SRUP_CUDA(cudaMemcpyAsync(to.get(), all.data(), all.size(), cudaMemcpyHostToDevice, s));
        SRUP_CUDA(cudaStreamSynchronize(s));
        tables_ = std::move(to);
    }
    const Inputs in(t);
    const size_t bytes = in.pack.bytes.size();
    if (up_bytes_[k] < bytes) {
        if (up_[k]) SRUP_CUDA(cudaFreeHost(up_[k]));
        up_[k] = nullptr, up_bytes_[k] = 0;
        SRUP_CUDA(cudaMallocHost(&up_[k], bytes));
        up_bytes_[k] = bytes;
    }
    std::memcpy(up_[k], in.pack.bytes.data(), bytes);
    const ArenaLease lease(arena, up(bytes) + Room(nullptr, t.w, t.h).bytes, s);
    char* const base = lease.base();
    way.up(base, up_[k], bytes);
    Room r(base + up(bytes), t.w, t.h);
    finish_with(way, tables_.as<char>(), in, base, r, made, f16, kept);
}

}  // namespace srup
