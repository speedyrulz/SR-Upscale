#include "color_match.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>

#include "common.h"
#include "device.h"
#include "match_kernels.h"
#include "parallel.h"
#include "with_room.h"

namespace srup {

using namespace match;

namespace {

constexpr double kWeak = 8.0;  // Lab units: an answer below it is corrected less

int most_threads() { return std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 8); }

struct OnCard {
    cudaStream_t s;
    std::vector<DeviceBuffer> rooms;
    void* take(size_t bytes) {
        rooms.emplace_back(std::max<size_t>(bytes, 1));
        return rooms.back().as<char>();
    }
    template <typename Step>
    void each(const Step& step, int w, int h) { run(step, w, h, s); }
    void up(void* to, const void* from, size_t bytes) {
        SRUP_CUDA(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, s));
        SRUP_CUDA(cudaStreamSynchronize(s));  // whatever fails later, no copy goes on in memory of the host that is gone
    }
    void down(void* to, const void* from, size_t bytes) {
        SRUP_CUDA(cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToHost, s));
        SRUP_CUDA(cudaStreamSynchronize(s));
    }
    void copy(void* to, const void* from, size_t bytes) { SRUP_CUDA(cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToDevice, s)); }
    void zero(void* p, size_t bytes) { SRUP_CUDA(cudaMemsetAsync(p, 0, bytes, s)); }
};

struct OnProcessor {
    std::vector<std::vector<float>> rooms;
    void* take(size_t bytes) {
        rooms.emplace_back(bytes / sizeof(float) + 1);
        return rooms.back().data();
    }
    template <typename Step>
    void each(const Step& step, int w, int h) {
        const auto row = [&](int y) {
            for (int x = 0; x < w; ++x) step(x, y);
        };
        parallel_strided(h, w > 1 && static_cast<size_t>(w) * h < 8192 ? 1 : most_threads(), row);
    }
    void up(void* to, const void* from, size_t bytes) { std::memcpy(to, from, bytes); }
    void down(void* to, const void* from, size_t bytes) { std::memcpy(to, from, bytes); }
    void copy(void* to, const void* from, size_t bytes) { std::memcpy(to, from, bytes); }
    void zero(void* p, size_t bytes) { std::memset(p, 0, bytes); }
};

Filter gaussian(double sigma) {
    Filter f{};
    f.reach = std::clamp(static_cast<int>(std::lround(4 * sigma)), 1, kReach);
    double k[kReach + 1], sum = 0.0;
    for (int i = 0; i <= f.reach; ++i) sum += (k[i] = std::exp(-0.5 * (i / sigma) * (i / sigma))) * (i ? 2 : 1);
    for (int i = 0; i <= f.reach; ++i) f.k[i] = static_cast<float>(k[i] / sum);
    return f;
}

Filter window(double reach) {
    Filter f{};
    f.reach = std::clamp(static_cast<int>(std::lround(reach)), 1, kReach);
    for (int i = 0; i <= f.reach; ++i) f.k[i] = 1.0f / (2 * f.reach + 1);
    return f;
}

template <typename Way>
MatchMade match_with(Way& way, const MatchPlanes& in, const std::vector<MatchLayer>& layers, std::vector<MatchPiece>& pieces) {
    const int w = in.w, h = in.h, longest = std::max(w, h);
    const size_t n = static_cast<size_t>(w) * h, plane = n * sizeof(float);
    const double unit = longest / 512.0;
    const float feather = static_cast<float>(5.0 * longest / 1024.0);  // as the app fades a thing
    const auto floats = [&](size_t planes) { return static_cast<float*>(way.take(planes * plane)); };
    const auto bytes = [&](size_t planes) { return static_cast<uint8_t*>(way.take(planes * n)); };

    float *const before = floats(2), *const after = floats(2), *const planes = floats(2), *const covered = floats(1), *const gray = floats(1);
    float *const old = floats(1), *const spare = floats(1);
    uint8_t* const steps = bytes(1);
    float *const shift = floats(2), *const there = floats(1), *const layer_mask = floats(1);
    float *const work = floats(4), *const t0 = work, *const t1 = work + n, *const follow = work + 2 * n, *const thing_way = work + 3 * n;
    float *const light = floats(1), *const like = floats(1), *const inside_way = floats(1), *const inside = floats(kInnerColors);
    uint8_t *const thing = bytes(2), *const outside = thing + n;
    int* const bins = static_cast<int*>(way.take(kBins * sizeof(int)));
    float* const rows = static_cast<float*>(way.take(static_cast<size_t>(h) * 3 * sizeof(float)));
    std::vector<int> bins_here(kBins);
    std::vector<float> rows_here(static_cast<size_t>(h) * 3);

    const auto filter = [&](Filter f, const float* from, float* to) {  // t0 takes the first way; `from` may be `to`
        f.w = w, f.h = h;
        f.v = from, f.out = t0, f.down = false;
        way.each(f, w, h);
        f.v = t0, f.out = to, f.down = true;
        way.each(f, w, h);
    };
    const auto distance = [&](const uint8_t* on, double reach, float* to) {  // squares; t0 between
        const int r = std::max(1, static_cast<int>(std::ceil(reach)));
        way.each(AcrossTo{on, t0, w, r}, w, h);
        way.each(DownTo{t0, to, w, h, r}, w, h);
    };
    const auto median = [&](const float* v, const uint8_t* on, float lo, float hi) {  // 0 without a pixel
        way.zero(bins, kBins * sizeof(int));
        way.each(Count{v, on, bins, lo, hi, w}, w, h);
        way.down(bins_here.data(), bins, kBins * sizeof(int));
        long long count = 0, seen = 0;
        for (const int c : bins_here) count += c;
        if (!count) return 0.0;
        const long long first = (count - 1) / 2, second = count / 2;
        double value = 0.0;
        for (int i = 0; i < kBins; ++i) {
            const long long now = seen + bins_here[i];
            const double at = lo + (i + 0.5) / kBins * (hi - lo);
            if (first >= seen && first < now) value += at / 2;
            if (second >= seen && second < now) value += at / 2;
            seen = now;
        }
        return value;
    };

    {
        float* const rgb = floats(3);
        way.up(rgb, in.rgb, 3 * plane);
        way.each(Light{rgb, light, w}, w, h);
    }
    way.up(before, in.before, 2 * plane);
    way.up(after, in.after, 2 * plane);
    way.copy(planes, before, 2 * plane);
    way.zero(covered, plane), way.zero(gray, plane);
    const Filter soft = gaussian(unit), around = window(7 * unit);
    const float edge2 = static_cast<float>(4 * unit * unit);
    const double pixel = longest / 1024.0;
    const int most_steps = std::max(2, static_cast<int>(std::lround(kGrow * pixel)));
    const auto inner = [&](const float* a, const float* b, double reach) {  // of `thing`, known so far around it
        way.each(Not{thing, outside, w}, w, h);
        distance(outside, 2 * unit + 1, inside_way);
        way.each(Inner{light, inside_way, a, b, inside, w, h, edge2}, w, h);
        for (int k = 0; k < kInnerColors; ++k) filter(around, inside + k * n, inside + k * n);
        for (double known = 5 * unit; known < reach; known += 7 * unit)
            for (int k = kInnerColors - 1; k >= 0; --k) {  // the share last: it says where
                filter(around, inside + k * n, spare);
                way.each(Further{inside, spare, inside + k * n, w}, w, h);
            }
    };
    // all: around the whole mask, not only what has grown.
    const auto widen = [&](const MatchLayer& layer, bool all, const float* where) {
        const bool alone = layer.grow < 0.0f, soft_alone = layer.feather < 0.0f;
        all = all || !alone || !soft_alone;
        way.each(Full{layer_mask, steps, w}, w, h);
        uint8_t last = 1;
        if (alone) {
            last = static_cast<uint8_t>(most_steps + 1);
            for (int i = 1; i <= most_steps; ++i) way.each(Grow{old, covered, steps, w, h, static_cast<uint8_t>(i), static_cast<uint8_t>(i + 1), 0}, w, h);
            way.each(Grow{old, covered, steps, w, h, last, kBeyond, 0}, w, h);
            for (int i = 0; i < most_steps + 2; ++i) way.each(Grow{nullptr, nullptr, steps, w, h, static_cast<uint8_t>(kBeyond + i), static_cast<uint8_t>(kBeyond + i + 1), last}, w, h);
        }
        way.each(Between{steps, outside, w, static_cast<uint8_t>(all ? 1 : 2), last}, w, h);
        const double by = alone ? (all ? 3 * pixel : 0.0) : layer.grow * pixel;
        double fade = std::max(layer.feather * pixel, 1e-3);
        if (soft_alone) {
            const double widest = 8 * pixel;
            distance(outside, widest, thing_way);
            way.each(Soft{old, thing_way, rows, w, static_cast<float>(widest * widest)}, 1, h);
            way.down(rows_here.data(), rows, static_cast<size_t>(h) * 2 * sizeof(float));
            double part = 0.0, count = 0.0;
            for (int y = 0; y < h; ++y) part += rows_here[2 * static_cast<size_t>(y)], count += rows_here[2 * static_cast<size_t>(y) + 1];
            fade = std::clamp(1.5 * pixel + part / std::max(count, 1.0), pixel, widest);
        }
        distance(outside, by + fade, thing_way);
        way.each(Widen{thing_way, where, covered, layer_mask, alone ? old : nullptr, outside, w, static_cast<float>(by), static_cast<float>(std::min(by, pixel)), static_cast<float>(fade), !soft_alone}, w, h);
    };
    for (size_t l = 0; l < layers.size(); ++l) {
        way.up(layer_mask, layers[l].mask, plane);
        way.zero(old, plane);
        const double reach = ((layers[l].grow < 0.0f ? kGrow + 1 : layers[l].grow) + (layers[l].feather < 0.0f ? 8 : layers[l].feather)) * pixel + 2;
        if (layers[l].gray) {
            way.each(Full{layer_mask, thing, w}, w, h);
            inner(before, before, layers[l].grow < 0.0f ? 0.0 : reach);
            way.each(Old{before, light, inside, old, w, h}, w, h);
            widen(layers[l], false, nullptr);
            way.each(Lay{nullptr, layer_mask, nullptr, nullptr, planes, covered, gray, w, h}, w, h);
            continue;
        }
        way.zero(shift, 2 * plane), way.zero(there, plane);
        bool wider = false, any = layers[l].grow >= 0.0f || layers[l].feather >= 0.0f;
        for (MatchPiece& p : pieces) {
            if (p.layer != static_cast<int>(l)) continue;
            p.answer = p.moved = p.lighter = 0.0f;
            way.up(thing, p.thing, n);
            distance(thing, std::max<double>({feather, unit, reach}), thing_way);
            Move move{before, after, follow, like, light, inside, thing_way, inside_way, shift, there, w, h, p.a, p.b, 0.0f, feather, static_cast<float>(reach), edge2, p.light < 0.0f ? 1.0f : p.raise, p.light >= 0.0f};
            if (p.light < 0.0f) {
                way.each(move, w, h);
                continue;
            }
            // How far each pixel followed.
            way.each(Change{before, after, thing, rows, w, h}, 1, h);
            way.down(rows_here.data(), rows, rows_here.size() * sizeof(float));
            double sum[3] = {0.0, 0.0, 0.0};
            for (size_t i = 0; i < rows_here.size(); ++i) sum[i % 3] += rows_here[i];
            const double pixels = std::max(sum[2], 1.0), ma = sum[0] / pixels, mb = sum[1] / pixels, answer = std::hypot(ma, mb), by = 1 / std::max(answer, 1e-3);
            move.trust = static_cast<float>(std::min(1.0, answer / kWeak));
            p.answer = static_cast<float>(answer);
            way.each(Along{before, after, t1, w, h, static_cast<float>(ma * by), static_cast<float>(mb * by)}, w, h);
            const double middle = std::max(median(t1, thing, -200.0f, 200.0f), 1.0);
            way.each(Share{t1, follow, w, static_cast<float>(1 / middle)}, w, h);
            filter(soft, follow, follow);
            wider = wider || move.raise != 1.0f, any = true;
            inner(before, after, layers[l].grow < 0.0f ? 0.0 : reach);
            way.each(Old{before, light, inside, old, w, h}, w, h);
            way.each(Like{light, inside_way, inside, like, w, h, edge2}, w, h);
            way.each(Went{before, after, follow, like, light, inside, thing, rows, w, h, p.a, p.b, move.trust, move.raise}, 1, h);
            way.down(rows_here.data(), rows, static_cast<size_t>(h) * 2 * sizeof(float));
            double went = 0.0;
            for (int y = 0; y < h; ++y) went += rows_here[2 * static_cast<size_t>(y)];
            p.moved = static_cast<float>(went / pixels);
            way.each(move, w, h);
        }
        if (any) widen(layers[l], wider, there);
        way.each(Lay{after, layer_mask, shift, there, planes, covered, gray, w, h}, w, h);
    }

    MatchMade made;
    made.planes.resize(2 * n), made.covered.resize(n), made.gray.resize(n);
    way.down(made.planes.data(), planes, 2 * plane);
    way.down(made.covered.data(), covered, plane);
    way.down(made.gray.data(), gray, plane);
    return made;
}

struct Box {
    int x0, y0, x1, y1;
};
// The pixels of a part that the pieces reach.
Box reached(const Lighter& by, const LightPart& part) {
    double x0 = by.w, y0 = by.h, x1 = 0, y1 = 0;
    for (const LightPiece& p : by.pieces) x0 = std::min<double>(x0, p.x), y0 = std::min<double>(y0, p.y), x1 = std::max<double>(x1, p.x + p.w), y1 = std::max<double>(y1, p.y + p.h);
    const double kx = static_cast<double>(part.full_w) / std::max(by.w, 1), ky = static_cast<double>(part.full_h) / std::max(by.h, 1);
    const auto on = [](double v, int from, int size) { return static_cast<int>(std::clamp(v - from, 0.0, static_cast<double>(size))); };
    return {on(std::floor((x0 - 0.5) * kx) - 1, part.left, part.w), on(std::floor((y0 - 0.5) * ky) - 1, part.top, part.h), on(std::ceil((x1 + 0.5) * kx) + 1, part.left, part.w),
            on(std::ceil((y1 + 0.5) * ky) + 1, part.top, part.h)};
}
Lighten step_of(const Lighter& by, const LightPart& part) {
    Lighten l{};
    l.rgb = part.rgb, l.stride = part.stride, l.left = part.left, l.top = part.top, l.plane_w = by.w, l.plane_h = by.h;
    l.fx = static_cast<float>(static_cast<double>(by.w) / part.full_w), l.fy = static_cast<float>(static_cast<double>(by.h) / part.full_h);
    l.pieces = by.pieces.data(), l.count = static_cast<int>(by.pieces.size()), l.cells = by.cells.data();
    return l;
}

}  // namespace

match::Lighten lighten_step(const Lighter& by, const LightPart& part) { return step_of(by, part); }

MatchMade color_match(const MatchPlanes& in, const std::vector<MatchLayer>& layers, std::vector<MatchPiece>& pieces) {
    OnProcessor way;
    return match_with(way, in, layers, pieces);
}

void lighten(const Lighter& by, const LightPart& part, int first) {
    if (by.pieces.empty()) return;
    const Box b = reached(by, part);
    const Lighten l = step_of(by, part);
    const int from = std::max(first, b.y0);
    parallel_strided(b.y1 - from, most_threads(), [&](int y) {
        for (int x = b.x0; x < b.x1; ++x) l(x, from + y);
    });
}

static size_t bytes_of(const Lighter& by) { return by.cells.size() * sizeof(float) + by.pieces.size() * sizeof(LightPiece); }

struct MatchCard::Impl {
    static constexpr size_t kFloats = 3u << 20;  // a megapixel at once
    cudaStream_t s = nullptr, own = nullptr;  // of match, of lighten
    std::mutex lightening;                    // for these two, which are of lighten
    DeviceBuffer there;                       // such a piece, and the largest cells so far
    float* here = nullptr;                    // pinned; both from the first match on that makes something lighter
    long long noted = 0;
};

MatchCard::MatchCard(int device) : device_(device), impl_(std::make_unique<Impl>()) {
    SRUP_CUDA(cudaStreamCreateWithFlags(&impl_->s, cudaStreamNonBlocking));
    try {
        SRUP_CUDA(cudaStreamCreateWithFlags(&impl_->own, cudaStreamNonBlocking));
    } catch (...) {
        cudaStreamDestroy(impl_->s);
        throw;
    }
}

MatchCard::~MatchCard() {
    cudaStreamSynchronize(impl_->s), cudaStreamSynchronize(impl_->own);
    impl_->there.free();
    if (impl_->here) cudaFreeHost(impl_->here);
    cudaStreamDestroy(impl_->s), cudaStreamDestroy(impl_->own);
    add_other_bytes(device_, -impl_->noted);
}

MatchMade MatchCard::match(const MatchPlanes& in, const std::vector<MatchLayer>& layers, std::vector<MatchPiece>& pieces) {
    MatchMade r;
    Impl& m = *impl_;
    with_room(device_, m.s, [&] {
        OnCard way{m.s, {}};
        r = match_with(way, in, layers, pieces);
    });
    if (r.lighter.pieces.empty()) return r;
    try {
        // Only this function changes them: it may read them without the lock, and waits for memory without it.
        if (!m.here) {
            float* made = nullptr;
            SRUP_CUDA(cudaMallocHost(reinterpret_cast<void**>(&made), Impl::kFloats * sizeof(float)));
            const std::lock_guard<std::mutex> lock(m.lightening);
            m.here = made;
        }
        const size_t bytes = Impl::kFloats * sizeof(float) + bytes_of(r.lighter);
        if (m.there.bytes() < bytes) {
            DeviceBuffer larger;
            with_room(device_, m.s, [&] { larger.alloc(bytes); });
            const std::lock_guard<std::mutex> lock(m.lightening);
            m.there = std::move(larger);
        }
    } catch (const DeviceOutOfMemory&) {  // the processor lightens then
        cudaGetLastError();
    }
    const long long now = static_cast<long long>(m.there.bytes());
    add_other_bytes(device_, now - std::exchange(m.noted, now));
    return r;
}

bool MatchCard::lighten(const Lighter& by, const LightPart& part, int& done) {
    done = part.h;
    if (by.pieces.empty()) return true;
    const Box b = reached(by, part);
    if (b.x1 <= b.x0 || b.y1 <= b.y0) return true;
    done = b.y0;
    Impl& m = *impl_;
    const std::lock_guard<std::mutex> lock(m.lightening);
    if (!m.here || m.there.bytes() < Impl::kFloats * sizeof(float) + bytes_of(by)) return false;
    const size_t row = static_cast<size_t>(b.x1 - b.x0) * 3;
    const int rows = std::max(1, static_cast<int>(std::min<size_t>(Impl::kFloats / row, b.y1 - b.y0)));
    SRUP_REQUIRE(row <= Impl::kFloats, "color match: a picture too wide");
    SRUP_CUDA(cudaStreamSynchronize(m.own));  // after a call that failed half way nothing may still use `here`
    {
        const size_t cells = by.cells.size() * sizeof(float), pieces = by.pieces.size() * sizeof(LightPiece);
        char* const all = m.there.as<char>() + Impl::kFloats * sizeof(float);
        SRUP_CUDA(cudaMemcpyAsync(all, by.cells.data(), cells, cudaMemcpyHostToDevice, m.own));
        SRUP_CUDA(cudaMemcpyAsync(all + cells, by.pieces.data(), pieces, cudaMemcpyHostToDevice, m.own));
        SRUP_CUDA(cudaStreamSynchronize(m.own));
        Lighten l = step_of(by, part);
        l.rgb = m.there.as<float>(), l.stride = row, l.left += b.x0, l.cells = reinterpret_cast<const float*>(all), l.pieces = reinterpret_cast<const LightPiece*>(all + cells);
        while (done < b.y1) {
            const int count = std::min(rows, b.y1 - done);
            float* const from = part.rgb + done * part.stride + 3 * static_cast<size_t>(b.x0);
            const auto copy = [&](bool back) {
                const auto line = [&](int y) {
                    float *const a = m.here + y * row, *const c = from + y * part.stride;
                    std::memcpy(back ? c : a, back ? a : c, row * sizeof(float));
                };
                try {
                    parallel_strided(count, static_cast<size_t>(count) * row < 65536 ? 1 : most_threads(), line);
                } catch (const std::exception&) {  // no more threads: some rows are there, and none may be done twice
                    for (int y = 0; y < count; ++y) line(y);
                }
            };
            copy(false);
            l.top = part.top + done;
            SRUP_CUDA(cudaMemcpyAsync(l.rgb, m.here, row * count * sizeof(float), cudaMemcpyHostToDevice, m.own));
            run(l, b.x1 - b.x0, count, m.own);
            SRUP_CUDA(cudaMemcpyAsync(m.here, l.rgb, row * count * sizeof(float), cudaMemcpyDeviceToHost, m.own));
            SRUP_CUDA(cudaStreamSynchronize(m.own));
            copy(true);
            done += count;
        }
    }
    done = part.h;
    return true;
}

}  // namespace srup
