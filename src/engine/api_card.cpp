// C interface of what works on finished pictures without a model (srup.h, "soft parts"; soft_mix.h).
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <memory>
#include <mutex>
#include <vector>

#include "api_internal.h"
#include "device.h"
#include "soft_mix.h"

struct srup_card {
    std::unique_ptr<srup::SoftCard> card;  // none: the processor, which needs no locks
    std::mutex seeing;                     // blur and compare; the growth gate is waited for with it held
    std::mutex laying;                     // apply, which must not wait for those
    std::atomic<bool> lost{false};         // the device: every later call says so at once
    std::mutex door;                       // the calls that have begun: srup_card_destroy waits for those that wait for a lock above, too
    std::condition_variable empty;
    int inside = 0;
};

using namespace srup;

namespace {

[[noreturn]] void bad(const char* msg) { throw ApiError(SRUP_E_INVALID_ARGUMENT, msg); }

constexpr int32_t kMostSide = 1 << 20;  // of a whole picture, in pixels: all places fit an int

// One call with a handle.
class Inside {
public:
    explicit Inside(srup_card& c) : c_(c) {
        std::lock_guard<std::mutex> lock(c_.door);
        ++c_.inside;
    }
    ~Inside() {
        std::lock_guard<std::mutex> lock(c_.door);  // held while it tells: afterwards the handle may be gone
        if (--c_.inside == 0) c_.empty.notify_all();
    }
    Inside(const Inside&) = delete;
    Inside& operator=(const Inside&) = delete;

private:
    srup_card& c_;
};

// Runs f with the lock and the device of the handle (its thread's current one from then on, as with the other small networks), or without.
template <typename F>
void on_device(srup_card& c, std::mutex& busy, F&& f) {
    const auto alive = [&] {
        if (c.lost) throw ApiError(SRUP_E_DEVICE_LOST, "the device was lost in an earlier call");
    };
    alive();
    std::lock_guard<std::mutex> lock(busy);
    alive();
    try {
        select_device(c.card->device());
        cudaGetLastError();  // what an earlier call of this thread left there is not a failure of this one
        f(*c.card);
    } catch (const CudaError& e) {
        if (is_sticky_cuda_error(e.code())) c.lost = true;
        throw;
    }
}

size_t stride_of(int64_t stride, int64_t row, const char* msg) {
    if (stride && stride < row) bad(msg);
    return static_cast<size_t>(stride ? stride : row);
}

}  // namespace

extern "C" {

srup_status srup_card_create(int32_t device, srup_card** out) {
    return api_guard([&] {
        if (out) *out = nullptr;
        if (!out || device < -1) bad("srup_card_create: bad argument");
        auto c = std::make_unique<srup_card>();
        if (device >= 0) {
            require_system_commit();
            select_device(device);
            c->card = std::make_unique<SoftCard>(device);
        }
        *out = c.release();
        return SRUP_OK;
    });
}

void srup_card_destroy(srup_card* c) {
    if (!c) return;
    api_guard([&] {
        {
            std::unique_lock<std::mutex> lock(c->door);
            c->empty.wait(lock, [&] { return c->inside == 0; });
        }
        if (c->card) {
            // Whatever they say: on a lost card too the memory must be let go of, and leave the figures.
            cudaSetDevice(c->card->device());
            cudaGetLastError();
            c->card.reset();
            cudaGetLastError();
        }
        delete c;
        return SRUP_OK;
    });
}

srup_status srup_soft_blur(srup_card* c, const float* rgb, int32_t width, int32_t height, int64_t stride, int32_t unit, float* blur, size_t count) {
    return api_guard([&] {
        constexpr const char* wrong = "srup_soft_blur: bad argument";
        if (!c || !rgb || !blur || unit < 1 || unit > 4 || width < 1 || height < 1 || width > kMostSide || height > kMostSide) bad(wrong);
        const int32_t side = 2 * unit;
        if (width % side || height % side || count != static_cast<size_t>(width / side) * (height / side)) bad(wrong);
        const size_t row = stride_of(stride, static_cast<int64_t>(width) * 3, wrong);
        const Inside inside(*c);
        std::vector<float> r;
        if (c->card)
            on_device(*c, c->seeing, [&](SoftCard& card) { r = card.blur(rgb, row, width, height, unit); });
        else
            r = soft_blur(rgb, row, width, height, unit);
        std::copy(r.begin(), r.end(), blur);
        return SRUP_OK;
    });
}

void srup_soft_seen_init(srup_soft_seen* s) {
    if (!s) return;
    *s = {};
    s->size = sizeof(*s);
}

srup_status srup_soft_compare(srup_card* c, const float* twice, int64_t twice_stride, const float* large, int64_t large_stride, int32_t width, int32_t height,
                              srup_soft_seen* out) {
    return api_guard([&] {
        constexpr const char* wrong = "srup_soft_compare: bad argument";
        if (!c || !twice || !large || !out || out->size < offsetof(srup_soft_seen, grain) + sizeof(float)) bad(wrong);
        if (!out->mask || !out->blur_twice || !out->blur_large || !out->detail || !out->means) bad(wrong);
        if (width < 1 || height < 1 || width > kMostSide || height > kMostSide || width % 4 || height % 4) bad(wrong);
        const size_t row = stride_of(twice_stride, static_cast<int64_t>(width) * 3, wrong), large_row = stride_of(large_stride, static_cast<int64_t>(width) * 6, wrong);
        const Inside inside(*c);
        SoftSeen r;
        if (c->card)
            on_device(*c, c->seeing, [&](SoftCard& card) { r = card.compare(twice, row, large, large_row, width, height); });
        else
            r = soft_compare(twice, row, large, large_row, width, height);
        std::copy(r.mask.begin(), r.mask.end(), out->mask);
        std::copy(r.blur_twice.begin(), r.blur_twice.end(), out->blur_twice);
        std::copy(r.blur_large.begin(), r.blur_large.end(), out->blur_large);
        std::copy(r.detail.begin(), r.detail.end(), out->detail);
        std::copy(r.means.begin(), r.means.end(), out->means);
        out->grain = r.grain;
        return SRUP_OK;
    });
}

void srup_soft_layer_init(srup_soft_layer* l) {
    if (!l) return;
    *l = {};
    l->size = sizeof(*l);
}

srup_status srup_soft_apply(srup_card* c, const srup_soft_layer* layer, float* rgb, int32_t width, int32_t height, int64_t stride, int32_t x, int32_t y) {
    return api_guard([&] {
        constexpr const char* wrong = "srup_soft_apply: bad argument";
        if (!c || !size_ok(layer) || !rgb || width < 1 || height < 1 || x < 0 || y < 0) bad(wrong);
        srup_soft_layer defaults;
        srup_soft_layer_init(&defaults);
        const srup_soft_layer a = read_struct(layer, defaults);
        if (!a.twice || !a.mask || !a.grain || !a.tone || a.full_width < 1 || a.full_height < 1 || a.full_width > kMostSide || a.full_height > kMostSide) bad(wrong);
        if (width > 2 * a.full_width - x || height > 2 * a.full_height - y) bad(wrong);
        if (a.width < 1 || a.height < 1 || a.cells_wide < 1 || a.cells_high < 1) bad(wrong);
        const int32_t grid_w = (a.full_width + 3) / 4, grid_h = (a.full_height + 3) / 4;
        // Whether from .. from + count has what the pixels at .. at + size need: `cell` of them for one, and `more` on each side, cut at the whole.
        const auto holds = [](int32_t from, int32_t count, int32_t at, int32_t size, int32_t cell, int32_t more, int32_t whole) {
            const int32_t lo = std::max(0, at / cell - more), hi = std::min(whole, (at + size + cell - 1) / cell + more);
            return from >= 0 && from <= lo && count <= whole - from && from + count >= hi;
        };
        if (!holds(a.x, a.width, x, width, 2, 2, a.full_width) || !holds(a.y, a.height, y, height, 2, 2, a.full_height))
            bad("srup_soft_apply: the pixels of the 2x result do not reach round the piece");
        if (!holds(a.cell_x, a.cells_wide, x, width, soft::kSoftCell, 1, grid_w) || !holds(a.cell_y, a.cells_high, y, height, soft::kSoftCell, 1, grid_h))
            bad("srup_soft_apply: the cells do not reach round the piece");
        soft::Lay l{};
        l.rgb = rgb, l.stride = stride_of(stride, static_cast<int64_t>(width) * 3, wrong), l.left = x, l.top = y;
        l.twice = a.twice, l.twice_stride = stride_of(a.stride, static_cast<int64_t>(a.width) * 3, wrong), l.twice_x = a.x, l.twice_y = a.y;
        l.full_w = a.full_width, l.full_h = a.full_height;
        l.mask = a.mask, l.grain = a.grain, l.tone = a.tone, l.cell_stride = stride_of(a.cell_stride, a.cells_wide, wrong);
        l.cell_x = a.cell_x, l.cell_y = a.cell_y, l.grid_w = grid_w, l.grid_h = grid_h, l.seed = a.seed;
        const Inside inside(*c);
        if (c->card)
            on_device(*c, c->laying, [&](SoftCard& card) { card.lay(l, width, height); });
        else
            soft_lay(l, width, height);
        return SRUP_OK;
    });
}

}  // extern "C"
