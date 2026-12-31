// C interface of what works on finished pictures without a model (srup.h, "soft parts", "color match", "the blur between two passes"; soft_mix.h, color_match.h, between_blur.h).
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <memory>
#include <mutex>
#include <vector>

#include "api_internal.h"
#include "between_blur.h"
#include "color_match.h"
#include "device.h"
#include "soft_mix.h"

struct srup_card {
    std::unique_ptr<srup::SoftCard> card;  // none: the processor, which needs no locks
    std::mutex seeing;                     // blur and compare; the growth gate is waited for with it held
    std::mutex laying;                     // apply, which must not wait for those
    std::mutex matching;                   // the color match
    std::mutex lightening;                 // the lightness, which must not wait for that
    std::mutex between;                    // the blur between two passes
    std::unique_ptr<srup::MatchCard> match; // from the first match on; with both of these held it changes
    std::atomic<bool> lost{false};         // the device: every later call says so at once
    std::mutex door;                       // the calls that have begun: srup_card_destroy waits for those that wait for a lock above, too
    std::condition_variable empty;
    int inside = 0;
};

struct srup_lighter {
    srup::Lighter by;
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
            c->match.reset();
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

srup_status srup_color_match(srup_card* c, const float* rgb, const float* before, const float* after, int32_t width, int32_t height, const srup_match_layer* layers,
                             int32_t layer_count, srup_match_piece* pieces, int32_t piece_count, float* planes, float* covered, float* gray, srup_lighter** lighter) {
    return api_guard([&] {
        constexpr const char* wrong = "srup_color_match: bad argument";
        if (lighter) *lighter = nullptr;
        if (!c || !rgb || !before || !after || width < 1 || height < 1 || width > kMostMatchSide || height > kMostMatchSide || layer_count < 0 || piece_count < 0 ||
            (layer_count && !layers) || (piece_count && !pieces) || !planes || !covered || !gray || !lighter)
            bad(wrong);
        std::vector<MatchLayer> l;
        std::vector<MatchPiece> p;
        for (int32_t i = 0; i < layer_count; ++i) {
            if (layers[i].size != sizeof(srup_match_layer) || !layers[i].mask) bad(wrong);
            l.push_back({layers[i].mask, layers[i].gray != 0});
        }
        for (int32_t i = 0; i < piece_count; ++i) {
            const srup_match_piece& q = pieces[i];
            if (q.size != sizeof(srup_match_piece) || !q.thing || !q.stroke || q.layer < 0 || q.layer >= layer_count || l[q.layer].gray || !std::isfinite(q.a) || !std::isfinite(q.b) ||
                !std::isfinite(q.light))
                bad(wrong);
            p.push_back({q.layer, q.thing, q.stroke, q.a, q.b, std::min(q.light, 100.0f)});
        }
        const Inside inside(*c);
        const MatchPlanes in{rgb, before, after, width, height};
        MatchMade r;
        if (c->card)
            on_device(*c, c->matching, [&](SoftCard& card) {
                if (!c->match) {
                    auto made = std::make_unique<MatchCard>(card.device());
                    const std::lock_guard<std::mutex> lock(c->lightening);
                    c->match = std::move(made);
                }
                r = c->match->match(in, l, p);
            });
        else
            r = color_match(in, l, p);
        std::unique_ptr<srup_lighter> made;
        if (!r.lighter.pieces.empty()) made = std::make_unique<srup_lighter>(srup_lighter{std::move(r.lighter)});
        std::copy(r.planes.begin(), r.planes.end(), planes);
        std::copy(r.covered.begin(), r.covered.end(), covered);
        std::copy(r.gray.begin(), r.gray.end(), gray);
        for (int32_t i = 0; i < piece_count; ++i) pieces[i].answer = p[i].answer, pieces[i].moved = p[i].moved, pieces[i].lighter = p[i].lighter;
        *lighter = made.release();
        return SRUP_OK;
    });
}

void srup_lighter_destroy(srup_lighter* l) { delete l; }

srup_status srup_lighter_apply(srup_card* c, const srup_lighter* l, float* rgb, int32_t width, int32_t height, int64_t stride, int32_t x, int32_t y, int32_t full_width,
                               int32_t full_height) {
    return api_guard([&] {
        constexpr const char* wrong = "srup_lighter_apply: bad argument";
        if (!c || !l || !rgb || width < 1 || height < 1 || x < 0 || y < 0 || full_width > kMostSide || full_height > kMostSide || width > full_width - x || height > full_height - y)
            bad(wrong);
        const LightPart part{rgb, stride_of(stride, static_cast<int64_t>(width) * 3, wrong), width, height, x, y, full_width, full_height};
        const Inside inside(*c);
        int done = 0;
        if (c->card) try {
                on_device(*c, c->lightening, [&](SoftCard&) {
                    if (c->match) c->match->lighten(l->by, part, done);
                });
            } catch (const std::exception&) {  // a lost card is noted
                cudaGetLastError();
            }
        lighten(l->by, part, done);
        if (c->lost) throw ApiError(SRUP_E_DEVICE_LOST, "the device was lost; the processor has done the rest");
        return SRUP_OK;
    });
}

void srup_between_init(srup_between* b) {
    if (!b) return;
    *b = {};
    b->size = sizeof(*b);
    b->format = SRUP_FORMAT_RGB8;
}

srup_status srup_between_blur(srup_card* c, const srup_between* between, srup_cancel* cancel) {
    return api_guard([&] {
        constexpr const char* wrong = "srup_between_blur: bad argument";
        if (!c || !size_ok(between)) bad(wrong);
        srup_between defaults;
        srup_between_init(&defaults);
        const srup_between a = read_struct(between, defaults);
        if (!a.photo || !a.first || !a.out || a.width < 1 || a.height < 1 || a.width > kMostSide / 4 || a.height > kMostSide / 4) bad(wrong);
        if (a.format != SRUP_FORMAT_RGB8 && a.format != SRUP_FORMAT_RGB_F32) bad(wrong);
        const int32_t whole = 4 * a.height;
        if (a.y < 0 || a.count < 1 || a.count > whole - a.y || a.top < 0 || a.rows < 1 || a.rows > whole - a.top) bad(wrong);
        if (a.top > std::max(0, a.y - kBetweenReach) || a.top + a.rows < std::min(whole, a.y + a.count + kBetweenReach))
            bad("srup_between_blur: the rows of the first result do not reach round those to be made");
        BetweenBlur b;
        b.photo = a.photo, b.photo_w = a.width, b.photo_h = a.height;
        if (a.format == SRUP_FORMAT_RGB8) b.bytes = static_cast<const uint8_t*>(a.first);
        else b.floats = static_cast<const float*>(a.first);
        b.top = a.top, b.rows = a.rows, b.from = a.y, b.count = a.count, b.out = a.out, b.map = a.map;
        const std::atomic<int>* const flag = cancel ? &cancel->flag : nullptr;
        const Inside inside(*c);
        if (c->card)
            on_device(*c, c->between, [&](SoftCard& card) { between_blur_on(card.device(), b, flag, static_cast<size_t>(a.most_bytes)); });
        else
            between_blur(b, flag);
        return SRUP_OK;
    });
}

}  // extern "C"
