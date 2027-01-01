// C interface of what works on finished pictures without a model (srup.h, "soft parts", "color match", "the blur between two passes"; soft_mix.h, color_match.h, between_blur.h).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <mutex>
#include <vector>

#include "adapter_fields.h"
#include "api_card.h"
#include "api_objects.h"
#include "api_skin_map.h"

using namespace srup;

namespace {

[[noreturn]] void bad(const char* msg) { throw ApiError(SRUP_E_INVALID_ARGUMENT, msg); }

constexpr int32_t kMostSide = 1 << 20;  // of a whole picture, in pixels: all places fit an int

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
            try {
                c->join = std::make_unique<JoinCard>(device);
            } catch (const DeviceOutOfMemory&) {  // the rest works without
                cudaGetLastError();
            }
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
            c->finish.reset();
            c->join.reset();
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
            const bool sized = layers[i].size == sizeof(srup_match_layer);  // (one from before `grow` ends there)
            if ((!sized && layers[i].size != offsetof(srup_match_layer, grow)) || !layers[i].mask || (sized && !(layers[i].grow <= 100.0f && layers[i].feather <= 100.0f))) bad(wrong);
            l.push_back({layers[i].mask, layers[i].gray != 0, sized ? layers[i].grow : -1.0f, sized ? layers[i].feather : -1.0f});
        }
        for (int32_t i = 0; i < piece_count; ++i) {
            const srup_match_piece& q = pieces[i];  // (one from before `raise` ends there)
            const bool raised = q.size == sizeof(srup_match_piece);
            if ((!raised && q.size != offsetof(srup_match_piece, raise)) || (raised && q.raise != 0.0f && !(q.raise >= 1.0f && q.raise <= 10000.0f)) || !q.thing || !q.stroke || q.layer < 0 || q.layer >= layer_count || l[q.layer].gray || !std::isfinite(q.a) || !std::isfinite(q.b) ||
                !std::isfinite(q.light))
                bad(wrong);
            p.push_back({q.layer, q.thing, q.stroke, q.a, q.b, std::min(q.light, 100.0f), raised && q.raise > 0.0f ? q.raise : 1.0f});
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

srup_status srup_resize8(srup_card* c, const uint8_t* pixels, int32_t width, int32_t height, int64_t stride, int32_t channels, const srup_resize_side* across,
                         const srup_resize_side* down, uint8_t* out, uint64_t most_bytes) {
    return api_guard([&] {
        constexpr const char* wrong = "srup_resize8: bad argument";
        if (!c || !pixels || !out || !across || !down || width < 1 || height < 1 || width > kMostSide || height > kMostSide) bad(wrong);
        if (channels != 1 && channels != 3 && channels != 4) bad(wrong);
        PictureResize r;
        r.in = pixels, r.width = width, r.height = height, r.channels = channels, r.out = out;
        r.stride = stride_of(stride, static_cast<int64_t>(width) * channels, wrong);
        const auto side = [&](const srup_resize_side& s, int32_t size) {
            if (!s.first || !s.taps || !s.weights || s.count < 1 || s.count > kMostSide) bad(wrong);
            const int32_t* k = s.weights;
            for (int32_t i = 0; i < s.count; ++i) {
                if (s.taps[i] < 1 || s.first[i] < 0 || s.first[i] > size - s.taps[i]) bad("srup_resize8: a pixel outside of the picture");
                int64_t sum = 0;
                for (const int32_t* const end = k + s.taps[i]; k < end; ++k) sum += std::abs(static_cast<int64_t>(*k));
                if (sum > int64_t{1} << 23) bad("srup_resize8: the weights of a pixel add up to more than two");
            }
            return PictureResizeSide{s.count, s.first, s.taps, s.weights};
        };
        r.across = side(*across, width), r.down = side(*down, height);
        const Inside inside(*c);
        if (!c->card) throw ApiError(SRUP_E_NO_DEVICE, "srup_resize8 works on a card only");
        on_device(*c, c->resizing, [&](SoftCard& card) { picture_resize_on(card.device(), r, static_cast<size_t>(most_bytes)); });
        return SRUP_OK;
    });
}

void srup_finish_colors_init(srup_finish_colors* c) {
    if (!c) return;
    *c = {};
    c->size = sizeof(*c);
    c->strength = 1.0f;
}

extern "C++" {
static FinishCard& finish_card(srup_card& c, SoftCard& card) {  // (with `finishing` held)
    if (c.no_finish) throw ApiError(SRUP_E_DEVICE_OUT_OF_MEMORY, "the final adjustments: the card had no room");
    if (!c.finish) try {
            c.finish = std::make_unique<FinishCard>(card.device());
        } catch (const DeviceOutOfMemory&) {
            c.no_finish = true;
            throw;
        }
    return *c.finish;
}
}

void srup_finish_init(srup_finish* f) {
    if (!f) return;
    *f = {};
    f->size = sizeof(*f);
    for (float& v : f->scale) v = 1.0f;
}

srup_status srup_finish_apply(srup_card* c, const srup_finish* finish, float* rgb, int32_t width, int32_t height) {
    return api_guard([&] {
        constexpr const char* wrong = "srup_finish_apply: bad argument";
        if (!c || !size_ok(finish) || !rgb || width < 1 || height < 1 || width > kMostSide || height > kMostSide) bad(wrong);
        srup_finish defaults;
        srup_finish_init(&defaults);
        const srup_finish a = read_struct(finish, defaults);
        const auto number = [](float v, float most) { return v >= 0.0f && v <= most; };
        if (a.wavelet < 0 || a.wavelet > kFinishLevels || a.sharpen < 0 || a.sharpen > SRUP_SHARPEN_WAVELET || !number(a.fidelity, 1) || !number(a.amount, 100)) bad(wrong);
        if ((a.wavelet || a.fidelity > 0) && !a.original) bad("srup_finish_apply: the original is missing");
        Finish f;
        f.original = a.original, f.wavelet = a.wavelet, f.lightness = a.lightness != 0, f.shifted = a.shifted != 0, f.fidelity = a.fidelity, f.before = a.before;
        std::copy_n(a.scale, 3, f.scale), std::copy_n(a.shift, 3, f.shift);
        f.sharpen = a.amount > 0 ? static_cast<FinishSharpen>(a.sharpen) : FinishSharpen::None, f.amount = a.amount;
        FinishColors colors;
        if (a.colors) {
            if (!size_ok(a.colors)) bad(wrong);
            srup_finish_colors none;
            srup_finish_colors_init(&none);
            const srup_finish_colors k = read_struct(a.colors, none);
            colors.place = {k.x, k.y, width, height, k.full_width ? k.full_width : width, k.full_height ? k.full_height : height};
            const FieldRect& p = colors.place;
            if (p.x < 0 || p.y < 0 || p.full_w > kMostSide || p.full_h > kMostSide || width > p.full_w - p.x || height > p.full_h - p.y) bad("srup_finish_apply: the piece is outside the picture");
            const auto plane = [&](const void* v, int32_t w, int32_t h) {
                if (v && (w < 1 || h < 1 || w > kMostSide || h > kMostSide)) bad(wrong);
                return v != nullptr;
            };
            if (plane(k.light, k.light_width, k.light_height)) {
                if (!number(k.light_from, 1) || !number(k.light_to, 1)) bad(wrong);
                colors.light = k.light, colors.light_w = k.light_width, colors.light_h = k.light_height, colors.from = k.light_from, colors.to = k.light_to;
                colors.light_curve = read_curve(k.light_curve, "srup_finish_apply");
            }
            if (plane(k.fields, k.fields_width, k.fields_height)) {
                if (!number(k.weight, 1) || !number(k.keep_tint, 1)) bad(wrong);
                colors.fields = k.fields, colors.fields_w = k.fields_width, colors.fields_h = k.fields_height, colors.weight = k.weight, colors.keep_tint = k.keep_tint;
                colors.fields_curve = read_curve(k.fields_curve, "srup_finish_apply");
            }
            if (k.contrasted) {
                if (!number(k.contrast, 1) || !number(k.strength, 2)) bad(wrong);
                colors.contrast = true, colors.curved = k.curve && k.contrast > 0, colors.strength = k.strength, colors.kept = k.kept;
                if (colors.curved) colors.curve = read_curve(k.curve, "srup_finish_apply").share(k.contrast);
            }
            if (k.skin) {
                srup_skin_correction d;
                srup_skin_correction_init(&d);
                if (!size_ok(k.correction)) bad(wrong);
                const srup_skin_correction s = read_struct(k.correction, d);
                if (s.level < SRUP_SKIN_OFF || s.level > SRUP_SKIN_HIGH || !number(s.factor, 1)) bad(wrong);
                colors.skin = &k.skin->map, colors.skin_kept = k.skin_kept;
                colors.correction.level = static_cast<SkinLevel>(s.level), colors.correction.state = static_cast<SkinState>(s.state);
                colors.correction.factor = s.factor, colors.correction.hue = s.hue;
            }
            if (plane(k.grain, k.grain_width, k.grain_height)) {
                if (!number(k.grain_amount, 2)) bad(wrong);
                colors.grain = k.grain, colors.grain_w = k.grain_width, colors.grain_h = k.grain_height, colors.amount = k.grain_amount;
            }
            f.colors = &colors;
        }
        const Inside inside(*c);
        if (!c->card) throw ApiError(SRUP_E_NO_DEVICE, "srup_finish_apply works on a card only");
        on_device(*c, c->finishing, [&](SoftCard& card) {
            finish_card(*c, card).apply(f, rgb, width, height, static_cast<size_t>(a.most_pixels));
        });
        return SRUP_OK;
    });
}

void srup_photo_paint_init(srup_photo_paint* p) {
    if (!p) return;
    *p = {};
    p->size = sizeof(*p);
}

srup_status srup_photo_paint_make(srup_card* c, const srup_photo_paint* paint, int32_t width, int32_t height, srup_image** out) {
    return api_guard([&] {
        constexpr const char* wrong = "srup_photo_paint_make: bad argument";
        if (out) *out = nullptr;
        if (!c || !out || !size_ok(paint) || width < 1 || height < 1 || width > kMostSide || height > kMostSide) bad(wrong);
        srup_photo_paint defaults;
        srup_photo_paint_init(&defaults);
        const srup_photo_paint a = read_struct(paint, defaults);
        if ((a.rgb8 != nullptr) + (a.rgb16 != nullptr) + (a.rgb != nullptr) != 1 || !a.fields || a.field_w < 1 || a.field_h < 1 || a.field_w > kMostSide || a.field_h > kMostSide) bad(wrong);
        const srup_adapter_info i = painting_adapter(a.info, "srup_photo_paint_make");
        PhotoPaint p;
        p.bytes = a.rgb8, p.deep = a.rgb16, p.values = a.rgb, p.grey = a.gray != 0;
        p.lighter = a.lighter ? &a.lighter->by : nullptr;
        p.fields = a.fields, p.fields_w = a.field_w, p.fields_h = a.field_h, p.strength = i.numbers[3] > 0 ? 0.0f : 1.0f;
        if (i.numbers[1] > 0) {
            p.light = a.fields + static_cast<size_t>(kGuidedFields) * a.field_w * a.field_h, p.to = i.numbers[2];
            p.curve = read_curve(a.curve, "srup_photo_paint_make");
        }
        const Inside inside(*c);
        if (!c->card) throw ApiError(SRUP_E_NO_DEVICE, "srup_photo_paint_make: the handle is on no card");
        auto img = std::make_unique<srup_image>();
        img->img.width = width, img->img.height = height;
        img->img.rgb.resize(static_cast<size_t>(3) * width * height);
        on_device(*c, c->finishing, [&](SoftCard& card) {
            finish_card(*c, card).paint(p, width, height, img->img.rgb.data(), static_cast<size_t>(a.most_pixels));
        });
        *out = img.release();
        return SRUP_OK;
    });
}

srup_status srup_mask_do(srup_card* c, srup_mask_step* step) {
    return api_guard([&] {
        constexpr int kMostMask = 4096;
        if (!c || !step || step->size != sizeof(*step) || step->width < 1 || step->height < 1 || step->width > kMostMask || step->height > kMostMask) bad("srup_mask_do: bad argument");
        for (const double v : step->numbers)
            if (!(std::abs(v) < 1e6)) bad("srup_mask_do: bad number");
        const Inside inside(*c);
        if (!c->card) throw ApiError(SRUP_E_NO_DEVICE, "srup_mask_do works on a card only");
        on_device(*c, c->finishing, [&](SoftCard& card) {
            try {
                finish_card(*c, card).mask(*step);
            } catch (const std::invalid_argument& e) {
                bad(e.what());
            }
        });
        return SRUP_OK;
    });
}

}  // extern "C"
