// C interface of the arithmetic of the tone and restoration adapters and of the guided colourisers' first pass (srup.h,
// "tone and restoration adapters"; adapter_fields.h). Their pass on the graphics card is in api_engine.cpp.
#include <algorithm>
#include <cstddef>
#include <cstring>

#include "adapter_fields.h"
#include "adapter_pass.h"
#include "api_internal.h"
#include "cielab.h"
#include "colorize_apply.h"
#include "cut_pixel.h"
#include "parallel.h"

using namespace srup;

namespace {

static_assert(sizeof(srup_restore_curve{}.x) / sizeof(float) == kMaxCurve);
static_assert(sizeof(srup_tone_tint{}.x) / sizeof(float) == kTintSteps);

[[noreturn]] void bad(const std::string& what) { throw ApiError(SRUP_E_INVALID_ARGUMENT, what); }

// The caller's info, checked as far as the functions here use it.
srup_adapter_info checked(const srup_adapter_info* info, bool one_pass) {
    if (!size_ok(info)) bad("info is null");
    srup_adapter_info d;
    srup_adapter_info_init(&d);
    d.kind = -1;
    const srup_adapter_info i = read_struct(info, d);
    if (i.kind == SRUP_ADAPTER_UPSCALE)
        throw ApiError(SRUP_E_MISMATCH, "\"" + std::string(i.id) + "\" is for the tiles of an upscale: it has no pass over the photo");
    if (i.kind == SRUP_ADAPTER_STROKES)
        throw ApiError(SRUP_E_MISMATCH, "\"" + std::string(i.id) + "\" is for color strokes: srup_engine_color_strokes does all of it");
    if (i.first_long_side < 16 || i.kind < SRUP_ADAPTER_COLORIZE || i.kind > SRUP_ADAPTER_PAINT)
        bad("info is not from srup_adapter_identify");
    if (one_pass && i.kind == SRUP_ADAPTER_COLORIZE)
        throw ApiError(SRUP_E_MISMATCH, "\"" + std::string(i.id) + "\" is a colouring adapter: it has no fields (srup_engine_colorize)");
    return i;
}

bool between(double v, double lo, double hi) { return v >= lo && v <= hi; }

ToneNumbers tone_numbers(const srup_adapter_info& i) {
    const float* n = i.numbers;
    if (!between(n[0], 0, 50) || !between(n[1], 0, 50) || n[1] <= n[0] || !between(n[2], 1, 64) || !between(n[3], 1, 16))
        bad("info is not from srup_adapter_identify");
    ToneNumbers t;
    t.from = n[0], t.to = n[1], t.radius = static_cast<int>(n[2]), t.lay_radius = static_cast<int>(n[3]);
    return t;
}

RestoreNumbers restore_numbers(const srup_adapter_info& i) {
    const float* n = i.numbers;
    if (!between(n[0], 9, 129) || !between(n[1], 4, 256) || !between(n[2], 0.5, 50) || !between(n[3], 0, 64) || !between(n[4], 0.5, 2))
        bad("info is not from srup_adapter_identify");
    RestoreNumbers r;
    r.steps = static_cast<int>(n[0]), r.radius = static_cast<int>(n[1]), r.eps = n[2], r.remainder = static_cast<int>(n[3]);
    r.saturation = n[4];
    return r;
}

int curve_steps(const srup_adapter_info& i) {
    if (!between(i.numbers[0], 9, 129)) bad("info is not from srup_adapter_identify");
    return static_cast<int>(i.numbers[0]);
}

// One that draws the photo anew: it has tones beside its colours.
bool draws(const srup_adapter_info& i) {
    if (i.kind != SRUP_ADAPTER_PAINT || !(i.numbers[1] > 0)) return false;
    if (!between(i.numbers[2], 0, 0.95) || !between(i.numbers[4], 2, 256)) bad("info is not from srup_adapter_identify");
    return true;
}

void first_size(const srup_adapter_info& i, int width, int height, int& w, int& h) {
    AdapterRecipe r;
    r.first_long_side = i.first_long_side;
    adapter_first_size(r, width, height, w, h);
}

// A buffer's place in its picture, from any of the apply options.
template <typename O>
FieldRect place(const O& o, int32_t width, int32_t height, const char* fn) {
    const FieldRect r{o.x, o.y, width, height, o.full_width ? o.full_width : width, o.full_height ? o.full_height : height};
    if (r.x < 0 || r.y < 0 || static_cast<int64_t>(r.x) + width > r.full_w || static_cast<int64_t>(r.y) + height > r.full_h)
        bad(std::string(fn) + ": the rectangle is outside the picture");
    return r;
}

void check_buffers(const float* fields, int32_t fw, int32_t fh, const float* rgb, int32_t w, int32_t h, const char* fn) {
    if (!fields || fw < 1 || fh < 1 || w < 0 || h < 0 || (w && h && !rgb)) bad(std::string(fn) + ": bad argument");
}

}  // namespace

srup_adapter_info srup::painting_adapter(const srup_adapter_info* info, const char* fn) {
    const srup_adapter_info i = checked(info, true);
    if (i.kind != SRUP_ADAPTER_PAINT) throw ApiError(SRUP_E_MISMATCH, std::string(fn) + ": the adapter does not paint");
    (void)draws(i);  // its numbers
    return i;
}

RestoreCurve srup::read_curve(const srup_restore_curve* c, const char* fn) {
    srup_restore_curve n;
    srup_restore_curve_init(&n);
    if (!size_ok(c)) bad(std::string(fn) + ": curve is null");
    const srup_restore_curve in = read_struct(c, n);
    if (in.points < 2 || in.points > kMaxCurve) bad(std::string(fn) + ": the curve is not from srup_adapter_make_fields");
    RestoreCurve r;
    r.points = in.points;
    std::copy_n(in.x, kMaxCurve, r.x), std::copy_n(in.y, kMaxCurve, r.y);
    return r;
}

extern "C" {

srup_status srup_adapter_pass_input(const srup_adapter_info* info, const float* rgb, int32_t width, int32_t height, int32_t grey,
                                    float* seen, size_t count) {
    return api_guard([&] {
        const srup_adapter_info i = checked(info, true);
        if (!rgb || !seen || width < 1 || height < 1) bad("rgb or seen is null, or the picture is empty");
        const AdapterKind kind = static_cast<AdapterKind>(i.kind);
        if (grey && !adapter_takes_grey(kind))
            throw ApiError(SRUP_E_MISMATCH, "only an adapter for tones, or one that paints, may be shown a greyed photo");
        if (!grey && i.pass_input == SRUP_PASS_INPUT_GREY) throw ApiError(SRUP_E_MISMATCH, adapter_needs_grey(i.id));
        int w = 0, h = 0;
        first_size(i, width, height, w, h);
        if (count < static_cast<size_t>(3) * w * h) bad("seen needs 3 floats for each pixel of srup_adapter_first_size");
        adapter_pass_input(rgb, width, height, w, h, adapter_sees(kind, grey != 0), seen);
        return SRUP_OK;
    });
}

void srup_restore_curve_init(srup_restore_curve* c) {
    if (!c) return;
    std::memset(c, 0, sizeof *c);
    c->size = sizeof *c;
    c->points = 2;
    c->x[1] = c->y[1] = 100.0f;
}

srup_status srup_adapter_fields_size(const srup_adapter_info* info, int32_t w, int32_t h, int32_t* field_w, int32_t* field_h,
                                     int32_t* planes) {
    return api_guard([&] {
        const srup_adapter_info i = checked(info, true);
        if (!field_w || !field_h || !planes || w < 1 || h < 1) bad("a size is null, or the picture is empty");
        const bool restore = i.kind == SRUP_ADAPTER_RESTORE;
        *field_w = restore ? restore_field_side(w) : w, *field_h = restore ? restore_field_side(h) : h;
        *planes = restore ? kRestoreFields : i.kind == SRUP_ADAPTER_TONE ? kToneFields : draws(i) ? kDrawnFields : kGuidedFields;
        return SRUP_OK;
    });
}

srup_status srup_adapter_make_fields(const srup_adapter_info* info, const float* seen, const float* made, int32_t w, int32_t h,
                                     float* fields, size_t count, srup_restore_curve* curve) {
    return api_guard([&] {
        const srup_adapter_info i = checked(info, true);
        if (!seen || !made || !fields || w < 1 || h < 1) bad("seen, made or fields is null, or the picture is empty");
        const bool tone = i.kind == SRUP_ADAPTER_TONE;
        int32_t fw = 0, fh = 0, planes = 0;
        if (srup_adapter_fields_size(info, w, h, &fw, &fh, &planes) != SRUP_OK) bad(srup_last_error_message());
        if (count < static_cast<size_t>(fw) * fh * planes) bad("fields is smaller than srup_adapter_fields_size says");
        if (tone) {
            if (curve) bad("a tone adapter has no curve");
            tone_fields(tone_numbers(i), seen, made, w, h, fields);
            return SRUP_OK;
        }
        if (!size_ok(curve)) bad("an adapter of this kind needs room for its curve");
        RestoreCurve c;
        if (i.kind == SRUP_ADAPTER_GUIDED || i.kind == SRUP_ADAPTER_PAINT) guided_fields(curve_steps(i), seen, made, w, h, fields, c);
        else restore_fields(restore_numbers(i), seen, made, w, h, fields, c);
        if (draws(i)) broad_light(seen, made, w, h, c, i.numbers[4], fields + static_cast<size_t>(kGuidedFields) * w * h);
        srup_restore_curve r;
        srup_restore_curve_init(&r);
        r.points = c.points;
        std::copy_n(c.x, kMaxCurve, r.x), std::copy_n(c.y, kMaxCurve, r.y);
        write_struct(curve, r);
        return SRUP_OK;
    });
}

void srup_tone_tint_init(srup_tone_tint* t) {
    if (!t) return;
    std::memset(t, 0, sizeof *t);
    t->size = sizeof *t;
}

srup_status srup_tone_measure_tint(const srup_adapter_info* info, const float* rgb, int32_t width, int32_t height, srup_tone_tint* tint) {
    return api_guard([&] {
        const srup_adapter_info i = checked(info, true);
        if (!rgb || !size_ok(tint) || width < 1 || height < 1) bad("rgb or tint is null, or the picture is empty");
        int w = 0, h = 0;
        first_size(i, width, height, w, h);
        std::vector<float> small(static_cast<size_t>(3) * w * h);
        adapter_pass_input(rgb, width, height, w, h, SeenAs::Color, small.data());
        const ToneTint t = tone_tint(small.data(), w, h);
        srup_tone_tint r;
        srup_tone_tint_init(&r);
        r.points = t.points;
        std::copy_n(t.x, kTintSteps, r.x), std::copy_n(t.a, kTintSteps, r.a), std::copy_n(t.b, kTintSteps, r.b);
        write_struct(tint, r);
        return SRUP_OK;
    });
}

void srup_tone_apply_options_init(srup_tone_apply_options* o) {
    if (!o) return;
    std::memset(o, 0, sizeof *o);
    o->size = sizeof *o;
    o->highlights = o->shadows = 1.0f;
    const ToneNumbers n;
    o->color_from = static_cast<float>(n.color_from), o->color_to = static_cast<float>(n.color_to);
}

srup_status srup_tone_apply(const float* fields, int32_t field_w, int32_t field_h, const srup_tone_apply_options* o, float* rgb,
                            int32_t width, int32_t height) {
    return api_guard([&] {
        check_buffers(fields, field_w, field_h, rgb, width, height, "srup_tone_apply");
        srup_tone_apply_options d;
        srup_tone_apply_options_init(&d);
        const srup_tone_apply_options opt = read_struct(o, d);
        if (!between(opt.highlights, 0, 2) || !between(opt.shadows, 0, 2)) bad("srup_tone_apply: highlights and shadows must be 0..2");
        if (!between(opt.color_from, 0, 50) || !(opt.color_to > opt.color_from)) bad("srup_tone_apply: color_to must be above color_from");
        const FieldRect r = place(opt, width, height, "srup_tone_apply");
        ToneTint t;
        if (opt.tint) {
            srup_tone_tint n;
            srup_tone_tint_init(&n);
            const srup_tone_tint in = read_struct(opt.tint, n);
            if (in.points < 0 || in.points > kTintSteps) bad("srup_tone_apply: the tint is not from srup_tone_measure_tint");
            t.points = in.points;
            std::copy_n(in.x, kTintSteps, t.x), std::copy_n(in.a, kTintSteps, t.a), std::copy_n(in.b, kTintSteps, t.b);
        }
        tone_apply(fields, field_w, field_h, opt.highlights, opt.shadows, opt.color_from, opt.color_to, opt.tint ? &t : nullptr, rgb, r);
        return SRUP_OK;
    });
}

void srup_restore_apply_options_init(srup_restore_apply_options* o) {
    if (!o) return;
    std::memset(o, 0, sizeof *o);
    o->size = sizeof *o;
    o->weight = 1.0f;
}

srup_status srup_restore_apply(const float* fields, int32_t field_w, int32_t field_h, const srup_restore_curve* curve,
                               const srup_restore_apply_options* o, float* rgb, int32_t width, int32_t height) {
    return api_guard([&] {
        check_buffers(fields, field_w, field_h, rgb, width, height, "srup_restore_apply");
        srup_restore_apply_options d;
        srup_restore_apply_options_init(&d);
        const srup_restore_apply_options opt = read_struct(o, d);
        if (!between(opt.weight, 0, 1) || !between(opt.keep_tint, 0, 1)) bad("srup_restore_apply: weight and keep_tint must be 0..1");
        const RestoreCurve c = read_curve(curve, "srup_restore_apply");
        restore_apply(fields, field_w, field_h, c, opt.weight, opt.keep_tint, rgb, place(opt, width, height, "srup_restore_apply"));
        return SRUP_OK;
    });
}

srup_status srup_paint_apply(const srup_adapter_info* info, const float* fields, int32_t field_w, int32_t field_h,
                             const srup_restore_curve* curve, float* rgb, int32_t width, int32_t height) {
    return api_guard([&] {
        const srup_adapter_info i = checked(info, true);
        if (i.kind != SRUP_ADAPTER_PAINT) throw ApiError(SRUP_E_MISMATCH, "srup_paint_apply: the adapter does not paint");
        check_buffers(fields, field_w, field_h, rgb, width, height, "srup_paint_apply");
        if (!width || !height) return SRUP_OK;
        parallel_strided(height, static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u)), [&](int y) {
            float* p = rgb + static_cast<size_t>(y) * width * 3;
            for (int x = 0; x < width; ++x, p += 3) p[0] = p[1] = p[2] = (p[0] + p[1] + p[2]) / 3.0f;
        });
        if (draws(i))
            paint_tones(fields + static_cast<size_t>(kGuidedFields) * field_w * field_h, field_w, field_h, read_curve(curve, "srup_paint_apply"), 0.0f,
                        i.numbers[2], rgb, {0, 0, width, height, width, height});
        colorize_apply(fields, field_w, field_h, i.numbers[3] > 0 ? 0.0f : 1.0f, rgb, width, height, 0, 0, width, height, nullptr);
        return SRUP_OK;
    });
}

void srup_paint_tones_options_init(srup_paint_tones_options* o) {
    if (!o) return;
    std::memset(o, 0, sizeof *o);
    o->size = sizeof *o;
}

srup_status srup_paint_tones(const srup_adapter_info* info, const float* fields, int32_t field_w, int32_t field_h,
                             const srup_restore_curve* curve, const srup_paint_tones_options* o, float* rgb, int32_t width, int32_t height) {
    return api_guard([&] {
        const srup_adapter_info i = checked(info, true);
        if (!draws(i)) throw ApiError(SRUP_E_MISMATCH, "srup_paint_tones: the adapter does not draw photos anew");
        check_buffers(fields, field_w, field_h, rgb, width, height, "srup_paint_tones");
        srup_paint_tones_options d;
        srup_paint_tones_options_init(&d);
        const srup_paint_tones_options opt = read_struct(o, d);
        const float from = opt.painted ? i.numbers[2] : 0.0f;
        if (!between(opt.contrast, 0, 1)) bad("srup_paint_tones: contrast must be 0..1");
        if (!width || !height) return SRUP_OK;
        paint_tones(fields + static_cast<size_t>(kGuidedFields) * field_w * field_h, field_w, field_h, read_curve(curve, "srup_paint_tones"), from,
                    opt.contrast, rgb, place(opt, width, height, "srup_paint_tones"));
        return SRUP_OK;
    });
}

srup_status srup_contrast_apply(const srup_restore_curve* curve, float contrast, float strength, float* rgb, int32_t width,
                                int32_t height) {
    return srup_contrast_apply_kept(curve, contrast, strength, nullptr, rgb, width, height);
}

srup_status srup_contrast_apply_kept(const srup_restore_curve* curve, float contrast, float strength_all, const float* kept, float* rgb,
                                     int32_t width, int32_t height) {
    return api_guard([&] {
        if (width < 0 || height < 0 || (width && height && !rgb)) bad("srup_contrast_apply: bad argument");
        if (!between(contrast, 0, 1) || !between(strength_all, 0, 2)) bad("srup_contrast_apply: contrast must be 0..1 and strength 0..2");
        const bool curved = curve && contrast > 0.0f;
        if (!curved && strength_all == 1.0f) return SRUP_OK;
        RestoreCurve c;
        if (curved) c = read_curve(curve, "srup_contrast_apply").share(contrast);
        parallel_strided(height, static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u)), [&](int y) {
            float* p = rgb + static_cast<size_t>(y) * width * 3;
            const float* keep = kept ? kept + static_cast<size_t>(y) * width : nullptr;
            for (int x = 0; x < width; ++x, p += 3) {
                float strength = strength_all;
                if (keep && keep[x] != 0.0f) {  // (a NaN is no share: nothing is kept)
                    const float k = keep[x] >= -1.0f ? std::min(keep[x], 2.0f) : keep[x] < -1.0f ? -1.0f : 0.0f;
                    strength = k == 1.0f ? 1.0f : strength_all + (1.0f - strength_all) * k;
                    if (!curved && strength == 1.0f) continue;
                }
                const CutPixel in(p);
                float fy, a, b;
                lab_from_srgb(in.q[0], in.q[1], in.q[2], fy, a, b);
                srgb_from_lab_open(curved ? curve_fy(c, fy) : fy, a * strength, b * strength, p);
                if (strength == 0.0f) p[0] = p[1] = p[2] = p[1] + in.mean_rest();  // neutral to the last bit
                else in.add_rest(p, strength);
            }
        });
        return SRUP_OK;
    });
}

srup_status srup_lab_from_rgb(const float* rgb, float* lab, size_t count) {
    return api_guard([&] {
        if (count && (!rgb || !lab)) bad("srup_lab_from_rgb: bad argument");
        constexpr size_t kPart = 65536;
        const size_t parts = (count + kPart - 1) / kPart;
        const auto part = [&](size_t k) {
            for (size_t i = k * kPart; i < std::min(count, (k + 1) * kPart); ++i) {
                float fy, a, b;
                lab_from_srgb(rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2], fy, a, b);
                lab[3 * i] = 116.0f * fy - 16.0f, lab[3 * i + 1] = a, lab[3 * i + 2] = b;
            }
        };
        if (parts <= 1) {
            if (parts) part(0);
            return SRUP_OK;
        }
        const size_t threads = std::min<size_t>(parts, std::clamp(std::thread::hardware_concurrency(), 1u, 16u));
        parallel_strided(static_cast<int>(threads), static_cast<int>(threads), [&](int t) {
            for (size_t k = t; k < parts; k += threads) part(k);
        });
        return SRUP_OK;
    });
}

}  // extern "C"
