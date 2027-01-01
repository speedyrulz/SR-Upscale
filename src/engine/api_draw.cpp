// C interface: a photo drawn anew before its upscale (srup.h, srup_engine_draw_photo). A job of scale 1 of the enlarged photo,
// so its tiles, their seams, the devices and the memory are those of every upscale.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "adapter_fields.h"
#include "area_plan.h"
#include "api_internal.h"
#include "api_objects.h"
#include "film_grain.h"
#include "model_info.h"
#include "parallel.h"

using namespace srup;

namespace {

void ok(srup_status s) {
    if (s != SRUP_OK) throw ApiError(s, srup_last_error_message());
}

srup_adapter_info drawing(const srup_adapter_info* info) {
    if (!size_ok(info)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "info is null");
    srup_adapter_info d;
    srup_adapter_info_init(&d);
    d.kind = -1;
    const srup_adapter_info i = read_struct(info, d);
    if (i.kind != SRUP_ADAPTER_PAINT || !(i.numbers[1] > 0))
        throw ApiError(SRUP_E_MISMATCH, "the adapter \"" + std::string(i.id) + "\" does not draw photos anew");
    const float *n = i.numbers;
    if (i.first_long_side < 16 || !(n[4] >= 2) || !(n[5] >= 1 && n[5] <= 4) || !(n[6] >= 16) || !(n[7] >= n[6] && n[7] <= 1 << 14))
        throw ApiError(SRUP_E_INVALID_ARGUMENT, "info is not from srup_adapter_identify");
    return i;
}

// The photo's size at which its long side is `side`.
void size_at(int width, int height, double side, int& w, int& h) {
    const double longest = std::max(width, height);
    w = std::max(16, static_cast<int>(std::lround(width * side / longest)));
    h = std::max(16, static_cast<int>(std::lround(height * side / longest)));
}

int tiles(int w, int h) {
    int n = 0;
    for (const AreaStrip& s : plan_area(w, h, kAreaMinOverlap).strips) n += s.count;
    return n;
}

// How much of a blurred print a photo is, 0..1, by its blur (edge_blur) at the long side kSeen.
constexpr int kSeen = 1024;
double blurred_print(double blur) { return std::clamp((blur - 1.6) / (2.2 - 1.6), 0.0, 1.0); }

// The tiles of a drawing, for the next one of a photo that is the same but for a part (srup_engine_draw_touched_photo): `was`, those of the one
// before, or none; `now`: where they are put, or null. touched: the mask (w x h) reaches into a tile of a picture of pw x ph.
struct Drawn {
    int w = 0, h = 0;
    float timestep = 0, strength = 0;
    bool lines = false;
    ModelBinding made_with;
    std::vector<TilePixels> tiles;
};
struct Again {
    const std::vector<Drawn>* was = nullptr;
    std::vector<Drawn>* now = nullptr;
    std::vector<float> mask;
    int w = 0, h = 0;
    size_t stage = 0;  // the next one

    bool touched(const Grid& g, int i) const { return mask_touches(mask, mask_part(g, g.output_rect(i), w, h)); }
    int count(int pw, int ph) const {
        if (!was) return tiles(pw, ph);
        const auto g = shared_grid(pw, ph, 1, kAreaMinOverlap, Tiling::Area);
        int n = 0;
        for (int i = 0; i < g->count(); ++i) n += touched(*g, i);
        return n;
    }
};

struct Steps {
    srup_step_fn fn;
    void* user;
    int done, total;
};
void on_tile(void* user, srup_job*, const srup_tile_result*) {
    Steps& s = *static_cast<Steps*>(user);
    ++s.done;
    if (s.fn) s.fn(s.user, s.done, s.total);
}

struct Close {
    void operator()(srup_image* i) const { srup_image_destroy(i); }
    void operator()(srup_job* j) const { srup_job_destroy(j); }
};

// Draws the picture (8 bits, w x h) anew in tiles, freely as `timestep` says, with the part `strength` of the adapter. Its colours get
// no stronger than those of `light`, and it stays as light: place by place (broad), or over all. lines: with the numbers that draw
// the lightness alone.
srup_status draw_once(srup_engine* e, const srup_adapter_info& i, const std::vector<uint8_t>& px, const std::vector<uint8_t>& light, int w, int h,
                      float timestep, float strength, bool broad, Steps& steps, srup_cancel* cancel, std::vector<float>& drawn, Again& again, bool lines = false) {
    srup_job_settings s;
    srup_job_settings_init(&s);
    s.scale = 1;
    s.timestep = timestep;
    s.own_tones = 1;  // the light is held below
    std::memcpy(s.upscale_adapter, i.id, sizeof s.upscale_adapter);
    std::unique_ptr<srup_image, Close> image;
    std::unique_ptr<srup_job, Close> job;
    {
        srup_image* p = nullptr;
        ok(srup_image_from_pixels(w, h, SRUP_FORMAT_RGB8, px.data(), static_cast<size_t>(w) * 3, &p));
        image.reset(p);
        srup_job* j = nullptr;
        ok(srup_job_create(image.get(), &s, &j));
        job.reset(j);
    }
    image.reset();
    job->job->signal_share = strength, job->job->signal_light = lines, job->job->drawn_anew = true;
    Job& J = *job->job;
    const int count = J.grid().count();
    if (again.was) {
        const Drawn* const d = again.stage < again.was->size() ? &(*again.was)[again.stage] : nullptr;
        if (!d || d->w != w || d->h != h || d->timestep != timestep || d->strength != strength || d->lines != lines || d->tiles.size() != static_cast<size_t>(count))
            return api_guard([]() -> srup_status { throw ApiError(SRUP_E_MISMATCH, "the photo was drawn in another way before"); });
        J.binding = d->made_with;  // (the run compares it with the engine's)
        for (int k = 0; k < count; ++k)
            if (!again.touched(J.grid(), k)) J.store(k, d->tiles[k]);
    }
    ++again.stage;
    srup_run_options run;
    srup_run_options_init(&run);
    run.on_tile = on_tile, run.user = &steps;
    const srup_status st = srup_engine_run(e, job.get(), &run, cancel);
    if (st != SRUP_OK) return st;  // the message is the run's
    if (again.now) {
        Drawn d{w, h, timestep, strength, lines, J.binding, {}};
        for (int k = 0; k < count; ++k) d.tiles.push_back(J.pixels(k));
        again.now->push_back(std::move(d));
    }

    const size_t row = static_cast<size_t>(w) * 3;
    drawn.resize(row * h);
    srup_blend_options b;
    srup_blend_options_init(&b);
    b.format = SRUP_FORMAT_RGB_F32, b.pixels = drawn.data(), b.stride = row * sizeof(float);
    ok(srup_job_blend(job.get(), &b, cancel));
    std::vector<float> before(row * h);
    for (size_t k = 0; k < before.size(); ++k) before[k] = light[k] / 255.0f;
    if (broad) hold_light(before.data(), i.numbers[4] * std::max(w, h) / i.first_long_side, drawn.data(), w, h);
    else hold_mean_light(before.data(), drawn.data(), w, h);
    if (!(i.numbers[3] > 0) && !lines) hold_strength(before.data(), drawn.data(), w, h);
    return SRUP_OK;
}

}  // namespace

struct srup_drawing {
    double blur = 0;  // of the photo, which says how it is drawn
    std::vector<Drawn> stages;
};

namespace {

// blur: that of the photo (edge_blur at kSeen); rgb: replaced only on SRUP_OK.
srup_status draw(srup_engine* e, const srup_adapter_info& i, double blur, float* rgb, int width, int height, int creativity, int32_t* gentle, srup_step_fn on_step,
                 void* user, srup_cancel* cancel, Again& again) {
    const bool grey = i.numbers[3] > 0;
    const double longest = std::max(width, height), blurred = blurred_print(blur);
    const auto times = creativity_timesteps(4);
    Steps steps{on_step, user, 0, 0};
    std::vector<float> photo(rgb, rgb + static_cast<size_t>(width) * height * 3), drawn;
    std::vector<uint8_t> px;
    int w = 0, h = 0;
    srup_status st = SRUP_OK;
    if (blurred > 0) {
        // Drawn as large as it is, such a print gets its grain and the mottle of the paper drawn as skin and cloth. What it can
        // show fits a much smaller picture, without them, and the model does with that what it was made for: four times the
        // size. Always as freely as it can: drawn with less, the marks that are left are not replaced but sharpened, into
        // spots and threads. (An adapter for black-and-white was not taught blur: all of it would keep that, half of it
        // leaves enough of the model's own drawing.) The light is held only over all: beside a border that was blurred and
        // is sharp now, a broad hold leaves a bright rim.
        constexpr double kSharp = 1.0, kGrain = 5;  // the blur that is left, in pixels; the grain that goes, in levels
        size_at(width, height, std::min({longest, kSharp * kSeen / blur, i.numbers[7] / 4.0}), w, h);
        take_specks(photo.data(), width, height, blur * longest / kSeen, blurred);
        std::vector<uint8_t> small;
        resize_photo(photo.data(), width, height, w, h, small);
        take_grain(small, w, h, kGrain * (0.4 + 0.6 * blurred));
        photo.resize(small.size());
        for (size_t k = 0; k < small.size(); ++k) photo[k] = small[k] / 255.0f;
        resize_photo(photo.data(), w, h, 4 * w, 4 * h, px);
        w *= 4, h *= 4;
        // Letters and badges: where they are blurred, the model takes their colours for something to draw and makes an emblem
        // of a "C". Of a grey copy it draws what is there, so where the two drawings disagree the lightness is that one's.
        const bool apart = !grey && i.numbers[1] > 1;
        steps.total = again.count(w, h) * (apart ? 2 : 1);
        st = draw_once(e, i, px, px, w, h, times.at(grey ? 5 + creativity / 4 : 8), grey ? 0.5f : 1.0f, false, steps, cancel, drawn, again);
        if (st == SRUP_OK && apart) {
            without_colours(px, w, h);
            std::vector<float> light;
            st = draw_once(e, i, px, px, w, h, times.at(8), 1.0f, false, steps, cancel, light, again, true);
            if (st == SRUP_OK) take_lines(light.data(), drawn.data(), w, h);
        }
    } else {
        const double side = std::clamp(longest * i.numbers[5], double(i.numbers[6]), double(i.numbers[7]));
        size_at(width, height, grey ? std::max(side, longest) : side, w, h);
        resize_photo(photo.data(), width, height, w, h, px);
        steps.total = again.count(w, h);
        if (grey) st = draw_once(e, i, px, px, w, h, times.at(creativity), 1.0f, true, steps, cancel, drawn, again);
        else {
            // First large and as freely as the model can, whatever Creativity is: drawn with less, what is a little blurred stays
            // and the new shapes lie over it. Then about as large as the photo is, where cloth, land and skin become one
            // picture; what is small is sharp by then and stays.
            int w2 = 0, h2 = 0;
            size_at(width, height, std::clamp(longest, double(i.numbers[6]), double(i.numbers[7])), w2, h2);
            steps.total += again.count(w2, h2);
            st = draw_once(e, i, px, px, w, h, times.at(8), 1.0f, true, steps, cancel, drawn, again);
            if (st != SRUP_OK) return st;
            resize_photo(drawn.data(), w, h, w2, h2, px);
            std::vector<uint8_t> light;
            resize_photo(photo.data(), width, height, w2, h2, light);
            w = w2, h = h2;
            st = draw_once(e, i, px, light, w, h, times.at(std::min(8, creativity + 4)), 1.0f, true, steps, cancel, drawn, again);
            if (st != SRUP_OK) return st;
            // The model draws skin, cloth and land with more contrast than any photo has, at every Creativity.
            std::vector<float> before(light.size());
            for (size_t k = 0; k < before.size(); ++k) before[k] = light[k] / 255.0f;
            calm_detail(before.data(), 0.45 + 0.55 * creativity / 8, drawn.data(), w, h);
        }
    }
    if (st != SRUP_OK) return st;
    resize_photo(drawn.data(), w, h, width, height, px);
    for (size_t k = 0; k < px.size(); ++k) rgb[k] = px[k] / 255.0f;
    if (gentle) *gentle = blurred > 0 && !grey;
    return SRUP_OK;
}

}  // namespace

extern "C" {

srup_status srup_engine_draw_photo(srup_engine* e, const srup_adapter_info* info, float* rgb, int32_t width, int32_t height,
                                   int32_t creativity, int32_t* gentle, srup_step_fn on_step, void* user, srup_cancel* cancel) {
    return srup_engine_draw_toned_photo(e, info, rgb, rgb, width, height, creativity, gentle, on_step, user, cancel);
}

srup_status srup_engine_draw_toned_photo(srup_engine* e, const srup_adapter_info* info, const float* plain, float* rgb, int32_t width, int32_t height,
                                         int32_t creativity, int32_t* gentle, srup_step_fn on_step, void* user, srup_cancel* cancel) {
    return api_guard([&] {
        const srup_adapter_info i = drawing(info);
        if (!e || !plain || !rgb || width < 1 || height < 1 || creativity < 0 || creativity > 8)
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "srup_engine_draw_photo: bad argument");
        Again all;
        return draw(e, i, edge_blur(plain, width, height, kSeen), rgb, width, height, creativity, gentle, on_step, user, cancel, all);
    });
}

srup_status srup_engine_draw_touched_photo(srup_engine* e, const srup_adapter_info* info, const float* plain, float* rgb, int32_t width, int32_t height,
                                           int32_t creativity, int32_t* gentle, srup_step_fn on_step, void* user, srup_cancel* cancel,
                                           srup_drawing** kept, const float* mask, int32_t mask_width, int32_t mask_height) {
    return api_guard([&] {
        const srup_adapter_info i = drawing(info);
        if (!e || !rgb || width < 1 || height < 1 || creativity < 0 || creativity > 8 || !kept || (!*kept && !plain) ||
            (*kept && (!mask || mask_width < 1 || mask_height < 1 || mask_width > 1 << 14 || mask_height > 1 << 14)))
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "srup_engine_draw_touched_photo: bad argument");
        Again again;
        if (*kept) {
            again.was = &(*kept)->stages, again.w = mask_width, again.h = mask_height;
            again.mask.assign(mask, mask + static_cast<size_t>(mask_width) * mask_height);
            const srup_status st = draw(e, i, (*kept)->blur, rgb, width, height, creativity, gentle, on_step, user, cancel, again);
            if (st != SRUP_E_MISMATCH) return st;
        }
        auto made = std::make_unique<srup_drawing>();
        made->blur = *kept ? (*kept)->blur : edge_blur(plain, width, height, kSeen);
        again = {};
        again.now = &made->stages;
        const srup_status st = draw(e, i, made->blur, rgb, width, height, creativity, gentle, on_step, user, cancel, again);
        if (st == SRUP_OK) *kept = made.release();
        return st;
    });
}

void srup_drawing_destroy(srup_drawing* d) { delete d; }

srup_status srup_make_grain(const float* photo, int32_t width, int32_t height, const float* drawn, int32_t drawn_width, int32_t drawn_height,
                            int8_t* grain) {
    return api_guard([&] {
        if (!photo || !drawn || !grain || width < 1 || height < 1 || drawn_width < 1 || drawn_height < 1)
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "srup_make_grain: bad argument");
        film_grain(photo, width, height, drawn, drawn_width, drawn_height, grain);
        return SRUP_OK;
    });
}

void srup_grain_options_init(srup_grain_options* o) {
    if (!o) return;
    std::memset(o, 0, sizeof *o);
    o->size = sizeof *o;
}

srup_status srup_grain_apply(const int8_t* grain, int32_t grain_w, int32_t grain_h, const srup_grain_options* o, float* rgb, int32_t width,
                             int32_t height) {
    return api_guard([&] {
        srup_grain_options d;
        srup_grain_options_init(&d);
        if (!size_ok(o)) throw ApiError(SRUP_E_INVALID_ARGUMENT, "srup_grain_apply: options are null");
        const srup_grain_options g = read_struct(o, d);
        const FieldRect r{g.x, g.y, width, height, g.full_width ? g.full_width : width, g.full_height ? g.full_height : height};
        if (!grain || grain_w < 1 || grain_h < 1 || width < 0 || height < 0 || (width && height && !rgb) || !(g.amount >= 0 && g.amount <= 2) || r.x < 0 ||
            r.y < 0 || static_cast<int64_t>(r.x) + width > r.full_w || static_cast<int64_t>(r.y) + height > r.full_h)
            throw ApiError(SRUP_E_INVALID_ARGUMENT, "srup_grain_apply: bad argument");
        lay_grain(grain, grain_w, grain_h, g.amount, rgb, r);
        return SRUP_OK;
    });
}

}  // extern "C"
