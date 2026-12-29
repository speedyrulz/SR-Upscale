// C interface of the touch-up of a photo before its upscale (srup.h, "touch-up"; touch.h).
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

#include "api_internal.h"
#include "touch.h"
#include "touch_move.h"

using namespace srup;

// The surroundings are made for one position of the sliders before Highlights and Shadows, and kept: a picture done in parts asks for
// the same each time, and so does moving these two. Two of them: the viewer and the job behind it may ask for different ones by turns.
namespace {
struct Measured {
    TouchMeasure measure, rough;

    std::shared_ptr<const TouchSurroundings> surroundings(const TouchTones& t) const {
        std::lock_guard lk(m_);
        if (!is(last_[0], t)) {
            std::swap(last_[0], last_[1]);
            if (!is(last_[0], t)) last_[0] = {t, std::make_shared<const TouchSurroundings>(touch_surroundings(measure, TouchCurve(measure, t)))};
        }
        return last_[0].made;
    }
    // The plane that the surroundings of a position are made from. `quick`: the rough one, unless they are there.
    const TouchMeasure& plane(const TouchTones& t, bool quick) const {
        if (!quick || !t.local()) return measure;
        std::unique_lock lk(m_, std::try_to_lock); // (else they are being made, which would take far longer than the rough ones)
        return lk && (is(last_[0], t) || is(last_[1], t)) ? measure : rough;
    }
    TouchPosition position(const TouchSliders& s, const TouchMeasure& by) const {
        if (!s.tones.local()) return TouchPosition(by, s, nullptr);
        return TouchPosition(by, s, &by == &measure ? surroundings(s.tones) : std::make_shared<const TouchSurroundings>(touch_surroundings(by, TouchCurve(by, s.tones))));
    }

private:
    struct Kept {
        TouchTones of;
        std::shared_ptr<const TouchSurroundings> made;
    };
    static bool is(const Kept& k, const TouchTones& t) {
        return k.made && t.auto_levels == k.of.auto_levels && t.brightness == k.of.brightness && t.contrast == k.of.contrast;
    }
    mutable std::mutex m_;
    mutable Kept last_[2];  // the one asked for last first
};
}  // namespace

struct srup_touch_measure {
    std::shared_ptr<const Measured> of;
};

struct srup_touch_position {
    std::shared_ptr<const Measured> of;
    TouchSliders sliders;
    const TouchMeasure& by;
    const bool later;  // `position` is without its surroundings: made when srup_touch_move asks for them first
    const bool soon;   // these are the rough ones then, unless the others are there
    TouchPosition position;

    srup_touch_position(std::shared_ptr<const Measured> m, const TouchSliders& s, bool quick, bool wait, bool soon_)
        : of(std::move(m)), sliders(s), by(of->plane(s.tones, quick)), later(wait && s.tones.local()), soon(soon_), position(later ? TouchPosition(by, s, nullptr) : of->position(s, by)) {}
    const TouchPosition& ready() const {
        if (!later) return position;
        std::call_once(once_, [&] { made_ = std::make_unique<const TouchPosition>(of->position(sliders, soon ? of->plane(sliders.tones, true) : by)); });
        return *made_;
    }

private:
    mutable std::once_flag once_;
    mutable std::unique_ptr<const TouchPosition> made_;
};

namespace {

[[noreturn]] void bad(const std::string& what) { throw ApiError(SRUP_E_INVALID_ARGUMENT, what); }
bool slider(float v) { return v >= -100.0f && v <= 100.0f; }  // (not one that is no number)

void check_picture(const float* rgb, int32_t width, int32_t height, const char* fn) {
    if (width < 0 || height < 0 || (width && height && !rgb)) bad(std::string(fn) + ": bad picture");
}

TouchTones read_tones(const srup_touch_tones& o, const char* fn) {
    if (!slider(o.brightness) || !slider(o.contrast) || !slider(o.highlights) || !slider(o.shadows)) bad(std::string(fn) + ": the sliders go from -100 to 100");
    return {o.auto_levels != 0, o.brightness, o.contrast, o.highlights, o.shadows};
}

}  // namespace

extern "C" {

srup_status srup_touch_measure_create(const float* rgb, int32_t width, int32_t height, srup_touch_measure** out) {
    return api_guard([&] {
        if (out) *out = nullptr;
        if (!rgb || !out || width < 1 || height < 1) bad("srup_touch_measure_create: bad argument");
        auto m = std::make_shared<Measured>();
        m->measure = touch_measure(rgb, width, height);
        m->rough = touch_rough(m->measure);
        *out = new srup_touch_measure{std::move(m)};
        return SRUP_OK;
    });
}

srup_status srup_touch_measure_destroy(srup_touch_measure* m) {
    return api_guard([&] {
        delete m;
        return SRUP_OK;
    });
}

void srup_touch_tones_init(srup_touch_tones* t) {
    if (!t) return;
    std::memset(t, 0, sizeof *t);
    t->size = sizeof *t;
}

srup_status srup_touch_tones_apply(const srup_touch_measure* m, const srup_touch_tones* t, float* rgb, int32_t width, int32_t height) {
    return api_guard([&] {
        if (!m || !size_ok(t)) bad("srup_touch_tones_apply: bad argument");
        check_picture(rgb, width, height, "srup_touch_tones_apply");
        srup_touch_tones d;
        srup_touch_tones_init(&d);
        const srup_touch_tones o = read_struct(t, d);
        const TouchTones tones = read_tones(o, "srup_touch_tones_apply");
        const TouchRect r{o.x, o.y, width, height, o.full_width ? o.full_width : width, o.full_height ? o.full_height : height};
        if (r.x < 0 || r.y < 0 || static_cast<int64_t>(r.x) + width > r.full_w || static_cast<int64_t>(r.y) + height > r.full_h)
            bad("srup_touch_tones_apply: the rectangle is outside the picture");
        if (!width || !height) return SRUP_OK;
        const auto s = tones.local() ? m->of->surroundings(tones) : nullptr;
        touch_tones_apply(m->of->measure, tones, s.get(), rgb, r);
        return SRUP_OK;
    });
}

void srup_touch_colors_init(srup_touch_colors* c) {
    if (!c) return;
    std::memset(c, 0, sizeof *c);
    c->size = sizeof *c;
}

srup_status srup_touch_colors_apply(const srup_touch_colors* c, float* rgb, int32_t width, int32_t height) {
    return api_guard([&] {
        if (!size_ok(c)) bad("srup_touch_colors_apply: bad argument");
        check_picture(rgb, width, height, "srup_touch_colors_apply");
        srup_touch_colors d;
        srup_touch_colors_init(&d);
        const srup_touch_colors o = read_struct(c, d);
        if (!slider(o.warmth) || !slider(o.tint)) bad("srup_touch_colors_apply: warmth and tint go from -100 to 100");
        if (!slider(o.saturation) || !slider(o.vibrance)) bad("srup_touch_colors_apply: saturation and vibrance go from -100 to 100");
        if ((o.stride && o.stride < width) || (o.layer_stride && o.layer_stride < width))
            bad("srup_touch_colors_apply: a row is longer than the stride");
        touch_colors_apply({o.warmth, o.tint, o.color, o.light, o.stride, o.layer_stride, o.saturation, o.vibrance}, rgb, width, height);
        return SRUP_OK;
    });
}

srup_status srup_touch_position_create(const srup_touch_measure* m, const srup_touch_tones* tones, const srup_touch_colors* colors, int32_t rough,
                                       srup_touch_position** out) {
    return api_guard([&] {
        if (out) *out = nullptr;
        if (!m || !out || (tones && !size_ok(tones)) || (colors && !size_ok(colors))) bad("srup_touch_position_create: bad argument");
        srup_touch_tones t;
        srup_touch_tones_init(&t);
        srup_touch_colors c;
        srup_touch_colors_init(&c);
        t = read_struct(tones, t), c = read_struct(colors, c);
        if (!slider(c.warmth) || !slider(c.tint)) bad("srup_touch_position_create: warmth and tint go from -100 to 100");
        if (!slider(c.saturation) || !slider(c.vibrance)) bad("srup_touch_position_create: saturation and vibrance go from -100 to 100");
        if (c.color || c.light) bad("srup_touch_position_create: color and light laid on by hand are no part of it");
        const TouchSliders s{read_tones(t, "srup_touch_position_create"), c.warmth, c.tint, c.saturation, c.vibrance};
        *out = new srup_touch_position(m->of, s, (rough & 1) != 0, (rough & 2) != 0, (rough & 4) != 0);
        return SRUP_OK;
    });
}

srup_status srup_touch_position_destroy(srup_touch_position* p) {
    return api_guard([&] {
        delete p;
        return SRUP_OK;
    });
}

void srup_touch_move_options_init(srup_touch_move_options* o) {
    if (!o) return;
    std::memset(o, 0, sizeof *o);
    o->size = sizeof *o;
    o->w = o->h = 1;
}

srup_status srup_touch_move(const srup_touch_position* was, const srup_touch_position* now, const srup_touch_move_options* o, float* linear, int32_t width,
                            int32_t height) {
    return api_guard([&] {
        if (o && !size_ok(o)) bad("srup_touch_move: bad argument");
        check_picture(linear, width, height, "srup_touch_move");
        srup_touch_move_options d;
        srup_touch_move_options_init(&d);
        d = read_struct(o, d);
        if (!(d.w > 0) || !(d.h > 0) || !std::isfinite(d.x + d.y + d.w + d.h)) bad("srup_touch_move: bad place");
        if (d.stride && d.stride < width) bad("srup_touch_move: a row is longer than the stride");
        TouchMove(was ? &was->ready() : nullptr, now ? &now->ready() : nullptr, d.laid != 0)
            .apply(linear, d.stride, width, height, {d.x, d.y, d.w, d.h}, d.plain);
        return SRUP_OK;
    });
}

srup_status srup_touch_move_numbers(const srup_touch_position* was, const srup_touch_position* now, int32_t laid, srup_touch_numbers* out) {
    return api_guard([&] {
        if (!size_ok(out)) bad("srup_touch_move_numbers: bad argument");
        const TouchNumbers n = TouchMove(was ? &was->position : nullptr, now ? &now->position : nullptr, laid != 0).numbers();
        srup_touch_numbers r;
        std::memset(&r, 0, sizeof r);
        static_assert(sizeof r.was == sizeof n.was && sizeof r.steps == sizeof n.steps && sizeof(TouchStep) == 4 * sizeof(float));
        std::memcpy(r.was, n.was, sizeof r.was), std::memcpy(r.now, n.now, sizeof r.now), std::memcpy(r.steps, n.steps, sizeof r.steps);
        r.back = n.back ? &n.back->v : nullptr, r.back_count = n.back_count;
        const auto plane = [](const srup_touch_position* p) {
            srup_touch_plane t{};
            if (!p || !p->sliders.tones.local()) return t;
            const TouchMeasure& m = p->by;
            t = {m.light.data(), m.w, m.h, touch_reach(m), 0, static_cast<double>(m.width) / m.cell, static_cast<double>(m.height) / m.cell};
            return t;
        };
        r.was_plane = plane(was), r.now_plane = plane(now);
        if (n.steps[4] != 0 || n.steps[5] != 0) r.gamut = TouchGamut::get().table(), r.gamut_width = TouchGamut::kHues + 1, r.gamut_height = TouchGamut::kLights;
        r.size = sizeof r;
        write_struct(out, r);
        return SRUP_OK;
    });
}

}  // extern "C"
