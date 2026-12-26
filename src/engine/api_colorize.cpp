// C interface: a chroma put on a picture, and the defaults of the colourisers' structs (srup.h, "colourisation"). Their
// models are in api_colorize_model.cpp.
#include <cstddef>

#include "adapter_fields.h"
#include "api_internal.h"
#include "colorize_apply.h"

using namespace srup;

namespace {

srup_colorize_apply_options default_apply() {
    srup_colorize_apply_options o{};
    o.size = sizeof o;
    o.strength = 1.0f;
    o.contrast = 1.0f;
    return o;
}

}  // namespace

extern "C" {

void srup_colorize_model_info_init(srup_colorize_model_info* info) {
    if (!info) return;
    *info = {};
    info->size = sizeof *info;
    info->device = -1;
    info->input_size = SRUP_COLORIZE_INPUT;
}

void srup_colorize_options_init(srup_colorize_options* o) {
    if (!o) return;
    *o = {};
    o->size = sizeof *o;
    o->tone = SRUP_COLORIZE_TONE;
    o->local = -1;
}

void srup_colorize_apply_options_init(srup_colorize_apply_options* o) {
    if (o) *o = default_apply();
}

srup_status srup_colorize_apply(const float* ab, int32_t ab_width, int32_t ab_height,
                                const srup_colorize_apply_options* o, float* rgb, int32_t width, int32_t height) {
    return api_guard([&] {
        if (!ab || ab_width <= 0 || ab_height <= 0 || width < 0 || height < 0 || (width && height && !rgb))
            return api_fail(SRUP_E_INVALID_ARGUMENT, "srup_colorize_apply: bad argument");
        const srup_colorize_apply_options opt = read_struct(o, default_apply());
        const int fw = opt.full_width ? opt.full_width : width, fh = opt.full_height ? opt.full_height : height;
        if (opt.x < 0 || opt.y < 0 || static_cast<int64_t>(opt.x) + width > fw || static_cast<int64_t>(opt.y) + height > fh)
            return api_fail(SRUP_E_INVALID_ARGUMENT, "srup_colorize_apply: the rectangle is outside the picture");
        if (!(opt.strength >= 0.0f && opt.strength <= 2.0f))
            return api_fail(SRUP_E_INVALID_ARGUMENT, "srup_colorize_apply: strength must be 0..2");
        if (!(opt.contrast >= 0.0f && opt.contrast <= 1.0f))
            return api_fail(SRUP_E_INVALID_ARGUMENT, "srup_colorize_apply: contrast must be 0..1");
        const bool curved = opt.curve && opt.contrast > 0.0f;
        RestoreCurve curve;
        if (curved) curve = read_curve(opt.curve, "srup_colorize_apply").share(opt.contrast);
        colorize_apply(ab, ab_width, ab_height, opt.strength, rgb, width, height, opt.x, opt.y, fw, fh, curved ? &curve : nullptr);
        return SRUP_OK;
    });
}

}  // extern "C"
