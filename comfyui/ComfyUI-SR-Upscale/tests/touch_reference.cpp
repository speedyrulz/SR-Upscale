// The app's own TouchPicture.cpp and the engine's own touch.cpp as a library, for test_steps.py: the engine's functions with
// their names in srup.h, so that steps.py runs on them, and reference_touch, the app's way through them.
#include <cstring>
#include <vector>

#include "Adapters.h"
#include "TouchPicture.h"
#include "cielab.h"
#include "touch.h"

struct srup_touch_measure { srup::TouchMeasure of; };

namespace srup_app
{
    EngineError CaptureError(EngineApi const&, srup_status status) // (EngineApi.cpp needs Windows)
    {
        EngineError e;
        e.status = status;
        return e;
    }
}

extern "C" {
srup_status srup_touch_measure_create(float const* rgb, int32_t width, int32_t height, srup_touch_measure** out)
{
    *out = new srup_touch_measure{srup::touch_measure(rgb, width, height)};
    return SRUP_OK;
}
srup_status srup_touch_measure_destroy(srup_touch_measure* m) { return delete m, SRUP_OK; }
void srup_touch_tones_init(srup_touch_tones* t) { std::memset(t, 0, sizeof *t), t->size = sizeof *t; }
srup_status srup_touch_tones_apply(srup_touch_measure const* m, srup_touch_tones const* t, float* rgb, int32_t width, int32_t height)
{
    srup::TouchTones const tones{t->auto_levels != 0, t->brightness, t->contrast, t->highlights, t->shadows};
    srup::TouchSurroundings const s = srup::touch_surroundings(m->of, srup::TouchCurve(m->of, tones));
    srup::touch_tones_apply(m->of, tones, tones.local() ? &s : nullptr, rgb, {0, 0, width, height, width, height});
    return SRUP_OK;
}
void srup_touch_colors_init(srup_touch_colors* c) { std::memset(c, 0, sizeof *c), c->size = sizeof *c; }
srup_status srup_touch_colors_apply(srup_touch_colors const* c, float* rgb, int32_t width, int32_t height)
{
    srup::touch_colors_apply({c->warmth, c->tint, c->color, c->light, c->stride, c->layer_stride, c->saturation, c->vibrance}, rgb, width, height);
    return SRUP_OK;
}
srup_status srup_lab_from_rgb(float const* rgb, float* lab, size_t count)
{
    for (size_t i = 0; i < count; ++i)
    {
        float fy, a, b;
        srup::lab_from_srgb(rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2], fy, a, b);
        lab[3 * i] = 116.0f * fy - 16.0f, lab[3 * i + 1] = a, lab[3 * i + 2] = b;
    }
    return SRUP_OK;
}

// sliders: saturation, vibrance, warmth, tint. held: 2 planes of pw x ph. Returns TouchedPicture::strengthInside; -1: failed.
int reference_touch(float* rgb, int32_t w, int32_t h, float const* planes, int32_t pw, int32_t ph, int to_grey, double strength, float const* sliders,
                    float* held)
{
    using namespace srup_app;
    EngineApi api;
    api.srup_touch_colors_init = srup_touch_colors_init;
    api.srup_touch_colors_apply = srup_touch_colors_apply;
    api.srup_lab_from_rgb = srup_lab_from_rgb;
    AdapterFields signal;
    signal.info.kind = SRUP_ADAPTER_PAINT;
    signal.info.numbers[1] = signal.info.numbers[3] = to_grey ? 1.0f : 0.0f;
    signal.width = pw, signal.height = ph;
    signal.planes.assign(planes, planes + size_t(pw) * ph * 2);
    TouchUp touch;
    touch.tones.saturation = sliders[0], touch.tones.vibrance = sliders[1], touch.tones.warmth = sliders[2], touch.tones.tint = sliders[3];
    FloatImage photo{w, h, std::vector<float>(rgb, rgb + size_t(w) * h * 3)};
    PixelSize const size{uint32_t(w), uint32_t(h)};
    TouchedPicture made;
    if (!ApplyTouchColors(api, touch, {{0, 0, double(w), double(h)}, size, size}, &signal, strength, photo, made, {}).Ok()) return -1;
    std::memcpy(rgb, photo.px.data(), photo.px.size() * sizeof(float));
    if (made.held) std::memcpy(held, made.held->data(), made.held->size() * sizeof(float));
    return made.strengthInside;
}
}
