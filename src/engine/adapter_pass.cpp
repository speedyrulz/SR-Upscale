#include "adapter_pass.h"

#include "adapter_step.h"

namespace srup {

void adapter_first_size(const AdapterRecipe& r, int width, int height, int& w, int& h) {
    SRUP_REQUIRE(width > 0 && height > 0, "adapter pass: empty picture");
    w = adapter_fit(r.first_long_side, width, width, height), h = adapter_fit(r.first_long_side, height, width, height);
}

SeenAs adapter_sees(AdapterKind kind, bool grey) {
    return !grey ? SeenAs::Color : kind == AdapterKind::Paint ? SeenAs::Mean : SeenAs::Lightness;
}

void adapter_pass(Transformer& tr, Vae& vae, const AdapterRecipe& r, const float* rgb, int width, int height, bool grey,
                  float* seen, float* made, SafeTensorsWriter* dump) {
    SRUP_REQUIRE(r.kind != AdapterKind::Colorize && r.whole_photo(), "adapter pass: the adapter has another recipe");
    int w = 0, h = 0;
    adapter_first_size(r, width, height, w, h);
    adapter_pass_input(rgb, width, height, w, h, adapter_sees(r.kind, grey), seen);
    adapter_step_on(tr, vae, r, w, h, seen, made, dump);
}

void adapter_step_on(Transformer& tr, Vae& vae, const AdapterRecipe& r, int w, int h, const float* seen, float* made, SafeTensorsWriter* dump) {
    const size_t n = static_cast<size_t>(w) * h;
    std::vector<float> x(3 * n);
    for (size_t i = 0; i < n; ++i)
        for (size_t c = 0; c < 3; ++c) x[c * n + i] = seen[i * 3 + c];
    AdapterStep step(tr, vae, static_cast<size_t>(adapter_padded(w)) * adapter_padded(h));
    check_cancel(current_cancel());
    step.run(x, w, h, r.first_t, dump);
    for (size_t i = 0; i < n; ++i)
        for (size_t c = 0; c < 3; ++c) made[i * 3 + c] = std::clamp(x[c * n + i], 0.0f, 1.0f);
}

}  // namespace srup
