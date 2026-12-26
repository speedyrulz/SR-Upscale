// One step of the 4B model with an adapter beside it, on a picture in host memory: what the colouring recipe
// (adapter_colorize.cpp) and the one-pass recipes (adapter_pass.cpp) share.
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "dit.h"
#include "dit_kernels.h"
#include "tiling.h"
#include "upscaler.h"
#include "vae.h"

namespace srup {

// `n`, one of the picture's sides, when its long side becomes `side`
inline int adapter_fit(int side, int n, int width, int height) {
    return std::max(16, static_cast<int>(std::nearbyint(static_cast<double>(n) * side / std::max(width, height))));
}
inline int adapter_padded(int v) { return (v + 15) / 16 * 16; }

class AdapterStep {
public:
    AdapterStep(Transformer& tr, Vae& vae, size_t max_pixels) : tr_(tr), vae_(vae) {
        const size_t lat = max_pixels / 64 * 16;
        in_.alloc(max_pixels * 3 * 4), out_.alloc(max_pixels * 3 * 4);
        mode_.alloc(lat * 2), z_.alloc(lat * 4), v_.alloc(lat * 4), zo_.alloc(lat * 4);
    }
    // rgb: planar w x h, replaced by the model's output; padded to multiples of 16 by repeating the edge in between
    void run(std::vector<float>& rgb, int w, int h, float t, SafeTensorsWriter* dump) {
        const int W = adapter_padded(w), H = adapter_padded(h), lw = W / 8, lh = H / 8;
        const size_t n = static_cast<size_t>(3) * W * H, lat = static_cast<size_t>(16) * lw * lh;
        std::vector<float> p = pad_replicate(std::move(rgb), h, w, H, W);
        cudaStream_t s = nullptr;
        Stopwatch sw;
        SRUP_CUDA(cudaMemcpy(in_.get(), p.data(), n * 4, cudaMemcpyHostToDevice));
        vae_.encode(in_.as<float>(), H, W, mode_.as<bf16>(), z_.as<float>(), s);
        tr_.predict(z_.as<float>(), lh, lw, t, v_.as<float>(), s, AdapterUse::Photo);
        dit_correct(z_.as<float>(), v_.as<float>(), t, zo_.as<float>(), lat, s);
        vae_.decode(zo_.as<float>(), lh, lw, out_.as<float>(), s);
        if (dump) dump->add_f32("rgb_in", {3, H, W}, p);
        SRUP_CUDA(cudaMemcpy(p.data(), out_.get(), n * 4, cudaMemcpyDeviceToHost));
        seconds += sw.seconds();
        if (dump) {
            dump->add_f32("z", {16, lh, lw}, download_f32(z_.as<float>(), lat));
            dump->add_f32("z_out", {16, lh, lw}, download_f32(zo_.as<float>(), lat));
            dump->add_f32("rgb_out", {3, H, W}, p);
        }
        rgb.resize(static_cast<size_t>(3) * w * h);
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < h; ++y)
                std::copy_n(p.data() + (static_cast<size_t>(c) * H + y) * W, w, rgb.data() + (static_cast<size_t>(c) * h + y) * w);
    }
    double seconds = 0;

private:
    Transformer& tr_;
    Vae& vae_;
    DeviceBuffer in_, out_, mode_, z_, v_, zo_;
};

}  // namespace srup
