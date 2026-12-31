// From speedyrulz's fork (github.com/speedyrulz/SR-Upscale, v0.2.5, MIT), adapted for this engine: the result is
// returned in BF16 (the job's tile format), and the transformer is this engine's (Transformer::predict_whole).
#include "flash_pipeline.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "common.h"
#include "device.h"
#include "dit.h"
#include "dit_kernels.h"
#include "flash_pipeline_kernels.h"
#include "vae.h"

namespace srup {

namespace {
constexpr int kMinSide = 496;   // the reference pads to at least 31 tokens per side (one 31 x 31 window)
constexpr int kVaeSide = 1024;  // VAE tiles: at most this many pixels per side
constexpr double kVaeOverlap = 0.25;
}  // namespace

int flash_padded(int n) { return n < kMinSide ? kMinSide : (n + 15) / 16 * 16; }

FlashAxis flash_vae_grid(int n, int side, double overlap) {
    FlashAxis a;
    if (n <= side) {
        a.pos = {0};
        a.len = n;
        return a;
    }
    // vae_grid in Python: float division, math.ceil, and round() rounding halves to even (nearbyint does that in the
    // default rounding mode)
    const int count = 1 + static_cast<int>(std::ceil((n - side) / (side * (1.0 - overlap))));
    a.len = std::min(side, static_cast<int>(std::ceil((n + (count - 1) * side * overlap) / count / 16)) * 16);
    for (int i = 0; i < count; ++i)
        a.pos.push_back(static_cast<int>(std::nearbyint(static_cast<double>(i) * (n - a.len) / (count - 1) / 16)) * 16);
    return a;
}

uint64_t flash_buffer_bytes(int H, int W, int s) {
    const uint64_t h = static_cast<uint64_t>(H) * s, w = static_cast<uint64_t>(W) * s;
    const int ph = flash_padded(static_cast<int>(h)), pw = flash_padded(static_cast<int>(w));
    const uint64_t P = static_cast<uint64_t>(ph) * pw, L = P / 64;
    const FlashAxis gy = flash_vae_grid(ph), gx = flash_vae_grid(pw);
    const bool tiled = gy.pos.size() > 1 || gx.pos.size() > 1;
    const uint64_t T = static_cast<uint64_t>(gy.len) * gx.len;  // pixels of one VAE tile
    // as flash_upscale allocates them, stage by stage (float32 unless noted)
    const uint64_t ref = 12 * P, lat = 64 * L;  // the padded bicubic picture; one latent
    const uint64_t bicubic = 12ull * H * W + ref;
    const uint64_t encode = ref + lat + (tiled ? 4 * L + 12 * T + 64 * T / 64 + 32 * T / 64 : 32 * L);
    const uint64_t predict = ref + 3 * lat;
    const uint64_t decode = ref + lat + 12 * P + (tiled ? 4 * P + 64 * T / 64 + 12 * T : 0);
    const uint64_t wavelet = ref + 12 * P + 24 * h * w;
    return std::max({bicubic, encode, predict, decode, wavelet});
}

uint64_t flash_arena_bytes(const TransformerInfo& t, int H, int W, int s, bool w8a8, uint64_t vae_arena) {
    const int ph = flash_padded(H * s), pw = flash_padded(W * s);
    return std::max<uint64_t>(Transformer::flash_scratch_bytes(t, ph / 8, pw / 8, w8a8), vae_arena);
}

void flash_upscale(Transformer& tr, Vae& vae, const float* img, int H, int W, int s, float t, uint16_t* out,
                   FlashTimes* times, cudaStream_t stream, const FlashWith& with) {
    SRUP_REQUIRE(tr.info().flash, "flash_upscale needs a Flash transformer");
    SRUP_REQUIRE(H >= 1 && W >= 1 && (s == 1 || s == 2 || s == 4), "flash_upscale: bad size or scale");
    tr.timestep_index(t);  // throws if t is not baked
    const int h = H * s, w = W * s;
    const int ph = flash_padded(h), pw = flash_padded(w);
    const int lh = ph / 8, lw = pw / 8;
    const size_t P = static_cast<size_t>(ph) * pw, L = static_cast<size_t>(lh) * lw;
    FlashTimes ft;
    Stopwatch sw;

    // bicubic and padding
    DeviceBuffer ref(3 * P * 4);
    {
        DeviceBuffer src(static_cast<size_t>(3) * H * W * 4);
        SRUP_CUDA(cudaMemcpyAsync(src.get(), img, src.bytes(), cudaMemcpyHostToDevice, stream));
        flash_bicubic_pad(src.as<float>(), H, W, s, ref.as<float>(), ph, pw, stream);
        SRUP_CUDA(cudaStreamSynchronize(stream));
    }
    ft.bicubic = sw.seconds();
    check_cancel(current_cancel());

    // encode
    sw.reset();
    const FlashAxis gy = flash_vae_grid(ph), gx = flash_vae_grid(pw);
    const bool tiled = gy.pos.size() > 1 || gx.pos.size() > 1;
    const int th = gy.len, tw = gx.len;
    DeviceBuffer lq(16 * L * 4);
    if (!tiled) {
        DeviceBuffer mode(16 * L * 2);
        vae.encode(ref.as<float>(), ph, pw, mode.as<bf16>(), lq.as<float>(), stream);
    } else {
        DeviceBuffer wts(L * 4), tin(static_cast<size_t>(3) * th * tw * 4);
        const size_t tl = static_cast<size_t>(th / 8) * (tw / 8);
        DeviceBuffer tlat(16 * tl * 4), mode(16 * tl * 2);
        SRUP_CUDA(cudaMemsetAsync(lq.get(), 0, lq.bytes(), stream));
        SRUP_CUDA(cudaMemsetAsync(wts.get(), 0, wts.bytes(), stream));
        for (int y : gy.pos)
            for (int x : gx.pos) {
                flash_crop(ref.as<float>(), 3, ph, pw, y, x, th, tw, tin.as<float>(), stream);
                vae.encode(tin.as<float>(), th, tw, mode.as<bf16>(), tlat.as<float>(), stream);
                flash_accumulate(lq.as<float>(), wts.as<float>(), 16, lh, lw, tlat.as<float>(), y / 8, x / 8, th / 8,
                                 tw / 8, y == 0, y + th == ph, x == 0, x + tw == pw, stream);
                SRUP_CUDA(cudaStreamSynchronize(stream));
                check_cancel(current_cancel());
            }
        flash_normalize(lq.as<float>(), wts.as<float>(), 16, lh, lw, stream);
    }
    SRUP_CUDA(cudaStreamSynchronize(stream));
    ft.encode = sw.seconds();
    check_cancel(current_cancel());

    // the transformer, then lq - t * prediction
    sw.reset();
    DeviceBuffer corr(16 * L * 4);
    {
        DeviceBuffer pred(16 * L * 4);
        tr.predict_whole(lq.as<float>(), lh, lw, t, pred.as<float>(), stream, with.use, with.share, with.light);
        dit_correct(lq.as<float>(), pred.as<float>(), t, corr.as<float>(), 16 * L, stream);
        SRUP_CUDA(cudaStreamSynchronize(stream));
    }
    lq.free();
    ft.predict = sw.seconds();
    check_cancel(current_cancel());

    // decode
    sw.reset();
    DeviceBuffer dec(3 * P * 4);
    if (!tiled) {
        vae.decode(corr.as<float>(), lh, lw, dec.as<float>(), stream);
    } else {
        DeviceBuffer wts(P * 4), tlat(static_cast<size_t>(16) * (th / 8) * (tw / 8) * 4),
            tout(static_cast<size_t>(3) * th * tw * 4);
        SRUP_CUDA(cudaMemsetAsync(dec.get(), 0, dec.bytes(), stream));
        SRUP_CUDA(cudaMemsetAsync(wts.get(), 0, wts.bytes(), stream));
        for (int y : gy.pos)
            for (int x : gx.pos) {
                flash_crop(corr.as<float>(), 16, lh, lw, y / 8, x / 8, th / 8, tw / 8, tlat.as<float>(), stream);
                vae.decode(tlat.as<float>(), th / 8, tw / 8, tout.as<float>(), stream);
                flash_accumulate(dec.as<float>(), wts.as<float>(), 3, ph, pw, tout.as<float>(), y, x, th, tw, y == 0,
                                 y + th == ph, x == 0, x + tw == pw, stream);
                SRUP_CUDA(cudaStreamSynchronize(stream));
                check_cancel(current_cancel());
            }
        flash_normalize(dec.as<float>(), wts.as<float>(), 3, ph, pw, stream);
    }
    corr.free();

    // crop to the picture and take the low frequencies from the bicubic picture
    {
        const size_t n = static_cast<size_t>(3) * h * w;
        DeviceBuffer a(n * 4), b(n * 4);
        if (with.wavelet) flash_wavelet(dec.as<float>(), pw, ph, ref.as<float>(), pw, ph, h, w, a.as<float>(), a.as<float>(),
                                        b.as<float>(), stream);
        else flash_crop(dec.as<float>(), 3, ph, pw, 0, 0, h, w, a.as<float>(), stream);
        // in the VAE's precision, as the job keeps its tiles (FP16 with the FP16 VAE; BF16, and with TAEF1)
        flash_to_tile(a.as<float>(), b.as<uint16_t>(), n, vae.precision() == VaePrecision::Fp16, stream);  // b is free again
        SRUP_CUDA(cudaMemcpyAsync(out, b.get(), n * 2, cudaMemcpyDeviceToHost, stream));
        SRUP_CUDA(cudaStreamSynchronize(stream));
    }
    ft.decode = sw.seconds();
    if (times) *times = ft;
}

}  // namespace srup
