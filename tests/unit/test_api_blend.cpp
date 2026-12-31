// The processor's part of an upscale against its plain definition, value for value: the stored tiles as they come out of the
// blend, the pixel formats, the bicubic enlargement and Flash's wavelet step. No GPU is used.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "api_internal.h"
#include "common.h"
#include "finer.h"
#include "job.h"
#include "match_tile.h"
#include "test.h"
#include "tiling.h"
#include "upscaler.h"
#include "wavelet.h"

#pragma fp_contract(off)  // as the engine's sources

namespace {

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// A job of W x H at x2 that is bound to a model, its photo a pattern.
std::unique_ptr<srup::Job> bound_job(int W, int H, srup_tiling tiling, srup_vae_precision precision, srup_variant variant = SRUP_VARIANT_4B, int own_tones = 0) {
    std::vector<uint8_t> px(static_cast<size_t>(W) * H * 3);
    for (size_t i = 0; i < px.size(); ++i) px[i] = static_cast<uint8_t>(i * i / 7 + i / 300);
    srup_job_settings s;
    srup_job_settings_init(&s);
    s.scale = 2;
    s.overlap = 0.25;
    s.tiling = tiling;
    s.own_tones = own_tones;
    auto job = std::make_unique<srup::Job>(px.data(), W, H, s);
    job->binding.bound = true;
    job->binding.vae_precision = precision;
    job->binding.transformer.variant = variant;
    return job;
}

// Tile i of values in -1..1 that differ from pixel to pixel.
std::unique_ptr<uint16_t[]> noisy_tile(const srup::Job& job, int i, bool f16) {
    const size_t n = 3 * job.grid().pixels(i);
    auto t = std::make_unique<uint16_t[]>(n);
    std::mt19937 random(static_cast<unsigned>(i) + 1);
    for (size_t k = 0; k < n; ++k) {
        const float v = static_cast<float>(random() % 200001) / 100000.0f - 1.0f;
        t[k] = f16 ? srup::f64_to_f16(v) : srup::f32_to_bf16(v);
    }
    return t;
}

srup_blend_options options(srup_blend_mode mode, srup_rect region, srup_pixel_format format, void* pixels, size_t stride) {
    srup_blend_options o;
    srup_blend_options_init(&o);
    o.mode = mode;
    o.region = region;
    o.format = format;
    o.pixels = pixels;
    o.stride = stride;
    return o;
}

}  // namespace

// One tile over the whole picture weighs 1 everywhere, so the blend is the stored values: every 16-bit value from -1 to 1 there
// is, the smallest ones (subnormal in FP16) and both zeros among them.
TEST(the_blend_has_every_stored_value_of_a_tile_exactly) {
    for (const srup_vae_precision precision : {SRUP_VAE_FP16, SRUP_VAE_BF16}) {
        const bool f16 = precision == SRUP_VAE_FP16;
        std::vector<uint16_t> values;
        for (unsigned h = 0; h < 65536; ++h) {
            const float v = f16 ? srup::f16_to_f32(static_cast<uint16_t>(h)) : srup::bf16_to_f32(static_cast<uint16_t>(h));
            if (v >= -1.0f && v <= 1.0f) values.push_back(static_cast<uint16_t>(h));
        }
        const auto job = bound_job(160, 160, SRUP_TILING_WHOLE, precision);
        const srup::Grid& g = job->grid();
        const size_t n = g.pixels(0);
        CHECK(g.count() == 1 && g.outW == 320 && g.outH == 320 && 3 * n >= values.size());
        std::shared_ptr<uint16_t[]> tile(new uint16_t[3 * n]);
        for (size_t i = 0; i < 3 * n; ++i) tile[i] = values[i % values.size()];
        job->store(0, tile);
        std::vector<float> out(3 * n), want(3 * n);
        const srup::Rect& t = g.output_rect(0);
        for (int c = 0; c < 3; ++c)
            for (size_t i = 0; i < n; ++i) {
                const uint16_t h = tile[c * n + i];
                want[3 * i + c] = ((f16 ? srup::f16_to_f32(h) : srup::bf16_to_f32(h)) + 1.0f) * 0.5f;
            }
        CHECK(t.w == 320 && t.h == 320);
        job->blend(options(SRUP_BLEND_FINAL, {0, 0, 320, 320}, SRUP_FORMAT_RGB_F32, out.data(), 320 * 12), nullptr);
        CHECK(same_bits(out, want));
    }
}

// The 8-bit formats are the float one cut to bytes, in regions of any width; what no tile covers is not written.
TEST(the_blend_has_the_same_pixels_in_every_format) {
    for (const srup_tiling tiling : {SRUP_TILING_AREA, SRUP_TILING_GRID1024})
        for (const bool holes : {false, true}) {
            const auto job = bound_job(1100, 900, tiling, SRUP_VAE_FP16);
            const srup::Grid& g = job->grid();
            CHECK(g.count() >= 4);
            for (int i = 0; i < g.count(); ++i)
                if (!holes || i != 1) job->store(i, noisy_tile(*job, i, true));
            const srup_blend_mode mode = holes ? SRUP_BLEND_PARTIAL : SRUP_BLEND_FINAL;
            for (const srup_rect r : {srup_rect{0, 0, g.outW, g.outH}, srup_rect{g.outW / 2 - 333, 501, 667, 93}, srup_rect{g.outW - 5, g.outH - 700, 5, 700}}) {
                const size_t w = static_cast<size_t>(r.width), n = w * r.height, wide = w * 4 + 7;
                std::vector<float> f(3 * n, -1.0f);
                std::vector<uint8_t> rgb(3 * n, 77), bgra(wide * r.height, 77), some(n, 9), again(n, 9);
                srup_blend_options o = options(mode, r, SRUP_FORMAT_RGB_F32, f.data(), w * 12);
                o.coverage = some.data(), o.coverage_stride = w;
                job->blend(o, nullptr);
                job->blend(options(mode, r, SRUP_FORMAT_RGB8, rgb.data(), w * 3), nullptr);
                o = options(mode, r, SRUP_FORMAT_BGRA8, bgra.data(), wide);
                o.coverage = again.data(), o.coverage_stride = w;
                job->blend(o, nullptr);
                size_t wrong = 0, bare = 0;
                for (size_t i = 0; i < n; ++i) {
                    const uint8_t *q = &rgb[3 * i], *p = &bgra[i / w * wide + i % w * 4];
                    const float* v = &f[3 * i];
                    bare += !some[i];
                    if (some[i] > 1 || some[i] != again[i]) ++wrong;
                    else if (!some[i]) wrong += v[0] != -1.0f || v[1] != -1.0f || v[2] != -1.0f || q[0] != 77 || q[1] != 77 || q[2] != 77 || p[0] != 77 || p[3] != 77;
                    else
                        for (int c = 0; c < 3; ++c) wrong += q[c] != srup::to_u8(v[c]) || p[2 - c] != q[c] || p[3] != 255;
                }
                for (int y = 0; y < r.height; ++y)
                    for (size_t x = w * 4; x < wide; ++x) wrong += bgra[y * wide + x] != 77;  // beside the rows nothing is written
                CHECK(wrong == 0);
                CHECK(holes || bare == 0);
            }
        }
}

// Where tiles overlap, a pixel is the sum of their values by weight, in the tiles' order; in the grids divided by the sum of the weights. A
// region says the same as the whole.
TEST(a_region_of_the_blend_is_that_part_of_the_whole) {
    for (const srup_variant variant : {SRUP_VARIANT_4B, SRUP_VARIANT_FLASH})
        for (const srup_tiling tiling : {SRUP_TILING_AREA, SRUP_TILING_FITTED}) {
            const auto job = bound_job(1100, 900, tiling, SRUP_VAE_BF16, variant);
            const srup::Grid& g = job->grid();
            for (int i = 0; i < g.count(); ++i) job->store(i, noisy_tile(*job, i, false));
            std::vector<float> whole(static_cast<size_t>(g.outW) * g.outH * 3);
            job->blend(options(SRUP_BLEND_FINAL, {0, 0, g.outW, g.outH}, SRUP_FORMAT_RGB_F32, whole.data(), static_cast<size_t>(g.outW) * 12), nullptr);
            for (const srup_layer layer : {SRUP_LAYER_MODEL, SRUP_LAYER_BICUBIC}) {
                if (layer == SRUP_LAYER_BICUBIC) {
                    srup_blend_options o = options(SRUP_BLEND_FINAL, {0, 0, g.outW, g.outH}, SRUP_FORMAT_RGB_F32, whole.data(), static_cast<size_t>(g.outW) * 12);
                    o.layer = layer;
                    job->blend(o, nullptr);
                }
                const srup_rect r{g.outW / 2 - 211, g.outH / 2 - 307, 419, 613};
                std::vector<float> part(static_cast<size_t>(r.width) * r.height * 3), want(part.size());
                srup_blend_options o = options(SRUP_BLEND_PARTIAL, r, SRUP_FORMAT_RGB_F32, part.data(), static_cast<size_t>(r.width) * 12);
                o.layer = layer;
                job->blend(o, nullptr);
                for (int y = 0; y < r.height; ++y)
                    std::copy_n(whole.data() + (static_cast<size_t>(r.y + y) * g.outW + r.x) * 3, static_cast<size_t>(r.width) * 3, want.data() + static_cast<size_t>(y) * r.width * 3);
                CHECK(same_bits(part, want));
            }
        }
}

// The grain that lies beside the tiles of a picture drawn once more. Here it depends on the place in the result alone, so tiles that overlap have
// the same, and the blend is that, whatever they weigh: a value read from another place, or of the picture itself, would show.
TEST(the_grain_of_a_picture_drawn_once_more_is_blended_in_its_place) {
    const int W = 1500, H = 1100;
    for (const int shrink : {2, 4}) {
        auto picture = std::make_shared<srup::RgbImage>();
        picture->width = W * (shrink / 2), picture->height = H * (shrink / 2);
        picture->rgb.assign(static_cast<size_t>(3) * picture->width * picture->height, 128);
        srup_job_settings s;
        srup_job_settings_init(&s);
        s.scale = 1, s.timestep = 0.28f;
        srup::Job job(picture, W, H, shrink, s);
        job.binding.bound = true, job.binding.vae_precision = SRUP_VAE_BF16, job.binding.transformer.variant = SRUP_VARIANT_4B;
        const srup::Grid& g = job.grid();
        CHECK(g.count() > 1 && g.outW == W && g.outH == H);
        const auto grain_at = [](int x, int y) { return static_cast<int8_t>((x * 7 + y * 13) % 255 - 127); };
        for (int i = 0; i < g.count(); ++i) {
            const srup::Rect& t = g.output_rect(i);
            const size_t n = g.pixels(i);
            std::shared_ptr<uint16_t[]> kept(new uint16_t[srup::FinerPicture::stored(n)]);
            std::fill_n(kept.get(), 3 * n, srup::f32_to_bf16(0.5f));
            int8_t* const grain = reinterpret_cast<int8_t*>(kept.get() + 3 * n);
            for (int y = 0; y < t.h; ++y)
                for (int x = 0; x < t.w; ++x) grain[static_cast<size_t>(y) * t.w + x] = grain_at(t.x + x, t.y + y);
            job.store(i, kept);
        }
        for (const srup_rect r : {srup_rect{0, 0, W, H}, srup_rect{W / 2 - 201, H / 2 - 153, 403, 307}})
            for (const srup_blend_mode mode : {SRUP_BLEND_FINAL, SRUP_BLEND_PARTIAL}) {
                std::vector<float> out(static_cast<size_t>(3) * r.width * r.height, 9.0f);
                srup_blend_options o = options(mode, r, SRUP_FORMAT_RGB_F32, out.data(), static_cast<size_t>(r.width) * 12);
                o.layer = SRUP_LAYER_GRAIN;
                job.blend(o, nullptr);
                float off = 0;
                for (int y = 0; y < r.height; ++y)
                    for (int x = 0; x < r.width; ++x)
                        for (int c = 0; c < 3; ++c)
                            off = std::max(off, std::fabs(out[(static_cast<size_t>(y) * r.width + x) * 3 + c] - grain_at(r.x + x, r.y + y) * srup::kKeptGrainStep));
                CHECK(off < 1e-6f);
                // and the picture has nothing of it
                o.layer = SRUP_LAYER_MODEL;
                job.blend(o, nullptr);
                CHECK(std::all_of(out.begin(), out.end(), [](float v) { return std::fabs(v - 0.75f) < 1e-6f; }));
            }
    }
}

TEST(the_grain_is_refused_where_there_is_none) {
    const auto refused = [](const srup::Job& job, srup_layer layer, srup_pixel_format format) {
        std::vector<float> out(3 * 16 * 16);
        srup_blend_options o = options(SRUP_BLEND_PARTIAL, {0, 0, 16, 16}, format, out.data(), 16 * 12);
        o.layer = layer;
        try {
            job.blend(o, nullptr);
        } catch (const srup::ApiError& e) {
            return e.status() == SRUP_E_UNSUPPORTED_SETTING;
        }
        return false;
    };
    CHECK(refused(*bound_job(160, 160, SRUP_TILING_AREA, SRUP_VAE_BF16), SRUP_LAYER_GRAIN, SRUP_FORMAT_RGB_F32));
    auto picture = std::make_shared<srup::RgbImage>();
    picture->width = picture->height = 160;
    picture->rgb.assign(3 * 160 * 160, 128);
    srup_job_settings s;
    srup_job_settings_init(&s);
    s.scale = 1, s.timestep = 0.28f;
    const srup::Job finer(picture, 160, 160, 2, s);
    CHECK(refused(finer, SRUP_LAYER_GRAIN, SRUP_FORMAT_RGB8) && refused(finer, SRUP_LAYER_BICUBIC, SRUP_FORMAT_RGB_F32));
    CHECK(!refused(finer, SRUP_LAYER_GRAIN, SRUP_FORMAT_RGB_F32));
}

namespace {

// Pixel (x, y) of the enlargement of channel c: four rows by four columns, along x first.
float bicubic_at(const float* plane, int stride, const srup::CubicTaps& tx, const srup::CubicTaps& ty) {
    float acc = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const float* row = plane + static_cast<size_t>(ty.idx[i]) * stride;
        float s = row[tx.idx[0]] * tx.w[0];
        for (int k = 1; k < 4; ++k) {
            const float part = row[tx.idx[k]] * tx.w[k];
            s = s + part;
        }
        const float part = s * ty.w[i];
        acc = i ? acc + part : part;
    }
    return std::min(std::max(acc, 0.0f), 1.0f);
}

}  // namespace

TEST(the_bicubic_enlargement_is_its_definition) {
    const int W = 211, H = 173;
    std::vector<float> img(static_cast<size_t>(W) * H * 3);
    std::mt19937 random(3);
    for (float& v : img) v = static_cast<float>(random() % 256) / 255.0f;
    for (const int scale : {2, 4}) {
        // a tile: the taps end at its own sides
        const int top = 9, left = 21, lw = 128, lh = 96, w = lw * scale, h = lh * scale;
        std::vector<float> made(static_cast<size_t>(w) * h * 3), want(made.size());
        srup::bicubic_tile(img.data(), H, W, top, left, lw, lh, w, h, made.data());
        std::vector<srup::CubicTaps> tx = srup::cubic_taps(lw, w), ty = srup::cubic_taps(lh, h);
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x)
                    want[(static_cast<size_t>(c) * h + y) * w + x] = bicubic_at(img.data() + (static_cast<size_t>(c) * H + top) * W + left, W, tx[x], ty[y]);
        CHECK(same_bits(made, want));
        // a part of the enlargement of the whole picture
        const int x0 = 37, y0 = H * scale - 101, rw = 301, rh = 101;
        made.assign(static_cast<size_t>(rw) * rh * 3, 0.0f), want.assign(made.size(), 0.0f);
        srup::bicubic_region(img.data(), H, W, H, W, scale, x0, y0, rw, rh, made.data());
        tx = srup::cubic_taps(W, W * scale), ty = srup::cubic_taps(H, H * scale);
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < rh; ++y)
                for (int x = 0; x < rw; ++x)
                    want[(static_cast<size_t>(c) * rh + y) * rw + x] = bicubic_at(img.data() + static_cast<size_t>(c) * H * W, W, tx[x0 + x], ty[y0 + y]);
        CHECK(same_bits(made, want));
    }
}

// Five passes of [1 2 1] / 4 along both sides, 1, 2, 4, 8 and 16 pixels apart, over what the enlargement has more than the result; beyond
// an edge its last value goes on.
TEST(the_wavelet_step_is_its_definition) {
    std::mt19937 random(5);
    for (const auto& [w, h] : {std::pair{1, 1}, std::pair{7, 40}, std::pair{45, 3}, std::pair{1337, 71}, std::pair{260, 611}}) {
        const size_t plane = static_cast<size_t>(w) * h;
        std::vector<float> sr(3 * plane), ref(3 * plane);
        for (float& v : sr) v = static_cast<float>(random() % 1001) / 1000.0f;
        for (float& v : ref) v = static_cast<float>(random() % 1001) / 1000.0f;
        std::vector<float> want(3 * plane), d(plane), t(plane);
        for (int c = 0; c < 3; ++c) {
            for (size_t i = 0; i < plane; ++i) d[i] = ref[c * plane + i] - sr[c * plane + i];
            for (const int r : {1, 2, 4, 8, 16}) {
                const auto third = [](float a, float b, float e) {
                    const float x = 0.25f * a, y = 0.5f * b, z = 0.25f * e;
                    const float two = x + y;
                    return two + z;
                };
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x) {
                        const float* s = d.data() + static_cast<size_t>(y) * w;
                        t[static_cast<size_t>(y) * w + x] = third(s[std::max(x - r, 0)], s[x], s[std::min(x + r, w - 1)]);
                    }
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x)
                        d[static_cast<size_t>(y) * w + x] = third(t[static_cast<size_t>(std::max(y - r, 0)) * w + x], t[static_cast<size_t>(y) * w + x], t[static_cast<size_t>(std::min(y + r, h - 1)) * w + x]);
            }
            for (size_t i = 0; i < plane; ++i) want[c * plane + i] = std::min(std::max(sr[c * plane + i] + d[i], 0.0f), 1.0f);
        }
        srup::wavelet_correct(sr.data(), ref.data(), w, h);
        CHECK(same_bits(sr, want));
    }
}
