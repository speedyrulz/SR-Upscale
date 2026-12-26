// What the worker takes from the engine, as far as it goes without a GPU. Only in the main build.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "api_objects.h"
#include "backend.h"
#include "common.h"
#include "model_info.h"
#include "temp_dir.h"
#include "test.h"

using namespace srup;

TEST(engine_high_part_is_the_engines_8_bit_value) {
    std::vector<float> v{0.0f, -0.0f, 1.0f, -3.0f, 7.0f, 1e-30f};
    for (int b = 0; b < 256; ++b)
        for (float e : {std::nextafter(static_cast<float>(b) / 255.0f, -1.0f), static_cast<float>(b) / 255.0f,
                        std::nextafter(static_cast<float>(b) / 255.0f, 2.0f)})
            v.push_back(e);
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> d(-0.01f, 1.01f);
    for (int i = 0; i < 1000000; ++i) v.push_back(d(rng));
    std::vector<uint8_t> hi(v.size()), lo(v.size());
    for (int l : {0, 4, 8}) {
        wire::to_fixed(v.data(), v.size(), l, hi.data(), lo.data());
        size_t wrong = 0;
        for (size_t i = 0; i < v.size(); ++i) wrong += hi[i] != to_u8(v[i]);
        CHECK(wrong == 0);
    }
}

namespace {

srup_image* noise_image(int w, int h, std::mt19937& rng) {
    std::vector<uint8_t> px(static_cast<size_t>(3 * w * h));
    for (uint8_t& b : px) b = static_cast<uint8_t>(rng());
    srup_image* img = nullptr;
    CHECK(srup_image_from_pixels(w, h, SRUP_FORMAT_RGB8, px.data(), static_cast<size_t>(3 * w), &img) == SRUP_OK);
    return img;
}

srup_job* empty_job(const srup_image* img, int scale, srup_tiling tiling) {
    srup_job_settings set;
    srup_job_settings_init(&set);
    set.scale = scale, set.tiling = tiling;
    if (tiling != SRUP_TILING_AREA) set.overlap = 0.25;
    srup_job* job = nullptr;
    CHECK(srup_job_create(img, &set, &job) == SRUP_OK);
    return job;
}

// A job with made-up tiles, as if this model had computed them.
srup_job* tiled_job(const srup_image* img, int scale, srup_tiling tiling, srup_variant variant, std::mt19937& rng) {
    srup_job* job = empty_job(img, scale, tiling);
    job->job->binding.bound = true;
    job->job->binding.transformer.variant = variant;
    std::vector<uint16_t> values(4096);  // some beyond [0, 1] after the wavelet step
    for (uint16_t& f : values) f = f64_to_f16(static_cast<double>(rng() % 20001) / 10000.0 - 1.0);
    for (int i = 0; i < job->job->grid().count(); ++i) {
        const size_t n = 3 * job->job->grid().pixels(i);
        auto t = std::make_unique<uint16_t[]>(n);
        for (size_t k = 0; k < n; ++k) t[k] = values[rng() % values.size()];
        job->job->store(i, std::move(t));
    }
    return job;
}

}  // namespace

// The result in parts as float32 has the same bytes as the engine's own 8-bit blend of the whole.
TEST(engine_blend_in_parts) {
    const int w = 700, h = 600, scale = 4;
    std::mt19937 rng(2);
    srup_image* img = noise_image(w, h, rng);
    struct { srup_variant variant; srup_tiling tiling; } const cases[] = {{SRUP_VARIANT_4B, SRUP_TILING_FITTED},
                                                                          {SRUP_VARIANT_FLASH, SRUP_TILING_FITTED},
                                                                          {SRUP_VARIANT_4B, SRUP_TILING_AREA},
                                                                          {SRUP_VARIANT_FLASH, SRUP_TILING_AREA}};
    for (const auto& c : cases) {
        srup_job* job = tiled_job(img, scale, c.tiling, c.variant, rng);
        const wire::PartGrid grid{w * scale, h * scale};
        std::vector<uint8_t> whole(static_cast<size_t>(3) * grid.width * grid.height);
        srup_blend_options o;
        srup_blend_options_init(&o);
        o.pixels = whole.data(), o.stride = static_cast<size_t>(3 * grid.width);
        CHECK(srup_job_blend(job, &o, nullptr) == SRUP_OK);
        CHECK(grid.count() == 4);
        for (int i = 0; i < grid.count(); ++i) {
            const wire::PartRect r = grid.rect(i);
            std::vector<float> v(3 * r.pixels());
            std::vector<uint8_t> hi(v.size()), lo(v.size());
            o.region = {r.x, r.y, r.w, r.h};
            o.format = SRUP_FORMAT_RGB_F32;
            o.pixels = v.data(), o.stride = static_cast<size_t>(r.w) * 12;
            CHECK(srup_job_blend(job, &o, nullptr) == SRUP_OK);
            wire::to_fixed(v.data(), v.size(), 8, hi.data(), lo.data());
            bool same = true;
            for (int y = 0; y < r.h; ++y)
                same = same && std::memcmp(&hi[static_cast<size_t>(3 * r.w) * y],
                                           &whole[3 * (static_cast<size_t>(r.y + y) * grid.width + r.x)],
                                           static_cast<size_t>(3 * r.w)) == 0;
            CHECK(same);
        }
        CHECK(srup_job_destroy(job) == SRUP_OK);
    }
    srup_image_destroy(img);
}

/* ---- the result of another machine in a job here (srup_job_import_layer) ---- */

namespace {

// hi and lo of the wire (wire::to_fixed) as srup_job_import_layer takes them.
void join(const uint8_t* hi, const uint8_t* lo, size_t samples, int low_bits, uint16_t* out) {
    for (size_t i = 0; i < samples; ++i) {
        const int low = low_bits == 8 ? lo[i] : low_bits == 4 ? (lo[i / 2] >> (i % 2 * 4) & 15) << 4 : 0;
        out[i] = static_cast<uint16_t>(hi[i] << 8 | low);
    }
}

struct Source : srup_layer_source {
    srup_file_info transformer, vae;  // what the base's pointers of these names point to
    Source(const Source&) = delete;
    explicit Source(srup_variant v = SRUP_VARIANT_4B) {
        srup_layer_source_init(this);
        srup_file_info_init(&transformer);
        srup_file_info_init(&vae);
        srup_layer_source::transformer = &transformer, srup_layer_source::vae = &vae;
        transformer.kind = SRUP_FILE_TRANSFORMER, vae.kind = SRUP_FILE_VAE;
        const std::string print = "sha256:" + std::string(64, 'a');
        std::memcpy(transformer.fingerprint, print.c_str(), print.size() + 1);
        std::memcpy(vae.fingerprint, print.c_str(), print.size() + 1);
        transformer.generation = SRUP_GEN_B, transformer.variant = v, transformer.file_bytes = 5;
        vae.vae_layout = SRUP_VAE_BFL, vae.file_bytes = 6;
        transformer_name = "C:\\models\\t.safetensors", vae_name = "/models/v.safetensors";
        timestep = 0.244f;  // creativity 4 at x4
        attention = "flash2";
    }
};

template <typename T>
std::vector<T> blended(const srup_job* job, srup_rect r, srup_pixel_format format, srup_layer layer = SRUP_LAYER_MODEL,
                       srup_blend_mode mode = SRUP_BLEND_FINAL) {
    const size_t channels = format == SRUP_FORMAT_BGRA8 ? 4 : 3;
    std::vector<T> out(channels * static_cast<size_t>(r.width) * static_cast<size_t>(r.height));
    std::vector<uint8_t> coverage(static_cast<size_t>(r.width) * static_cast<size_t>(r.height), 7);
    srup_blend_options o;
    srup_blend_options_init(&o);
    o.region = r, o.format = format, o.layer = layer, o.mode = mode;
    o.pixels = out.data(), o.stride = channels * static_cast<size_t>(r.width) * sizeof(T);
    o.coverage = coverage.data(), o.coverage_stride = static_cast<size_t>(r.width);
    CHECK(srup_job_blend(job, &o, nullptr) == SRUP_OK);
    CHECK(coverage == std::vector<uint8_t>(coverage.size(), 1));
    return out;
}

}  // namespace

// Every value an imported layer can hold: read as the wire's own reader does, and its high byte again in 8 bits.
TEST(engine_fixed_value) {
    for (int l : {0, 4, 8}) {
        size_t wrong = 0, count = 0;
        for (int v = 0; v < 65536; ++v) {
            if (v & 0xFF >> l) continue;
            ++count;
            const uint8_t hi = static_cast<uint8_t>(v >> 8), lo = static_cast<uint8_t>((v & 0xFF) >> (8 - l));
            float f = 0;
            wire::from_fixed(&hi, &lo, 1, l, &f);
            const float mine = fixed_value(static_cast<uint16_t>(v), l);
            wrong += to_u8(mine) != hi || mine != std::min(f, 1.0f);
        }
        CHECK(count == size_t{256} << l && wrong == 0);
    }
}

// What the other machine sends, put into a second job, gives the first job's pixels.
TEST(engine_imported_layer) {
    const int w = 700, h = 600, scale = 4;
    std::mt19937 rng(3);
    srup_image* img = noise_image(w, h, rng);
    const wire::PartGrid grid{w * scale, h * scale};
    const size_t samples = static_cast<size_t>(3) * grid.width * grid.height;
    const srup_rect all{0, 0, grid.width, grid.height};
    const srup_rect odd[] = {{0, 0, 1, 1}, {1, 3, 641, 77}, {811, 1001, 1337, 999}, {grid.width - 5, grid.height - 3, 5, 3}};
    struct { srup_variant variant; srup_tiling tiling; } const cases[] = {{SRUP_VARIANT_4B, SRUP_TILING_FITTED},
                                                                          {SRUP_VARIANT_FLASH, SRUP_TILING_FITTED},
                                                                          {SRUP_VARIANT_FLASH, SRUP_TILING_WHOLE},
                                                                          {SRUP_VARIANT_4B, SRUP_TILING_AREA},
                                                                          {SRUP_VARIANT_FLASH, SRUP_TILING_AREA}};
    for (const auto& c : cases) {
        srup_job* there = tiled_job(img, scale, c.tiling, c.variant, rng);
        const std::vector<uint8_t> whole = blended<uint8_t>(there, all, SRUP_FORMAT_RGB8);
        const std::vector<float> exact = blended<float>(there, all, SRUP_FORMAT_RGB_F32);
        for (const int l : {0, 4, 8}) {
            std::vector<uint16_t> px(samples);
            for (int i = 0; i < grid.count(); ++i) {
                const wire::PartRect r = grid.rect(i);
                const std::vector<float> v = blended<float>(there, {r.x, r.y, r.w, r.h}, SRUP_FORMAT_RGB_F32);
                std::vector<uint8_t> hi(v.size()), lo(wire::low_bytes(v.size(), l));
                wire::to_fixed(v.data(), v.size(), l, hi.data(), lo.data());
                std::vector<uint16_t> part(v.size());
                join(hi.data(), lo.data(), v.size(), l, part.data());
                const size_t row = static_cast<size_t>(3 * r.w);
                for (int y = 0; y < r.h; ++y)
                    std::memcpy(&px[3 * (static_cast<size_t>(r.y + y) * grid.width + r.x)], &part[row * y], row * 2);
            }
            srup_job* here = empty_job(img, scale, c.tiling);
            const Source source(c.variant);
            CHECK(srup_job_import_layer(here, &source, px.data(), static_cast<size_t>(6 * grid.width), l, nullptr) == SRUP_OK);
            std::fill(px.begin(), px.end(), uint16_t{0});  // the engine has its own copy
            const int tiles = here->job->grid().count();
            CHECK(srup_job_tiles_done(here) == tiles && srup_job_tile_done(here, 0) && srup_job_tile_done(here, tiles - 1));
            CHECK(!srup_job_tile_done(here, tiles) && !srup_job_tile_done(here, -1));
            CHECK(blended<uint8_t>(here, all, SRUP_FORMAT_RGB8) == whole);
            for (const srup_rect& r : odd) {
                CHECK(blended<uint8_t>(here, r, SRUP_FORMAT_RGB8) == blended<uint8_t>(there, r, SRUP_FORMAT_RGB8));
                CHECK(blended<uint8_t>(here, r, SRUP_FORMAT_BGRA8, SRUP_LAYER_MODEL, SRUP_BLEND_PARTIAL) ==
                      blended<uint8_t>(there, r, SRUP_FORMAT_BGRA8));
                for (const srup_blend_mode mode : {SRUP_BLEND_FINAL, SRUP_BLEND_PARTIAL})
                    CHECK(blended<float>(here, r, SRUP_FORMAT_RGB_F32, SRUP_LAYER_BICUBIC, mode) ==
                          blended<float>(there, r, SRUP_FORMAT_RGB_F32, SRUP_LAYER_BICUBIC));
            }
            const std::vector<float> f = blended<float>(here, all, SRUP_FORMAT_RGB_F32);
            float worst = 0;  // clamped, as the other machine sends them
            for (size_t i = 0; i < samples; ++i)
                worst = std::max(worst, std::fabs(f[i] - std::min(std::max(exact[i], 0.0f), 1.0f)));
            CHECK(worst <= 1.0f / (255.0f * static_cast<float>(1 << l)));
            CHECK(srup_job_destroy(here) == SRUP_OK);
        }
        CHECK(srup_job_destroy(there) == SRUP_OK);
    }
    srup_image_destroy(img);
}

TEST(engine_import_refuses) {
    std::mt19937 rng(4);
    srup_image* img = noise_image(300, 200, rng);
    srup_job* job = empty_job(img, 4, SRUP_TILING_FITTED);
    const size_t stride = 6 * 1200;
    std::vector<uint16_t> px(static_cast<size_t>(3) * 1200 * 800, 0x1230);
    const auto import = [&](const srup_layer_source& s, int low_bits = 4) {
        const srup_status st = srup_job_import_layer(job, &s, px.data(), stride, low_bits, nullptr);
        CHECK(st == SRUP_OK || (!job->job->binding.bound && srup_job_tiles_done(job) == 0 && !srup_job_tile_done(job, 0)));
        return st;
    };
    const auto refuses = [&](auto change, srup_status expected = SRUP_E_INVALID_ARGUMENT) {
        Source s;
        change(s);
        return import(s) == expected;
    };
    const Source good;
    CHECK(srup_job_import_layer(nullptr, &good, px.data(), stride, 4, nullptr) == SRUP_E_INVALID_ARGUMENT);
    CHECK(srup_job_import_layer(job, nullptr, px.data(), stride, 4, nullptr) == SRUP_E_INVALID_ARGUMENT);
    CHECK(srup_job_import_layer(job, &good, nullptr, stride, 4, nullptr) == SRUP_E_INVALID_ARGUMENT);
    CHECK(srup_job_import_layer(job, &good, px.data(), stride - 1, 4, nullptr) == SRUP_E_INVALID_ARGUMENT);
    for (int l : {-1, 1, 5, 16}) CHECK(import(good, l) == SRUP_E_INVALID_ARGUMENT);
    CHECK(import(good, 0) == SRUP_E_INVALID_ARGUMENT);  // the pixels have four low bits
    px.back() = 0x1231;
    CHECK(import(good) == SRUP_E_INVALID_ARGUMENT);  // and one of them five
    px.back() = 0x1230;

    CHECK(refuses([](Source& s) { s.size = 0; }));
    CHECK(refuses([](Source& s) { s.size = offsetof(srup_layer_source, transformer_name); }));
    CHECK(refuses([](Source& s) { s.transformer.size = 0; }));
    CHECK(refuses([](Source& s) { s.srup_layer_source::transformer = nullptr; }));
    CHECK(refuses([](Source& s) { s.srup_layer_source::vae = nullptr; }));
    CHECK(refuses([](Source& s) { std::swap(s.transformer, s.vae); }));
    CHECK(refuses([](Source& s) { s.transformer.generation = SRUP_GEN_NONE; }));
    CHECK(refuses([](Source& s) { s.transformer.variant = SRUP_VARIANT_NONE; }));
    CHECK(refuses([](Source& s) { s.transformer.precision = static_cast<srup_precision>(2); }));
    CHECK(refuses([](Source& s) { s.transformer.precision = SRUP_PRECISION_INT8_CONVROT; }));
    CHECK(refuses([](Source& s) { s.int8_path = 1; }));
    CHECK(refuses([](Source& s) { s.transformer.file_bytes = 0; }));
    CHECK(refuses([](Source& s) { s.transformer.fingerprint[70] = '\0'; }));
    CHECK(refuses([](Source& s) { s.transformer.fingerprint[71] = 'a'; }));
    CHECK(refuses([](Source& s) { s.vae.fingerprint[10] = 'A'; }));
    CHECK(refuses([](Source& s) { s.vae.vae_layout = SRUP_VAE_NONE; }));
    CHECK(refuses([](Source& s) { s.vae.vae_layout = SRUP_VAE_TAEF1; }));  // which runs in BF16
    CHECK(refuses([](Source& s) { s.vae_precision = SRUP_VAE_INT8; }));
    for (const char* name : {static_cast<const char*>(nullptr), "", "folder/", "\xff.safetensors", "\xc0\xaf"}) {
        CHECK(refuses([&](Source& s) { s.transformer_name = name; }));
        CHECK(refuses([&](Source& s) { s.vae_name = name; }));
        CHECK(refuses([&](Source& s) { s.attention = name; }));
    }
    CHECK(refuses([](Source& s) { s.engine_version = "\xed\xa0\x80"; }));
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    for (float t : {0.0f, -0.244f, inf, nan}) CHECK(refuses([&](Source& s) { s.timestep = t; }));
    CHECK(refuses([](Source& s) { s.timestep = 0.278f; }, SRUP_E_MISMATCH));

    srup_cancel* cancel = nullptr;
    CHECK(srup_cancel_create(&cancel) == SRUP_OK);
    srup_cancel_request(cancel);
    CHECK(srup_job_import_layer(job, &good, px.data(), stride, 4, cancel) == SRUP_CANCELLED);
    CHECK(!job->job->binding.bound && srup_job_tiles_done(job) == 0);
    job->job->running = true;
    CHECK(import(good) == SRUP_E_BUSY);
    job->job->running = false;

    Source int8;  // the other branch of the INT8 path, and the names as the record has them
    int8.transformer.precision = SRUP_PRECISION_INT8_CONVROT, int8.int8_path = 2, int8.engine_version = "9.9.9";
    CHECK(import(int8) == SRUP_OK);
    CHECK(!job->job->running);
    const ModelBinding& b = job->job->binding;
    CHECK(b.transformer_name == "t.safetensors" && b.vae_name == "v.safetensors" && b.engine_version == "9.9.9");
    CHECK(b.int8_path == 2 && b.transformer_fp == int8.transformer.fingerprint && b.vae_fp == int8.vae.fingerprint);
    CHECK(srup_job_import_layer(job, &good, px.data(), stride, 4, nullptr) == SRUP_E_EXISTS);
    CHECK(srup_job_tiles_done(job) == job->job->grid().count());

    std::vector<uint8_t> tile(static_cast<size_t>(3) * 1152 * 1152);
    CHECK(srup_job_tile_pixels(job, 0, SRUP_FORMAT_RGB8, tile.data(), 3 * 1152) == SRUP_E_TILES_MISSING);
    srup_blend_options o;
    srup_blend_options_init(&o);
    o.pixels = tile.data(), o.stride = 3 * 1152, o.region = {0, 0, 100, 100};
    CHECK(srup_job_blend(job, &o, cancel) == SRUP_CANCELLED);
    o.region.x = 1101;
    CHECK(srup_job_blend(job, &o, nullptr) == SRUP_E_INVALID_ARGUMENT);
    srup_cancel_destroy(cancel);
    CHECK(srup_job_destroy(job) == SRUP_OK);

    std::mt19937 r2(5);
    job = tiled_job(img, 4, SRUP_TILING_FITTED, SRUP_VARIANT_4B, r2);
    CHECK(srup_job_import_layer(job, &good, px.data(), stride, 4, nullptr) == SRUP_E_EXISTS);
    CHECK(srup_job_destroy(job) == SRUP_OK);
    job = empty_job(img, 4, SRUP_TILING_WHOLE);
    CHECK(import(good) == SRUP_E_UNSUPPORTED_SETTING);
    CHECK(import(Source(SRUP_VARIANT_FLASH)) == SRUP_OK);
    CHECK(srup_job_destroy(job) == SRUP_OK);

    // the job of a painted photo: its tiles need an adapter, or its colours are held
    const std::vector<float> ab(2 * 4 * 4, 10.0f);
    srup_color_hold hold;
    srup_color_hold_init(&hold);
    hold.ab = ab.data(), hold.width = hold.height = 4;
    job = empty_job(img, 4, SRUP_TILING_AREA);
    CHECK(srup_job_hold_colors(job, &hold) == SRUP_OK);
    CHECK(import(good) == SRUP_E_UNSUPPORTED_SETTING);
    CHECK(srup_job_hold_colors(job, nullptr) == SRUP_OK);
    CHECK(import(good) == SRUP_OK);
    CHECK(srup_job_hold_colors(job, &hold) == SRUP_E_UNSUPPORTED_SETTING && !job->job->holds_colors());
    CHECK(srup_job_destroy(job) == SRUP_OK);
    srup_job_settings painted;
    srup_job_settings_init(&painted);
    painted.scale = 4;
    std::memcpy(painted.upscale_adapter, "painted-1", 10);
    CHECK(srup_job_create(img, &painted, &job) == SRUP_OK);
    CHECK(import(good) == SRUP_E_UNSUPPORTED_SETTING);
    CHECK(srup_job_destroy(job) == SRUP_OK);
    srup_image_destroy(img);

    img = noise_image(2049, 16, r2);  // beyond Flash's limits for a whole picture
    job = empty_job(img, 1, SRUP_TILING_WHOLE);
    Source flash(SRUP_VARIANT_FLASH);
    srup_job_settings set;
    set.size = sizeof set;
    CHECK(srup_job_get_settings(job, &set) == SRUP_OK);
    flash.timestep = creativity_timesteps(1).at(set.creativity);
    CHECK(srup_job_import_layer(job, &flash, px.data(), 6 * 2049, 4, nullptr) == SRUP_E_UNSUPPORTED_SETTING);
    CHECK(srup_job_destroy(job) == SRUP_OK);
    srup_image_destroy(img);
}

// Readers on other threads see the job without the layer or with all of it.
TEST(engine_import_beside_readers) {
    std::mt19937 rng(6);
    srup_image* img = noise_image(300, 300, rng);
    const int side = 1200;
    const std::vector<uint16_t> px(static_cast<size_t>(3) * side * side, 0x8000);
    const Source source(SRUP_VARIANT_FLASH);
    std::atomic<int> wrong{0};
    for (int round = 0; round < 40; ++round) {
        srup_job* job = empty_job(img, 4, SRUP_TILING_FITTED);
        const int tiles = job->job->grid().count();
        std::atomic<int> started{0};
        const auto read = [&](srup_blend_mode mode, srup_layer layer) {
            std::vector<uint8_t> out(3 * 64 * 64), cov(64 * 64);
            srup_blend_options o;
            srup_blend_options_init(&o);
            o.region = {round, 500, 64, 64}, o.mode = mode, o.layer = layer;
            o.pixels = out.data(), o.stride = 3 * 64, o.coverage = cov.data(), o.coverage_stride = 64;
            for (bool last = false;;) {
                const int done = srup_job_tiles_done(job);
                if (done != 0 && done != tiles) ++wrong;
                if (done && !srup_job_tile_done(job, tiles - 1)) ++wrong;
                const srup_status st = srup_job_blend(job, &o, nullptr);
                ++started;
                if (st == SRUP_OK) {
                    // partial: nothing or all of it
                    const std::vector<uint8_t> none(cov.size(), 0), full(cov.size(), 1);
                    if (cov != full && (cov != none || done || mode == SRUP_BLEND_FINAL)) ++wrong;
                    if (layer == SRUP_LAYER_MODEL && cov == full && out != std::vector<uint8_t>(out.size(), 0x80)) ++wrong;
                } else if (st != SRUP_E_TILES_MISSING || done || mode == SRUP_BLEND_PARTIAL) {
                    ++wrong;
                }
                if (last) return;
                last = done == tiles;
            }
        };
        std::thread a(read, SRUP_BLEND_FINAL, SRUP_LAYER_MODEL), b(read, SRUP_BLEND_PARTIAL, SRUP_LAYER_MODEL),
            c(read, SRUP_BLEND_PARTIAL, SRUP_LAYER_BICUBIC);
        while (started < 3) std::this_thread::yield();
        srup_status other = SRUP_OK;
        std::thread d([&] { other = srup_job_import_layer(job, &source, px.data(), 6 * side, 8, nullptr); });
        const srup_status mine = srup_job_import_layer(job, &source, px.data(), 6 * side, 8, nullptr);
        for (std::thread* t : {&a, &b, &c, &d}) t->join();
        if ((mine == SRUP_OK) == (other == SRUP_OK)) ++wrong;  // one of the two
        CHECK(srup_job_destroy(job) == SRUP_OK);
    }
    CHECK(wrong == 0);
    srup_image_destroy(img);
}

TEST(engine_backend_checks_settings) {
    const TempDir dir;
    const std::unique_ptr<Backend> b = make_engine_backend(dir.path.string(), 0);
    PictureSettings s;
    s.width = s.height = 1024, s.scale = 4, s.overlap = 0.25, s.tiling = "fitted";
    int tiles = 0;
    CHECK(b->check(s, &tiles).ok() && tiles == 25);
    s.tiling = "whole";
    CHECK(b->check(s, &tiles).ok() && tiles == 1);
    s.tiling = "area", s.overlap = 0.10;
    CHECK(b->check(s, &tiles).ok() && tiles > 1 && tiles < 25);
    const int least = tiles;
    s.overlap = 1e-20;  // counts as 0.10
    CHECK(b->check(s, &tiles).ok() && tiles == least);
    s.tiling = "grid1024", s.overlap = 1e-20;
    CHECK(b->check(s, &tiles).code == "invalid");
    s.width = s.height = 4096;  // the largest result: 16384 x 16384
    s.overlap = 0.25;
    CHECK(b->check(s, &tiles).ok());
    s.overlap = 0.9;
    CHECK(b->check(s, &tiles).code == "too_large");
    s.tiling = "area";
    CHECK(!b->check(s, &tiles).ok());
    s.overlap = 0.10;
    CHECK(b->check(s, &tiles).ok());
    s.tiling = "grid1024";
    s.overlap = 0.9999;
    CHECK(!b->check(s, &tiles).ok());
    Cancel cancelled;
    cancelled.request();
    wire::Json binding;
    CHECK(b->load(
               {"int8", "vae", "fp16", "auto"}, cancelled, [](const char*, const std::string&, uint64_t, uint64_t) {},
               &binding)
              .code == kCancelled);
}
