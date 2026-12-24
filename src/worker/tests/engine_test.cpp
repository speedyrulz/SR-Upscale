// What the worker takes from the engine, as far as it goes without a GPU. Only in the main build.
#include <cstring>
#include <random>
#include <vector>

#include "api_objects.h"
#include "backend.h"
#include "common.h"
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

// The result in parts as float32 has the same bytes as the engine's own 8-bit blend of the whole.
TEST(engine_blend_in_parts) {
    const int w = 700, h = 600, scale = 4;
    std::mt19937 rng(2);
    std::vector<uint8_t> px(static_cast<size_t>(3 * w * h));
    for (uint8_t& b : px) b = static_cast<uint8_t>(rng());
    srup_image* img = nullptr;
    CHECK(srup_image_from_pixels(w, h, SRUP_FORMAT_RGB8, px.data(), 3 * w, &img) == SRUP_OK);
    for (const srup_variant variant : {SRUP_VARIANT_4B, SRUP_VARIANT_FLASH}) {
        srup_job_settings set;
        srup_job_settings_init(&set);
        set.scale = scale;
        srup_job* job = nullptr;
        CHECK(srup_job_create(img, &set, &job) == SRUP_OK);
        job->job->binding.bound = true;
        job->job->binding.transformer.variant = variant;
        std::vector<uint16_t> values(4096);  // some beyond [0, 1] after the wavelet step
        for (uint16_t& f : values) f = f64_to_f16(static_cast<double>(rng() % 20001) / 10000.0 - 1.0);
        const size_t n = 3 * job->job->grid().tile_pixels();
        for (int i = 0; i < job->job->grid().count(); ++i) {
            auto t = std::make_unique<uint16_t[]>(n);
            for (size_t k = 0; k < n; ++k) t[k] = values[rng() % values.size()];
            job->job->store(i, std::move(t));
        }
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

TEST(engine_backend_checks_settings) {
    const TempDir dir;
    const std::unique_ptr<Backend> b = make_engine_backend(dir.path.string(), 0);
    PictureSettings s;
    s.width = s.height = 1024, s.scale = 4, s.overlap = 0.25, s.tiling = "fitted";
    int tiles = 0;
    CHECK(b->check(s, &tiles).ok() && tiles == 25);
    s.tiling = "whole";
    CHECK(b->check(s, &tiles).ok() && tiles == 1);
    s.tiling = "grid1024", s.overlap = 1e-20;
    CHECK(b->check(s, &tiles).code == "invalid");
    s.width = s.height = 4096;  // the largest result: 16384 x 16384
    s.overlap = 0.25;
    CHECK(b->check(s, &tiles).ok());
    s.overlap = 0.9;
    CHECK(b->check(s, &tiles).code == "too_large");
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
