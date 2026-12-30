// The application's own picture steps (ImageOps.cpp) against a plain version of the same sums.
#include "Buckets.h"
#include "ImageOps.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <new>
#include <vector>

#include "test.h"

using namespace srup_app;

namespace {

FloatImage Picture(int32_t w, int32_t h, int seed)
{
    FloatImage p;
    p.w = w;
    p.h = h;
    for (int32_t i = 0; i < w * h * 3; ++i)
        p.px.push_back(0.5f + 0.4f * float(std::sin((i / 3 % w) * 0.21 + i / 3 / w * 0.13 + seed + i % 3)) + 0.05f * float((i * 7919 + seed) % 97) / 97.0f);
    return p;
}

float const* At(FloatImage const& p, int32_t x, int32_t y) // the edges repeated
{
    return p.px.data() + (size_t(std::clamp(y, 0, p.h - 1)) * p.w + std::clamp(x, 0, p.w - 1)) * 3;
}

float LargestDifference(FloatImage const& a, FloatImage const& b)
{
    float worst = a.px.size() == b.px.size() ? 0.0f : 1.0f;
    for (size_t i = 0; i < std::min(a.px.size(), b.px.size()); ++i) worst = std::max(worst, std::fabs(a.px[i] - b.px[i]));
    return worst;
}

int32_t const kSizes[][2] = {{1, 1}, {2, 5}, {3, 90}, {90, 3}, {131, 77}};

}  // namespace

TEST(imageops_edge_aware_sharpening_adds_what_the_bilateral_filter_removes)
{
    for (auto const& [w, h] : kSizes)
    {
        FloatImage const from = Picture(w, h, 1);
        FloatImage expected = from, got = from;
        auto const luma = [](float const* p) { return 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2]; };
        for (int32_t y = 0; y < h; ++y)
            for (int32_t x = 0; x < w; ++x)
            {
                float const* c = At(from, x, y);
                float sum[4] = {};
                for (int32_t dy = -3; dy <= 3; ++dy)
                    for (int32_t dx = -3; dx <= 3; ++dx)
                    {
                        float const* p = At(from, x + dx, y + dy);
                        float const diff = luma(p) - luma(c);
                        int const step = std::min(4095, int(diff * diff * 4096)); // the weights come from a table
                        float const wt = float(std::exp(-0.5 * (dx * dx + dy * dy) / (1.5 * 1.5))) * float(std::exp(-0.5 * (step / 4096.0) / (0.08 * 0.08)));
                        for (int k = 0; k < 3; ++k) sum[k] += wt * p[k];
                        sum[3] += wt;
                    }
                for (int k = 0; k < 3; ++k) expected.px[(size_t(y) * w + x) * 3 + k] += 0.2f * (c[k] - sum[k] / sum[3]);
            }
        PostOptions post;
        post.sharpen = 0.2;
        post.sharpenMethod = SharpenMethod::Bilateral;
        ApplyOperations(post, got, {});
        CHECK(LargestDifference(got, expected) < 1e-6f);
        CHECK(LargestDifference(got, from) > 0.0f || w * h == 1);
    }
}

TEST(imageops_wavelet_color_fix_swaps_the_low_frequencies)
{
    for (auto const& [w, h] : kSizes)
    {
        FloatImage const image = Picture(w, h, 1), bicubic = Picture(w, h, 2);
        FloatImage low[2] = {image, bicubic};
        for (FloatImage& l : low)
            for (int d = 1; d <= 16; d *= 2)
            {
                FloatImage const from = l;
                for (int32_t y = 0; y < h; ++y)
                    for (int32_t x = 0; x < w; ++x)
                        for (int k = 0; k < 3; ++k)
                        {
                            float sum = 0;
                            for (int dy = -1; dy <= 1; ++dy)
                                for (int dx = -1; dx <= 1; ++dx) sum += (dy ? 0.25f : 0.5f) * (dx ? 0.25f : 0.5f) * At(from, x + dx * d, y + dy * d)[k];
                            l.px[(size_t(y) * w + x) * 3 + k] = sum;
                        }
            }
        FloatImage expected = image, got = image;
        for (size_t i = 0; i < expected.px.size(); ++i) expected.px[i] += low[1].px[i] - low[0].px[i];
        PostOptions post;
        post.colorFix = ColorFix::Wavelet;
        ApplyOperations(post, got, bicubic);
        CHECK(LargestDifference(got, expected) < 1e-5f);
    }
}

// The rows' buffers are made on the threads: without memory for one the caller is told, and the program goes on.
// The expected values are those of Pillow 13.0's Image.resize on the same bytes.
TEST(imageops_resampling_to_8_bits_gives_pillows_bytes)
{
    auto const pattern = [](size_t bytes, bool extremes) {
        std::vector<uint8_t> p;
        for (uint32_t s = 1; p.size() < bytes;) s = s * 1664525u + 1013904223u, p.push_back(uint8_t(extremes ? (s >> 31) * 255 : s >> 24));
        return p;
    };
    auto const hash = [](std::vector<uint8_t> const& v) {
        uint64_t h = 14695981039346656037ull;
        for (uint8_t b : v) h = (h ^ b) * 1099511628211ull;
        return h;
    };
    std::vector<uint8_t> const rgb = pattern(300 * 200 * 3, false), hard = pattern(150 * 100, true);
    CHECK(hash(PillowResize(rgb.data(), 300, 200, 900, 3, {0, 0, 300, 200}, 97, 71, PillowFilter::Box)) == 5770015873273199600ull);
    CHECK(hash(PillowResize(rgb.data(), 300, 200, 900, 3, {10, 20, 250, 190}, 97, 71, PillowFilter::Box)) == 15767189904318361924ull);
    CHECK(hash(ResampleBox8(rgb.data(), 300, 200, 900, 3, {10, 20, 240, 170}, 97, 71)) == 15767189904318361924ull);
    CHECK(hash(PillowResize(hard.data(), 150, 100, 150, 1, {0, 0, 150, 100}, 300, 200, PillowFilter::Bicubic)) == 13026280489455257084ull);
    CHECK(hash(PillowResize(rgb.data(), 300, 200, 900, 3, {0, 0, 300, 200}, 451, 333, PillowFilter::Bicubic)) == 346278777327709285ull);
}

TEST(imageops_parallel_for_hands_an_exception_to_the_caller)
{
    std::vector<char> done(1000);
    bool caught = false;
    try
    {
        ParallelFor(1000, [&](int32_t y0, int32_t y1) {
            if (y1 == 1000) throw std::bad_alloc();
            for (int32_t y = y0; y < y1; ++y) done[y] = 1;
        });
    }
    catch (std::bad_alloc const&)
    {
        caught = true;
    }
    CHECK(caught);
    CHECK(done[0] == 1 || std::count(done.begin(), done.end(), 1) == 0); // one processor: a single part
}
