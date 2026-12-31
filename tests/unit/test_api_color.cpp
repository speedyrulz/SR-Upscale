// Tests of the engine's C API on the CPU: colour restoration and colourisation arguments, and the image size limit.
// No GPU is used.
#include <chrono>
#include <cmath>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "srup.h"
#include "test.h"
#include "test_os.h"

namespace fs = std::filesystem;

// The rectangle check was done in 32 bits: x + width wrapped past INT32_MAX, passed, and the chroma was read far
// outside its buffer.
TEST(colorize_apply_rejects_a_rectangle_whose_end_overflows) {
    std::vector<float> ab(2 * 4 * 4, 0.0f);
    std::vector<float> rgb(10 * 1 * 3, 0.5f);
    srup_colorize_apply_options o;
    srup_colorize_apply_options_init(&o);
    o.full_width = 100;
    o.full_height = 100;
    o.x = INT32_MAX - 4;
    o.y = 0;
    CHECK(srup_colorize_apply(ab.data(), 4, 4, &o, rgb.data(), 10, 1) == SRUP_E_INVALID_ARGUMENT);
    o.x = 0;
    o.y = INT32_MAX - 4;
    CHECK(srup_colorize_apply(ab.data(), 4, 4, &o, rgb.data(), 1, 10) == SRUP_E_INVALID_ARGUMENT);
    o.y = 0;
    CHECK(srup_colorize_apply(ab.data(), 4, 4, &o, rgb.data(), 10, 1) == SRUP_OK);
}

// A caller's older, shorter srup_color_transform (size set to the fields it knows) is read only as far as its size:
// placed so that it ends at a page the process may not read, the call used to fault.
TEST(color_apply_reads_a_short_transform_only_to_its_end) {
    const srup_test::GuardedMemory memory;
    const size_t known = offsetof(srup_color_transform, chroma_out);  // the struct before chroma_out and later
    srup_color_transform full;
    srup_color_transform_init(&full);
    full.size = static_cast<uint32_t>(known);
    uint8_t* at = memory.end() - known;  // its last byte is the last readable one
    std::memcpy(at, &full, known);
    std::vector<float> rgb = {0.2f, 0.4f, 0.6f, 0.9f, 0.1f, 0.5f};
    const std::vector<float> before = rgb;
    srup_color_apply_options ao;
    srup_color_apply_options_init(&ao);
    CHECK(srup_color_apply(reinterpret_cast<const srup_color_transform*>(at), &ao, rgb.data(), 2) == SRUP_OK);
    for (size_t i = 0; i < rgb.size(); ++i) CHECK(std::abs(rgb[i] - before[i]) < 1e-3f);  // the identity
}

// WIC reads an image from memory of at most 4 GiB (and the engine on Linux keeps to that): a larger file is refused before it is read (and hashed), not after
// 4 GiB of it was read into memory.
TEST(image_load_refuses_a_file_over_4_gib_at_once) {
    const fs::path p = fs::temp_directory_path() / ("srup_unit_api_big_" + std::to_string(srup_test::process_id()) + ".png");
    if (srup_test::make_sparse_file(p, (uint64_t{1} << 32) + 16)) {
        srup_image* img = nullptr;
        const auto t0 = std::chrono::steady_clock::now();
        const srup_status st = srup_image_load(p.wstring().c_str(), &img);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(st == SRUP_E_IMAGE_DECODE);
        CHECK(img == nullptr);
        CHECK(std::strstr(srup_last_error_message(), "4 GiB") != nullptr);
        std::printf("  4 GiB + 16 byte file refused in %.1f ms\n", ms);
        CHECK(ms < 1000.0);
        if (img) srup_image_destroy(img);
    } else {
        std::printf("  (skipped: the temporary folder does not take a sparse file)\n");
    }
    std::error_code ec;
    fs::remove(p, ec);
}
