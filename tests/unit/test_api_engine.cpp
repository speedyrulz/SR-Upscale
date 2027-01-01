// Tests of the engine's C API on the CPU: image loading, tile grids, blending, model file checks, the record reader.
// No GPU is used. Test data is in tests/unit/data (SRUP_TEST_DATA).
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "device.h"
#include "safetensors.h"
#include "srup.h"
#include "test.h"
#include "test_os.h"

namespace fs = std::filesystem;

namespace {

fs::path data_file(const char* name) { return fs::path(SRUP_TEST_DATA) / name; }

// A folder for this process's scratch files, emptied at the start.
fs::path scratch_dir() {
    static const fs::path p = [] {
        fs::path d = fs::temp_directory_path() / ("srup_unit_api_" + std::to_string(srup_test::process_id()));
        std::error_code ec;
        fs::remove_all(d, ec);
        fs::create_directories(d);
        return d;
    }();
    return p;
}

void write_file(const fs::path& p, const std::string& bytes) {
    std::ofstream f(p, std::ios::binary);
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

// ---- safetensors files written by hand ----------------------------------------------------------------------------

struct Tensor {
    std::string name, dtype, shape;  // shape: the JSON array text, e.g. "[2,2]"
    size_t bytes;                    // size of its data
};

// An 8-byte little-endian header length, the JSON header (offsets laid out one tensor after the other), zero data.
std::string safetensors_bytes(const std::vector<Tensor>& ts) {
    std::string json = "{";
    size_t off = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        if (i) json += ",";
        json += "\"" + ts[i].name + "\":{\"dtype\":\"" + ts[i].dtype + "\",\"shape\":" + ts[i].shape +
                ",\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + ts[i].bytes) + "]}";
        off += ts[i].bytes;
    }
    json += "}";
    std::string out(8, '\0');
    const uint64_t n = json.size();
    std::memcpy(out.data(), &n, 8);
    out += json;
    out.append(off, '\0');
    return out;
}

// The tensors identify_transformer looks for, with 1 x 1 matrices; `norm_shape` is query_norm.weight's shape.
std::vector<Tensor> transformer_like(const std::string& norm_shape, size_t norm_bytes) {
    const std::string b = "visual_transformer_blocks.0.";
    return {{b + "self_attention.to_query.weight", "BF16", "[4,4]", 32},
            {"time_embed_table", "BF16", "[1,1]", 2},
            {"visual_embeddings.in_layer.weight", "BF16", "[1,64]", 128},
            {"out_layer.out_layer.weight", "BF16", "[1,1]", 2},
            {"out_layer.modulation.out_layer.weight", "BF16", "[1,1]", 2},
            {b + "self_attention.query_norm.weight", "BF16", norm_shape, norm_bytes},
            {b + "feed_forward.in_layer.weight", "BF16", "[1,1]", 2}};
}

// The tensors identify_vae looks for in a tiny autoencoder (diffusers AutoencoderTiny), `latent` channels.
std::vector<Tensor> tiny_vae_like(int latent) {
    const std::string L = std::to_string(latent);
    const size_t n = static_cast<size_t>(64) * latent * 9 * 4;
    return {{"encoder.layers.0.weight", "F32", "[64,3,3,3]", 64 * 27 * 4},
            {"encoder.layers.14.weight", "F32", "[" + L + ",64,3,3]", n},
            {"decoder.layers.0.weight", "F32", "[64," + L + ",3,3]", n}};
}

std::wstring wpath(const fs::path& p) { return p.wstring(); }

}  // namespace

// ---- B1: corrupt ICC profile tags must not crash the image load ---------------------------------------------------

TEST(image_load_survives_icc_tag_offsets_that_wrap) {
    for (const char* name : {"icc_ok.png", "icc_desc_wrap.png", "icc_mluc_wrap.png"}) {
        srup_image* img = nullptr;
        const srup_status st = srup_image_load(wpath(data_file(name)).c_str(), &img);
        CHECK(st == SRUP_OK);
        if (st == SRUP_OK) {
            CHECK(srup_image_width(img) == 8);
            CHECK(srup_image_height(img) == 8);
        } else {
            std::printf("  %s: %s\n", name, srup_last_error_message());
        }
        srup_image_destroy(img);
    }
}

// ---- E1, B6: model files that are not usable are reported, never a crash ------------------------------------------

TEST(identify_file_with_empty_query_norm_is_unusable) {
    const fs::path p = scratch_dir() / "empty_query_norm.safetensors";
    write_file(p, safetensors_bytes(transformer_like("[0]", 0)));
    srup_file_info info;
    srup_file_info_init(&info);
    CHECK(srup_identify_file(wpath(p).c_str(), &info) == SRUP_OK);
    CHECK(info.kind != SRUP_FILE_TRANSFORMER);
    CHECK(info.reason[0] != 0);
}

TEST(identify_file_with_head_size_that_does_not_divide_model_dim_is_unusable) {
    const fs::path p = scratch_dir() / "odd_heads.safetensors";
    write_file(p, safetensors_bytes(transformer_like("[3]", 6)));  // model_dim 4, head_dim 3
    srup_file_info info;
    srup_file_info_init(&info);
    CHECK(srup_identify_file(wpath(p).c_str(), &info) == SRUP_OK);
    CHECK(info.kind != SRUP_FILE_TRANSFORMER);
    CHECK(std::string(info.reason).find("multiple") != std::string::npos);
}

TEST(identify_file_knows_the_tiny_autoencoder_taef1) {
    const fs::path p = scratch_dir() / "taef1_like.safetensors";
    write_file(p, safetensors_bytes(tiny_vae_like(16)));
    srup_file_info info;
    srup_file_info_init(&info);
    CHECK(srup_identify_file(wpath(p).c_str(), &info) == SRUP_OK);
    CHECK(info.kind == SRUP_FILE_VAE);
    CHECK(info.vae_layout == SRUP_VAE_TAEF1);
    CHECK(info.device_bytes > 0 && info.device_bytes < (64ull << 20));
}

TEST(identify_file_rejects_a_tiny_autoencoder_with_four_latent_channels) {
    const fs::path p = scratch_dir() / "taesd_like.safetensors";
    write_file(p, safetensors_bytes(tiny_vae_like(4)));  // TAESD, for Stable Diffusion 1 and 2
    srup_file_info info;
    srup_file_info_init(&info);
    CHECK(srup_identify_file(wpath(p).c_str(), &info) == SRUP_OK);
    CHECK(info.kind != SRUP_FILE_VAE);
    CHECK(std::string(info.reason).find("16-channel") != std::string::npos);
}

TEST(memory_estimate_with_taef1_needs_less_than_with_the_flux_vae) {
    srup_file_info t, flux, tiny;
    srup_file_info_init(&t), srup_file_info_init(&flux), srup_file_info_init(&tiny);
    t.kind = SRUP_FILE_TRANSFORMER, t.precision = SRUP_PRECISION_BF16;
    t.device_bytes = t.device_bytes_dequant = 8ull << 30;
    flux.kind = tiny.kind = SRUP_FILE_VAE;
    flux.vae_layout = SRUP_VAE_DIFFUSERS, tiny.vae_layout = SRUP_VAE_TAEF1;
    flux.device_bytes = 232ull << 20, tiny.device_bytes = 6ull << 20;
    srup_memory_estimate a{}, b{};
    a.size = b.size = sizeof a;
    CHECK(srup_estimate_memory(&t, &flux, SRUP_INT8_DEFAULT, SRUP_ATTENTION_DEFAULT, nullptr, &a) == SRUP_OK);
    CHECK(srup_estimate_memory(&t, &tiny, SRUP_INT8_DEFAULT, SRUP_ATTENTION_DEFAULT, nullptr, &b) == SRUP_OK);
    CHECK(b.device_scratch + (512ull << 20) < a.device_scratch);  // the arena: 400 MiB instead of 1056
    CHECK(b.device_total < a.device_total);
}

TEST(safetensors_rejects_shapes_that_wrap_the_size_check) {
    struct Case {
        const char* name;
        std::string shape;
        size_t bytes;
    };
    // [-2,-2] has a product of 4 (16 bytes of F32); the others are fractional or have a product of 2^64 or more.
    const Case cases[] = {{"negative", "[-2,-2]", 16},
                          {"fractional", "[2.5,2]", 20},
                          {"huge", "[4294967296,4294967296]", 0},
                          {"huge_f32", "[4294967296,4294967297]", 16}};
    for (const Case& c : cases) {
        const fs::path p = scratch_dir() / (std::string("bad_shape_") + c.name + ".safetensors");
        write_file(p, safetensors_bytes({{"w", "F32", c.shape, c.bytes}}));
        bool threw = false;
        try {
            srup::SafeTensors st(p);
        } catch (const std::exception&) {
            threw = true;
        }
        if (!threw) std::printf("  accepted: %s\n", c.name);
        CHECK(threw);
        srup_file_info info;
        srup_file_info_init(&info);
        CHECK(srup_identify_file(wpath(p).c_str(), &info) == SRUP_OK);
        CHECK(info.kind == SRUP_FILE_UNKNOWN);
        CHECK(info.reason[0] != 0);
    }
}

TEST(safetensors_accepts_a_zero_size_tensor_and_a_normal_one) {
    const fs::path p = scratch_dir() / "fine.safetensors";
    write_file(p, safetensors_bytes({{"a", "F32", "[0]", 0}, {"b", "BF16", "[2,3]", 12}}));
    srup::SafeTensors st(p);
    CHECK(st.has("a"));
    CHECK(st.has("b"));
}

// ---- FP16 weights --------------------------------------------------------------------------------------------------

TEST(floats_become_the_nearest_fp16_value) {
    std::vector<float> in;
    const float inf = std::numeric_limits<float>::infinity();
    for (uint16_t h = 0; h <= 0x7bff; ++h) {  // every finite FP16 value and the midpoint to the next, with their neighbours
        const float v = srup::f16_to_f32(h), mid = h == 0x7bff ? 65520.0f : (v + srup::f16_to_f32(static_cast<uint16_t>(h + 1))) / 2;
        for (const float x : {v, mid})
            for (const float y : {x, std::nextafter(x, 0.0f), std::nextafter(x, inf)}) in.push_back(y), in.push_back(-y);
    }
    for (const float x : {std::numeric_limits<float>::max(), inf, std::numeric_limits<float>::quiet_NaN()}) in.push_back(x), in.push_back(-x);
    const std::vector<uint16_t> out = srup::to_f16_host(in);
    int wrong = 0;
    for (size_t i = 0; i < in.size(); ++i) wrong += out[i] != srup::f64_to_f16(in[i]);
    for (uint16_t h = 0; h <= 0x7bff; ++h) wrong += out[h * 12u] != h;  // an FP16 value stays what it is
    CHECK(wrong == 0);
}

// ---- B3, B4: tile grid ---------------------------------------------------------------------------------------------

TEST(grid_rejects_overlap_zero_and_one) {
    srup_grid g{};
    g.size = sizeof g;
    CHECK(srup_grid_compute(1100, 600, 2, 0.0, &g) == SRUP_E_INVALID_ARGUMENT);
    CHECK(srup_grid_compute(1100, 600, 2, 1.0, &g) == SRUP_E_INVALID_ARGUMENT);
    CHECK(srup_grid_compute(1100, 600, 2, -0.1, &g) == SRUP_E_INVALID_ARGUMENT);
    CHECK(srup_grid_compute(1100, 600, 2, 0.25, &g) == SRUP_OK);
}

TEST(grid_with_a_tiny_overlap_has_overlapping_tiles) {
    srup_grid g{};
    g.size = sizeof g;
    CHECK(srup_grid_compute(1024, 512, 2, 0.001, &g) == SRUP_OK);
    CHECK(g.cols >= 2);  // 0, 511 and 512 on the input: three columns
    CHECK(g.rows == 1);
    // every tile's output rectangle overlaps the next one's by at least one pixel
    for (int i = 0; i + 1 < g.tile_count; ++i) {
        srup_tile_info a{}, b{};
        a.size = b.size = sizeof a;
        CHECK(srup_grid_tile(&g, i, 0, &a) == SRUP_OK);
        CHECK(srup_grid_tile(&g, i + 1, 0, &b) == SRUP_OK);
        CHECK(b.output.x < a.output.x + a.output.width);
    }
}

TEST(grid_with_too_many_tiles_is_rejected_quickly) {
    srup_grid g{};
    g.size = sizeof g;
    // stride 1 over a huge image: billions of tiles, and a tile count that does not fit an int
    CHECK(srup_grid_compute(50000, 50000, 4, 0.999, &g) == SRUP_E_INVALID_ARGUMENT);
    CHECK(srup_grid_compute(100000, 100000, 4, 0.999, &g) == SRUP_E_INVALID_ARGUMENT);
}

// ---- the version, and tiles fitted by their area (SRUP_TILING_AREA) -------------------------------------------------

TEST(the_api_version_is_upstreams_and_1000) {
    static_assert(SRUP_API_VERSION == 1000 + SRUP_UPSTREAM_API_VERSION && SRUP_UPSTREAM_API_VERSION == 16);
    CHECK(srup_api_version() == SRUP_API_VERSION);
}

TEST(area_tiles_cover_the_result_and_their_pixels_add_up) {
    for (const auto& [w, h, scale] : {std::array{700, 600, 4}, std::array{1100, 600, 2}, std::array{3000, 1000, 1}, std::array{100, 100, 2}}) {
        srup_grid g{}, tiny{}, more{};
        g.size = tiny.size = more.size = sizeof g;
        CHECK(srup_grid_compute_ex(w, h, scale, 0.10, SRUP_TILING_AREA, &g) == SRUP_OK);
        CHECK(g.tiling == SRUP_TILING_AREA && g.output_width == w * scale && g.output_height == h * scale);
        int64_t pixels = 0;
        std::vector<uint8_t> covered(static_cast<size_t>(g.output_width) * g.output_height, 0);
        for (int i = 0; i < g.tile_count; ++i) {
            srup_tile_info t{};
            t.size = sizeof t;
            CHECK(srup_grid_tile(&g, i, 0, &t) == SRUP_OK);
            pixels += static_cast<int64_t>(t.output.width) * t.output.height;
            CHECK(t.output.width * t.output.height <= 1152 * 1152 && t.output.width <= 1456 && t.output.height <= 1456);
            for (int y = std::max(t.output.y, 0); y < std::min(t.output.y + t.output.height, g.output_height); ++y)
                for (int x = std::max(t.output.x, 0); x < std::min(t.output.x + t.output.width, g.output_width); ++x)
                    covered[static_cast<size_t>(y) * g.output_width + x] = 1;
        }
        CHECK(pixels == g.tile_pixels);
        CHECK(std::find(covered.begin(), covered.end(), 0) == covered.end());
        // a smaller overlap counts as 0.10
        CHECK(srup_grid_compute_ex(w, h, scale, 0.001, SRUP_TILING_AREA, &tiny) == SRUP_OK);
        CHECK(tiny.tile_count == g.tile_count && tiny.tile_pixels == g.tile_pixels && tiny.rows == g.rows && tiny.cols == g.cols);
        CHECK(srup_grid_compute_ex(w, h, scale, 0.25, SRUP_TILING_AREA, &more) == SRUP_OK);
        CHECK(more.tile_pixels >= g.tile_pixels);
    }
}

TEST(a_new_jobs_tiles_are_fitted_by_area_with_an_overlap_of_a_tenth) {
    srup_job_settings s;
    srup_job_settings_init(&s);
    CHECK(s.tiling == SRUP_TILING_AREA && s.overlap == 0.10 && s.upscale_adapter[0] == 0);
}

// ---- B3: no black seam at a small overlap; E8: a region that wraps ------------------------------------------------

namespace {

srup_job* make_grey_job(int w, int h, double overlap, srup_tiling tiling = SRUP_TILING_FITTED, const char* adapter = "") {
    std::vector<uint8_t> px(static_cast<size_t>(w) * h * 3, 128);
    srup_image* img = nullptr;
    CHECK(srup_image_from_pixels(w, h, SRUP_FORMAT_RGB8, px.data(), static_cast<size_t>(w) * 3, &img) == SRUP_OK);
    srup_job_settings s;
    srup_job_settings_init(&s);
    s.scale = 2;
    s.overlap = overlap;
    s.tiling = tiling;
    std::memcpy(s.upscale_adapter, adapter, std::strlen(adapter) + 1);
    srup_job* job = nullptr;
    const srup_status st = srup_job_create(img, &s, &job);
    srup_image_destroy(img);
    CHECK(st == SRUP_OK);
    return job;
}

}  // namespace

TEST(bicubic_blend_of_a_uniform_image_has_no_seam_at_a_small_overlap) {
    // overlap 0 would leave a black column and row (the blend weight of a tile's first row and column is 0)
    {
        std::vector<uint8_t> px(100 * 100 * 3, 128);
        srup_image* img = nullptr;
        CHECK(srup_image_from_pixels(100, 100, SRUP_FORMAT_RGB8, px.data(), 300, &img) == SRUP_OK);
        srup_job_settings s;
        srup_job_settings_init(&s);
        s.overlap = 0.0;
        srup_job* job = nullptr;
        CHECK(srup_job_create(img, &s, &job) == SRUP_E_INVALID_ARGUMENT);
        if (job) srup_job_destroy(job);
        srup_image_destroy(img);
    }
    for (const auto& [overlap, tiling] : {std::pair{0.001, SRUP_TILING_FITTED}, std::pair{0.25, SRUP_TILING_FITTED},
                                          std::pair{0.001, SRUP_TILING_AREA}, std::pair{0.25, SRUP_TILING_AREA}}) {
        srup_job* job = make_grey_job(1100, 600, overlap, tiling);
        if (!job) return;
        srup_grid g{};
        g.size = sizeof g;
        CHECK(srup_job_get_grid(job, &g) == SRUP_OK);
        std::vector<uint8_t> out(static_cast<size_t>(g.output_width) * g.output_height * 3, 0);
        srup_blend_options o;
        srup_blend_options_init(&o);
        o.mode = SRUP_BLEND_FINAL;
        o.layer = SRUP_LAYER_BICUBIC;
        o.format = SRUP_FORMAT_RGB8;
        o.pixels = out.data();
        o.stride = static_cast<size_t>(g.output_width) * 3;
        CHECK(srup_job_blend(job, &o, nullptr) == SRUP_OK);
        size_t bad = 0;
        for (uint8_t v : out)
            if (v < 126 || v > 130) ++bad;
        if (bad) std::printf("  overlap %g: %zu bytes off 128\n", overlap, bad);
        CHECK(bad == 0);
        CHECK(srup_job_destroy(job) == SRUP_OK);
    }
}

TEST(job_rejects_a_blend_region_that_overflows) {
    srup_job* job = make_grey_job(100, 100, 0.25);
    if (!job) return;
    std::vector<uint8_t> out(1000 * 3);
    srup_blend_options o;
    srup_blend_options_init(&o);
    o.layer = SRUP_LAYER_BICUBIC;
    o.format = SRUP_FORMAT_RGB8;
    o.pixels = out.data();
    o.stride = 1000 * 3;
    o.region = srup_rect{INT32_MAX - 10, 0, 100, 1};
    CHECK(srup_job_blend(job, &o, nullptr) == SRUP_E_INVALID_ARGUMENT);
    o.region = srup_rect{0, INT32_MAX - 10, 1, 100};
    CHECK(srup_job_blend(job, &o, nullptr) == SRUP_E_INVALID_ARGUMENT);
    CHECK(srup_job_destroy(job) == SRUP_OK);
}

// ---- E10: a record version that does not fit an int is a damaged record -------------------------------------------

namespace {

uint32_t crc32_of(const std::string& s) {
    uint32_t c = 0xFFFFFFFFu;
    for (unsigned char ch : s) {
        c ^= ch;
        for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}

void put_be32(std::string& s, uint32_t v) {
    for (int sh = 24; sh >= 0; sh -= 8) s += static_cast<char>((v >> sh) & 0xFF);
}

std::string png_chunk(const std::string& type, const std::string& data) {
    std::string c;
    put_be32(c, static_cast<uint32_t>(data.size()));
    c += type + data;
    put_be32(c, crc32_of(type + data));
    return c;
}

// A PNG file with nothing but our record chunk and an IEND (the reader stops at the first IDAT or IEND).
std::string png_with_record(const std::string& version) {
    const std::string text = "{\"record\":\"SR Upscale parameters\",\"version\":\"" + version +
                             "\",\"software\":{\"name\":\"x\"},\"upscale\":{\"scale\":2},\"output\":{}}";
    // keyword NUL, compression flag, method, language tag NUL, translated keyword NUL, text
    std::string itxt = std::string("SR-Upscale-Record") + '\0' + '\0' + '\0' + '\0' + '\0' + text;
    return std::string("\x89PNG\r\n\x1a\n", 8) + png_chunk("iTXt", itxt) + png_chunk("IEND", "");
}

srup_record_state read_state(const std::string& version, srup_status* status) {
    const fs::path p = scratch_dir() / "record.png";
    write_file(p, png_with_record(version));
    srup_record_state state = SRUP_RECORD_NONE;
    srup_record* rec = nullptr;
    *status = srup_png_read_record(wpath(p).c_str(), &state, &rec);
    srup_record_destroy(rec);
    return state;
}

}  // namespace

TEST(record_with_a_huge_version_number_is_damaged_not_an_internal_error) {
    srup_status st = SRUP_OK;
    CHECK(read_state("1.0", &st) == SRUP_RECORD_VALID);
    CHECK(st == SRUP_OK);
    CHECK(read_state("9999999999.1", &st) == SRUP_RECORD_DAMAGED);
    CHECK(st == SRUP_OK);
    CHECK(read_state("1.9999999999", &st) == SRUP_RECORD_DAMAGED);
    CHECK(st == SRUP_OK);
    CHECK(read_state("2.0", &st) == SRUP_RECORD_NEWER);
    CHECK(st == SRUP_OK);
}

// ---- review follow-ups ----------------------------------------------------------------------------------------------

// Tiles that only touch leave a seam. The 1024 grid refuses an overlap that small; fitted tiles raise it to a pixel.
TEST(a_tiny_overlap_never_gives_tiles_that_only_touch) {
    srup_grid g{};
    g.size = sizeof g;
    CHECK(srup_grid_compute_ex(1100, 600, 2, 1e-17, SRUP_TILING_GRID1024, &g) == SRUP_E_INVALID_ARGUMENT);
    for (int32_t scale : {1, 2, 4}) {
        for (int32_t width = 1153; width <= 4700; ++width) {
            CHECK(srup_grid_compute_ex(width, 200, scale, 1e-17, SRUP_TILING_FITTED, &g) == SRUP_OK);
            CHECK(g.cols > 1);
            for (int32_t c = 0; c + 1 < g.cols; ++c) {
                srup_tile_info a{}, b{};
                a.size = b.size = sizeof a;
                CHECK(srup_grid_tile(&g, c, 0, &a) == SRUP_OK);
                CHECK(srup_grid_tile(&g, c + 1, 0, &b) == SRUP_OK);
                CHECK(a.input.x + g.tile_width / scale > b.input.x);
            }
        }
    }
    std::vector<uint8_t> px(100 * 100 * 3, 128);
    srup_image* img = nullptr;
    CHECK(srup_image_from_pixels(100, 100, SRUP_FORMAT_RGB8, px.data(), 300, &img) == SRUP_OK);
    srup_job_settings s;
    srup_job_settings_init(&s);
    s.overlap = 1e-17;
    s.tiling = SRUP_TILING_GRID1024;
    srup_job* job = nullptr;
    CHECK(srup_job_create(img, &s, &job) == SRUP_E_INVALID_ARGUMENT);
    if (job) srup_job_destroy(job);
    srup_image_destroy(img);
}

TEST(safetensors_rejects_offsets_that_are_not_whole_numbers_from_zero) {
    const std::string good = safetensors_bytes({{"w", "F32", "[2]", 8}});
    for (const char* bad : {"[-8,0]", "[0.5,8]", "[0,8.5]", "[1e30,1e30]"}) {
        // the same file with its data_offsets replaced (the header length is rewritten)
        const size_t at = good.find("\"data_offsets\":[") + 16;
        const size_t close = good.find(']', at);
        std::string json = good.substr(8, at - 1 - 8) + bad + good.substr(close + 1, good.find('}', close) + 1 - (close + 1));
        std::string out(8, '\0');
        const uint64_t n = json.size();
        std::memcpy(out.data(), &n, 8);
        out += json + std::string(8, '\0');
        const fs::path p = scratch_dir() / "bad_offsets.safetensors";
        write_file(p, out);
        bool threw = false;
        try {
            srup::SafeTensors st(p);
        } catch (const std::exception&) {
            threw = true;
        }
        if (!threw) std::printf("  accepted offsets %s\n", bad);
        CHECK(threw);
    }
}

#include "upscaler.h"

TEST(upscaler_run_checks_the_grid_before_any_gpu_work) {
    srup::Upscaler up;  // no models: an identity run, which fails on the grid before it touches the device
    srup::UpscaleOptions o;
    o.identity = true;
    o.scale = 4;
    const std::vector<float> none;
    auto fails = [&](int W, int H, double overlap) {
        o.overlap = overlap;
        try {
            up.run(none, H, W, o, nullptr);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    CHECK(fails(100000, 100000, 0.999));  // too many tiles
    CHECK(fails(2000, 2000, 1e-17));      // tiles that only touch
}

// ---- a lost GPU: every CUDA call fails while the error unwinds, as every call does on a machine without a GPU -------

TEST(a_failing_cuda_call_does_not_end_the_program_when_a_lease_ends) {
    srup::SharedArena arena;
    { srup::ArenaLease lease(arena, 0, nullptr); }
    CHECK(arena.bytes() == 0);  // reached: the end of the lease did not throw
}

// ---- several devices: the options are checked before any file or device is touched --------------------------------

namespace {

srup_status load_with_devices(const int32_t* devices, int32_t count) {
    srup_engine_options o;
    srup_engine_options_init(&o);
    o.transformer_path = L"no-such-transformer.safetensors";
    o.vae_path = L"no-such-vae.safetensors";
    o.devices = devices;
    o.device_count = count;
    srup_engine* e = nullptr;
    const srup_status s = srup_engine_load(&o, nullptr, &e);
    if (e) srup_engine_destroy(e);
    return s;
}

}  // namespace

TEST(engine_load_rejects_a_bad_device_list) {
    const int32_t dup[] = {0, 1, 0};
    CHECK(load_with_devices(dup, 3) == SRUP_E_INVALID_ARGUMENT);
    const int32_t nine[] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    static_assert(sizeof nine / sizeof nine[0] == SRUP_MAX_DEVICES + 1, "one more than the most");
    CHECK(load_with_devices(nine, SRUP_MAX_DEVICES + 1) == SRUP_E_INVALID_ARGUMENT);
    const int32_t neg[] = {0, -1};
    CHECK(load_with_devices(neg, 2) == SRUP_E_INVALID_ARGUMENT);
    CHECK(load_with_devices(dup, -1) == SRUP_E_INVALID_ARGUMENT);
    // a well-formed list goes on to the files (missing here)
    const int32_t two[] = {0, 1};
    CHECK(load_with_devices(two, 2) == SRUP_E_NOT_FOUND);
    // NULL or a count of 0: the single `device`
    CHECK(load_with_devices(nullptr, 3) == SRUP_E_NOT_FOUND);
    CHECK(load_with_devices(two, 0) == SRUP_E_NOT_FOUND);
}

TEST(engine_device_queries_reject_null_arguments) {
    int32_t n = -1;
    CHECK(srup_engine_get_device_count(nullptr, &n) == SRUP_E_INVALID_ARGUMENT);
    srup_engine_memory m{};
    m.size = sizeof m;
    int32_t dev = -1;
    CHECK(srup_engine_get_device_memory(nullptr, 0, &dev, &m) == SRUP_E_INVALID_ARGUMENT);
}

TEST(device_info_has_a_uuid_field_and_rejects_a_bad_index) {
    srup_device_info di{};
    di.size = sizeof di;
    CHECK(srup_device_get_info(-1, &di) == SRUP_E_NO_DEVICE);
    CHECK(srup_device_get_info(1000, &di) == SRUP_E_NO_DEVICE);
}

// ---- a result's temporary file must not need a longer name than the result ----------------------------------------

namespace {

srup_status write_grey_result(const std::wstring& path, srup_file_type type, uint32_t flags = 0) {
    const std::vector<uint8_t> px(8 * 8 * 3, 128);
    srup_image_write_options o;
    srup_image_write_options_init(&o);
    o.path = path.c_str();
    o.file_type = type;
    o.width = o.height = 8;
    o.format = SRUP_FORMAT_RGB8;
    o.pixels = px.data();
    o.stride = 8 * 3;
    o.flags = flags;
    return srup_image_write(&o);
}

}  // namespace

TEST(image_write_takes_names_and_paths_close_to_the_limits) {
    const std::wstring dir = wpath(scratch_dir());
#ifdef _WIN32
    // a name of 240 characters (at most 255; "\\?\" lifts the limit on the path), and a path of 255 (at most 259)
    std::vector<std::wstring> paths{L"\\\\?\\" + dir + L"\\" + std::wstring(236, L'n') + L".img"};
    if (dir.size() < 220) paths.push_back(dir + L"\\" + std::wstring(255 - dir.size() - 5, L'p') + L".img");
#else
    const std::vector<std::wstring> paths{dir + L"/" + std::wstring(251, L'n') + L".img"};  // the longest name, 255 bytes
#endif
    for (const std::wstring& p : paths)
        for (srup_file_type type : {SRUP_FILE_TYPE_PNG, SRUP_FILE_TYPE_JPEG, SRUP_FILE_TYPE_WEBP}) {
            const srup_status st = write_grey_result(p, type);
            if (st != SRUP_OK) std::printf("  type %d: %s\n", static_cast<int>(type), srup_last_error_message());
            CHECK(st == SRUP_OK);
            CHECK(srup_test::delete_file(p));
        }
}

// ---- a file that cannot be saved or loaded: the message says why --------------------------------------------------

#include "image_write.h"

namespace {

bool message_has(const char* text) {
    const std::string m = srup_last_error_message();
    std::printf("  %s\n", m.c_str());
    return m.find(text) != std::string::npos;
}

}  // namespace

TEST(a_failed_save_names_the_file_and_the_reason) {
    const std::wstring p = wpath(scratch_dir() / "held.img");
    for (srup_file_type type : {SRUP_FILE_TYPE_PNG, SRUP_FILE_TYPE_JPEG, SRUP_FILE_TYPE_WEBP}) {
        CHECK(write_grey_result(p, type) == SRUP_OK);
        {
            const srup_test::HeldFile held(p);
            CHECK(write_grey_result(p, type, SRUP_WRITE_OVERWRITE) == SRUP_E_IO);
            CHECK(message_has("held.img: "));
        }
        CHECK(srup_test::delete_file(p));
    }
    CHECK(srup::why_failed(srup_test::kDiskFull) == ": the disk is full");
}

#ifdef _WIN32
// What a closing or crashing program leaves of a file that it was writing: nothing. A finished one stays, and so does one beside it.
TEST(an_unfinished_file_goes_with_its_handle_and_a_finished_one_stays) {
    const std::wstring p = wpath(scratch_dir() / "unfinished.srup-tmp");
    for (const bool finished : {false, true}) {
        HANDLE h = CreateFileW(p.c_str(), GENERIC_WRITE | DELETE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        CHECK(h != INVALID_HANDLE_VALUE);
        srup::gone_with_the_program(h, true);
        DWORD n = 0;
        CHECK(WriteFile(h, "abc", 3, &n, nullptr) && n == 3);
        if (finished) srup::gone_with_the_program(h, false);
        CloseHandle(h);
        CHECK((GetFileAttributesW(p.c_str()) != INVALID_FILE_ATTRIBUTES) == finished);
    }
    CHECK(srup_test::delete_file(p));
}
#endif

TEST(a_failed_load_names_the_file_and_the_reason) {
    const std::wstring p = wpath(scratch_dir() / "held.img");
    CHECK(write_grey_result(p, SRUP_FILE_TYPE_PNG) == SRUP_OK);
    {
        const srup_test::HeldFile held(p);
        srup_image* img = nullptr;
        CHECK(srup_image_load(p.c_str(), &img) == SRUP_E_IO);
        CHECK(message_has("held.img: "));
    }
    CHECK(srup_test::delete_file(p));
}

TEST(an_empty_picture_file_is_named_and_called_empty) {
    const fs::path p = scratch_dir() / "nothing.jpg";
    write_file(p, "");
    srup_image* img = nullptr;
    CHECK(srup_image_load(wpath(p).c_str(), &img) == SRUP_E_IMAGE_DECODE);
    CHECK(message_has("nothing.jpg: the file is empty"));
}

TEST(safetensors_closes_a_file_with_a_malformed_entry) {
    // valid JSON, but an entry without its dtype, shape or offsets, or with one of the wrong type
    int i = 0;
    for (const char* entry : {"{}", "{\"dtype\":\"F32\"}", "{\"dtype\":\"F32\",\"shape\":[\"a\"]}",
                              "{\"dtype\":\"F32\",\"shape\":[1]}",
                              "{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[\"0\",4]}"}) {
        const std::string json = std::string("{\"a\":") + entry + "}      ";
        std::string bytes(8, '\0');
        const uint64_t n = json.size();
        std::memcpy(bytes.data(), &n, 8);
        const fs::path p = scratch_dir() / ("malformed_" + std::to_string(i++) + ".safetensors");
        write_file(p, bytes + json + std::string(4, '\0'));
        bool threw = false;
        try {
            srup::SafeTensors st(p);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
        CHECK(srup_test::delete_file(p));  // fails while the file is still open or mapped
    }
}

// ---- a profile with both a lookup table and a matrix: the table counts, as in LittleCMS ---------------------------

#include "image_io.h"

TEST(image_load_prefers_an_icc_lookup_table_to_the_matrix) {
    // Every pixel is 200, 40, 90. The profile's A2B0 table is sRGB; its matrix has red and green swapped, which would
    // give 35, 201, 90.
    const srup::RgbImage img = srup::load_image_srgb(data_file("icc_lut_and_swapped_matrix.png"));
    CHECK(img.rgb.size() == 8 * 8 * 3);
    const uint8_t* px = img.rgb.data();
    std::printf("  %d, %d, %d\n", px[0], px[1], px[2]);
    CHECK(px[0] >= 196 && px[0] <= 204);
    CHECK(px[1] >= 36 && px[1] <= 44);
    CHECK(px[2] >= 86 && px[2] <= 94);
}

TEST(image_load_converts_a_matrix_profile_as_its_formula_says) {
    // 32 x 32 colours in Adobe RGB, pixel i: i * 37 % 256, i * 101 % 251, i * i % 253
    const srup::RgbImage img = srup::load_image_srgb(data_file("adobe_rgb.png"));
    CHECK(img.rgb.size() == 32 * 32 * 3 && img.notes.empty());
    if (img.rgb.size() != 32 * 32 * 3) return;
    static const double to_srgb[3][3] = {{1.398356445682, -0.398333825958, -0.000016238117},
                                         {-0.000002329514, 0.999988719032, 0.000010971235},
                                         {0.000007083623, -0.042937964261, 1.042938672711}};
    int wrong = 0;
    for (int i = 0; i < 32 * 32; ++i) {
        double l[3];
        for (int c = 0; c < 3; ++c) l[c] = std::pow((c == 0 ? i * 37 % 256 : c == 1 ? i * 101 % 251 : i * i % 253) / 255.0, 563 / 256.0);
        for (int c = 0; c < 3; ++c) {
            const double v = std::clamp(to_srgb[c][0] * l[0] + to_srgb[c][1] * l[1] + to_srgb[c][2] * l[2], 0.0, 1.0);
            const double e = v <= 0.0031308 ? 12.92 * v : 1.055 * std::pow(v, 1.0 / 2.4) - 0.055;
            if (img.rgb[3 * i + c] != std::lround(e * 255.0)) ++wrong;
        }
    }
    CHECK(wrong == 0);
}

TEST(a_result_of_a_photo_in_adobe_rgb_says_that_it_is_srgb) {
    // The source has the profile, and EXIF with the colour space 0xFFFF (not sRGB).
    srup_image* source = nullptr;
    CHECK(srup_image_load(wpath(data_file("adobe_rgb.png")).c_str(), &source) == SRUP_OK);
    if (!source) return;
    const std::wstring p = wpath(scratch_dir() / "from_adobe_rgb.jpg");
    const std::vector<uint8_t> px(64 * 64 * 3, 128);
    srup_image_write_options o;
    srup_image_write_options_init(&o);
    o.path = p.c_str();
    o.file_type = SRUP_FILE_TYPE_JPEG;
    o.width = o.height = 64;
    o.format = SRUP_FORMAT_RGB8;
    o.pixels = px.data();
    o.stride = 64 * 3;
    o.metadata_source = source;
    CHECK(srup_image_write(&o) == SRUP_OK);
    srup_image_destroy(source);
    const std::vector<uint8_t> file = srup::read_file_bytes(p);
    const uint8_t tag[10] = {0xA0, 0x01, 0, 3, 0, 0, 0, 1, 0, 1};  // ColorSpace, SHORT, count 1: sRGB
    CHECK(std::search(file.begin(), file.end(), tag, tag + 10) != file.end());
    CHECK(srup_test::delete_file(p));
}

// ---- blends of flat tiles -----------------------------------------------------------------------------------------

#include "job.h"

namespace {

// Tile i of one BF16 value in -1..1.
std::unique_ptr<uint16_t[]> flat_tile(const srup::Job& job, int i, float value) {
    const size_t n = 3 * job.grid().pixels(i);
    auto t = std::make_unique<uint16_t[]>(n);
    uint32_t bits = 0;
    std::memcpy(&bits, &value, 4);
    std::fill(t.get(), t.get() + n, static_cast<uint16_t>(bits >> 16));
    return t;
}

std::vector<float> blend_f32(const srup::Job& job, srup_blend_mode mode, srup_rect region, srup_layer layer = SRUP_LAYER_MODEL) {
    std::vector<float> out(static_cast<size_t>(region.width) * region.height * 3, -1.0f);
    srup_blend_options o;
    srup_blend_options_init(&o);
    o.region = region;
    o.mode = mode;
    o.layer = layer;
    o.format = SRUP_FORMAT_RGB_F32;
    o.pixels = out.data();
    o.stride = static_cast<size_t>(region.width) * 12;
    job.blend(o, nullptr);
    return out;
}

}  // namespace

// ---- no dark spots where a tile's corners weigh next to nothing ---------------------------------------------------

namespace {

// The largest error of the blend of tiles that are all 0.5 (value 0).
float flat_blend_error(int W, int H, double overlap, bool first_tile_only) {
    const std::vector<uint8_t> px(static_cast<size_t>(W) * H * 3, 128);
    srup_job_settings s;
    srup_job_settings_init(&s);
    s.scale = 1;
    s.overlap = overlap;
    s.tiling = SRUP_TILING_GRID1024;
    srup::Job job(px.data(), W, H, s);
    CHECK(job.grid().count() >= 4);
    for (int i = 0; i < (first_tile_only ? 1 : job.grid().count()); ++i) job.store(i, flat_tile(job, i, 0.0f));
    const srup_rect r = first_tile_only ? srup_rect{0, 0, 1024, 1024} : srup_rect{0, 0, W, H};
    float worst = 0.0f;
    for (float v : blend_f32(job, first_tile_only ? SRUP_BLEND_PARTIAL : SRUP_BLEND_FINAL, r))
        worst = std::max(worst, std::fabs(v - 0.5f));
    std::printf("  overlap %g, %s: largest error %g of 0.5\n", overlap, first_tile_only ? "one tile" : "all tiles", worst);
    return worst;
}

}  // namespace

TEST(blend_has_no_dark_spots_where_tiles_meet_at_a_small_overlap) {
    CHECK(flat_blend_error(2036, 2036, 0.008, false) < 1e-3f);
    CHECK(flat_blend_error(2036, 2036, 0.01, false) < 1e-3f);
    CHECK(flat_blend_error(1500, 1500, 0.25, false) < 1e-3f);
}

TEST(partial_blend_has_no_dark_corner_next_to_missing_tiles) {
    CHECK(flat_blend_error(1500, 1500, 0.25, true) < 1e-3f);
}

// ---- the bicubic layer --------------------------------------------------------------------------------------------

#include "area_plan.h"
#include "upscaler.h"

TEST(the_bicubic_layer_is_the_enlargement_of_each_tile) {
    const int W = 700, H = 512;
    std::vector<uint8_t> px(static_cast<size_t>(W) * H * 3);
    for (size_t i = 0; i < px.size(); ++i) px[i] = static_cast<uint8_t>(i * i / 7 + i / 300);
    for (const auto& [tiling, scale] : {std::pair{SRUP_TILING_GRID1024, 2}, std::pair{SRUP_TILING_FITTED, 2},
                                        std::pair{SRUP_TILING_AREA, 2}, std::pair{SRUP_TILING_AREA, 1}}) {
        srup_job_settings s;
        srup_job_settings_init(&s);
        s.scale = scale;
        s.tiling = tiling;
        const srup::Job job(px.data(), W, H, s);
        const srup::Grid& g = job.grid();
        const srup_rect all{0, 0, g.outW, g.outH};
        const std::vector<float> whole = blend_f32(job, SRUP_BLEND_FINAL, all, SRUP_LAYER_BICUBIC);
        // a part is the same part of the whole
        const srup_rect part{g.outW / 3, g.outH / 2, g.outW / 2, 37};
        const std::vector<float> cut = blend_f32(job, SRUP_BLEND_FINAL, part, SRUP_LAYER_BICUBIC);
        for (int y = 0; y < part.height; ++y)
            CHECK(std::equal(cut.begin() + 3 * y * part.width, cut.begin() + 3 * (y + 1) * part.width,
                             whole.begin() + 3 * (static_cast<size_t>(part.y + y) * g.outW + part.x)));
        // where one tile lies alone, its own enlargement
        const srup::Rect in = g.input_rect(0), out = g.output_rect(0);
        std::vector<float> tile(3 * g.pixels(0));
        srup::bicubic_tile(job.padded().data(), g.Hp, g.Wp, in.y, in.x, in.w, in.h, out.w, out.h, tile.data());
        float worst = 0.0f;
        for (int y = 100; y < 150; ++y)
            for (int x = 100; x < 150; ++x)
                for (int c = 0; c < 3; ++c)
                    worst = std::max(worst, std::fabs(whole[3 * (static_cast<size_t>(y) * g.outW + x) + c] -
                                                      tile[(static_cast<size_t>(c) * out.h + y - out.y) * out.w + x - out.x]));
        std::printf("  tiling %d, x%d: %d tiles, largest difference %g\n", static_cast<int>(tiling), scale, g.count(), worst);
        CHECK(worst < 1e-5f);
    }
}

TEST(a_jobs_picture_is_padded_by_its_edges) {
    const int W = 37, H = 21;
    std::vector<uint8_t> px(static_cast<size_t>(W) * H * 3);
    for (size_t i = 0; i < px.size(); ++i) px[i] = static_cast<uint8_t>(i * 11);
    for (srup_tiling tiling : {SRUP_TILING_GRID1024, SRUP_TILING_AREA}) {
        srup_job_settings s;
        srup_job_settings_init(&s);
        s.scale = 2;
        s.tiling = tiling;
        const srup::Job job(px.data(), W, H, s);
        const srup::Grid& g = job.grid();
        const int reach = tiling == SRUP_TILING_AREA ? srup::kAreaOver / s.scale : 0;  // mirrored so far, then the last one again
        const auto place = [&](int i, int n) {
            i = std::clamp(i, -reach, n - 1 + reach);
            while (i < 0 || i >= n) i = i < 0 ? -1 - i : 2 * n - 1 - i;
            return i;
        };
        size_t wrong = 0;
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < g.Hp; ++y)
                for (int x = 0; x < g.Wp; ++x)
                    if (job.padded()[(static_cast<size_t>(c) * g.Hp + y) * g.Wp + x] !=
                        static_cast<float>(px[3 * (static_cast<size_t>(place(y - g.padY, H)) * W + place(x - g.padX, W)) + c]) / 255.0f)
                        ++wrong;
        std::printf("  %d x %d in %d x %d at %d, %d\n", W, H, g.Wp, g.Hp, g.padX, g.padY);
        CHECK(job.padded().size() == static_cast<size_t>(3) * g.Hp * g.Wp && wrong == 0);
    }
}

// ---- a partial blend with every tile present equals the final blend -----------------------------------------------

namespace {

void check_partial_blend_of_a_flash_job(srup_tiling tiling, int W, int H) {
    std::vector<uint8_t> px(static_cast<size_t>(W) * H * 3);
    for (size_t i = 0; i < px.size(); ++i) px[i] = static_cast<uint8_t>((i / 3 % W) / 4);
    srup_job_settings s;
    srup_job_settings_init(&s);
    s.scale = 2;
    s.overlap = 0.25;
    s.tiling = tiling;
    srup::Job job(px.data(), W, H, s);
    job.binding.bound = true;
    job.binding.vae_precision = SRUP_VAE_BF16;
    job.binding.transformer.variant = SRUP_VARIANT_FLASH;
    const int count = job.grid().count();
    CHECK(tiling == SRUP_TILING_AREA ? count >= 3 : count == 4);
    for (int i = 0; i + 1 < count; ++i) job.store(i, flat_tile(job, i, 0.25f * i - 0.5f));
    const srup_rect all{0, 0, W * 2, H * 2}, first{0, 0, 400, 100};
    // the last tile is missing: the whole picture is the tiles as they are, a region away from the gap is final
    const std::vector<float> gap = blend_f32(job, SRUP_BLEND_PARTIAL, all);
    CHECK(gap[0] == 0.25f);
    CHECK(blend_f32(job, SRUP_BLEND_PARTIAL, first) == blend_f32(job, SRUP_BLEND_FINAL, first));
    job.store(count - 1, flat_tile(job, count - 1, 0.25f));
    CHECK(blend_f32(job, SRUP_BLEND_PARTIAL, all) == blend_f32(job, SRUP_BLEND_FINAL, all));
}

}  // namespace

TEST(partial_blend_of_a_complete_flash_job_equals_the_final_blend) {
    check_partial_blend_of_a_flash_job(SRUP_TILING_GRID1024, 700, 600);  // 2 x 2 tiles at x2
    check_partial_blend_of_a_flash_job(SRUP_TILING_AREA, 700, 1100);
}

// Tiles that are lighter or darker than the photo as a whole: own_tones 0 gives them the photo's brightness, 1 leaves them.
// A part of a blend, and a partial one, get the same light as the whole.
TEST(own_tones_decides_whether_the_tiles_get_the_brightness_of_the_photo) {
    const int W = 700, H = 1100;
    const std::vector<uint8_t> px(static_cast<size_t>(W) * H * 3, 128);
    for (const int own : {0, 1}) {
        srup_job_settings s;
        srup_job_settings_init(&s);
        CHECK(s.own_tones == 0 && s.gentle == 0);
        s.scale = 2;
        s.tiling = SRUP_TILING_AREA;
        s.own_tones = own;
        srup::Job job(px.data(), W, H, s);
        job.binding.bound = true;
        job.binding.vae_precision = SRUP_VAE_BF16;
        job.binding.transformer.variant = SRUP_VARIANT_4B;
        const int count = job.grid().count();
        CHECK(count > 1);
        for (int i = 0; i + 1 < count; ++i) job.store(i, flat_tile(job, i, i % 2 ? -0.25f : 0.25f));
        const srup_rect all{0, 0, W * 2, H * 2}, part{301, 77, 640, 300};
        CHECK(blend_f32(job, SRUP_BLEND_PARTIAL, part) == blend_f32(job, SRUP_BLEND_FINAL, part));  // away from the last tile
        job.store(count - 1, flat_tile(job, count - 1, 0.25f));
        const std::vector<float> whole = blend_f32(job, SRUP_BLEND_FINAL, all), cut = blend_f32(job, SRUP_BLEND_FINAL, part);
        CHECK(whole == blend_f32(job, SRUP_BLEND_PARTIAL, all));
        bool same = true;
        for (int y = 0; y < part.height; ++y)
            same = same && std::equal(cut.begin() + static_cast<size_t>(y) * part.width * 3, cut.begin() + static_cast<size_t>(y + 1) * part.width * 3,
                                      whole.begin() + (static_cast<size_t>(part.y + y) * W * 2 + part.x) * 3);
        CHECK(same);
        const auto [low, high] = std::minmax_element(whole.begin(), whole.end());
        std::printf("  own_tones %d: %.4f to %.4f\n", own, *low, *high);
        if (own) CHECK(std::fabs(*low - 0.375f) < 1e-4f && std::fabs(*high - 0.625f) < 1e-4f);
        else CHECK(std::fabs(*low - 128 / 255.0f) < 1e-3f && std::fabs(*high - 128 / 255.0f) < 1e-3f);
        // the bicubic layer is the photo itself
        const std::vector<float> plain = blend_f32(job, SRUP_BLEND_FINAL, all, SRUP_LAYER_BICUBIC);
        CHECK(std::all_of(plain.begin(), plain.end(), [](float v) { return std::fabs(v - 128 / 255.0f) < 1e-4f; }));
    }
}

// ---- a model layer from another machine (srup_job_import_layer) ---------------------------------------------------

#include "api_internal.h"
#include "api_objects.h"

namespace {

std::string record_json_of(const srup_job* job) {
    srup_record_extra x;
    srup_record_extra_init(&x);
    x.app_version = "1.2.3";
    x.source_name = "C:\\pictures\\photo.png";
    x.options_json = "{\"a\": 1}";
    srup_record* rec = nullptr;
    CHECK(srup_job_record(job, &x, &rec) == SRUP_OK);
    const std::string json = srup_record_json(rec);
    srup_record_destroy(rec);
    return json;
}

// The job a local run of this model leaves: its binding as the engine sets it, and every tile.
void finish_job(srup_job* job, const srup_layer_source& s, const char* transformer_name, const char* vae_name) {
    srup::ModelBinding& b = job->job->binding;
    b.bound = true;
    b.transformer_fp = s.transformer->fingerprint, b.vae_fp = s.vae->fingerprint;
    b.int8_path = s.int8_path;
    b.transformer = *s.transformer, b.vae = *s.vae;
    b.transformer_name = transformer_name, b.vae_name = vae_name;
    b.timestep = s.timestep;
    b.attention = s.attention;
    b.vae_precision = s.vae_precision;
    for (int i = 0; i < job->job->grid().count(); ++i) job->job->store(i, flat_tile(*job->job, i, 0.0f));
}

}  // namespace

TEST(an_imported_layer_has_the_record_and_the_pixels_of_a_local_job) {
    struct Model {
        srup_variant variant;
        srup_generation generation;
        srup_precision precision;
        int int8_path;
        srup_vae_layout layout;
        srup_vae_precision vae_precision;
        const char* attention;
    };
    for (const Model& m : {Model{SRUP_VARIANT_4B, SRUP_GEN_A, SRUP_PRECISION_INT8_CONVROT, 1, SRUP_VAE_BFL, SRUP_VAE_FP16, "flash2"},
                           Model{SRUP_VARIANT_FLASH, SRUP_GEN_B, SRUP_PRECISION_BF16, 0, SRUP_VAE_TAEF1, SRUP_VAE_BF16, "mea"},
                           Model{SRUP_VARIANT_OTHER, SRUP_GEN_B, SRUP_PRECISION_INT8_CONVROT, 2, SRUP_VAE_DIFFUSERS, SRUP_VAE_BF16, "int8"}}) {
        srup_layer_source s;
        srup_layer_source_init(&s);
        srup_file_info transformer, vae;
        srup_file_info_init(&transformer), srup_file_info_init(&vae);
        transformer.kind = SRUP_FILE_TRANSFORMER, vae.kind = SRUP_FILE_VAE;
        s.transformer = &transformer, s.vae = &vae;
        const std::string print = "sha256:" + std::string(60, '0') + "beef";
        std::memcpy(transformer.fingerprint, print.c_str(), print.size() + 1);
        std::memcpy(vae.fingerprint, print.c_str(), print.size() + 1);
        transformer.variant = m.variant, transformer.generation = m.generation, transformer.precision = m.precision;
        transformer.file_bytes = 8123456789ull, vae.file_bytes = 335304388ull;
        vae.vae_layout = m.layout, s.vae_precision = m.vae_precision, s.int8_path = m.int8_path;
        s.transformer_name = "/models/gro\xC3\x9F.safetensors", s.vae_name = "D:\\vae\\ae.safetensors";
        s.timestep = 0.15f;  // creativity 4 at x2
        s.attention = m.attention;

        srup_job *local = make_grey_job(1100, 600, 0.25), *job = make_grey_job(1100, 600, 0.25);
        finish_job(local, s, "gro\xC3\x9F.safetensors", "ae.safetensors");
        const int W = 2200, H = 1200;
        std::vector<uint16_t> px(static_cast<size_t>(3) * W * H);
        for (size_t i = 0; i < px.size(); ++i) px[i] = static_cast<uint16_t>(i * 40503u);
        srup_record* none = nullptr;
        CHECK(srup_job_record(job, nullptr, &none) == SRUP_E_TILES_MISSING);
        CHECK(srup_job_import_layer(job, &s, px.data(), static_cast<size_t>(W) * 6, 8, nullptr) == SRUP_OK);
        CHECK(srup_job_tiles_done(job) == srup_job_tiles_done(local));
        CHECK(record_json_of(job) == record_json_of(local));

        std::vector<uint8_t> out(static_cast<size_t>(3) * W * H), high(out.size());
        for (size_t i = 0; i < px.size(); ++i) high[i] = static_cast<uint8_t>(px[i] >> 8);
        srup_blend_options o;
        srup_blend_options_init(&o);
        o.pixels = out.data(), o.stride = static_cast<size_t>(W) * 3;
        CHECK(srup_job_blend(job, &o, nullptr) == SRUP_OK);
        CHECK(out == high);
        CHECK(srup_job_import_layer(job, &s, px.data(), static_cast<size_t>(W) * 6, 8, nullptr) == SRUP_E_EXISTS);
        CHECK(srup_job_destroy(job) == SRUP_OK);

        // computed by another version of the engine: only software.engine differs
        job = make_grey_job(1100, 600, 0.25);
        s.engine_version = "99.8.7";
        CHECK(srup_job_import_layer(job, &s, px.data(), static_cast<size_t>(W) * 6, 8, nullptr) == SRUP_OK);
        std::string expected = record_json_of(local);
        const std::string ours = "\"engine\": \"" + std::string(srup_engine_version()) + "\"";
        const size_t at = expected.find(ours);
        CHECK(at != std::string::npos);
        if (at != std::string::npos) expected.replace(at, ours.size(), "\"engine\": \"99.8.7\"");
        CHECK(record_json_of(job) == expected);
        CHECK(srup_job_destroy(job) == SRUP_OK);
        CHECK(srup_job_destroy(local) == SRUP_OK);
    }
}

TEST(an_imported_layer_is_checked_before_the_job_changes) {
    srup_job* job = make_grey_job(100, 100, 0.25);
    srup_layer_source s;
    srup_layer_source_init(&s);
    const std::vector<uint16_t> px(static_cast<size_t>(3) * 200 * 200);
    CHECK(srup_job_import_layer(job, &s, px.data(), 1200, 0, nullptr) == SRUP_E_INVALID_ARGUMENT);  // names no model
    CHECK(srup_job_import_layer(job, nullptr, px.data(), 1200, 0, nullptr) == SRUP_E_INVALID_ARGUMENT);
    CHECK(srup_job_tiles_done(job) == 0 && !job->job->binding.bound);
    CHECK(srup_job_destroy(job) == SRUP_OK);
}

namespace {

// A source every job of make_grey_job takes.
struct AnySource : srup_layer_source {
    srup_file_info t, v;
    AnySource(const AnySource&) = delete;
    explicit AnySource(srup_variant variant) {
        srup_layer_source_init(this);
        srup_file_info_init(&t), srup_file_info_init(&v);
        transformer = &t, vae = &v;
        t.kind = SRUP_FILE_TRANSFORMER, v.kind = SRUP_FILE_VAE;
        const std::string print = "sha256:" + std::string(64, 'c');
        std::memcpy(t.fingerprint, print.c_str(), print.size() + 1);
        std::memcpy(v.fingerprint, print.c_str(), print.size() + 1);
        t.generation = SRUP_GEN_B, t.variant = variant, t.file_bytes = v.file_bytes = 5;
        v.vae_layout = SRUP_VAE_BFL;
        transformer_name = "t.safetensors", vae_name = "v.safetensors", attention = "flash2";
        timestep = 0.15f;  // creativity 4 at x2
    }
};

}  // namespace

// Both layers of a job with an imported layer are whole, whatever the mode asks for.
TEST(a_partial_blend_with_an_imported_layer_is_the_final_one) {
    for (const srup_tiling tiling : {SRUP_TILING_FITTED, SRUP_TILING_AREA})
        for (const srup_variant variant : {SRUP_VARIANT_4B, SRUP_VARIANT_FLASH}) {
            const int w = 1100, h = 700, W = 2 * w, H = 2 * h;
            std::vector<uint8_t> picture(static_cast<size_t>(w) * h * 3);
            for (size_t i = 0; i < picture.size(); ++i) picture[i] = static_cast<uint8_t>(i * 2654435761u >> 24);
            srup_image* img = nullptr;
            CHECK(srup_image_from_pixels(w, h, SRUP_FORMAT_RGB8, picture.data(), static_cast<size_t>(w) * 3, &img) == SRUP_OK);
            srup_job_settings s;
            srup_job_settings_init(&s);
            s.tiling = tiling;
            srup_job *job = nullptr, *empty = nullptr;
            CHECK(srup_job_create(img, &s, &job) == SRUP_OK && srup_job_create(img, &s, &empty) == SRUP_OK);
            srup_image_destroy(img);
            CHECK(job->job->grid().count() > 1);
            const AnySource source(variant);
            std::vector<uint16_t> px(static_cast<size_t>(3) * W * H);
            for (size_t i = 0; i < px.size(); ++i) px[i] = static_cast<uint16_t>(i * 40503u);
            CHECK(srup_job_import_layer(job, &source, px.data(), static_cast<size_t>(W) * 6, 8, nullptr) == SRUP_OK);

            for (const srup_rect r : {srup_rect{0, 0, W, H}, srup_rect{901, 333, 700, 901}}) {
                const size_t n = static_cast<size_t>(r.width) * r.height;
                const auto blend = [&](const srup_job* of, srup_layer layer, srup_blend_mode mode, uint8_t covered) {
                    std::vector<float> out(3 * n, -1.0f);
                    std::vector<uint8_t> coverage(n, 9);
                    srup_blend_options o;
                    srup_blend_options_init(&o);
                    o.region = r, o.layer = layer, o.mode = mode, o.format = SRUP_FORMAT_RGB_F32;
                    o.pixels = out.data(), o.stride = static_cast<size_t>(r.width) * 12;
                    o.coverage = coverage.data(), o.coverage_stride = static_cast<size_t>(r.width);
                    CHECK(srup_job_blend(of, &o, nullptr) == SRUP_OK);
                    CHECK(o.mode == mode);
                    CHECK(coverage == std::vector<uint8_t>(n, covered));
                    return out;
                };
                for (const srup_layer layer : {SRUP_LAYER_MODEL, SRUP_LAYER_BICUBIC})
                    CHECK(blend(job, layer, SRUP_BLEND_PARTIAL, 1) == blend(job, layer, SRUP_BLEND_FINAL, 1));
                // the bicubic layer is the one of a job without the import, which in partial mode has nothing yet
                CHECK(blend(job, SRUP_LAYER_BICUBIC, SRUP_BLEND_PARTIAL, 1) == blend(empty, SRUP_LAYER_BICUBIC, SRUP_BLEND_FINAL, 1));
                blend(empty, SRUP_LAYER_BICUBIC, SRUP_BLEND_PARTIAL, 0);
            }
            CHECK(srup_job_destroy(job) == SRUP_OK && srup_job_destroy(empty) == SRUP_OK);
        }
}

TEST(the_job_of_a_painted_photo_takes_no_imported_layer) {
    const AnySource source(SRUP_VARIANT_4B);
    const std::vector<uint16_t> px(static_cast<size_t>(3) * 200 * 200, 0x8000);
    const auto import = [&](srup_job* job) { return srup_job_import_layer(job, &source, px.data(), 1200, 0, nullptr); };
    const std::vector<float> ab(2 * 5 * 5, 20.0f);
    srup_color_hold hold;
    srup_color_hold_init(&hold);
    hold.ab = ab.data(), hold.width = hold.height = 5;

    srup_job* job = make_grey_job(100, 100, 0.10, SRUP_TILING_AREA, "painted-1");  // names an adapter
    CHECK(import(job) == SRUP_E_UNSUPPORTED_SETTING);
    CHECK(srup_job_tiles_done(job) == 0 && !job->job->binding.bound && !job->job->imported() && !job->job->running);
    CHECK(srup_job_destroy(job) == SRUP_OK);

    job = make_grey_job(100, 100, 0.10, SRUP_TILING_AREA);
    CHECK(srup_job_hold_colors(job, &hold) == SRUP_OK);
    CHECK(import(job) == SRUP_E_UNSUPPORTED_SETTING);
    CHECK(srup_job_tiles_done(job) == 0 && !job->job->binding.bound && !job->job->imported() && job->job->holds_colors());
    CHECK(srup_job_hold_colors(job, nullptr) == SRUP_OK);  // no longer
    CHECK(import(job) == SRUP_OK && job->job->imported());
    CHECK(srup_job_hold_colors(job, &hold) == SRUP_E_UNSUPPORTED_SETTING);
    CHECK(!job->job->holds_colors() && !job->job->running);
    CHECK(srup_job_hold_colors(job, nullptr) == SRUP_OK);
    std::vector<uint8_t> out(3 * 200 * 200);
    srup_blend_options o;
    srup_blend_options_init(&o);
    o.pixels = out.data(), o.stride = 600;
    CHECK(srup_job_blend(job, &o, nullptr) == SRUP_OK);
    CHECK(out == std::vector<uint8_t>(out.size(), 0x80));
    CHECK(srup_job_destroy(job) == SRUP_OK);
}

// ---- an imported layer has no single tiles: what works on those refuses it ----------------------------------------

namespace {

// The call was refused with this status, for this reason and not for another one with the same status.
bool refused(srup_status got, srup_status status, const char* reason) {
    const std::string message = srup_last_error_message();
    if (got == status && message.find(reason) != std::string::npos) return true;
    std::printf("  %s: %s\n", srup_status_name(got), message.c_str());
    return false;
}

template <typename Fn>
bool throws(srup_status status, const char* reason, Fn&& fn) {
    return refused(srup::api_guard([&] {
        fn();
        return SRUP_OK;
    }), status, reason);
}

// Two tiles by area, x2.
constexpr int kPairW = 1100, kPairH = 600;
srup_job* make_pair_job() {
    srup_job* job = make_grey_job(kPairW, kPairH, 0.10, SRUP_TILING_AREA);
    CHECK(job->job->grid().count() > 1);
    return job;
}

srup_status import_grey(srup_job* job, srup_variant variant = SRUP_VARIANT_4B) {
    const AnySource source(variant);
    const std::vector<uint16_t> px(static_cast<size_t>(3) * 2 * kPairW * 2 * kPairH, 0x8000);
    return srup_job_import_layer(job, &source, px.data(), static_cast<size_t>(kPairW) * 12, 0, nullptr);
}

// The imported layer is there and unchanged.
bool still_imported(const srup_job* job) {
    std::vector<uint8_t> out(static_cast<size_t>(3) * 2 * kPairW * 2 * kPairH);
    srup_blend_options o;
    srup_blend_options_init(&o);
    o.pixels = out.data(), o.stride = static_cast<size_t>(kPairW) * 6;
    return job->job->imported() && !job->job->running && !job->job->users && srup_job_blend(job, &o, nullptr) == SRUP_OK &&
           out == std::vector<uint8_t>(out.size(), 0x80);
}

}  // namespace

TEST(an_imported_layer_gives_no_tiles) {
    srup_job* job = make_pair_job();
    CHECK(import_grey(job) == SRUP_OK);
    CHECK(srup_job_tile_done(job, 0) == 1 && !job->job->tile(0));
    const char* const why = "imported whole";
    srup_tile* tile = nullptr;
    CHECK(refused(srup_job_share_tile(job, 0, &tile), SRUP_E_TILES_MISSING, why) && !tile);
    std::vector<uint8_t> px(3 * job->job->grid().pixels(0));
    CHECK(refused(srup_job_tile_pixels(job, 0, SRUP_FORMAT_RGB8, px.data(), static_cast<size_t>(3) * job->job->grid().output_rect(0).w),
                  SRUP_E_TILES_MISSING, why));
    CHECK(throws(SRUP_E_TILES_MISSING, why, [&] { job->job->pixels(0); }));
    CHECK(throws(SRUP_E_TILES_MISSING, why, [&] { job->job->tile_key(0); }));
    CHECK(still_imported(job));
    CHECK(srup_job_destroy(job) == SRUP_OK);
}

TEST(an_imported_layer_takes_no_tiles) {
    const AnySource source(SRUP_VARIANT_4B);
    srup_job *from = make_pair_job(), *job = make_pair_job(), *open = make_pair_job();
    finish_job(from, source, "t.safetensors", "v.safetensors");
    srup_tile* tile = nullptr;
    CHECK(srup_job_share_tile(from, 1, &tile) == SRUP_OK && tile);
    CHECK(import_grey(job) == SRUP_OK);
    CHECK(refused(srup_job_take_tile(job, 1, tile), SRUP_E_EXISTS, "an imported layer, which takes no tiles"));
    CHECK(still_imported(job) && !job->job->tile(1));
    // the tile is a good one: the same job without the import takes it, and then no import
    CHECK(srup_job_take_tile(open, 1, tile) == SRUP_OK && open->job->tile(1) == from->job->tile(1));
    CHECK(refused(import_grey(open), SRUP_E_EXISTS, "computed tiles or an imported layer"));
    CHECK(srup_tile_destroy(tile) == SRUP_OK);
    for (srup_job* j : {from, job, open}) CHECK(srup_job_destroy(j) == SRUP_OK);
}

TEST(hints_and_an_imported_layer_do_not_go_together) {
    const std::vector<uint16_t> weight(20 * 20, 65535);
    const srup_hint_part part{{40, 40, 20, 20}, weight.data()};
    srup_hint_hold hold;
    srup_hint_hold_init(&hold);
    hold.width = kPairW, hold.height = kPairH, hold.count = 1, hold.parts = &part;

    srup_job* job = make_pair_job();
    CHECK(srup_job_hold_hints(job, &hold) == SRUP_OK && job->job->holds_hints());
    CHECK(refused(import_grey(job), SRUP_E_UNSUPPORTED_SETTING, "holds hints"));
    CHECK(srup_job_tiles_done(job) == 0 && !job->job->binding.bound && !job->job->imported() && !job->job->running);
    CHECK(srup_job_hold_hints(job, nullptr) == SRUP_OK && !job->job->holds_hints());  // no longer
    CHECK(import_grey(job) == SRUP_OK);
    CHECK(refused(srup_job_hold_hints(job, &hold), SRUP_E_UNSUPPORTED_SETTING, "hints of an imported layer"));
    CHECK(!job->job->holds_hints() && srup_job_hold_hints(job, nullptr) == SRUP_OK);
    CHECK(still_imported(job));
    CHECK(srup_job_destroy(job) == SRUP_OK);
}

TEST(a_job_of_a_picture_drawn_once_more_takes_no_imported_layer) {
    const int W = 700, H = 500;
    const std::vector<uint8_t> grey(static_cast<size_t>(3) * W * H, 128);
    srup_image* img = nullptr;
    CHECK(srup_image_from_pixels(W, H, SRUP_FORMAT_RGB8, grey.data(), static_cast<size_t>(W) * 3, &img) == SRUP_OK);
    srup_job_settings s;
    srup_job_settings_init(&s);
    s.scale = 1, s.timestep = 0.28f;
    srup_job* job = nullptr;
    CHECK(srup_job_create_finer(img, &s, W, H, 2, &job) == SRUP_OK);
    srup_image_destroy(img);  // the job keeps the pixels
    AnySource source(SRUP_VARIANT_4B);
    source.timestep = s.timestep;
    const std::vector<uint16_t> px(static_cast<size_t>(3) * W * H, 0x8000);
    CHECK(refused(srup_job_import_layer(job, &source, px.data(), static_cast<size_t>(W) * 6, 0, nullptr), SRUP_E_UNSUPPORTED_SETTING, "srup_job_create_finer"));
    CHECK(srup_job_tiles_done(job) == 0 && !job->job->binding.bound && !job->job->imported() && !job->job->running);
    CHECK(srup_job_destroy(job) == SRUP_OK);
}

TEST(a_job_with_an_imported_layer_is_not_kept_outside_a_mask) {
    const std::vector<float> nothing(4 * 4, 0.0f), all(4 * 4, 1.0f);
    srup_job *before = make_pair_job(), *job = make_pair_job();
    CHECK(import_grey(before) == SRUP_OK);
    CHECK(refused(srup_job_keep_outside(job, before, nothing.data(), 4, 4), SRUP_E_UNSUPPORTED_SETTING, "the job before has an imported layer"));
    CHECK(!job->job->outside() && still_imported(before));
    // nor does it keep another one itself
    CHECK(refused(srup_job_keep_outside(before, job, nothing.data(), 4, 4), SRUP_E_INVALID_ARGUMENT, "the job has tiles"));
    CHECK(srup_job_destroy(before) == SRUP_OK);

    before = make_pair_job();
    CHECK(srup_job_keep_outside(job, before, nothing.data(), 4, 4) == SRUP_OK);
    CHECK(refused(import_grey(job), SRUP_E_UNSUPPORTED_SETTING, "keeps the tiles of another job"));
    CHECK(srup_job_tiles_done(job) == 0 && !job->job->binding.bound && !job->job->imported() && !job->job->running);
    job->job->check_before();  // nothing to say yet
    for (srup_job* j : {job, before}) CHECK(srup_job_destroy(j) == SRUP_OK);

    // The job before may still get a layer after that: it has no tile, and does not know who keeps it. Then nothing reads its tiles.
    const AnySource source(SRUP_VARIANT_4B);
    srup_job* from = make_pair_job();
    finish_job(from, source, "t.safetensors", "v.safetensors");
    srup_tile* tile = nullptr;
    CHECK(srup_job_share_tile(from, 0, &tile) == SRUP_OK);
    for (const std::vector<float>& mask : {nothing, all}) {
        job = make_pair_job(), before = make_pair_job();
        CHECK(srup_job_keep_outside(job, before, mask.data(), 4, 4) == SRUP_OK && job->job->touched(0) == (mask == all));
        CHECK(import_grey(before) == SRUP_OK);
        CHECK(throws(SRUP_E_UNSUPPORTED_SETTING, "the job before the change has an imported layer", [&] { job->job->check_before(); }));  // a run
        std::vector<uint16_t> px(3 * job->job->grid().pixels(0));
        CHECK(throws(SRUP_E_TILES_MISSING, "imported whole", [&] { job->job->mix(0, px.data(), true); }));
        CHECK(refused(srup_job_take_tile(job, 0, tile), SRUP_E_TILES_MISSING, "imported whole"));
        CHECK(srup_job_tiles_done(job) == 0 && !job->job->binding.bound && still_imported(before));
        for (srup_job* j : {job, before}) CHECK(srup_job_destroy(j) == SRUP_OK);
    }
    CHECK(srup_tile_destroy(tile) == SRUP_OK && srup_job_destroy(from) == SRUP_OK);
}

TEST(a_stroke_does_not_go_on_from_an_imported_layer) {
    std::vector<float> corner(32 * 32, 0.0f);
    corner[0] = 1.0f;
    const AnySource source(SRUP_VARIANT_4B);
    for (const bool imported : {false, true}) {
        srup_job *before = make_pair_job(), *earlier = make_pair_job(), *job = make_pair_job();
        if (!imported) finish_job(before, source, "t.safetensors", "v.safetensors");
        for (srup_job* j : {earlier, job}) CHECK(srup_job_keep_outside(j, before, corner.data(), 32, 32) == SRUP_OK && j->job->touched(0));
        if (imported) CHECK(import_grey(before) == SRUP_OK);
        finish_job(earlier, source, "t.safetensors", "v.safetensors");
        double share = 0;
        CHECK(srup_job_tile_share(job, 0, &share) == SRUP_OK && (imported ? share == 1.0 : share < 1.0));
        int32_t tiles = -1;
        CHECK(srup_job_go_on(job, earlier, &tiles) == SRUP_OK && (tiles > 0) == !imported);
        if (imported) CHECK(!job->job->binding.bound && srup_job_tiles_done(job) == 0 && still_imported(before));
        for (srup_job* j : {job, earlier, before}) CHECK(srup_job_destroy(j) == SRUP_OK);
    }
}

// The even brightness is given to tiles when they are joined: an imported layer is as it came, and its record says so.
TEST(an_imported_layer_has_no_even_tones) {
    const AnySource source(SRUP_VARIANT_4B);
    srup_job *local = make_pair_job(), *job = make_pair_job();
    CHECK(local->job->settings().own_tones == 0);
    finish_job(local, source, "t.safetensors", "v.safetensors");
    CHECK(record_json_of(local).find("\"even_tones\"") != std::string::npos);
    CHECK(import_grey(job) == SRUP_OK && still_imported(job));
    CHECK(record_json_of(job).find("\"even_tones\"") == std::string::npos);
    for (srup_job* j : {local, job}) CHECK(srup_job_destroy(j) == SRUP_OK);
}

// Which settings of a job a layer from an earlier worker goes with: its timestep is that of the usual creativity scale.
TEST(an_imported_layer_goes_with_the_usual_creativity_scale) {
    const std::vector<uint8_t> grey(static_cast<size_t>(3) * kPairW * kPairH, 128);
    srup_image* img = nullptr;
    CHECK(srup_image_from_pixels(kPairW, kPairH, SRUP_FORMAT_RGB8, grey.data(), static_cast<size_t>(3) * kPairW, &img) == SRUP_OK);
    for (const int gentle : {0, 1})
        for (const int own_tones : {0, 1}) {
            srup_job_settings s;
            srup_job_settings_init(&s);
            s.gentle = gentle, s.own_tones = own_tones;
            srup_job* job = nullptr;
            CHECK(srup_job_create(img, &s, &job) == SRUP_OK);
            if (gentle) CHECK(refused(import_grey(job), SRUP_E_MISMATCH, "timestep"));
            else CHECK(import_grey(job) == SRUP_OK && still_imported(job));
            CHECK(srup_job_destroy(job) == SRUP_OK);
        }
    srup_image_destroy(img);
}
