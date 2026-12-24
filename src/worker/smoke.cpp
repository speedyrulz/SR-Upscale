// Smoke test of the Linux engine build.
//   srup_smoke                       CPU checks; needs no GPU
//   srup_smoke <transformer> <vae> [<folder>]   upscales a generated 1024 x 1024 picture at x4 on the first GPU, twice;
//                                    writes in.ppm and out.ppm into the folder
// Exits with 1 if anything fails.
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "common.h"  // utf8_from_wide, wide_from_utf8
#include "hash.h"
#include "srup.h"

namespace {

int failures = 0;

void check(bool ok, const char* what, const std::string& detail = {}) {
    std::printf("%s  %s%s%s\n", ok ? "ok  " : "FAIL", what, detail.empty() ? "" : ": ", detail.c_str());
    if (!ok) ++failures;
}

bool call(srup_status s, const char* what) {
    check(s == SRUP_OK, what,
          s == SRUP_OK ? std::string() : std::string(srup_status_name(s)) + " " + srup_last_error_message());
    return s == SRUP_OK;
}

std::string sha256(const void* data, size_t bytes) {
    srup::Sha256 h;
    h.update(data, bytes);
    return h.hex();
}

std::vector<uint8_t> picture(int w, int h) {
    std::vector<uint8_t> p(static_cast<size_t>(3) * w * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            uint8_t* q = &p[3 * (static_cast<size_t>(y) * w + x)];
            q[0] = static_cast<uint8_t>(x), q[1] = static_cast<uint8_t>(y),
            q[2] = static_cast<uint8_t>(((x / 16) + (y / 16)) % 2 ? 220 : 40);
        }
    return p;
}

void write_safetensors(const std::filesystem::path& path, const std::string& header, size_t data_bytes) {
    std::ofstream f(path, std::ios::binary);
    const uint64_t n = header.size();
    f.write(reinterpret_cast<const char*>(&n), 8);
    f.write(header.data(), static_cast<std::streamsize>(header.size()));
    f.write(std::string(data_bytes, '\0').data(), static_cast<std::streamsize>(data_bytes));
}

void identify(const std::filesystem::path& p, const char* what) {
    srup_file_info info;
    srup_file_info_init(&info);
    const srup_status s = srup_identify_file(p.wstring().c_str(), &info);
    check(s == SRUP_OK && info.kind == SRUP_FILE_UNKNOWN && info.reason[0], what,
          s == SRUP_OK ? std::string(info.reason) : std::string(srup_last_error_message()));
}

void cpu_checks() {
    std::printf("engine %s, API %u\n", srup_engine_version(), srup_api_version());
    check(srup_api_version() == SRUP_API_VERSION, "API version");

    int32_t devices = -1;
    const srup_status ds = srup_device_count(&devices);
    if (ds == SRUP_OK && devices > 0)
        check(true, "device count", std::to_string(devices));
    else
        check(true, "no GPU", std::string(srup_status_name(ds)) + ", " + std::to_string(devices) + " devices, " +
                                  (ds == SRUP_OK ? "" : srup_last_error_message()));

    // UTF-8 <-> 32-bit wchar_t: 1, 2, 3 and 4 byte characters
    const std::string utf8 = "a \xc3\xa9 \xe2\x82\xac \xf0\x9f\x98\x80";
    const std::wstring wide = L"a \u00e9 \u20ac \U0001F600";
    check(srup::wide_from_utf8(utf8) == wide && srup::utf8_from_wide(wide) == utf8, "UTF-8 round trip");
    check(srup::wide_from_utf8("\xff") == L"\ufffd", "invalid UTF-8 replaced");

    check(sha256("abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "SHA-256 of \"abc\"");
    check(sha256("", 0) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "SHA-256 of nothing");

    srup_grid grid{};
    grid.size = sizeof grid;
    if (call(srup_grid_compute(1920, 1080, 2, 0.25, &grid), "grid 1920 x 1080 x2"))
        std::printf("      %d x %d tiles of %d x %d, result %d x %d\n", grid.cols, grid.rows, grid.tile_width,
                    grid.tile_height, grid.output_width, grid.output_height);

    const int w = 512, h = 512;
    const std::vector<uint8_t> px = picture(w, h);
    srup_image* img = nullptr;
    if (!call(srup_image_from_pixels(w, h, SRUP_FORMAT_RGB8, px.data(), 3 * w, &img), "image from pixels")) return;
    check(srup_image_width(img) == w && srup_image_height(img) == h, "image size");
    srup_job_settings set;
    srup_job_settings_init(&set);
    srup_job* job = nullptr;
    if (call(srup_job_create(img, &set, &job), "job create")) {
        srup_grid g{};
        g.size = sizeof g;
        if (call(srup_job_get_grid(job, &g), "job grid"))
            check(g.output_width == 2 * w && g.tile_count > 0 && srup_job_tiles_done(job) == 0, "job is empty",
                  std::to_string(g.tile_count) + " tiles");
        std::vector<uint8_t> out(static_cast<size_t>(3) * 4 * w * h);
        srup_blend_options b;
        srup_blend_options_init(&b);
        b.format = SRUP_FORMAT_RGB8;
        b.pixels = out.data();
        b.stride = static_cast<size_t>(3) * 2 * w;
        check(srup_job_blend(job, &b, nullptr) == SRUP_E_TILES_MISSING, "blend without tiles is refused");
        call(srup_job_destroy(job), "job destroy");
    }
    srup_image_destroy(img);

    srup_image* none = nullptr;
    const srup_status ls = srup_image_load(L"x.png", &none);
    check(ls == SRUP_E_UNSUPPORTED_SETTING && !none, "image files are refused", srup_last_error_message());

    // safetensors through the mapping, at a path outside ASCII
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / L"srup-smoke-\u00e9\U0001F600";
    std::filesystem::create_directories(dir);
    write_safetensors(dir / "tiny.safetensors", "{\"x\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]}}", 16);
    identify(dir / "tiny.safetensors", "tiny safetensors is not a model");
    write_safetensors(dir / "bad.safetensors", "{\"x\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,99]}}", 16);
    identify(dir / "bad.safetensors", "bad safetensors is refused");
    std::ofstream(dir / "short.safetensors") << "short";
    identify(dir / "short.safetensors", "short file is refused");
    std::filesystem::remove_all(dir);
}

void write_ppm(const std::filesystem::path& path, const std::vector<uint8_t>& rgb, int w, int h) {
    std::ofstream f(path, std::ios::binary);
    f << "P6\n" << w << " " << h << "\n255\n";
    f.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    check(f.good(), "picture written", path.string());
}

// Twice: the second pass is timed with everything warm, and must give the same bytes.
void upscale(const char* transformer, const char* vae, const char* out_dir) {
    const std::wstring t = std::filesystem::path(transformer).wstring(), v = std::filesystem::path(vae).wstring();
    const int w = 1024, h = 1024, scale = 4;
    const std::vector<uint8_t> px = picture(w, h);
    srup_image* img = nullptr;
    srup_job* job = nullptr;
    srup_engine* engine = nullptr;
    std::vector<uint8_t> out(static_cast<size_t>(3) * scale * scale * w * h);

    srup_job_settings set;
    srup_job_settings_init(&set);
    set.scale = scale;
    srup_engine_options o;
    srup_engine_options_init(&o);
    o.transformer_path = t.c_str();
    o.vae_path = v.c_str();

    srup::Stopwatch total;
    if (call(srup_image_from_pixels(w, h, SRUP_FORMAT_RGB8, px.data(), 3 * w, &img), "image from pixels") &&
        call(srup_job_create(img, &set, &job), "job create") &&
        call(srup_engine_load(&o, nullptr, &engine), "engine load")) {
        std::printf("      load %.2f s\n", total.seconds());
        std::string first;
        for (int pass = 0; pass < 2; ++pass) {
            if (pass) {
                call(srup_job_destroy(job), "job destroy");
                job = nullptr;
                if (!call(srup_job_create(img, &set, &job), "job create again")) break;
            }
            srup::Stopwatch run;
            if (!call(srup_engine_run(engine, job, nullptr, nullptr), "run")) break;
            const int tiles = srup_job_tiles_done(job);
            std::printf("      run %.2f s, %d tiles, %.3f s per tile\n", run.seconds(), tiles, run.seconds() / tiles);
            srup_blend_options b;
            srup_blend_options_init(&b);
            b.format = SRUP_FORMAT_RGB8;
            b.pixels = out.data();
            b.stride = static_cast<size_t>(3) * scale * w;
            srup::Stopwatch blend;
            if (!call(srup_job_blend(job, &b, nullptr), "blend")) break;
            std::printf("      blend %.2f s\n", blend.seconds());
            const std::string sum = sha256(out.data(), out.size());
            std::printf("      output %d x %d RGB8, SHA-256 %s\n", scale * w, scale * h, sum.c_str());
            if (pass) check(sum == first, "both passes give the same bytes");
            first = sum;
        }
        srup_engine_memory mem{};
        mem.size = sizeof mem;
        if (call(srup_engine_get_memory(engine, &mem), "memory"))
            std::printf("      engine peak %.2f GiB\n", static_cast<double>(mem.peak) / (1 << 30));
        if (out_dir) {
            write_ppm(std::filesystem::path(out_dir) / "in.ppm", px, w, h);
            write_ppm(std::filesystem::path(out_dir) / "out.ppm", out, scale * w, scale * h);
        }
    }
    if (engine) call(srup_engine_destroy(engine), "engine destroy");
    if (job) call(srup_job_destroy(job), "job destroy");
    srup_image_destroy(img);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1) {
            cpu_checks();
        } else if (argc == 3 || argc == 4) {
            upscale(argv[1], argv[2], argc == 4 ? argv[3] : nullptr);
        } else {
            std::fprintf(stderr, "usage: %s [<transformer.safetensors> <vae.safetensors> [<folder>]]\n", argv[0]);
            return 2;
        }
    } catch (const std::exception& e) {
        check(false, "exception", e.what());
    }
    std::printf("%s\n", failures ? "FAILED" : "PASSED");
    return failures ? 1 : 0;
}
