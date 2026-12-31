// The engine's picture files and the command-line program's folders on Linux: src/engine/image_io_linux.cpp, image_write_linux.cpp,
// src/cli/os_linux.cpp. Pictures are made here with the same libraries, through their own simple interfaces.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#include <png.h>
#include <tiffio.h>
#include <webp/encode.h>

#include <jpeglib.h>

#include "../../src/app/ResultNames.h"
#include "../../src/cli/os.h"
#include "common.h"
#include "hash.h"
#include "srup.h"
#include "test.h"
#include "test_os.h"

namespace fs = std::filesystem;

namespace {

// Emptied at the start, gone at the end.
struct Folder {
    fs::path path;
    explicit Folder(const char* name) : path(fs::temp_directory_path() / ("srup_unit_" + std::string(name) + "_" + std::to_string(srup_test::process_id()))) {
        fs::remove_all(path);
        fs::create_directories(path);
    }
    ~Folder() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

constexpr int kW = 61, kH = 43;

std::vector<uint8_t> photo() {
    std::vector<uint8_t> px(static_cast<size_t>(kW) * kH * 3);
    for (int y = 0; y < kH; ++y)
        for (int x = 0; x < kW; ++x) {
            uint8_t* p = &px[(static_cast<size_t>(y) * kW + x) * 3];
            p[0] = static_cast<uint8_t>(4 * x), p[1] = static_cast<uint8_t>(5 * y), p[2] = static_cast<uint8_t>(x * y);
        }
    return px;
}

void write_bytes(const fs::path& p, const void* data, size_t n) {
    std::ofstream f(p, std::ios::binary);
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
}
void write_png(const fs::path& p, uint32_t format, const void* px) {
    png_image img{};
    img.version = PNG_IMAGE_VERSION, img.width = kW, img.height = kH, img.format = format;
    if (!png_image_write_to_file(&img, p.c_str(), 0, px, 0, nullptr)) throw std::runtime_error(img.message);
}
struct Tiff {
    int samples = 3, bits = 8;
    uint16_t light = PHOTOMETRIC_RGB, compression = COMPRESSION_NONE, orientation = 1, planes = PLANARCONFIG_CONTIG;
    bool tiled = false;
};
// `value`: of a sample, by its place
void write_tiff(const fs::path& p, const Tiff& t, const std::function<uint32_t(int, int, int)>& value) {
    const std::unique_ptr<TIFF, void (*)(TIFF*)> f(TIFFOpen(p.c_str(), "w"), TIFFClose);
    if (!f) throw std::runtime_error("TIFFOpen");
    TIFFSetField(f.get(), TIFFTAG_IMAGEWIDTH, kW), TIFFSetField(f.get(), TIFFTAG_IMAGELENGTH, kH);
    TIFFSetField(f.get(), TIFFTAG_SAMPLESPERPIXEL, t.samples), TIFFSetField(f.get(), TIFFTAG_BITSPERSAMPLE, t.bits);
    TIFFSetField(f.get(), TIFFTAG_PHOTOMETRIC, t.light), TIFFSetField(f.get(), TIFFTAG_COMPRESSION, t.compression);
    TIFFSetField(f.get(), TIFFTAG_PLANARCONFIG, t.planes), TIFFSetField(f.get(), TIFFTAG_ORIENTATION, t.orientation);
    const int bw = t.tiled ? 32 : kW, bh = t.tiled ? 16 : 1, inner = t.planes == PLANARCONFIG_CONTIG ? t.samples : 1, bytes = t.bits / 8;
    if (t.tiled) TIFFSetField(f.get(), TIFFTAG_TILEWIDTH, bw), TIFFSetField(f.get(), TIFFTAG_TILELENGTH, bh);
    else TIFFSetField(f.get(), TIFFTAG_ROWSPERSTRIP, 8);
    std::vector<uint8_t> block(static_cast<size_t>(bw) * bh * inner * bytes);
    for (int plane = 0; plane < t.samples / inner; ++plane)
        for (int y0 = 0; y0 < kH; y0 += bh)
            for (int x0 = 0; x0 < kW; x0 += bw) {
                for (int y = 0; y < bh; ++y)
                    for (int x = 0; x < bw; ++x)
                        for (int c = 0; c < inner; ++c) {
                            const uint32_t v = value(std::min(x0 + x, kW - 1), std::min(y0 + y, kH - 1), plane + c);
                            const size_t at = ((static_cast<size_t>(y) * bw + x) * inner + c) * bytes;
                            if (bytes == 1) block[at] = static_cast<uint8_t>(v);
                            else block[at] = static_cast<uint8_t>(v), block[at + 1] = static_cast<uint8_t>(v >> 8);
                        }
                const auto ok = t.tiled ? TIFFWriteTile(f.get(), block.data(), x0, y0, 0, static_cast<uint16_t>(plane))
                                        : TIFFWriteScanline(f.get(), block.data(), y0, static_cast<uint16_t>(plane));
                if (ok < 0) throw std::runtime_error("TIFFWrite");
            }
}

using Picture = std::unique_ptr<srup_image, void (*)(srup_image*)>;
Picture load(const fs::path& p) {
    srup_image* img = nullptr;
    if (srup_image_load(p.wstring().c_str(), &img) != SRUP_OK) std::printf("  %s\n", srup_last_error_message());
    return {img, srup_image_destroy};
}
bool is(const Picture& img, int w, int h, const std::vector<uint8_t>& px) {
    return img && srup_image_width(img.get()) == w && srup_image_height(img.get()) == h && std::memcmp(srup_image_rgb8(img.get()), px.data(), px.size()) == 0;
}
bool refused(const fs::path& p, const char* text) {
    srup_image* img = nullptr;
    const srup_status s = srup_image_load(p.wstring().c_str(), &img);
    srup_image_destroy(img);
    const std::string why = srup_last_error_message();
    if (s != SRUP_E_IMAGE_DECODE || why.find(text) == std::string::npos) std::printf("  %s: %s\n", srup_status_name(s), why.c_str());
    return s == SRUP_E_IMAGE_DECODE && why.find(text) != std::string::npos;
}

}  // namespace

TEST(linux_png_of_every_kind_is_read) {
    const Folder dir("png");
    const std::vector<uint8_t> px = photo();
    write_png(dir.path / "rgb.png", PNG_FORMAT_RGB, px.data());
    CHECK(is(load(dir.path / "rgb.png"), kW, kH, px));

    std::vector<uint8_t> four(static_cast<size_t>(kW) * kH * 4), gray(static_cast<size_t>(kW) * kH), three(px.size());
    for (size_t i = 0; i < gray.size(); ++i) {
        std::memcpy(&four[4 * i], &px[3 * i], 3), four[4 * i + 3] = static_cast<uint8_t>(i);  // transparency is left out, not mixed in
        gray[i] = px[3 * i], three[3 * i] = three[3 * i + 1] = three[3 * i + 2] = gray[i];
    }
    write_png(dir.path / "rgba.png", PNG_FORMAT_RGBA, four.data());
    CHECK(is(load(dir.path / "rgba.png"), kW, kH, px));
    write_png(dir.path / "gray.png", PNG_FORMAT_GRAY, gray.data());
    CHECK(is(load(dir.path / "gray.png"), kW, kH, three));
}

TEST(linux_tiff_of_every_layout_is_read) {
    const Folder dir("tiff");
    const std::vector<uint8_t> px = photo();
    const auto of_photo = [&](int x, int y, int c) -> uint32_t { return c < 3 ? px[(static_cast<size_t>(y) * kW + x) * 3 + c] : 77; };
    const auto deep = [&](int x, int y, int c) -> uint32_t { return of_photo(x, y, c) * 257 + (c < 3 && of_photo(x, y, c) < 255 ? 100 : 0); };
    int n = 0;
    for (const uint16_t compression : {uint16_t{COMPRESSION_NONE}, uint16_t{COMPRESSION_LZW}, uint16_t{COMPRESSION_ADOBE_DEFLATE}})
        for (const uint16_t planes : {uint16_t{PLANARCONFIG_CONTIG}, uint16_t{PLANARCONFIG_SEPARATE}})
            for (const bool tiled : {false, true})
                for (const int samples : {3, 4})
                    for (const int bits : {8, 16}) {
                        const fs::path p = dir.path / (std::to_string(n++) + ".tif");
                        write_tiff(p, {samples, bits, PHOTOMETRIC_RGB, compression, 1, planes, tiled}, bits == 8 ? std::function<uint32_t(int, int, int)>(of_photo) : deep);
                        const Picture img = load(p);
                        CHECK(is(img, kW, kH, px));  // 16 bits: v * 257 + 100 rounds to v
                        const uint16_t* all = nullptr;
                        CHECK(srup_image_rgb16(img.get(), &all) == SRUP_OK);
                        CHECK((all != nullptr) == (bits == 16));
                        if (all) CHECK(all[3 * kW * 7 + 3 * 11 + 1] == deep(11, 7, 1));
                    }
}

TEST(linux_tiff_kinds_of_color_and_its_orientation) {
    const Folder dir("tiffs");
    std::vector<uint8_t> three(static_cast<size_t>(kW) * kH * 3), turned(three.size());
    for (int y = 0; y < kH; ++y)
        for (int x = 0; x < kW; ++x)
            for (int c = 0; c < 3; ++c) {
                three[(static_cast<size_t>(y) * kW + x) * 3 + c] = static_cast<uint8_t>(x + y);
                turned[(static_cast<size_t>(x) * kH + (kH - 1 - y)) * 3 + c] = static_cast<uint8_t>(x + y);  // 6: a quarter turn to the right
            }
    write_tiff(dir.path / "black.tif", {1, 8, PHOTOMETRIC_MINISBLACK}, [](int x, int y, int) { return static_cast<uint32_t>(x + y); });
    CHECK(is(load(dir.path / "black.tif"), kW, kH, three));
    write_tiff(dir.path / "white.tif", {1, 8, PHOTOMETRIC_MINISWHITE}, [](int x, int y, int) { return static_cast<uint32_t>(255 - x - y); });
    CHECK(is(load(dir.path / "white.tif"), kW, kH, three));
    write_tiff(dir.path / "turned.tif", {1, 8, PHOTOMETRIC_MINISBLACK, COMPRESSION_NONE, 6}, [](int x, int y, int) { return static_cast<uint32_t>(x + y); });
    CHECK(is(load(dir.path / "turned.tif"), kH, kW, turned));
}

TEST(linux_results_of_every_type_are_read_again) {
    const Folder dir("results");
    const std::vector<uint8_t> px = photo();
    std::vector<uint8_t> four(static_cast<size_t>(kW) * kH * 4);
    for (size_t i = 0; i < static_cast<size_t>(kW) * kH; ++i) four[4 * i] = px[3 * i + 2], four[4 * i + 1] = px[3 * i + 1], four[4 * i + 2] = px[3 * i], four[4 * i + 3] = 9;
    for (const bool bgra : {false, true})
        for (const auto& [type, name] : {std::pair{SRUP_FILE_TYPE_PNG, "a.png"}, {SRUP_FILE_TYPE_WEBP, "a.webp"}, {SRUP_FILE_TYPE_JPEG, "a.jpg"}}) {
            const std::wstring path = (dir.path / name).wstring();
            srup_image_write_options o;
            srup_image_write_options_init(&o);
            o.path = path.c_str();
            o.pixels = bgra ? four.data() : px.data();
            o.format = bgra ? SRUP_FORMAT_BGRA8 : SRUP_FORMAT_RGB8;
            o.stride = static_cast<size_t>(kW) * (bgra ? 4 : 3);
            o.width = kW, o.height = kH;
            o.file_type = type;
            o.jpeg_quality = 100;
            CHECK(srup_image_write(&o) == (bgra ? SRUP_E_EXISTS : SRUP_OK));  // never over a file without being told to
            o.flags = SRUP_WRITE_OVERWRITE;
            CHECK(srup_image_write(&o) == SRUP_OK);
            const Picture img = load(dir.path / name);
            if (type != SRUP_FILE_TYPE_JPEG) {
                CHECK(is(img, kW, kH, px));
            } else if (img) {
                int most = 0;
                for (size_t i = 0; i < px.size(); ++i) most = std::max(most, std::abs(px[i] - srup_image_rgb8(img.get())[i]));
                std::printf("  JPEG of quality 100: up to %d levels off\n", most);
                CHECK(most <= 6);
            }
        }
    size_t files = 0;
    for ([[maybe_unused]] const auto& e : fs::directory_iterator(dir.path)) ++files;
    CHECK(files == 3);  // no temporary one is left
}

TEST(linux_damaged_pictures_are_refused_with_their_names) {
    const Folder dir("damaged");
    write_png(dir.path / "a.png", PNG_FORMAT_RGB, photo().data());
    std::vector<char> bytes(fs::file_size(dir.path / "a.png"));
    std::ifstream(dir.path / "a.png", std::ios::binary).read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    write_bytes(dir.path / "half.png", bytes.data(), bytes.size() / 2);
    CHECK(refused(dir.path / "half.png", "half.png: not a readable PNG file"));
    for (const char* begin : {"II*", "\xFF\xD8\xFF\xE0", "RIFF\x20\0\0\0WEBPVP8 ", "\x89PNG\r\n\x1a\n"}) {
        std::vector<char> b(64, 0);
        std::memcpy(b.data(), begin, begin[0] == 'R' ? 16 : std::strlen(begin));
        write_bytes(dir.path / "b.bin", b.data(), b.size());
        CHECK(refused(dir.path / "b.bin", "b.bin: not a readable "));
    }
    write_bytes(dir.path / "c.gif", "GIF89a", 6);
    CHECK(refused(dir.path / "c.gif", "c.gif: not a PNG, JPEG, WebP or TIFF file"));
}

TEST(linux_folders_are_listed_in_natural_order) {
    const Folder dir("list");
    for (const char* n : {"b10.jpg", "B9.jpg", "a.png", "b010.jpg", "\xC3\x84" "b.jpg", "bad\xFF.jpg"}) write_bytes(dir.path / n, "x", 1);
    fs::create_directories(dir.path / "Folder 2");
    fs::create_directories(dir.path / "folder 10");
    fs::create_directory_symlink(dir.path / "Folder 2", dir.path / "link");
    fs::create_symlink(dir.path / "a.png", dir.path / "z.png");
    fs::create_symlink(dir.path / "nothing", dir.path / "broken.png");
    std::vector<std::wstring> files, dirs;
    CHECK(srup_cli::list_folder(dir.path, files, dirs));
    CHECK(files == (std::vector<std::wstring>{L"a.png", L"B9.jpg", L"b010.jpg", L"b10.jpg", L"z.png", L"\u00c4b.jpg"}));
    CHECK(dirs == (std::vector<std::wstring>{L"Folder 2", L"folder 10"}));
    CHECK(!srup_cli::list_folder(dir.path / "nothing", files, dirs));
}

TEST(linux_md5_as_in_its_standard) {
    CHECK(srup::md5_name("", 0) == "D41D8CD98F00B204E9800998ECF8427E");
    CHECK(srup::md5_name("abc", 3) == "900150983CD24FB0D6963F7D28E17F72");
    CHECK(srup::md5_name("message digest", 14) == "F96B697D7CB7938D525A2F31AAF161D0");
    const std::string digits = "12345678901234567890123456789012345678901234567890123456789012345678901234567890";
    CHECK(srup::md5_name(digits.data(), digits.size()) == "57EDF4A22BE3C955AC49DA2E2107B67A");
    CHECK(srup::md5_name(digits.data(), 56) == "49F193ADCE178490E34D1B3A4EC0064C");
}

TEST(linux_names_and_paths_keep_their_case) {
    CHECK(!srup_cli::same_name(L"Photo.jpg", L"photo.jpg"));
    CHECK(srup_cli::path_key("/a/./B/../C/") == L"/a/C");
    CHECK(srup_cli::path_key("/") == L"/");
    CHECK(srup_app::LowerInvariant(L"\u00c4B\u0416.JPG") == L"\u00e4b\u0436.jpg");  // the suffix and the types are still found in any
    CHECK(srup_app::ResultStem(L"a\\b.jpg", L"upscaled") == L"a\\b_upscaled");
}

TEST(linux_an_output_that_cannot_be_made_is_refused_first) {
    const Folder dir("probe");
    const auto fails = [](const fs::path& p) {
        try {
            srup_cli::probe_output(p);
            return false;
        } catch (const std::runtime_error& e) {
            std::printf("  %s\n", e.what());
            return true;
        }
    };
    CHECK(!fails(dir.path / "new.png"));
    CHECK(!fs::exists(dir.path / "new.png"));
    write_bytes(dir.path / "old.png", "old", 3);
    CHECK(!fails(dir.path / "old.png"));
    CHECK(fs::file_size(dir.path / "old.png") == 3);
    CHECK(fails(dir.path / "none" / "a.png"));
    CHECK(fails(dir.path));
    CHECK(fails("/dev/null"));
    CHECK(fails(dir.path / (std::string(300, 'a') + ".png")));
    if (geteuid() != 0) {  // root may write everywhere
        chmod((dir.path / "old.png").c_str(), 0444);
        CHECK(fails(dir.path / "old.png"));
        chmod((dir.path / "old.png").c_str(), 0644);
        chmod(dir.path.c_str(), 0555);
        CHECK(fails(dir.path / "old.png"));
        CHECK(fails(dir.path / "new.png"));
        chmod(dir.path.c_str(), 0755);
    }
}
