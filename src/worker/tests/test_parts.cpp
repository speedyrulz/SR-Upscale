// Parts, fixed point and codecs (wire_parts.h).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string_view>
#include <utility>
#include <vector>

#include <jpeglib.h>
#include <webp/encode.h>

#include "hash.h"
#include "test.h"
#include "wire_frame.h"
#include "wire_parts.h"

using namespace srup::wire;

TEST(part_grid) {
    for (const auto& [w, h, cols, rows] : {std::array{1, 1, 1, 1},
                                           {2048, 2048, 1, 1},
                                           {2049, 2048, 2, 1},
                                           {2048, 4097, 1, 3},
                                           {5000, 3000, 3, 2},
                                           {16384, 16384, 8, 8},
                                           {1, 65536, 1, 32}}) {
        const PartGrid g{w, h};
        CHECK(g.columns() == cols && g.rows() == rows && g.count() == cols * rows);
        size_t pixels = 0;
        for (int i = 0; i < g.count(); ++i) {
            const PartRect r = g.rect(i);
            CHECK(r.x == i % cols * 2048 && r.y == i / cols * 2048);
            CHECK(r.w >= 1 && r.h >= 1 && r.w <= 2048 && r.h <= 2048 && r.x + r.w <= w && r.y + r.h <= h);
            CHECK((r.w == 2048 || r.x + r.w == w) && (r.h == 2048 || r.y + r.h == h));
            pixels += r.pixels();
        }
        CHECK(pixels == static_cast<size_t>(w) * static_cast<size_t>(h));
    }
}

namespace {

// The contract's formula, one value at a time.
void check_fixed(const std::vector<float>& v, int low_bits) {
    const size_t n = v.size();
    std::vector<uint8_t> hi(n + 1, 0xee), lo(low_bytes(n, low_bits) + 1, 0xee);
    to_fixed(v.data(), n, low_bits, hi.data(), lo.data());
    CHECK(hi.back() == 0xee && lo.back() == 0xee);  // nothing written past the end
    std::vector<float> back(n);
    from_fixed(hi.data(), lo.data(), n, low_bits, back.data());
    const float steps = static_cast<float>(1 << low_bits);
    int wrong = 0;
    for (size_t i = 0; i < n; ++i) {
        const float f = std::isnan(v[i]) ? 0.0f : std::min(std::max(v[i] * 255.0f, 0.0f), 255.0f);  // as to_u8
        const int h = static_cast<int>(std::floor(f));
        const int l = std::min(static_cast<int>(std::floor((f - static_cast<float>(h)) * steps)), (1 << low_bits) - 1);
        const int got = low_bits == 8 ? lo[i] : low_bits == 4 ? (lo[i / 2] >> (i % 2 ? 4 : 0)) & 15 : 0;
        wrong += hi[i] != h || got != l;
        wrong += low_bits == 0 ? back[i] * 255.0f != static_cast<float>(h) &&
                                     std::fabs(back[i] * 255.0f - static_cast<float>(h)) > 1e-4f
                               : std::fabs(back[i] * 255.0f - f) > 0.5f / steps + 1e-4f && f < 255.0f;
    }
    CHECK(wrong == 0);
    if (low_bits == 4 && n % 2) CHECK(lo[n / 2] >> 4 == 0);  // the padding
}

}  // namespace

TEST(fixed_point) {
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<float> v{0.0f,
                         -0.0f,
                         1.0f,
                         -1.0f,
                         2.0f,
                         inf,
                         -inf,
                         std::nanf(""),
                         0.5f,
                         1e-30f,
                         1e-45f,
                         std::nextafter(1.0f, 0.0f),
                         std::nextafter(1.0f, 2.0f)};
    for (int b = 0; b < 256; ++b) {  // each level's edge, and the values beside it
        const float e = static_cast<float>(b) / 255.0f;
        v.insert(v.end(),
                 {std::nextafter(e, -1.0f), e, std::nextafter(e, 2.0f), (static_cast<float>(b) + 0.25f) / 255.0f});
    }
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> d(-0.05f, 1.05f);
    for (int i = 0; i < 100000; ++i) v.push_back(d(rng));
    for (int l : {0, 4, 8})
        for (size_t n : {v.size(), v.size() - 1, size_t(1), size_t(2), size_t(3), size_t(9), size_t(0)})
            check_fixed({v.end() - static_cast<ptrdiff_t>(n), v.end()}, l);
    CHECK(low_bytes(3, 8) == 3 && low_bytes(3, 4) == 2 && low_bytes(4, 4) == 2 && low_bytes(3, 0) == 0);
    CHECK(valid_low_bits(0) && valid_low_bits(4) && valid_low_bits(8) && !valid_low_bits(1) && !valid_low_bits(-4) &&
          !valid_low_bits(16));
}

TEST(low_nibble_first) {
    const float v[3] = {(10 + 1 / 16.0f + 0.01f) / 255.0f, (20 + 2 / 16.0f + 0.01f) / 255.0f,
                        (30 + 3 / 16.0f + 0.01f) / 255.0f};
    uint8_t hi[3], lo[2];
    to_fixed(v, 3, 4, hi, lo);
    CHECK(hi[0] == 10 && hi[1] == 20 && hi[2] == 30 && lo[0] == 0x21 && lo[1] == 0x03);
}

namespace {

std::vector<uint8_t> noise(int w, int h, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> v(static_cast<size_t>(3 * w * h));
    for (uint8_t& b : v) b = static_cast<uint8_t>(rng());
    return v;
}

std::vector<uint8_t> lossy_webp(const std::vector<uint8_t>& rgb, int w, int h) {
    uint8_t* out = nullptr;
    const size_t n = WebPEncodeRGB(rgb.data(), w, h, 3 * w, 80, &out);
    std::vector<uint8_t> v(out, out + n);
    WebPFree(out);
    return v;
}

enum class Kind { Same, Grey, Halved, Progressive, Rgb };
std::vector<uint8_t> other_jpeg(const std::vector<uint8_t>& px, int w, int h, Kind kind) {
    jpeg_compress_struct c;
    jpeg_error_mgr errors;
    c.err = jpeg_std_error(&errors);
    jpeg_create_compress(&c);
    unsigned char* mem = nullptr;
    unsigned long n = 0;
    jpeg_mem_dest(&c, &mem, &n);
    c.image_width = static_cast<JDIMENSION>(w), c.image_height = static_cast<JDIMENSION>(h);
    c.input_components = 3, c.in_color_space = JCS_RGB;
    jpeg_set_defaults(&c);
    jpeg_set_quality(&c, 95, TRUE);
    if (kind == Kind::Grey) jpeg_set_colorspace(&c, JCS_GRAYSCALE);
    if (kind == Kind::Rgb) jpeg_set_colorspace(&c, JCS_RGB);
    c.comp_info[0].h_samp_factor = c.comp_info[0].v_samp_factor = kind == Kind::Halved ? 2 : 1;
    if (kind == Kind::Progressive) jpeg_simple_progression(&c);
    jpeg_start_compress(&c, TRUE);
    while (c.next_scanline < c.image_height) {
        JSAMPROW row = const_cast<uint8_t*>(px.data()) + static_cast<size_t>(3 * w) * c.next_scanline;
        jpeg_write_scanlines(&c, &row, 1);
    }
    jpeg_finish_compress(&c);
    jpeg_destroy_compress(&c);
    std::vector<uint8_t> v(mem, mem + n);
    std::free(mem);
    return v;
}

}  // namespace

TEST(codec_round_trip) {
    for (const auto& [w, h] : {std::pair{1, 1}, {1, 7}, {7, 1}, {64, 33}, {2048, 3}}) {
        const std::vector<uint8_t> px = noise(w, h, 7);
        const auto webp = encode_webp(px.data(), w, h);
        CHECK(webp.has_value());
        const size_t row = static_cast<size_t>(3 * w), stride = row + 5;
        for (Codec c : {Codec::Raw, Codec::Webp}) {
            const std::vector<uint8_t>& data = c == Codec::Raw ? px : *webp;
            std::vector<uint8_t> out(stride * static_cast<size_t>(h), 0xaa);
            CHECK(decode_part(c, data.data(), data.size(), w, h, out.data(), stride));
            bool same = true;
            for (int y = 0; y < h; ++y) {
                const uint8_t* o = out.data() + static_cast<size_t>(y) * stride;
                same = same && std::memcmp(o, px.data() + static_cast<size_t>(y) * row, row) == 0;
                same = same && std::all_of(o + row, o + stride, [](uint8_t b) { return b == 0xaa; });
            }
            CHECK(same);
        }
    }
}

TEST(codec_refuses) {
    const std::vector<uint8_t> px = noise(16, 8, 3);
    const std::vector<uint8_t> webp = *encode_webp(px.data(), 16, 8);
    std::vector<uint8_t> out(4096);
    const auto ok = [&](Codec c, const std::vector<uint8_t>& d, int w, int h) {
        return decode_part(c, d.data(), d.size(), w, h, out.data(), static_cast<size_t>(3 * w));
    };
    CHECK(ok(Codec::Webp, webp, 16, 8) && ok(Codec::Raw, px, 16, 8) && ok(Codec::Raw, px, 8, 16));
    CHECK(!ok(Codec::Webp, webp, 8, 16) && !ok(Codec::Webp, webp, 16, 7) && !ok(Codec::Webp, webp, 17, 8));
    CHECK(!ok(Codec::Raw, px, 16, 9) && !ok(Codec::Raw, px, 15, 8) && !ok(Codec::Raw, {}, 1, 1));
    CHECK(!ok(Codec::Webp, px, 16, 8) && !ok(Codec::Webp, {}, 16, 8));
    CHECK(!ok(Codec::Webp, lossy_webp(px, 16, 8), 16, 8));
    for (size_t n = 0; n < webp.size(); ++n)
        CHECK(!ok(Codec::Webp, {webp.begin(), webp.begin() + static_cast<ptrdiff_t>(n)}, 16, 8));
    // damage must not crash; whether it decodes is the hash's business
    std::mt19937 rng(5);
    for (int i = 0; i < 3000; ++i) {
        std::vector<uint8_t> bad = webp;
        for (int k = 0; k < 3; ++k) bad[rng() % bad.size()] = static_cast<uint8_t>(rng());
        ok(Codec::Webp, bad, 16, 8);
    }
    CHECK(!codec_from_name("png") && codec_from_name("raw") == Codec::Raw && codec_from_name("webp") == Codec::Webp);
}

TEST(jpeg_round_trip) {
    for (const auto& [w, h] : {std::pair{1, 1}, {1, 7}, {7, 1}, {64, 33}, {2048, 3}}) {
        std::vector<uint8_t> px(static_cast<size_t>(3 * w * h));
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                uint8_t* p = &px[static_cast<size_t>(3 * (y * w + x))];
                p[0] = static_cast<uint8_t>(40 + x / 16), p[1] = static_cast<uint8_t>(200 - y), p[2] = 90;
            }
        const auto jpeg = encode_jpeg(px.data(), w, h, 98);
        CHECK(jpeg.has_value());
        if (!jpeg) continue;
        const size_t row = static_cast<size_t>(3 * w), stride = row + 5;
        std::vector<uint8_t> out(stride * static_cast<size_t>(h), 0xaa);
        CHECK(decode_part(Codec::Jpeg, jpeg->data(), jpeg->size(), w, h, out.data(), stride));
        int worst = 0;
        bool beside = true;
        for (int y = 0; y < h; ++y) {
            const uint8_t* o = out.data() + static_cast<size_t>(y) * stride;
            for (size_t i = 0; i < row; ++i)
                worst = std::max(worst, std::abs(o[i] - px[static_cast<size_t>(y) * row + i]));
            beside = beside && std::all_of(o + row, o + stride, [](uint8_t b) { return b == 0xaa; });
        }
        CHECK(worst <= 3 && beside);
    }
}

// Colours as sharp as the brightness: every second column another colour of the same brightness (nearly).
TEST(jpeg_keeps_fine_colour) {
    constexpr int kSide = 64;
    std::vector<uint8_t> px;
    for (int i = 0; i < kSide * kSide; ++i)
        for (int v : i % 2 ? std::array{170, 90, 90} : std::array{90, 131, 90}) px.push_back(static_cast<uint8_t>(v));
    const std::vector<uint8_t> jpeg = *encode_jpeg(px.data(), kSide, kSide, 98);
    std::vector<uint8_t> out(px.size());
    CHECK(decode_part(Codec::Jpeg, jpeg.data(), jpeg.size(), kSide, kSide, out.data(), 3 * kSide));
    int worst = 0;
    for (size_t i = 0; i < px.size(); ++i) worst = std::max(worst, std::abs(out[i] - px[i]));
    CHECK(worst <= 6);
}

TEST(jpeg_quality_and_size) {
    const std::vector<uint8_t> px = noise(256, 256, 11);
    size_t last = 0;
    for (int quality : {1, 50, 75, 95, 98, 100}) {
        const auto jpeg = encode_jpeg(px.data(), 256, 256, quality);
        CHECK(jpeg && jpeg->size() > last);
        if (jpeg) last = jpeg->size();
    }
    for (int quality : {-1, 0, 101}) CHECK(!encode_jpeg(px.data(), 256, 256, quality) && !valid_quality(quality));
    CHECK(valid_quality(1) && valid_quality(100));
    // the worst a part can be still fits into a frame
    const std::vector<uint8_t> whole = noise(kPartSide, kPartSide, 12);
    const auto jpeg = encode_jpeg(whole.data(), kPartSide, kPartSide, 100);
    CHECK(jpeg && jpeg->size() < kMaxData / 2);
}

TEST(jpeg_refuses) {
    const std::vector<uint8_t> px = noise(16, 8, 3);
    const std::vector<uint8_t> jpeg = *encode_jpeg(px.data(), 16, 8, 95);
    std::vector<uint8_t> out(4096);
    const auto ok = [&](const std::vector<uint8_t>& d, int w, int h) {
        return decode_part(Codec::Jpeg, d.data(), d.size(), w, h, out.data(), static_cast<size_t>(3 * w));
    };
    CHECK(ok(jpeg, 16, 8));
    CHECK(!ok(jpeg, 8, 16) && !ok(jpeg, 16, 7) && !ok(jpeg, 17, 8) && !ok(jpeg, 15, 8));
    CHECK(!ok(px, 16, 8) && !ok({}, 16, 8) && !ok(*encode_webp(px.data(), 16, 8), 16, 8));
    // cut short anywhere, or with something behind its end
    for (size_t n = 0; n < jpeg.size(); ++n)
        CHECK(!ok({jpeg.begin(), jpeg.begin() + static_cast<ptrdiff_t>(n)}, 16, 8));
    std::vector<uint8_t> more = jpeg;
    more.push_back(0);
    CHECK(!ok(more, 16, 8));
    // other kinds of JPEG than the worker makes
    CHECK(ok(other_jpeg(px, 16, 8, Kind::Same), 16, 8));
    CHECK(!ok(other_jpeg(px, 16, 8, Kind::Grey), 16, 8) && !ok(other_jpeg(px, 16, 8, Kind::Halved), 16, 8) &&
          !ok(other_jpeg(px, 16, 8, Kind::Progressive), 16, 8) && !ok(other_jpeg(px, 16, 8, Kind::Rgb), 16, 8));
    // damage must not crash; whether it decodes is the hash's business
    std::mt19937 rng(5);
    for (int i = 0; i < 20000; ++i) {
        std::vector<uint8_t> bad = jpeg;
        for (int k = 0; k < 3; ++k) bad[rng() % bad.size()] = static_cast<uint8_t>(rng());
        ok(bad, 16, 8);
    }
    CHECK(codec_from_name("jpeg") == Codec::Jpeg && std::string_view(codec_name(Codec::Jpeg)) == "jpeg");
}

TEST(hash_text) {
    CHECK(sha256_hex("abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(is_sha256_hex(sha256_hex("", 0)) && !is_sha256_hex("") && !is_sha256_hex(std::string(64, 'A')) &&
          !is_sha256_hex(std::string(63, 'a')));
}

// Byte i is i * 131 % 251, handed over in pieces of 1, 2, 3, ... bytes; the digests are from Python's hashlib.
TEST(hash_of_lengths_around_the_block_size) {
    static const std::pair<size_t, const char*> cases[] = {
        {1, "6e340b9cffb37a989ca544e6bb780a2c78901d3fb33738768511a30617afa01d"},
        {55, "11f49e5a3251c91547c7644471ddfa847b9e36a6954aabae2a87dc61be2d5385"},
        {56, "33cb953b70ac5a397072fc05e14d2b08ab5ed46b6865b11ae77ac1b17f1cddc8"},
        {63, "355c1534642bdaf0e0e99390b6d787b6d6d0cc15f8e9e3a67c1fcbe448f65592"},
        {64, "9f58228f097f7a046a6db122f2d085f84825639bcc63daac24249c0b67b070d8"},
        {65, "e82b5233d4f301688c99e32b40ac033adb94efea7aee69fba504ed55ac7499a9"},
        {119, "15de28e2d7ddf5d8c342f539a9981781704f02b012a215e392e8104184a2cf83"},
        {128, "de31d577fbd072c038b6c4eb9c8dd203bda7b963dbd0f1065354f2513b0fcb4e"},
        {5000, "8d9eeb0f219cd0369a0a96b7c71ed0618016fded828739a130d57211f49964e2"}};
    for (const auto& [n, digest] : cases) {
        std::vector<uint8_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = static_cast<uint8_t>(i * 131 % 251);
        CHECK(sha256_hex(v.data(), n) == digest);
        srup::Sha256 pieces;
        for (size_t at = 0, k = 1; at < n; at += k, k = std::min(k + 1, n - at)) pieces.update(v.data() + at, k);
        CHECK(pieces.hex() == digest);
    }
}
