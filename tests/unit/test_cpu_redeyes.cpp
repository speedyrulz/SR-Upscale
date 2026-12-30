// Red eye removal (src/app/RedEyes.h) on drawn faces: which spots are red eyes, and that nothing else changes.
#include "test.h"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "../../src/app/RedEyes.h"
#include "../../src/app/Restore.h"
#include "../../src/app/Settings.h"

using namespace srup_app;

namespace {

struct Color {
    int r, g, b;
};

constexpr Color kSkin{214, 160, 134}, kRed{205, 38, 44}, kBrown{92, 58, 40}, kGlint{250, 248, 246};
constexpr int kSide = 200;
constexpr int kLeftX = 72, kRightX = 128, kEyeY = 83;

FaceBox face() {
    FaceBox f{};
    f.x0 = 40, f.y0 = 30, f.x1 = 160, f.y1 = 170;
    return f;
}

struct Picture {
    std::vector<uint8_t> px = std::vector<uint8_t>(size_t(kSide) * kSide * 3);
    void set(int x, int y, Color c) {
        uint8_t* p = px.data() + (size_t(y) * kSide + x) * 3;
        p[0] = uint8_t(c.r), p[1] = uint8_t(c.g), p[2] = uint8_t(c.b);
    }
    const uint8_t* at(int x, int y) const { return px.data() + (size_t(y) * kSide + x) * 3; }
    void disc(int cx, int cy, double rx, double ry, Color c) {
        for (int y = 0; y < kSide; ++y)
            for (int x = 0; x < kSide; ++x)
                if (std::pow((x - cx) / rx, 2) + std::pow((y - cy) / ry, 2) <= 1) set(x, y, c);
    }
    std::vector<RedEye> eyes() const { return RedEyesIn(px.data(), kSide, kSide, {face()}); }
};

// White of the eye, iris, pupil and the glint of the flash in it
Picture drawn(Color skin, Color left, Color right) {
    Picture p;
    p.disc(100, 100, 400, 400, skin);
    for (const auto& [x, pupil] : {std::pair{kLeftX, left}, std::pair{kRightX, right}}) {
        p.disc(x, kEyeY, 14, 8, {226, 220, 216});
        p.disc(x, kEyeY, 8, 8, kBrown);
        p.disc(x, kEyeY, 5, 5, pupil);
        p.disc(x + 1, kEyeY - 1, 1, 1, kGlint);
    }
    p.disc(100, 140, 22, 7, {186, 70, 78});  // the mouth
    return p;
}

int spread(const uint8_t* p) { return std::max({p[0], p[1], p[2]}) - std::min({p[0], p[1], p[2]}); }

}  // namespace

TEST(red_eyes_are_fixed_and_nothing_else_changes) {
    const Picture before = drawn(kSkin, kRed, kRed);
    const std::vector<RedEye> eyes = before.eyes();
    CHECK(eyes.size() == 2);
    if (eyes.size() != 2) return;
    CHECK(std::abs(eyes[0].x - kLeftX) < 3 && std::abs(eyes[1].x - kRightX) < 3 && std::abs(eyes[0].y - kEyeY) < 3);
    Picture after = before;
    FixRedEyes(after.px.data(), kSide, kSide, eyes);
    for (int x : {kLeftX, kRightX}) {
        const uint8_t* pupil = after.at(x - 2, kEyeY + 2);
        CHECK(spread(pupil) < 24 && pupil[0] < 80);
        CHECK(std::equal(after.at(x + 1, kEyeY - 1), after.at(x + 1, kEyeY - 1) + 3, before.at(x + 1, kEyeY - 1)));  // the glint
    }
    size_t outside = 0;
    for (int y = 0; y < kSide; ++y)
        for (int x = 0; x < kSide; ++x) {
            const bool near = std::min(std::hypot(x - kLeftX, y - kEyeY), std::hypot(x - kRightX, y - kEyeY)) < 10;
            if (!near && !std::equal(after.at(x, y), after.at(x, y) + 3, before.at(x, y))) ++outside;
        }
    CHECK(outside == 0);
    CHECK(after.eyes().empty());  // a second time there is nothing to do
}

TEST(red_eyes_one_alone) {
    CHECK(drawn(kSkin, kRed, {20, 16, 15}).eyes().size() == 1);
    CHECK(drawn(kSkin, {20, 16, 15}, kRed).eyes().size() == 1);
}

TEST(red_eyes_none_where_there_are_none) {
    CHECK(drawn(kSkin, {20, 16, 15}, {20, 16, 15}).eyes().empty());  // dark pupils; the mouth is no eye
    CHECK(drawn(kSkin, kBrown, kBrown).eyes().empty());
    CHECK(drawn({150, 150, 150}, {60, 60, 60}, {60, 60, 60}).eyes().empty());
    CHECK(drawn({210, 40, 44}, {205, 38, 44}, {205, 38, 44}).eyes().empty());  // red light: no redder than the skin
    const Picture p = drawn(kSkin, kRed, kRed);
    CHECK(RedEyesIn(p.px.data(), kSide, kSide, {}).empty());  // only in faces
    FaceBox tiny = face();
    tiny.x1 = tiny.x0 + 10, tiny.y1 = tiny.y0 + 12;
    FaceBox away = face();
    away.x0 += 1000, away.x1 += 1000;
    CHECK(RedEyesIn(p.px.data(), kSide, kSide, {tiny, away}).empty());
}

TEST(red_eyes_at_the_border_of_the_photo) {
    Picture p = drawn(kSkin, kRed, kRed);
    FixRedEyes(p.px.data(), kSide, kSide, {{0, 0, 9, 0.1f, 0.4f}, {float(kSide), float(kSide), 9, 0.1f, 0.4f}, {-50, 500, 9, 0.1f, 0.4f}});
    FaceBox half = face();
    half.x0 = -60, half.y0 = -40;
    p.eyes();
    RedEyesIn(p.px.data(), kSide, kSide, {half});  // reads nothing past the picture
    CHECK(true);
}

TEST(red_eyes_in_floats_as_in_bytes) {
    Picture p = drawn(kSkin, kRed, kRed);
    const std::vector<RedEye> eyes = p.eyes();
    std::vector<float> f(p.px.size());
    for (size_t i = 0; i < f.size(); ++i) f[i] = p.px[i] / 255.0f;
    FixRedEyes(p.px.data(), kSide, kSide, eyes);
    FixRedEyes(f.data(), kSide, kSide, eyes);
    float worst = 0;
    for (size_t i = 0; i < f.size(); ++i) worst = std::max(worst, std::abs(f[i] * 255.0f - p.px[i]));
    CHECK(worst < 1.01f);
}

TEST(red_eyes_setting_and_record) {
    Settings s;
    CHECK(!s.options.redEye && !ParseSettings("scale = 4\n").options.redEye);
    s.options.redEye = true;
    CHECK(ParseSettings(SerializeSettings(s)).options.redEye);

    RecordSettings r;
    CHECK(ReadRecordSettings("{\"upscale\":{\"scale\":2},\"options\":{\"red_eye\": " + RedEyeJson(2) + "}}", r) && r.options.redEye);
    CHECK(ReadRecordSettings("{\"upscale\":{\"scale\":2},\"options\":{\"red_eye\": " + RedEyeJson(0) + "}}", r) && r.options.redEye);
    CHECK(ReadRecordSettings(R"({"upscale":{"scale":2},"options":{}})", r) && !r.options.redEye);
}
