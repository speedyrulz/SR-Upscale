// What every system's picture decoder shares: see image_color.h.
#include "image_color.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "parallel.h"

namespace srup {

namespace {

uint32_t be32(const uint8_t* p) { return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3]; }

// Description of an ICC profile (tag 'desc', v2 textDescription or v4 multiLocalizedUnicode), lower case. The offsets
// and sizes come from the file: every bounds check is done in 64 bits, so that a corrupt value cannot wrap around.
// A tag that lies outside the profile gives an empty description; a string longer than its tag gives what fits.
std::string icc_description(const std::vector<uint8_t>& icc) {
    if (icc.size() < 132) return {};
    const uint64_t total = icc.size();
    const uint32_t n = be32(&icc[128]);
    for (uint32_t i = 0; i < n && 132 + 12 * (static_cast<uint64_t>(i) + 1) <= total; ++i) {
        const uint8_t* e = &icc[132 + 12 * static_cast<size_t>(i)];
        if (be32(e) != 0x64657363u) continue;  // 'desc'
        const uint64_t off = be32(e + 4), size = be32(e + 8);
        if (off > total || size > total - off || size < 12) return {};
        const uint8_t* t = &icc[static_cast<size_t>(off)];
        std::string s;
        if (be32(t) == 0x64657363u) {  // textDescriptionType
            const uint64_t len = be32(t + 8);
            for (uint64_t k = 0; k < len && 12 + k < size && t[12 + k]; ++k) s += static_cast<char>(t[12 + k]);
        } else if (be32(t) == 0x6D6C7563u && size >= 28) {  // 'mluc': first record
            const uint64_t len = be32(t + 20), so = be32(t + 24);
            for (uint64_t k = 0; k + 1 < len && so + k + 1 < size; k += 2) {
                const unsigned c = (unsigned(t[so + k]) << 8) | t[so + k + 1];
                s += c < 128 ? static_cast<char>(c) : '?';
            }
        }
        for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return s;
    }
    return {};
}

// PIL's ImageOps.exif_transpose for orientations 2..8. Image: RgbImage or RgbImage16, of which the pixels and the size change.
template <class Image>
void apply_orientation(Image& img, int o) {
    if (o <= 1) return;
    const int W = img.width, H = img.height;
    const bool swap = o >= 5;
    const auto in = std::move(img.rgb);
    img.width = swap ? H : W;
    img.height = swap ? W : H;
    img.rgb = {};
    img.rgb.resize(in.size());
    for (int y = 0; y < img.height; ++y)
        for (int x = 0; x < img.width; ++x) {
            int sx = x, sy = y;
            switch (o) {
                case 2: sx = W - 1 - x; sy = y; break;          // flip left-right
                case 3: sx = W - 1 - x; sy = H - 1 - y; break;  // rotate 180
                case 4: sx = x; sy = H - 1 - y; break;          // flip top-bottom
                case 5: sx = y; sy = x; break;                  // transpose
                case 6: sx = y; sy = H - 1 - x; break;          // rotate 90 clockwise
                case 7: sx = W - 1 - y; sy = H - 1 - x; break;  // transverse
                case 8: sx = W - 1 - y; sy = x; break;          // rotate 90 counter-clockwise
            }
            const auto* s = &in[(static_cast<size_t>(sy) * W + sx) * 3];
            auto* d = &img.rgb[(static_cast<size_t>(y) * img.width + x) * 3];
            d[0] = s[0], d[1] = s[1], d[2] = s[2];
        }
}

const uint8_t* find_tag(const std::vector<uint8_t>& icc, uint32_t sig, uint32_t* size) {
    if (icc.size() < 132) return nullptr;
    const uint32_t n = be32(&icc[128]);
    for (uint32_t i = 0; i < n && 132 + 12 * (i + 1) <= icc.size(); ++i) {
        const uint8_t* e = &icc[132 + 12 * i];
        if (be32(e) != sig) continue;
        const uint32_t off = be32(e + 4), sz = be32(e + 8);
        if (off > icc.size() || sz > icc.size() - off || sz < 12) return nullptr;
        *size = sz;
        return &icc[off];
    }
    return nullptr;
}

double s15(const uint8_t* p) { return static_cast<int32_t>(be32(p)) / 65536.0; }

// One tone reproduction curve of a matrix/TRC profile ('curv' or 'para'), as a function on [0, 1].
struct Trc {
    int kind = -1;  // 0: table, 1: parametric
    std::vector<double> table;
    int fn = 0;
    double g[7] = {1, 1, 0, 0, 0, 0, 0};
    double operator()(double x) const {
        x = std::min(std::max(x, 0.0), 1.0);
        if (kind == 0) {
            if (table.empty()) return x;
            if (table.size() == 1) return std::pow(x, table[0]);
            const double pos = x * (table.size() - 1);
            const size_t i = std::min(static_cast<size_t>(pos), table.size() - 2);
            const double f = pos - i;
            return table[i] + f * (table[i + 1] - table[i]);
        }
        const double G = g[0], A = g[1], B = g[2], C = g[3], D = g[4], E = g[5], F = g[6];
        auto pw = [](double v, double e) { return v > 0 ? std::pow(v, e) : 0.0; };
        switch (fn) {
            case 0: return pw(x, G);
            case 1: return x >= -B / A ? pw(A * x + B, G) : 0.0;
            case 2: return x >= -B / A ? pw(A * x + B, G) + C : C;
            case 3: return x >= D ? pw(A * x + B, G) : C * x;
            default: return x >= D ? pw(A * x + B, G) + E : C * x + F;
        }
    }
};

bool read_trc(const uint8_t* t, uint32_t size, Trc& out) {
    if (be32(t) == 0x63757276u) {  // 'curv'
        const uint32_t n = be32(t + 8);
        if (12 + 2ull * n > size) return false;
        out.kind = 0;
        if (n == 1) out.table = {((t[12] << 8) | t[13]) / 256.0};
        for (uint32_t i = 0; n > 1 && i < n; ++i) out.table.push_back(((t[12 + 2 * i] << 8) | t[13 + 2 * i]) / 65535.0);
        return true;
    }
    if (be32(t) == 0x70617261u) {  // 'para'
        static const int count[5] = {1, 3, 4, 5, 7};
        const int fn = (t[8] << 8) | t[9];
        if (fn > 4 || 12u + 4u * count[fn] > size) return false;
        out.kind = 1;
        out.fn = fn;
        for (int i = 0; i < count[fn]; ++i) out.g[i] = s15(t + 12 + 4 * i);
        return true;
    }
    return false;
}

// inverse of the sRGB (IEC 61966-2.1) RGB -> XYZ D50 matrix, built as LittleCMS builds its sRGB profile
// (Rec. 709 primaries, D65 white, Bradford adaptation to D50)
const double S_inv[3][3] = {{3.134186364237, -1.617208958998, -0.490694064006},
                            {-0.978748504191, 1.916130096774, 0.033433399160},
                            {0.071963927802, -0.228993873453, 1.405753732896}};

template <class T>  // uint8_t or uint16_t
T srgb_encode(double v) {
    v = std::min(std::max(v, 0.0), 1.0);
    v = v <= 0.0031308 ? 12.92 * v : 1.055 * std::pow(v, 1.0 / 2.4) - 0.055;
    return static_cast<T>(std::lround(std::min(std::max(v, 0.0), 1.0) * static_cast<double>(std::numeric_limits<T>::max())));
}

// fn(first, last) for parts of the values, `last` excluded; a pixel is never divided. The large pictures of 16 bits on several threads.
template <class T, class Fn>
void each_part(size_t values, Fn&& fn) {
    if (sizeof(T) == 1) return fn(size_t{0}, values);
    constexpr size_t kPart = 3u << 16;
    parallel_strided(static_cast<int>((values + kPart - 1) / kPart), static_cast<int>(std::clamp(std::thread::hardware_concurrency() / 2, 1u, 16u)),
                     [&](int i) { fn(i * kPart, std::min(values, (i + 1) * kPart)); });
}

// srgb_encode<uint8_t> by table, 65536 steps: the same bytes. The few steps in which its result changes (255) are computed.
class SrgbTable {
public:
    SrgbTable() {
        for (int i = 0; i <= kSteps; ++i) {
            const uint8_t a = srgb_encode<uint8_t>(double(i) / kSteps), b = srgb_encode<uint8_t>(double(i + 1) / kSteps);
            t_[i] = a == b ? a : kMixed;
        }
    }
    uint8_t operator()(double v) const {
        const uint16_t e = t_[static_cast<size_t>((v > 0 ? std::min(v, 1.0) : 0.0) * kSteps)];  // not a number: 0
        return e != kMixed ? static_cast<uint8_t>(e) : srgb_encode<uint8_t>(v);
    }

private:
    static constexpr int kSteps = 65536;
    static constexpr uint16_t kMixed = 256;
    std::vector<uint16_t> t_ = std::vector<uint16_t>(kSteps + 1);
};
const SrgbTable& srgb_table() {  // for 8 bits, where three pow() calls per pixel took longer than decoding the file
    static const SrgbTable table;
    return table;
}

// Matrix/TRC RGB profile -> sRGB, relative colorimetric, in double precision: the source curves and colorants
// (D50 PCS) give XYZ, the inverse of the D50-adapted sRGB matrix and the sRGB curve give the output; values outside
// [0, 1] are clipped as LittleCMS (the reference's colour engine) does. False if the profile is not matrix/TRC.
template <class Image>
bool icc_matrix_trc_to_srgb(Image& img, const std::vector<uint8_t>& icc) {
    using T_ = typename decltype(img.rgb)::value_type;
    constexpr int kLevels = std::numeric_limits<T_>::max() + 1;
    static const uint32_t col[3] = {0x7258595Au, 0x6758595Au, 0x6258595Au};  // rXYZ gXYZ bXYZ
    static const uint32_t trc[3] = {0x72545243u, 0x67545243u, 0x62545243u};  // rTRC gTRC bTRC
    double M[3][3];
    Trc curve[3];
    for (int c = 0; c < 3; ++c) {
        uint32_t sz = 0;
        const uint8_t* t = find_tag(icc, col[c], &sz);
        if (!t || be32(t) != 0x58595A20u || sz < 20) return false;  // 'XYZ '
        for (int r = 0; r < 3; ++r) M[r][c] = s15(t + 8 + 4 * r);
        t = find_tag(icc, trc[c], &sz);
        if (!t || !read_trc(t, sz, curve[c])) return false;
    }
    double T[3][3];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) T[r][c] = S_inv[r][0] * M[0][c] + S_inv[r][1] * M[1][c] + S_inv[r][2] * M[2][c];
    std::vector<double> lut[3];
    for (int c = 0; c < 3; ++c) {
        lut[c].resize(kLevels);
        for (int v = 0; v < kLevels; ++v) lut[c][v] = curve[c](v / static_cast<double>(kLevels - 1));
    }
    const SrgbTable* const encode = sizeof(T_) == 1 ? &srgb_table() : nullptr;
    each_part<T_>(img.rgb.size(), [&](size_t from, size_t to) {
        for (size_t i = from; i < to; i += 3) {
            const double l[3] = {lut[0][img.rgb[i]], lut[1][img.rgb[i + 1]], lut[2][img.rgb[i + 2]]};
            for (int r = 0; r < 3; ++r) {
                const double v = T[r][0] * l[0] + T[r][1] * l[1] + T[r][2] * l[2];
                if constexpr (sizeof(T_) == 1) img.rgb[i + r] = (*encode)(v);
                else img.rgb[i + r] = srgb_encode<T_>(v);
            }
        }
    });
    return true;
}

// Gray profile (kTRC) -> sRGB, relative colorimetric, as LittleCMS converts an 'L' image: Y = TRC(v), XYZ = Y times
// the D50 PCS white, then the sRGB inverse matrix and curve. img holds the gray value in all three channels.
template <class Image>
bool icc_gray_to_srgb(Image& img, const std::vector<uint8_t>& icc) {
    using T_ = typename decltype(img.rgb)::value_type;
    constexpr int kLevels = std::numeric_limits<T_>::max() + 1;
    uint32_t sz = 0;
    const uint8_t* t = find_tag(icc, 0x6B545243u, &sz);  // 'kTRC'
    Trc curve;
    if (!t || !read_trc(t, sz, curve)) return false;
    static const double d50[3] = {0.9642, 1.0, 0.8249};
    std::vector<std::array<T_, 3>> lut(kLevels);
    for (int v = 0; v < kLevels; ++v) {
        const double y = curve(v / static_cast<double>(kLevels - 1));
        for (int r = 0; r < 3; ++r)
            lut[v][r] = srgb_encode<T_>(y * (S_inv[r][0] * d50[0] + S_inv[r][1] * d50[1] + S_inv[r][2] * d50[2]));
    }
    for (size_t i = 0; i < img.rgb.size(); i += 3) {
        const T_ v = img.rgb[i];
        for (int r = 0; r < 3; ++r) img.rgb[i + r] = lut[v][r];
    }
    return true;
}

// RGB profile -> sRGB with the relative colorimetric intent (as the reference's LittleCMS call): matrix/TRC
// profiles in the engine, others (lookup tables) through the system's colour engine. A profile with both is taken by
// its table, as LittleCMS does (the matrix is only a rough or even deliberately wrong stand-in), and by its matrix
// where that engine refuses it. False: image unchanged.
bool icc_rgb_to_srgb(RgbImage& img, const std::vector<uint8_t>& icc) {
    uint32_t sz = 0;
    const bool table = find_tag(icc, 0x41324231u, &sz) || find_tag(icc, 0x41324230u, &sz);  // A2B1, A2B0
    if (!table && icc_matrix_trc_to_srgb(img, icc)) return img.way = ColorWay::Matrix, true;
    std::vector<uint8_t> out;
    if (!tables_to_srgb(icc, img.rgb.data(), false, img.width, img.height, out)) {
        if (!table || !icc_matrix_trc_to_srgb(img, icc)) return false;
        img.way = ColorWay::Matrix;
        return true;
    }
    img.rgb.swap(out);
    img.way = ColorWay::Tables;
    return true;
}

std::string space_name(uint32_t sig) {
    std::string s;
    for (int i = 3; i >= 0; --i) {
        const char c = static_cast<char>((sig >> (8 * i)) & 0xFF);
        if (c != ' ') s += c;
    }
    return s;
}

// CMYK without colour management, PIL's convert("RGB"): R = (255 - K) - C (255 - K) / 255 with PIL's rounding.
void cmyk_plain_to_rgb(const std::vector<uint8_t>& px, RgbImage& img) {
    img.rgb.resize(px.size() / 4 * 3);
    for (size_t i = 0, o = 0; i < px.size(); i += 4, o += 3) {
        const int nk = 255 - px[i + 3];
        for (int c = 0; c < 3; ++c) {
            const int t = px[i + c] * nk + 128;
            img.rgb[o + c] = static_cast<uint8_t>(std::min(std::max(nk - (((t >> 8) + t) >> 8), 0), 255));
        }
    }
}

}  // namespace

RgbImage raw_to_srgb(RawImage&& raw, const std::string& name) {
    const std::vector<uint8_t>& icc = raw.icc;
    const bool gray = raw.gray;
    // The reference's rules (PIL + LittleCMS): no profile or an sRGB profile -> plain conversion; otherwise the
    // profile is applied to gray, RGB or CMYK pixels, and if LittleCMS refuses it (for instance a profile whose
    // colour space does not match the pixels) the plain conversion is used. Every such fallback is reported.
    const bool has_icc = icc.size() >= 128;
    const bool srgb = has_icc && icc_description(icc).rfind("srgb", 0) == 0;
    const uint32_t space = has_icc ? be32(&icc[16]) : 0;
    constexpr uint32_t kRgb = 0x52474220u, kGray = 0x47524159u, kCmyk = 0x434D594Bu;
    const std::string what = has_icc ? "embedded " + space_name(space) + " colour profile \"" +
                                           icc_description(icc) + "\"" : std::string();
    auto fallback = [&](const std::string& why) {
        return name + ": " + what + " not applied (" + why + "); colours converted without colour management, " +
               "as the reference does when its colour engine refuses a profile";
    };
    RgbImage img;
    img.width = raw.width;
    img.height = raw.height;
    if (raw.cmyk) {
        bool done = false;
        if (has_icc && !srgb && space == kCmyk) {
            done = tables_to_srgb(icc, raw.px.data(), true, img.width, img.height, img.rgb);
            if (done)
                img.notes.push_back(name + ": CMYK image converted to sRGB with its " + what +
                                    " through " + kColorEngine + kColorEngineCmyk);
            else
                img.notes.push_back(fallback(std::string(kColorEngine) + " refused it"));
        } else if (has_icc && !srgb) {
            img.notes.push_back(fallback("a " + space_name(space) + " profile does not describe CMYK pixels"));
        } else {
            img.notes.push_back(name + ": CMYK image without a colour profile; converted with the plain formula "
                                "R = (255 - K) - C (255 - K) / 255 (as the reference), which is only an approximation "
                                "of printed colours");
        }
        if (!done) cmyk_plain_to_rgb(raw.px, img);
        img.from_profile = done;
    } else {
        img.rgb = std::move(raw.px);
        img.deep = raw.deep;
        if (has_icc && !srgb) {
            bool ok = false;
            std::string why;
            if (space == kGray) {
                // gray formats, and gray with alpha (which Windows hands over as RGBA): every pixel has R = G = B
                bool all_gray = true;
                for (size_t i = 0; all_gray && i < img.rgb.size(); i += 3)
                    all_gray = img.rgb[i] == img.rgb[i + 1] && img.rgb[i] == img.rgb[i + 2];
                if (gray || all_gray) ok = icc_gray_to_srgb(img, icc), why = "no usable gray tone curve";
                else why = "a GRAY profile does not describe colour pixels";
                if (ok) img.way = ColorWay::Gray;
            } else if (space == kRgb) {
                if (!gray) ok = icc_rgb_to_srgb(img, icc), why = std::string(kColorEngine) + " refused it";
                else why = "an RGB profile does not describe gray pixels";
            } else {
                why = "a " + space_name(space) + " profile does not describe " + (gray ? "gray" : "RGB") + " pixels";
            }
            if (!ok) img.notes.push_back(fallback(why));
            img.from_profile = ok;
        }
    }
    apply_orientation(img, raw.orientation);
    return img;
}

void raw_to_srgb16(RgbImage16& img, const std::vector<uint8_t>& icc, int orientation, const std::string& name, ColorWay way) {
    const bool ok = way == ColorWay::Gray     ? icc_gray_to_srgb(img, icc)
                    : way == ColorWay::Matrix ? icc_matrix_trc_to_srgb(img, icc)
                    : way == ColorWay::Tables ? tables_to_srgb(icc, img)
                                              : true;
    if (!ok) throw std::runtime_error(name + ": its color profile cannot be applied with 16 bits");
    apply_orientation(img, orientation);
}

std::vector<float> to_planar_f32(const RgbImage& image) {
    const size_t n = static_cast<size_t>(image.width) * image.height;
    std::vector<float> out(3 * n);
    for (size_t i = 0; i < n; ++i)
        for (int c = 0; c < 3; ++c) out[c * n + i] = static_cast<float>(image.rgb[i * 3 + c]) / 255.0f;
    return out;
}

}  // namespace srup
