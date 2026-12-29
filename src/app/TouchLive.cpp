#include "TouchLive.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace srup_app
{
    // ---- where a picture lies on the photo ----

    namespace
    {
        constexpr double kTouches = 1e-6; // of a pixel: what lies less than this in it does not count, or rounding would add a pixel

        bool Usable(TouchPlace const& p) { return p.input.w && p.input.h && p.region.w > 0 && p.region.h > 0; }
    }

    int LevelFor(double perSource, size_t levels)
    {
        if (!(perSource > 0) || perSource >= 1 || levels < 2) return 0;
        return static_cast<int>(std::min(std::floor(std::log2(1.0 / perSource)), static_cast<double>(levels - 1)));
    }

    TouchPlace LevelPlace(SourceRect const& shown, PixelSize photo, SourceRect const& fills, PixelSize level0, PixelSize level)
    {
        if (!(fills.w > 0) || !(fills.h > 0)) return {};
        double const x = shown.w / fills.w, y = shown.h / fills.h; // pixels of the photo for one of level 0
        return {{shown.x - fills.x * x, shown.y - fills.y * y, level0.w * x, level0.h * y}, photo, level};
    }

    SourceRect PhotoRect(TouchPlace const& p, PixelRect const& r)
    {
        if (!Usable(p) || r.w <= 0 || r.h <= 0) return {};
        double const sx = p.region.w / p.input.w, sy = p.region.h / p.input.h;
        return {p.region.x + r.x * sx, p.region.y + r.y * sy, r.w * sx, r.h * sy};
    }

    PixelRect PixelsAt(TouchPlace const& p, SourceRect const& photo)
    {
        if (!Usable(p) || !(photo.w > 0) || !(photo.h > 0)) return {};
        double const sx = p.input.w / p.region.w, sy = p.input.h / p.region.h;
        auto const held = [](double v, uint32_t n) { return static_cast<int32_t>(std::clamp(v, 0.0, static_cast<double>(n))); };
        double const left = (photo.x - p.region.x) * sx, top = (photo.y - p.region.y) * sy;
        int32_t const x0 = held(std::floor(left + kTouches), p.input.w), x1 = held(std::ceil(left + photo.w * sx - kTouches), p.input.w);
        int32_t const y0 = held(std::floor(top + kTouches), p.input.h), y1 = held(std::ceil(top + photo.h * sy - kTouches), p.input.h);
        if (x0 >= x1 || y0 >= y1) return {};
        return {x0, y0, x1 - x0, y1 - y0};
    }

    PixelRect PixelsOf(TouchPlace const& from, PixelRect const& r, TouchPlace const& to)
    {
        if (!Usable(from) || !Usable(to) || r.w <= 0 || r.h <= 0) return {};
        SourceRect const p = PhotoRect(from, r);
        double const x = std::max(from.region.w / from.input.w, to.region.w / to.input.w);
        double const y = std::max(from.region.h / from.input.h, to.region.h / to.input.h);
        return PixelsAt(to, {p.x - x, p.y - y, p.w + 2 * x, p.h + 2 * y});
    }

    // ---- the layers at the pixels of a picture ----

    namespace
    {
        // Along one side: which of n values give each of `count` pixels, and with which shares. A pixel larger than a value has the mean of
        // what it covers, a smaller one the two around its middle; at the ends what there is counts. One whose middle lies beyond them has
        // nothing. It depends on the pixel alone, not on the others that are asked for with it.
        struct Taps
        {
            int32_t first = 0, last = 0; // the pixels that have any
            int32_t each = 1;            // for one pixel at the most
            std::vector<int32_t> from;
            std::vector<float> share; // `each` for every pixel, 0 for those it does not have

            // Pixel i begins at offset + i * step, counted in values.
            Taps(double offset, double step, int32_t begin, int32_t count, int32_t n) : from(count)
            {
                struct Span // the values lo <= v < hi, of which the first and the last only in part
                {
                    double lo, hi;
                    int32_t From() const { return static_cast<int32_t>(lo); }
                    int32_t To() const { return static_cast<int32_t>(std::ceil(hi)); }
                };
                auto const middle = [&](int32_t i) { return offset + (static_cast<double>(begin) + i + 0.5) * step; };
                auto const whole = [](double v) { return std::abs(v - std::round(v)) < kTouches ? std::round(v) : v; };
                double const half = std::max(step, 1.0) / 2; // (a box as wide as one value: linear between two)
                auto const span = [&](int32_t i) {
                    return Span{whole(std::max(middle(i) - half, 0.0)), whole(std::min(middle(i) + half, static_cast<double>(n)))};
                };
                while (first < count && !(middle(first) > 0)) ++first;
                for (last = first; last < count && middle(last) < n; ++last) each = std::max(each, span(last).To() - span(last).From());
                share.resize(static_cast<size_t>(count) * each);
                for (int32_t i = first; i < last; ++i)
                {
                    Span const s = span(i);
                    from[i] = std::min(s.From(), n - each);
                    float* const to = &share[static_cast<size_t>(i) * each];
                    for (int32_t k = s.From(); k < s.To(); ++k)
                        to[k - from[i]] = static_cast<float>((std::min(s.hi, k + 1.0) - std::max(s.lo, static_cast<double>(k))) / (s.hi - s.lo));
                }
            }
            bool Empty() const { return first >= last; }
        };

        // Adds what the pixels of a picture `w` wide have of a block of values, N for each pixel, `stride` from one row to the next.
        template <int N, typename T>
        void Add(PixelRect const& block, T const* values, size_t stride, Taps const& across, Taps const& down, int32_t w, float* out,
                 std::vector<float>& line)
        {
            int32_t x0 = across.first, x1 = across.last; // the pixels that have any of the block, and its columns that they have
            while (x0 < x1 && across.from[x0] + across.each <= block.x) ++x0;
            while (x0 < x1 && across.from[x1 - 1] >= block.x + block.w) --x1;
            if (x0 >= x1) return;
            int32_t const c0 = std::max(block.x, across.from[x0]), c1 = std::min(block.x + block.w, across.from[x1 - 1] + across.each);
            size_t const n = static_cast<size_t>(c1 - c0) * N;
            line.resize(n);
            for (int32_t y = down.first; y < down.last; ++y)
            {
                int32_t const top = std::max(down.from[y], block.y), bottom = std::min(down.from[y] + down.each, block.y + block.h);
                if (top >= bottom) continue;
                // Down first, for it is the same for all the columns: several values at once.
                float* const sums = line.data();
                std::fill_n(sums, n, 0.0f);
                for (int32_t k = top; k < bottom; ++k)
                {
                    float const share = down.share[static_cast<size_t>(y) * down.each + (k - down.from[y])];
                    if (share == 0) continue;
                    T const* const v = values + static_cast<size_t>(k - block.y) * stride + static_cast<size_t>(c0 - block.x) * N;
                    for (size_t i = 0; i < n; ++i) sums[i] += share * v[i];
                }
                float* to = out + (static_cast<size_t>(y) * w + x0) * N;
                for (int32_t x = x0; x < x1; ++x, to += N)
                {
                    int32_t const from = across.from[x], k0 = std::max(from, c0), k1 = std::min(from + across.each, c1);
                    float const* share = &across.share[static_cast<size_t>(x) * across.each + (k0 - from)];
                    float const* v = sums + static_cast<size_t>(k0 - c0) * N;
                    float sum[N] = {};
                    for (int32_t k = k0; k < k1; ++k, ++share, v += N)
                        for (int c = 0; c < N; ++c) sum[c] += *share * v[c];
                    for (int c = 0; c < N; ++c) to[c] += sum[c];
                }
            }
        }

        // The rows or columns of `r` of a picture, in those of another one.
        Taps Between(double from, double length, uint32_t n, double toFrom, double toLength, uint32_t toN, int32_t begin, int32_t count)
        {
            double const each = n / length; // of the values, for one pixel of the photo
            return Taps((toFrom - from) * each, toLength / toN * each, begin, count, static_cast<int32_t>(n));
        }
        Taps AcrossOf(TouchPlace const& from, TouchPlace const& to, PixelRect const& r)
        {
            return Between(from.region.x, from.region.w, from.input.w, to.region.x, to.region.w, to.input.w, r.x, r.w);
        }
        Taps DownOf(TouchPlace const& from, TouchPlace const& to, PixelRect const& r)
        {
            return Between(from.region.y, from.region.h, from.input.h, to.region.y, to.region.h, to.input.h, r.y, r.h);
        }
    }

    bool SampleTouch(TouchDrawn const& drawn, TouchPlace const& to, PixelRect const& r, TouchSample& out)
    {
        out.w = std::max(r.w, 0), out.h = std::max(r.h, 0);
        out.color.clear(), out.light.clear();
        if (r.w <= 0 || r.h <= 0 || !Usable(drawn.Place()) || !Usable(to)) return false;
        std::vector<TouchDrawn::Block> const blocks = drawn.Blocks(PixelsOf(to, r, drawn.Place()));
        if (blocks.empty()) return false;
        Taps const across = AcrossOf(drawn.Place(), to, r), down = DownOf(drawn.Place(), to, r);
        if (across.Empty() || down.Empty()) return false;
        size_t const n = static_cast<size_t>(r.w) * r.h;
        std::vector<float> line;
        for (TouchDrawn::Block const& b : blocks)
        {
            if (b.color)
            {
                out.color.resize(n * 3);
                Add<3>(b.at, b.color, static_cast<size_t>(b.at.w) * 3, across, down, r.w, out.color.data(), line);
            }
            if (b.light)
            {
                out.light.resize(n);
                Add<1>(b.at, b.light, static_cast<size_t>(b.at.w), across, down, r.w, out.light.data(), line);
            }
        }
        // What is in these blocks may lie beside the pixels.
        bool any = false;
        for (size_t i = 2; i < out.color.size(); i += 3) any |= out.color[i] != 0, out.color[i] = std::min(out.color[i], 1.0f);
        if (!any) out.color.clear();
        if (std::all_of(out.light.begin(), out.light.end(), [](float e) { return e == 0; })) out.light.clear();
        return !out.Empty();
    }

    void LayStroke(TouchSample& on, TouchSample const& stroke, TouchTool tool, float strength)
    {
        if (tool == TouchTool::Redraw) return; // not on the layers
        if (on.Empty()) on.w = stroke.w, on.h = stroke.h;
        if (tool == TouchTool::Dodge || tool == TouchTool::Burn)
        {
            if (on.light.empty()) on.light.resize(stroke.light.size());
            for (size_t i = 0; i < stroke.light.size(); ++i) on.light[i] = std::clamp(on.light[i] + stroke.light[i], -kTouchStops, kTouchStops);
            return;
        }
        std::vector<float> const& c = stroke.color;
        if (tool == TouchTool::Eraser)
        {
            for (size_t i = 0; 3 * i < c.size(); ++i)
            {
                float const rest = 1.0f - c[3 * i + 2];
                for (size_t j = 3 * i; j < 3 * i + 3 && !on.color.empty(); ++j) on.color[j] *= rest;
                if (!on.light.empty()) on.light[i] *= rest;
            }
            return;
        }
        if (on.color.empty()) on.color.resize(c.size());
        for (size_t i = 0; i < c.size(); i += 3)
        {
            float const rest = 1.0f - c[i + 2];
            for (size_t j = i; j < i + 3; ++j) on.color[j] = rest * on.color[j] + strength * c[j];
        }
    }

    // ---- onto the pixels ----

    namespace
    {
        // The arithmetic of the engine (cielab.h, touch_colors_apply) by tables: its powers and roots take ten times as long.
        class Tables
        {
        public:
            float linear[257]; // of a byte

            Tables()
            {
                auto const lin = [](double c) { return c > 0.04045 ? std::pow((c + 0.055) / 1.055, 2.4) : c / 12.92; };
                auto const root = [](double v) { return v > 0.008856 ? std::cbrt(v) : 7.787 * v + 16.0 / 116.0; };
                for (int i = 0; i <= 256; ++i) linear[i] = static_cast<float>(lin(i / 255.0));
                for (size_t i = 0; i < m_f.size(); ++i)
                {
                    double const v = static_cast<double>(i);
                    m_f[i] = {static_cast<float>(root(v / kSteps)), static_cast<float>(root((v + 1) / kSteps) - root(v / kSteps))};
                }
                // Where each byte begins. A little early: a pixel that nothing has changed must come back as it was, not one level darker.
                m_begins[0] = 0;
                for (int i = 1; i <= 255; ++i) m_begins[i] = static_cast<float>(lin(i / 255.0) - (lin(i / 255.0) - lin((i - 1) / 255.0)) / 64);
                m_begins[256] = 2; // never
                for (int i = 0, b = 0; i < kSteps; ++i)
                {
                    while (b < 255 && m_begins[b + 1] <= static_cast<float>(i) / kSteps) ++b;
                    m_first[i] = static_cast<uint8_t>(b);
                }
            }

            // A value 0..255 with its fraction, as a linear one.
            float Linear(float v) const
            {
                int const i = static_cast<int>(v);
                return linear[i] + (v - i) * (linear[i + 1] - linear[i]);
            }
            // CIELAB's f, up to 10: 1.6 stops above white, after 1.6 below it were taken back. Below 0: a color that no screen has.
            float F(float v) const
            {
                if (!(v > 0)) return 7.787f * v + 16.0f / 116.0f;
                if (v <= kMost) return Between(v);
                return 2.0f * Between(std::min(v, 10.0f) / 8); // the cube root of 8
            }
            // A linear value as a byte. The fraction is cut off, as ToByte (ImageOps.h) does it for the tiles.
            uint8_t Byte(float v) const
            {
                float const held = std::min(std::max(v, 0.0f), 0.9999999f);
                int const b = m_first[static_cast<int>(held * kSteps)]; // (no step has two of the places where a byte begins)
                return static_cast<uint8_t>(b + (held >= m_begins[b + 1]));
            }
            // The same with its fraction.
            float Level(float v) const
            {
                if (!(v > 0)) return 0;
                int const b = Byte(v);
                return b == 255 ? 255.0f : b + (v - m_begins[b]) / (m_begins[b + 1] - m_begins[b]);
            }

        private:
            static constexpr int kSteps = 4096; // for 1.0
            static constexpr float kMost = 1.25f;
            struct Step
            {
                float f, next; // next: so much more at the following one
            };
            float Between(float v) const
            {
                float const at = v * kSteps;
                int const i = static_cast<int>(at);
                return m_f[i].f + (at - i) * m_f[i].next;
            }
            std::array<Step, kSteps * 5 / 4 + 1> m_f;
            std::array<float, 257> m_begins;
            std::array<uint8_t, kSteps> m_first;
        };

        float Back(float f) { return f > 0.206893f ? f * f * f : (f - 16.0f / 116.0f) / 7.787f; }

        struct Lab
        {
            float y, fy, a, b; // y: linear; its f
        };
        Lab LabOf(Tables const& t, float r, float g, float b)
        {
            float const x = (0.412453f / 0.95047f) * r + (0.357580f / 0.95047f) * g + (0.180423f / 0.95047f) * b;
            float const y = 0.212671f * r + 0.715160f * g + 0.072169f * b;
            float const z = (0.019334f / 1.08883f) * r + (0.119193f / 1.08883f) * g + (0.950227f / 1.08883f) * b;
            float const fx = t.F(x), fy = t.F(y), fz = t.F(z);
            return {y, fy, 500.0f * (fx - fy), 200.0f * (fy - fz)};
        }
        void Linear(Tables const& t, uint8_t const* px, float& r, float& g, float& b) // premultiplied BGRA, not without alpha
        {
            if (px[3] == 255)
                r = t.linear[px[2]], g = t.linear[px[1]], b = t.linear[px[0]];
            else
            {
                float const by = 255.0f / px[3];
                auto const value = [&](uint8_t c) { return t.Linear(std::min(c * by, 255.0f)); };
                r = value(px[2]), g = value(px[1]), b = value(px[0]);
            }
        }
        Lab LabOf(Tables const& t, uint8_t const* px)
        {
            float r, g, b;
            Linear(t, px, r, g, b);
            return LabOf(t, r, g, b);
        }

        // Under a hint of nearly full weight a pixel no longer tells the color that was there: from the first weight on the picture without any
        // layers counts, too, and from the second on it alone.
        constexpr float kFades = 0.7f, kGone = 0.95f;

        // A layer of a sample, row by row: of one that is not there a single 0 that serves for all.
        constexpr float kNothing[3] = {};
        struct Layer
        {
            float const* at;
            size_t each;
            Layer(std::vector<float> const& v, size_t n) : at(v.empty() ? kNothing : v.data()), each(v.empty() ? 0 : n) {}
        };

        // One pixel, in linear light. `below`: gives the color there without any layers.
        template <typename Below>
        void Mix(Tables const& t, Lab p, float const* old, float const* hint, bool colored, float stops, Below const& below, float rgb[3])
        {
            if (stops != 0) p.y *= std::exp2(stops), p.fy = t.F(p.y);
            if (colored)
            {
                // What is there without the hints of `was`, then those of `now` on it.
                float const weight = old[2], by = 1.0f / std::max(1.0f - weight, 1.0f - kGone);
                float a = (p.a - old[0]) * by, b = (p.b - old[1]) * by;
                if (weight > kFades)
                {
                    float const u = std::min((weight - kFades) / (kGone - kFades), 1.0f), s = u * u * (3.0f - 2.0f * u);
                    Lab const o = below();
                    a += s * (o.a - a), b += s * (o.b - b);
                }
                p.a = (1.0f - hint[2]) * a + hint[0], p.b = (1.0f - hint[2]) * b + hint[1];
            }
            rgb[0] = rgb[1] = rgb[2] = p.y;
            if (std::abs(p.a) >= 0.01f || std::abs(p.b) >= 0.01f) // (else neutral, as the engine has it)
            {
                float const X = Back(p.fy + p.a / 500.0f) * 0.95047f, Z = Back(p.fy - p.b / 200.0f) * 1.08883f;
                rgb[0] = 3.240481343f * X - 1.537151516f * p.y - 0.498536326f * Z;
                rgb[1] = -0.969254950f * X + 1.875990001f * p.y + 0.041555927f * Z;
                rgb[2] = 0.055646639f * X - 0.204041338f * p.y + 1.057311070f * Z;
            }
        }
        void Store(Tables const& t, float const* rgb, int alpha, uint8_t* out, float early = 0)
        {
            if (alpha == 255)
                out[0] = t.Byte(rgb[2]), out[1] = t.Byte(rgb[1]), out[2] = t.Byte(rgb[0]);
            else
                for (int c = 0; c < 3; ++c) out[2 - c] = static_cast<uint8_t>(std::min(static_cast<int>(t.Level(rgb[c]) * alpha / 255.0f + early), alpha));
            out[3] = static_cast<uint8_t>(alpha);
        }
        Tables const& OurTables()
        {
            static Tables const t;
            return t;
        }
        bool Others(float const* a, float const* b) { return a[0] != b[0] || a[1] != b[1] || a[2] != b[2]; }
    }

    bool NeedsUnder(TouchSample const& was, TouchSample const& now)
    {
        std::vector<float> const &c = was.color, &d = now.color;
        for (size_t i = 0; i < c.size(); i += 3)
            if (c[i + 2] > kFades && (d.empty() || (d[i + 2] < 1 && (d[i] != c[i] || d[i + 1] != c[i + 1] || d[i + 2] != c[i + 2])))) return true;
        return false;
    }

    void MixTouch(Pixels from, uint8_t* to, size_t toStride, int32_t w, int32_t h, TouchSample const& was, TouchSample const& now, Pixels under)
    {
        Tables const& t = OurTables();
        if (w <= 0 || h <= 0) return;
        Layer c0(was.color, 3), c1(now.color, 3), e0(was.light, 1), e1(now.light, 1);
        for (int32_t y = 0; y < h; ++y)
        {
            uint8_t const* px = from.px + static_cast<size_t>(y) * from.stride;
            uint8_t const* below = under.px ? under.px + static_cast<size_t>(y) * under.stride : nullptr;
            uint8_t* out = to + static_cast<size_t>(y) * toStride;
            for (int32_t x = 0; x < w; ++x, px += 4, out += 4, c0.at += c0.each, c1.at += c1.each, e0.at += e0.each, e1.at += e1.each)
            {
                float const *const old = c0.at, *const hint = c1.at, stops = *e1.at - *e0.at;
                bool const colored = Others(old, hint);
                if (!colored && stops == 0)
                {
                    std::memcpy(out, px, 4);
                    continue;
                }
                int const alpha = px[3];
                if (alpha == 0)
                {
                    std::memset(out, 0, 4);
                    continue;
                }
                float rgb[3];
                Mix(t, LabOf(t, px), old, hint, colored, stops, [&] {
                    uint8_t const* const photo = below ? below + 4 * static_cast<size_t>(x) : nullptr;
                    return photo && photo[3] ? LabOf(t, photo) : Lab{};
                }, rgb);
                Store(t, rgb, alpha, out);
            }
        }
    }

    void MixTouch(float* rgb, int32_t w, int32_t h, TouchSample const& was, TouchSample const& now, float const* under)
    {
        Tables const& t = OurTables();
        if (w <= 0 || h <= 0) return;
        Layer c0(was.color, 3), c1(now.color, 3), e0(was.light, 1), e1(now.light, 1);
        for (size_t i = 0, n = static_cast<size_t>(w) * h; i < n; ++i, rgb += 3, c0.at += c0.each, c1.at += c1.each, e0.at += e0.each, e1.at += e1.each)
        {
            float const stops = *e1.at - *e0.at;
            bool const colored = Others(c0.at, c1.at);
            if (!colored && stops == 0) continue;
            Mix(t, LabOf(t, rgb[0], rgb[1], rgb[2]), c0.at, c1.at, colored, stops, [&] {
                float const* const u = under ? under + 3 * i : nullptr;
                return u ? LabOf(t, u[0], u[1], u[2]) : Lab{};
            }, rgb);
        }
    }

    void ToLinear(Pixels from, int32_t w, int32_t h, float* rgb)
    {
        Tables const& t = OurTables();
        for (int32_t y = 0; y < h; ++y)
        {
            uint8_t const* px = from.px + static_cast<size_t>(y) * from.stride;
            for (int32_t x = 0; x < w; ++x, px += 4, rgb += 3)
                if (px[3]) Linear(t, px, rgb[0], rgb[1], rgb[2]);
                else rgb[0] = rgb[1] = rgb[2] = 0;
        }
    }

    void FromLinear(float const* rgb, Pixels like, int32_t w, int32_t h, uint8_t* to, size_t toStride)
    {
        Tables const& t = OurTables();
        for (int32_t y = 0; y < h; ++y)
        {
            uint8_t const* px = like.px + static_cast<size_t>(y) * like.stride;
            uint8_t* out = to + static_cast<size_t>(y) * toStride;
            for (int32_t x = 0; x < w; ++x, px += 4, out += 4, rgb += 3) Store(t, rgb, px[3], out, 1.0f / 64);
        }
    }

    bool PictureAt(ImagePyramid const& picture, SourceRect const& fills, SourceRect const& shown, PixelSize photo, TouchPlace const& at, PixelRect const& r,
                   std::vector<uint8_t>& bgra)
    {
        PixelSize const size{picture.Width(), picture.Height()};
        TouchPlace const whole = LevelPlace(shown, photo, fills, size, size);
        if (!Usable(whole) || !Usable(at) || r.w <= 0 || r.h <= 0) return false;
        double const perSource = std::min(at.input.w / at.region.w * whole.region.w / size.w, at.input.h / at.region.h * whole.region.h / size.h);
        HostImage const& level = picture.levels[LevelFor(perSource, picture.levels.size())];
        TouchPlace const from = LevelPlace(shown, photo, fills, size, {level.w, level.h});
        if (!level.px || !Usable(from)) return false;
        Taps const across = AcrossOf(from, at, r), down = DownOf(from, at, r);
        if (across.Empty() || down.Empty()) return false;
        std::vector<float> sums(static_cast<size_t>(r.w) * r.h * 4), line;
        PixelRect const all{0, 0, static_cast<int32_t>(level.w), static_cast<int32_t>(level.h)};
        Add<4>(all, level.px.get(), level.stride, across, down, r.w, sums.data(), line);
        bgra.resize(sums.size());
        for (size_t i = 0; i < sums.size(); ++i) bgra[i] = static_cast<uint8_t>(std::min(sums[i] + 0.5f, 255.0f));
        return true;
    }
}
