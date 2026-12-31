#include "FaceFinish.h"
#include "../engine/waves.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <utility>

#include "SmallFaces.h"

namespace srup_app
{
    namespace
    {
        constexpr int32_t kEnlargeReach = 4;     // pixels of the 4x upscale beside a window that its enlargement reads, with some to spare
        constexpr int32_t kBlendReach = 24 + 31; // and beside those, in which lie tiles that they depend on (srup_job_blend)

        // How soft a head is made
        constexpr double kDetailSide = 0.45; // half the side of the square that is measured, of the head's height
        constexpr double kDetailShare = 0.92;
        constexpr int kBlurSteps = 16;       // of 0.1 pixels of the 4x picture
        // The bands of the grain: what is between two blurs. LayGrain has the same.
        struct GrainRule
        {
            double around, inside, calm; // half the side of the squares for the picture and for the head, of the head's height; and which part of either is taken for calm
            bool careful;                // the picture counts where it is calmer, around the head or in it, and no band is stronger than the finer one before it
        };
        // At 2x eyes and hair are as fine as grain, so it is measured farther around. There leaves and cloth can be all there is: they are coarse, and grain is not.
        constexpr GrainRule RuleFor(int32_t scale) { return scale > 2 ? GrainRule{0.55, 0.55, 0.2, false} : GrainRule{1.3, 0.4, 0.1, true}; }

        PixelRect Within(int32_t x0, int32_t y0, int32_t x1, int32_t y1, PixelRect const& in)
        {
            x0 = std::max(x0, in.x), y0 = std::max(y0, in.y), x1 = std::min(x1, in.x + in.w), y1 = std::min(y1, in.y + in.h);
            return x0 < x1 && y0 < y1 ? PixelRect{x0, y0, x1 - x0, y1 - y0} : PixelRect{};
        }

        struct Head // itself, also where more than it is drawn (CrowdBox)
        {
            double cx, cy, height;
        };
        Head HeadIn(HeadBox const& box, double scale) // in pixels of a picture that is `scale` times the photo
        {
            double const h = box.Height() / (box.crowd ? 1.4 : 1.0);
            return {(box.x0 + box.x1) / 2 * scale, ((box.y0 + box.y1) / 2 - (box.crowd ? 0.15 * h : 0)) * scale, h * scale};
        }

        float Light(float const* p) { return 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2]; }

        struct Plane
        {
            int32_t w = 0, h = 0;
            std::vector<float> v;
        };
        Plane LightOf(FloatImage const& image, PixelRect const& part)
        {
            Plane out{part.w, part.h, {}};
            out.v.reserve(size_t(part.w) * part.h);
            for (int32_t y = 0; y < part.h; ++y)
                for (int32_t x = 0; x < part.w; ++x) out.v.push_back(Light(image.Row(part.y + y) + size_t(part.x + x) * 3));
            return out;
        }

        // Standard deviation of the Laplacian of a Gaussian (1 pixel) in the square around the middle of a head
        double DetailIn(Plane const& light, PixelRect const& square)
        {
            Plane const first = {light.w, light.h, GaussFiltered(light.v, light.w, light.h, 1.0, 1, 2, 0)};
            Plane const second = {light.w, light.h, GaussFiltered(light.v, light.w, light.h, 1.0, 1, 0, 2)};
            double sum = 0, squares = 0;
            for (int32_t y = square.y; y < square.y + square.h; ++y)
                for (int32_t x = square.x; x < square.x + square.w; ++x)
                {
                    double const v = double(first.v[size_t(y) * light.w + x]) + second.v[size_t(y) * light.w + x];
                    sum += v, squares += v * v;
                }
            double const n = double(square.w) * square.h, mean = sum / n;
            return std::sqrt(std::max(0.0, squares / n - mean * mean));
        }

        // The blur that a head needs, in tenths of a pixel. The detail falls with it, so the first one that does is found by halves.
        int BlurFor(FloatImage const& drawn, FloatImage const& source, Head const& head)
        {
            PixelRect const all{0, 0, drawn.w, drawn.h};
            double const half = kDetailSide * head.height;
            PixelRect const square = Within(int32_t(head.cx - half), int32_t(head.cy - half), int32_t(head.cx + half), int32_t(head.cy + half), all);
            if (square.w < 4 || square.h < 4) return 0;
            constexpr int32_t kAround = 4 + 7; // of the measure, and of the widest blur
            PixelRect const part = Within(square.x - kAround, square.y - kAround, square.x + square.w + kAround, square.y + square.h + kAround, all);
            PixelRect const in{square.x - part.x, square.y - part.y, square.w, square.h};
            double const most = kDetailShare * DetailIn(LightOf(source, part), in);
            Plane const light = LightOf(drawn, part);
            auto const enough = [&](int step) {
                return DetailIn(step ? Plane{light.w, light.h, GaussFiltered(light.v, light.w, light.h, step / 10.0, 1, 0, 0)} : light, in) <= most;
            };
            if (enough(0)) return 0;
            int least = 0, last = kBlurSteps; // `least` is too little
            while (last - least > 1) (enough((least + last) / 2) ? last : least) = (least + last) / 2;
            return last;
        }

        // Each head as soft as `source` has it, both at 4x of the photo. Where two lie over each other, each pixel is that of the head it lies deeper in.
        FloatImage TakesSoftness(FloatImage const& drawn, FloatImage const& source, std::vector<LayMask> const& ellipses, std::vector<Head> const& heads)
        {
            FloatImage out = drawn;
            std::vector<float> deepest(size_t(drawn.w) * drawn.h, std::numeric_limits<float>::max());
            for (size_t i = 0; i < heads.size(); ++i)
            {
                LayMask const& m = ellipses[i];
                double const rx = m.rx * m.none, ry = m.ry * m.none;
                PixelRect const all{0, 0, drawn.w, drawn.h};
                PixelRect const at = Within(int32_t(std::floor(m.cx - rx)), int32_t(std::floor(m.cy - ry)), int32_t(std::ceil(m.cx + rx)), int32_t(std::ceil(m.cy + ry)), all);
                if (!at.w) continue;
                int const blur = BlurFor(drawn, source, heads[i]);
                constexpr int32_t kAround = 7;
                PixelRect const part = Within(at.x - kAround, at.y - kAround, at.x + at.w + kAround, at.y + at.h + kAround, all);
                std::vector<float> px;
                px.reserve(size_t(part.w) * part.h * 3);
                for (int32_t y = 0; y < part.h; ++y)
                {
                    float const* const row = drawn.Row(part.y + y) + size_t(part.x) * 3;
                    px.insert(px.end(), row, row + size_t(part.w) * 3);
                }
                if (blur) px = GaussFiltered(px, part.w, part.h, blur / 10.0, 3, 0, 0);
                for (int32_t y = at.y; y < at.y + at.h; ++y)
                    for (int32_t x = at.x; x < at.x + at.w; ++x)
                    {
                        double const dx = (x + 0.5 - m.cx) / m.rx, dy = (y + 0.5 - m.cy) / m.ry;
                        float const d = float(dx * dx + dy * dy);
                        float& best = deepest[size_t(y) * drawn.w + x];
                        if (d >= m.none * m.none || d >= best) continue;
                        best = d;
                        std::copy_n(px.data() + (size_t(y - part.y) * part.w + (x - part.x)) * 3, 3, out.px.data() + (size_t(y) * drawn.w + x) * 3);
                    }
            }
            return out;
        }

        // The strength of a band where it is calm: the root of the mean square around each pixel, 7 x 7, of which `share` of those in `at` have less.
        // `only`: which of these count, row by row.
        double Calm(std::vector<float> const& band, int32_t w, int32_t h, PixelRect const& at, double share, std::vector<bool> const* only = nullptr)
        {
            constexpr int32_t kHalf = 3;
            auto const mirror = [](int32_t i, int32_t n) {
                while (i < 0 || i >= n) i = i < 0 ? -1 - i : 2 * n - 1 - i;
                return i;
            };
            // Sums of whole numbers, so that they do not depend on where a square begins
            std::vector<uint64_t> column(size_t(at.w) + 2 * kHalf), all;
            std::vector<float> mean;
            mean.reserve(size_t(at.w) * at.h);
            auto const square = [&](int32_t x, int32_t y) {
                double const v = double(band[size_t(mirror(y, h)) * w + size_t(mirror(x, w))]) * (1 << 20);
                return uint64_t(v * v / (1 << 12));
            };
            for (int32_t y = 0; y < at.h; ++y)
            {
                for (size_t i = 0; i < column.size(); ++i)
                {
                    int32_t const x = at.x - kHalf + int32_t(i);
                    if (y == 0)
                    {
                        column[i] = 0;
                        for (int32_t k = -kHalf; k <= kHalf; ++k) column[i] += square(x, at.y + k);
                    }
                    else column[i] += square(x, at.y + y + kHalf) - square(x, at.y + y - 1 - kHalf);
                }
                uint64_t sum = 0;
                for (int32_t i = 0; i < 2 * kHalf; ++i) sum += column[size_t(i)];
                for (int32_t x = 0; x < at.w; ++x)
                {
                    sum += column[size_t(x) + 2 * kHalf];
                    if (!only || (*only)[size_t(y) * at.w + x]) mean.push_back(float(double(sum) / 49 / (1 << 28)));
                    sum -= column[size_t(x)];
                }
            }
            double const place = share * double(mean.size() - 1);
            size_t const k = size_t(place);
            std::nth_element(mean.begin(), mean.begin() + ptrdiff_t(k), mean.end());
            double const low = std::sqrt(double(mean[k]));
            double const high = k + 1 < mean.size() ? std::sqrt(double(*std::min_element(mean.begin() + ptrdiff_t(k) + 1, mean.end()))) : low;
            return low + (place - double(k)) * (high - low);
        }

        std::vector<std::vector<float>> BandsOf(std::vector<float> const& light, int32_t w, int32_t h)
        {
            std::vector<std::vector<float>> out;
            std::vector<float> fine = light;
            for (double const sigma : kGrainBlurs)
            {
                std::vector<float> broad = GaussFiltered(light, w, h, sigma, 1, 0, 0);
                for (size_t i = 0; i < fine.size(); ++i) fine[i] -= broad[i];
                out.push_back(std::move(fine));
                fine = std::move(broad);
            }
            return out;
        }

        // Where the grain of a head is measured, from the middle of its ellipse in half axes: inside, and in the soft edge
        constexpr double kInsideTo = 0.7, kRingFrom = 0.8, kRingTo = 1.1;
        constexpr double kZoneCalm = 0.3; // which part of either is taken for calm

        double Away(LayMask const& m, double x, double y) // from the middle of the ellipse, in half axes; the middle of the pixel (x, y)
        {
            double const dx = (x + 0.5 - m.cx) / m.rx, dy = (y + 0.5 - m.cy) / m.ry;
            return std::sqrt(dx * dx + dy * dy);
        }
        double WeightAt(LayMask const& m, double away) { return std::clamp((m.none - away) / (m.none - m.full), 0.0, 1.0); }
        PixelRect BoxOf(LayMask const& m, double far, PixelRect const& in) // the ellipse, `far` times as large
        {
            return Within(int32_t(std::floor(m.cx - far * m.rx)), int32_t(std::floor(m.cy - far * m.ry)), int32_t(std::ceil(m.cx + far * m.rx)), int32_t(std::ceil(m.cy + far * m.ry)), in);
        }

        // ---- Lines that only the drawing has: grain that runs in rows becomes dashes in the upscale, and lines in the drawing

        using srup::Wave;
        using srup::Waves;

        constexpr int kRings = 4, kWays = 12;
        using WayTable = std::array<std::array<double, kWays>, kRings>;
        struct Sector
        {
            int ring = -1, way = 0;
        };
        // Which ring and which direction the frequency (x, y) of n x n lies in; rings of these cycles for each pixel at 2x, half of them at 4x
        Sector SectorOf(size_t x, size_t y, size_t n, int32_t scale)
        {
            constexpr double kEdges[kRings + 1] = {0.18, 0.25, 0.32, 0.4, 0.5};
            double const fx = (x < n / 2 ? double(x) : double(x) - double(n)) / double(n), fy = (y < n / 2 ? double(y) : double(y) - double(n)) / double(n);
            double const r = std::sqrt(fx * fx + fy * fy) * scale / 2;
            Sector out;
            if (r < kEdges[0] || r >= kEdges[kRings]) return out;
            while (r >= kEdges[out.ring + 1]) ++out.ring;
            out.way = (int(std::lround(std::atan2(fy, fx) / 3.14159265358979323846 * kWays)) + kWays) % kWays;
            return out;
        }
        size_t SideFor(int32_t least)
        {
            size_t n = 32;
            while (n < size_t(least)) n *= 2;
            return n;
        }

        // How much each direction is held back, 1: not at all. Nothing: none is worth it. `both`: the lightness of the drawing and of the picture, two values each pixel.
        std::optional<WayTable> HoldBack(std::vector<float> both, int32_t w, int32_t h, int32_t scale)
        {
            std::vector<float> const broad = GaussFiltered(both, w, h, 2.0 * scale, 2, 0, 0);
            size_t const n = SideFor(std::max(w, h));
            std::vector<Wave> a(n * n); // the two at once, as the real and the imaginary part
            auto const hann = [](int32_t i, int32_t side) { return 0.5 - 0.5 * std::cos(2 * 3.14159265358979323846 * i / (side - 1)); };
            for (int32_t y = 0; y < h; ++y)
                for (int32_t x = 0; x < w; ++x)
                {
                    size_t const i = (size_t(y) * w + x) * 2;
                    float const v = float(hann(x, w) * hann(y, h));
                    a[size_t(y) * n + x] = {(both[i] - broad[i]) * v, (both[i + 1] - broad[i + 1]) * v};
                }
            Waves(n).turn(a, false);
            WayTable drawn{}, plain{}, count{};
            for (size_t y = 0; y < n; ++y)
                for (size_t x = 0; x <= n / 2; ++x) // (the others are the same once more)
                {
                    Sector const s = SectorOf(x, y, n, scale);
                    if (s.ring < 0) continue;
                    Wave const p = a[y * n + x], q = a[(n - y) % n * n + (n - x) % n];
                    double const r0 = double(p.re) + q.re, i0 = double(p.im) - q.im, r1 = double(p.im) + q.im, i1 = double(q.re) - p.re;
                    drawn[s.ring][s.way] += r0 * r0 + i0 * i0, plain[s.ring][s.way] += r1 * r1 + i1 * i1, count[s.ring][s.way] += 1;
                }
            WayTable out{};
            double least = 1;
            for (int ring = 0; ring < kRings; ++ring)
            {
                auto const shares = [&](WayTable const& of) {
                    std::array<double, kWays> v{}, sorted{};
                    for (int i = 0; i < kWays; ++i) v[i] = count[ring][i] > 0 ? of[ring][i] / count[ring][i] : 0;
                    sorted = v;
                    std::sort(sorted.begin(), sorted.end());
                    double const middle = (sorted[kWays / 2 - 1] + sorted[kWays / 2]) / 2;
                    for (double& s : v) s = middle > 0 ? s / middle : 1;
                    return v;
                };
                auto const q = shares(drawn), p = shares(plain);
                for (int i = 0; i < kWays; ++i)
                {
                    double const most = std::max(3.0, 1.5 * p[i]); // times the middle direction. A real fence stands out in the picture, too, and stays
                    out[ring][i] = q[i] > most ? std::sqrt(most / q[i]) : 1;
                    least = std::min(least, out[ring][i]);
                }
            }
            if (least > 0.8) return std::nullopt;
            return out;
        }

        // `px`: w x h pixels in three colors
        void Filter(std::vector<float>& px, int32_t w, int32_t h, WayTable const& hold, int32_t scale)
        {
            int32_t const reach = 12 * scale;
            size_t const n = SideFor(std::max(w, h) + 2 * reach);
            std::vector<float> factor(n * n, 1.0f); // with frequency 0 in the middle
            for (size_t y = 0; y < n; ++y)
                for (size_t x = 0; x < n; ++x)
                    if (Sector const s = SectorOf(x, y, n, scale); s.ring >= 0) factor[(y + n / 2) % n * n + (x + n / 2) % n] = float(hold[s.ring][s.way]);
            factor = GaussFiltered(factor, int32_t(n), int32_t(n), 1.5 * double(n) / (std::max(w, h) + 2 * reach), 1, 0, 0);
            Waves const waves(n);
            auto const mirror = [](int32_t i, int32_t side) {
                while (i < 0 || i >= side) i = i < 0 ? -1 - i : 2 * side - 1 - i;
                return i;
            };
            for (int c = 0; c < 3; c += 2) // two colors at once
            {
                std::vector<Wave> a(n * n);
                for (size_t y = 0; y < n; ++y)
                    for (size_t x = 0; x < n; ++x)
                    {
                        float const* const p = px.data() + (size_t(mirror(int32_t(y) - reach, h)) * w + size_t(mirror(int32_t(x) - reach, w))) * 3;
                        a[y * n + x] = {p[c], c ? 0 : p[1]};
                    }
                waves.turn(a, false);
                for (size_t y = 0; y < n; ++y)
                    for (size_t x = 0; x < n; ++x)
                    {
                        auto const at = [&](size_t u, size_t v) { return factor[(v + n / 2) % n * n + (u + n / 2) % n]; };
                        float const f = (at(x, y) + at((n - x) % n, (n - y) % n)) / 2 / (float(n) * float(n)); // the same for both signs: so the colors stay apart
                        a[y * n + x].re *= f, a[y * n + x].im *= f;
                    }
                waves.turn(a, true);
                for (int32_t y = 0; y < h; ++y)
                    for (int32_t x = 0; x < w; ++x)
                    {
                        Wave const v = a[size_t(y + reach) * n + size_t(x + reach)];
                        float* const p = px.data() + (size_t(y) * w + x) * 3;
                        p[c] = v.re;
                        if (!c) p[1] = v.im;
                    }
            }
        }

        // The drawing of a window without lines that the picture has not. Most heads have none. Nothing: no head has. `plain`: the picture under the window.
        std::shared_ptr<FloatImage const> WithoutRows(FloatImage const& drawn, float const* plain, size_t stride, std::vector<LayMask> const& ellipses, PixelRect const& at, int32_t scale)
        {
            std::shared_ptr<FloatImage> out;
            std::vector<double> deepest;
            PixelRect const all{0, 0, drawn.w, drawn.h};
            for (LayMask m : ellipses)
            {
                m.cx -= at.x, m.cy -= at.y;
                double const half = 2.2 * std::max(m.rx, m.ry);
                PixelRect const part = Within(int32_t(m.cx - half), int32_t(m.cy - half), int32_t(m.cx + half), int32_t(m.cy + half), all), own = BoxOf(m, m.none, part);
                if (part.w < 16 * scale || part.h < 16 * scale || !own.w) continue;
                std::vector<float> both;
                both.reserve(size_t(part.w) * part.h * 2);
                for (int32_t y = part.y; y < part.y + part.h; ++y)
                    for (int32_t x = part.x; x < part.x + part.w; ++x) both.push_back(Light(drawn.Row(y) + size_t(x) * 3)), both.push_back(Light(plain + size_t(y) * stride + size_t(x) * 3));
                auto const hold = HoldBack(std::move(both), part.w, part.h, scale);
                if (!hold && ellipses.size() == 1) continue;
                std::vector<float> px;
                if (hold)
                {
                    for (int32_t y = part.y; y < part.y + part.h; ++y) px.insert(px.end(), drawn.Row(y) + size_t(part.x) * 3, drawn.Row(y) + size_t(part.x + part.w) * 3);
                    Filter(px, part.w, part.h, *hold, scale);
                    if (!out) out = std::make_shared<FloatImage>(drawn);
                }
                if (deepest.empty()) deepest.assign(size_t(drawn.w) * drawn.h, std::numeric_limits<double>::max());
                for (int32_t y = own.y; y < own.y + own.h; ++y)
                    for (int32_t x = own.x; x < own.x + own.w; ++x)
                    {
                        double const d = Away(m, x, y);
                        double& best = deepest[size_t(y) * drawn.w + x];
                        if (d >= m.none || d >= best) continue;
                        best = d;
                        size_t const to = (size_t(y) * drawn.w + x) * 3;
                        if (hold) std::copy_n(px.data() + (size_t(y - part.y) * part.w + (x - part.x)) * 3, 3, out->px.data() + to);
                        else if (out) std::copy_n(drawn.px.data() + to, 3, out->px.data() + to);
                    }
            }
            return out;
        }

        // The same for the place of a stroke, as one: nullptr, nothing is to be taken out.
        std::shared_ptr<FloatImage const> WithoutRows(FloatImage const& drawn, float const* plain, size_t stride, PixelRect const& part, int32_t scale)
        {
            if (part.w < 16 * scale || part.h < 16 * scale) return nullptr;
            std::vector<float> both, px;
            both.reserve(size_t(part.w) * part.h * 2);
            for (int32_t y = part.y; y < part.y + part.h; ++y)
                for (int32_t x = part.x; x < part.x + part.w; ++x) both.push_back(Light(drawn.Row(y) + size_t(x) * 3)), both.push_back(Light(plain + size_t(y) * stride + size_t(x) * 3));
            auto const hold = HoldBack(std::move(both), part.w, part.h, scale);
            if (!hold) return nullptr;
            for (int32_t y = part.y; y < part.y + part.h; ++y) px.insert(px.end(), drawn.Row(y) + size_t(part.x) * 3, drawn.Row(y) + size_t(part.x + part.w) * 3);
            Filter(px, part.w, part.h, *hold, scale);
            auto out = std::make_shared<FloatImage>(drawn);
            for (int32_t y = 0; y < part.h; ++y) std::copy_n(px.data() + size_t(y) * part.w * 3, size_t(part.w) * 3, out->Row(part.y + y) + size_t(part.x) * 3);
            return out;
        }

        // The weights with the holes that strokes have made in them. `given`: the masks as they gave way, `fit` has them whole
        void CutHoles(LayFit& fit, std::vector<LayMask> const& given)
        {
            for (size_t i = 0; i < given.size(); ++i)
            {
                LayMask const& g = given[i];
                if (!g.plane) continue;
                LayMask& m = fit.masks[i];
                auto plane = std::make_shared<std::vector<float>>(g.plane->size());
                for (int32_t y = 0; y < g.at.h; ++y)
                    for (int32_t x = 0; x < g.at.w; ++x)
                    {
                        size_t const k = size_t(y) * g.at.w + x;
                        float const own = float(WeightAt(g, Away(g, g.at.x + x, g.at.y + y))), left = (*g.plane)[k];
                        int32_t const u = g.at.x + x - m.at.x, v = g.at.y + y - m.at.y;
                        float const now = !m.plane ? own : u >= 0 && v >= 0 && u < m.at.w && v < m.at.h ? (*m.plane)[size_t(v) * m.at.w + u] : 0;
                        (*plane)[k] = left == own ? now : own > 0 ? now * (left / own) : 0;
                    }
                m.at = g.at, m.plane = std::move(plane);
            }
        }

        // Beyond the middle of a head only what really changed is laid on: the picture keeps its own background. `under`: the picture under the window
        void KeepGround(LayFit& fit, float const* under, size_t stride, int32_t scale, PixelSize size)
        {
            constexpr double kSame = 4 / 255.0, kOther = 6 / 255.0; // so far apart nothing has changed; and so much more: all has
            constexpr double kMiddle = 0.75, kMiddleSoft = 0.25;    // the middle, which is always drawn, and how soft it ends
            int32_t const w = fit.at.w, h = fit.at.h, k = scale / 2;
            std::vector<float> plain, change;
            plain.reserve(size_t(w) * h * 3);
            for (int32_t y = 0; y < h; ++y) plain.insert(plain.end(), under + size_t(y) * stride, under + size_t(y) * stride + size_t(w) * 3);
            change = plain;
            LayFit full = fit;
            LayMask one;
            one.at = fit.at, one.plane = std::make_shared<std::vector<float> const>(size_t(w) * h, 1.0f);
            full.masks = {one}, full.deep = false;
            LayOptions alone;
            alone.threads = 1;
            LayOn(change.data(), size_t(w) * 3, fit.at, size, {full}, alone);
            for (size_t i = 0; i < change.size(); ++i) change[i] -= plain[i];
            change = GaussFiltered(change, w, h, 2.5 * k, 3, 0, 0);
            std::vector<float> much(size_t(w) * h), wide(much.size());
            for (size_t i = 0; i < much.size(); ++i)
                much[i] = float(std::clamp((std::max({std::abs(change[3 * i]), std::abs(change[3 * i + 1]), std::abs(change[3 * i + 2])}) - kSame) / kOther, 0.0, 1.0));
            // The largest within 2 pixels (4 at 4x) each way, then soft
            int32_t const r = 2 * k;
            for (int32_t y = 0; y < h; ++y)
                for (int32_t x = 0; x < w; ++x)
                {
                    float most = 0;
                    for (int32_t i = std::max(0, x - r); i <= std::min(w - 1, x + r); ++i) most = std::max(most, much[size_t(y) * w + i]);
                    wide[size_t(y) * w + x] = most;
                }
            for (int32_t y = 0; y < h; ++y)
                for (int32_t x = 0; x < w; ++x)
                {
                    float most = 0;
                    for (int32_t i = std::max(0, y - r); i <= std::min(h - 1, y + r); ++i) most = std::max(most, wide[size_t(i) * w + x]);
                    much[size_t(y) * w + x] = most;
                }
            much = GaussFiltered(much, w, h, 2.0 * k, 1, 0, 0);
            for (LayMask& m : fit.masks)
            {
                m.at = BoxOf(m, m.none, fit.at);
                auto plane = std::make_shared<std::vector<float>>();
                plane->reserve(size_t(m.at.w) * m.at.h);
                for (int32_t y = m.at.y; y < m.at.y + m.at.h; ++y)
                    for (int32_t x = m.at.x; x < m.at.x + m.at.w; ++x)
                    {
                        double const d = Away(m, x, y), middle = std::clamp((kMiddle - d) / kMiddleSoft, 0.0, 1.0);
                        plane->push_back(float(WeightAt(m, d) * std::max(double(much[size_t(y - fit.at.y) * w + (x - fit.at.x)]), middle)));
                    }
                m.plane = std::move(plane);
            }
        }

        // How much of each band of the noise a head needs to have the grain of what is around it. `edges`: and how much its soft edge. Of a head alone both are measured at the
        // same places before and after. In the picture tiny faces of a crowd are broken up, which would be taken for grain: inside, they go by what is around.
        void FillGrain(LayFit& fit, std::vector<Head> const& heads, std::vector<HeadBox> const& boxes, int32_t scale, PixelSize size, PlainPart const& plain, PixelRect const& part, bool edges)
        {
            FloatImage before;
            before.w = part.w, before.h = part.h;
            before.px.reserve(size_t(part.w) * part.h * 3);
            for (int32_t y = 0; y < part.h; ++y)
            {
                float const* const row = plain.rgb + size_t(part.y - plain.at.y + y) * plain.stride + size_t(part.x - plain.at.x) * 3;
                before.px.insert(before.px.end(), row, row + size_t(part.w) * 3);
            }
            FloatImage laid = before;
            LayOptions alone;
            alone.threads = 1;
            LayOn(laid.px.data(), size_t(part.w) * 3, part, size, {fit}, alone);
            PixelRect const all{0, 0, part.w, part.h};
            auto const had = BandsOf(LightOf(before, all).v, part.w, part.h), has = BandsOf(LightOf(laid, all).v, part.w, part.h);
            std::vector<std::vector<float>> noise(kGrainBands);
            for (size_t b = 0; b < kGrainBands; ++b)
                for (int32_t y = 0; y < part.h; ++y)
                    for (int32_t x = 0; x < part.w; ++x) noise[b].push_back(GrainNoise(b, part.x + x, part.y + y));
            GrainRule const rule = RuleFor(scale);
            for (Head const& head : heads)
            {
                std::array<float, kGrainBands> gain{};
                auto const square = [&](double half) {
                    half *= head.height;
                    double const x = head.cx - part.x, y = head.cy - part.y;
                    return Within(int32_t(std::floor(x - half)), int32_t(std::floor(y - half)), int32_t(std::floor(x + half)), int32_t(std::floor(y + half)), all);
                };
                PixelRect const around = square(rule.around), inside = square(rule.inside);
                if (int64_t(around.w) * around.h >= 100 && int64_t(inside.w) * inside.h >= 64)
                    for (size_t b = 0; b < kGrainBands; ++b)
                    {
                        double p = Calm(had[b], part.w, part.h, around, rule.calm);
                        if (rule.careful) p = std::min(p, Calm(had[b], part.w, part.h, inside, rule.calm));
                        double const m = Calm(has[b], part.w, part.h, inside, rule.calm);
                        double const n = Calm(noise[b], part.w, part.h, around, rule.calm);
                        if (p > m && n > 0) gain[b] = float(std::sqrt(p * p - m * m) / n);
                        if (rule.careful && b > 0) gain[b] = std::min(gain[b], gain[b - 1]);
                    }
                fit.grain.push_back(gain);
            }
            if (!edges) return;
            // What mixing old and new grain leaves to be filled
            std::vector<float> weight(size_t(part.w) * part.h);
            for (LayMask const& m : fit.masks)
            {
                PixelRect const b = m.plane ? m.at : BoxOf(m, m.none, part);
                for (int32_t y = b.y; y < b.y + b.h; ++y)
                    for (int32_t x = b.x; x < b.x + b.w; ++x)
                        weight[size_t(y - part.y) * part.w + (x - part.x)] += m.plane ? (*m.plane)[size_t(y - b.y) * b.w + (x - b.x)] : float(WeightAt(m, Away(m, x, y)));
            }
            std::vector<std::vector<float>> filled = noise;
            for (size_t i = 0; i < weight.size(); ++i)
            {
                float const w = std::min(weight[i], 1.0f), lacks = std::sqrt(w * (2 - w));
                for (auto& band : filled) band[i] *= lacks;
            }
            for (size_t i = 0; i < fit.masks.size(); ++i)
            {
                LayMask const& m = fit.masks[i];
                auto const measure = [&](double from, double to) {
                    std::array<float, kGrainBands> gain{};
                    PixelRect b = BoxOf(m, to, part);
                    std::vector<bool> zone;
                    for (int32_t y = b.y; y < b.y + b.h; ++y)
                        for (int32_t x = b.x; x < b.x + b.w; ++x)
                        {
                            double const d = Away(m, x, y);
                            zone.push_back(d > from && d < to);
                        }
                    if (std::count(zone.begin(), zone.end(), true) < 64) return gain;
                    b.x -= part.x, b.y -= part.y;
                    for (size_t k = 0; k < kGrainBands; ++k)
                    {
                        auto const calm = [&](std::vector<float> const& band) { return Calm(band, part.w, part.h, b, kZoneCalm, &zone); };
                        constexpr double kLeast = 0.05; // of the noise
                        double const p = calm(had[k]), now = calm(has[k]);
                        if (p > now) // where little is laid on there is hardly any to be filled: not more than all of the picture's
                            gain[k] = float(std::min(std::sqrt(p * p - now * now) / std::max(calm(filled[k]), kLeast), p / std::max(calm(noise[k]), kLeast)));
                        if (k > 0) gain[k] = std::min(gain[k], gain[k - 1]);
                    }
                    return gain;
                };
                if (!boxes[i].crowd) fit.grain[i] = measure(-1, kInsideTo);
                fit.edgeGrain.push_back(measure(kRingFrom, kRingTo));
            }
        }

        // How much of each band of the noise a stroke's place needs to be as grainy as the picture was there: measured before and after, where the stroke is
        // more than half. All of it goes onto the mix, so that the soft edge has it too (LayFit::edgeGrain).
        void FillGrain(LayFit& fit, PixelSize size, PlainPart const& plain, PixelRect const& part)
        {
            LayMask const& m = fit.masks.at(0);
            FloatImage before;
            before.w = part.w, before.h = part.h;
            before.px.reserve(size_t(part.w) * part.h * 3);
            for (int32_t y = 0; y < part.h; ++y)
            {
                float const* const row = plain.rgb + size_t(part.y - plain.at.y + y) * plain.stride + size_t(part.x - plain.at.x) * 3;
                before.px.insert(before.px.end(), row, row + size_t(part.w) * 3);
            }
            FloatImage laid = before;
            LayOptions alone;
            alone.threads = 1;
            LayOn(laid.px.data(), size_t(part.w) * 3, part, size, {fit}, alone);
            PixelRect const all{0, 0, part.w, part.h}, b{m.at.x - part.x, m.at.y - part.y, m.at.w, m.at.h};
            auto const had = BandsOf(LightOf(before, all).v, part.w, part.h), has = BandsOf(LightOf(laid, all).v, part.w, part.h);
            std::vector<bool> zone;
            for (float const w : *m.plane) zone.push_back(w > 0.5f);
            std::array<float, kGrainBands> gain{};
            if (std::count(zone.begin(), zone.end(), true) >= 64)
                for (size_t k = 0; k < kGrainBands; ++k)
                {
                    std::vector<float> filled(size_t(part.w) * part.h);
                    for (int32_t y = 0; y < b.h; ++y)
                        for (int32_t x = 0; x < b.w; ++x)
                        {
                            float const w = std::min((*m.plane)[size_t(y) * b.w + x], 1.0f);
                            filled[size_t(b.y + y) * part.w + (b.x + x)] = std::sqrt(w * (2 - w)) * GrainNoise(k, m.at.x + x, m.at.y + y);
                        }
                    auto const calm = [&](std::vector<float> const& band) { return Calm(band, part.w, part.h, b, kZoneCalm, &zone); };
                    double const p = calm(had[k]), now = calm(has[k]);
                    if (p > now) gain[k] = float(std::sqrt(p * p - now * now) / std::max(calm(filled), 0.05));
                    if (k > 0) gain[k] = std::min(gain[k], gain[k - 1]);
                }
            fit.grain = {gain}, fit.edgeGrain = {gain};
        }

        std::vector<uint16_t> Deep(FloatImage const& image)
        {
            std::vector<uint16_t> out;
            out.reserve(image.px.size());
            for (float const v : image.px) out.push_back(uint16_t(std::clamp(v, 0.0f, 1.0f) * 65535 + 0.5f));
            return out;
        }
    }

    srup_job_settings DrawingOf(srup_job_settings settings, float timestep)
    {
        settings.scale = 1;
        settings.timestep = timestep;
        return settings;
    }

    PixelRect SourcePart(PixelRect const& cut, PixelSize photo)
    {
        int32_t const s = kSourceScale;
        return Within(cut.x * s - kEnlargeReach, cut.y * s - kEnlargeReach, (cut.x + cut.w) * s + kEnlargeReach, (cut.y + cut.h) * s + kEnlargeReach,
                      {0, 0, int32_t(photo.w) * s, int32_t(photo.h) * s});
    }

    std::vector<uint8_t> EnlargedSource(std::vector<uint8_t> const& part, PixelRect const& at, PixelRect const& cut)
    {
        int32_t const s = kSourceScale;
        return CutOut(part.data(), {uint32_t(at.w), uint32_t(at.h)}, {cut.x * s - at.x, cut.y * s - at.y, cut.w * s, cut.h * s}, kSourceSteps.enlarge);
    }

    std::vector<int32_t> SourceTiles(srup_grid const& grid, PixelRect const& cut, PixelSize photo, decltype(&srup_grid_tile) tile)
    {
        PixelRect const at = SourcePart(cut, photo);
        std::vector<int32_t> out;
        for (int32_t i = 0; i < grid.tile_count; ++i)
        {
            srup_tile_info t{};
            t.size = sizeof(t);
            if (tile(&grid, i, 0, &t) != SRUP_OK) continue;
            srup_rect const& v = t.visible;
            if (v.x < at.x + at.w + kBlendReach && at.x - kBlendReach < v.x + v.width && v.y < at.y + at.h + kBlendReach && at.y - kBlendReach < v.y + v.height) out.push_back(i);
        }
        return out;
    }

    RedrawKey KeyOfTiles(uint8_t const* rgb, PixelSize photo, PixelRect const& cut, srup_grid const& grid, std::wstring const& settings, decltype(&srup_grid_tile) tile)
    {
        int32_t x0 = cut.x, y0 = cut.y, x1 = cut.x + cut.w, y1 = cut.y + cut.h;
        for (int32_t const i : SourceTiles(grid, cut, photo, tile))
        {
            srup_tile_info t{};
            t.size = sizeof(t);
            tile(&grid, i, 0, &t);
            int32_t const s = kSourceScale;
            x0 = std::min(x0, t.visible.x / s), y0 = std::min(y0, t.visible.y / s);
            x1 = std::max(x1, (t.visible.x + t.visible.width + s - 1) / s), y1 = std::max(y1, (t.visible.y + t.visible.height + s - 1) / s);
        }
        PixelRect const seen = Within(x0, y0, x1, y1, {0, 0, int32_t(photo.w), int32_t(photo.h)}); // (KeyOf adds what an enlargement reads beside it)
        std::wstring made = L"|upscaled";
        for (int32_t const v : {cut.x, cut.y, cut.w, cut.h}) made += L"," + std::to_wstring(v);
        return KeyOf(rgb, photo, seen, RedrawMethod::Faithful, 2, settings + made);
    }

    RedrawKey KeyOfSource(std::vector<uint8_t> const& part, PixelRect const& cut, PixelSize photo, std::wstring const& settings)
    {
        PixelRect const at = SourcePart(cut, photo);
        std::wstring made = L"|upscaled";
        for (int32_t const v : {cut.x, cut.y, cut.w, cut.h, int32_t(photo.w), int32_t(photo.h)}) made += L"," + std::to_wstring(v);
        return KeyOf(part.data(), {uint32_t(at.w), uint32_t(at.h)}, {0, 0, at.w, at.h}, RedrawMethod::Faithful, kSourceScale, settings + made);
    }

    double KeepDrawing(FloatImage const& large, std::vector<uint8_t> const& part, PixelRect const& at, PixelRect const& cut, int32_t scale, RedrawnCut& out)
    {
        FloatImage four = Reduced(large, kSourceSteps.enlarge);
        out.picture = Reduced(four, kSourceScale / 2);
        double const share = FineShare(out.picture);
        out.haze = share < kHazeShare;
        if (scale == kSourceScale)
        {
            out.picture = std::move(four);
            return share;
        }
        out.fine = Deep(four);
        int32_t const s = kSourceScale, x = cut.x * s - at.x, y = cut.y * s - at.y;
        for (int32_t row = 0; row < cut.h * s; ++row)
        {
            uint8_t const* const p = part.data() + (size_t(y + row) * at.w + x) * 3;
            out.source.insert(out.source.end(), p, p + size_t(cut.w) * s * 3);
        }
        return share;
    }

    PixelRect FinishPart(RedrawPlace const& place, int32_t scale, PixelSize size)
    {
        PixelRect const at = WindowAt(place, scale);
        int32_t around = 0;
        if (place.upscaled)
        {
            constexpr int32_t kBand = 11 + 3; // of the broadest blur, and of the mean square
            around = kBand;
            for (HeadBox const& h : place.heads)
            {
                Head const head = HeadIn(h, scale);
                double const half = RuleFor(scale).around * head.height;
                double const past = std::max({at.x - (head.cx - half), at.y - (head.cy - half), head.cx + half - (at.x + at.w), head.cy + half - (at.y + at.h), 0.0});
                around = std::max(around, int32_t(std::ceil(std::min(past, 512.0))) + kBand);
            }
        }
        return Within(at.x - around, at.y - around, at.x + at.w + around, at.y + at.h + around, {0, 0, int32_t(size.w), int32_t(size.h)});
    }

    std::optional<LayFit> FitFaces(RedrawPlace const& place, RedrawnCutPtr const& drawn, int32_t scale, PixelSize size, PlainPart const& plain, FaceSteps const& steps)
    {
        std::optional<LayWindow> window = WindowOf(place, drawn, scale);
        if (!window) return std::nullopt;
        window->whole = steps.whole;
        PixelRect const& at = window->at;
        float const* const under = plain.rgb + size_t(at.y - plain.at.y) * plain.stride + size_t(at.x - plain.at.x) * 3;
        if (!place.upscaled) return FitWindow(*window, under, plain.stride);
        if (!place.Found()) // a stroke: by its own shape. The user points at this place, so nothing of it is left as it was, or made softer
        {
            PixelRect const& own = window->masks.at(0).at;
            int32_t const more = 8 * scale, x = own.x - at.x, y = own.y - at.y;
            if (steps.rows)
                if (auto even = WithoutRows(*window->redrawn, under, plain.stride, Within(x - more, y - more, x + own.w + more, y + own.h + more, {0, 0, at.w, at.h}), scale))
                    window->redrawn = std::move(even);
            LayFit fit = FitWindow(*window, under, plain.stride);
            if (steps.grain) FillGrain(fit, size, plain, FinishPart(place, scale, size));
            return fit;
        }
        std::vector<Head> heads; // one for each mask
        std::vector<HeadBox> boxes;
        for (HeadBox const& h : place.heads)
            if (LiesIn(h, place.cut, place.input)) heads.push_back(HeadIn(h, scale)), boxes.push_back(h);
        if (steps.softness)
        {
            int32_t const s = kSourceScale;
            FloatImage four, source;
            source.w = place.cut.w * s, source.h = place.cut.h * s;
            source.px.reserve(size_t(source.w) * source.h * 3);
            if (scale == s)
                for (int32_t y = 0; y < source.h; ++y) source.px.insert(source.px.end(), under + size_t(y) * plain.stride, under + size_t(y) * plain.stride + size_t(source.w) * 3);
            else
            {
                four.w = source.w, four.h = source.h;
                for (uint16_t const v : drawn->fine) four.px.push_back(float(v) / 65535);
                for (uint8_t const v : drawn->source) source.px.push_back(float(v) / 255);
            }
            FloatImage const& picture = scale == s ? drawn->picture : four;
            if (picture.px.size() == source.px.size())
            {
                std::vector<LayMask> ellipses;
                std::vector<Head> large;
                for (HeadBox const& h : boxes)
                {
                    LayMask m = HeadMask(h.x0 * s, h.y0 * s, h.x1 * s, h.y1 * s);
                    Head head = HeadIn(h, s);
                    m.cx -= place.cut.x * s, m.cy -= place.cut.y * s, head.cx -= place.cut.x * s, head.cy -= place.cut.y * s;
                    ellipses.push_back(m), large.push_back(head);
                }
                FloatImage soft = TakesSoftness(picture, source, ellipses, large);
                window->redrawn = std::make_shared<FloatImage const>(scale == s ? std::move(soft) : Reduced(soft, s / scale));
            }
        }
        bool const parts = !steps.whole; // else all of the window is laid on, as it is
        if (steps.rows && parts)
            if (auto even = WithoutRows(*window->redrawn, under, plain.stride, window->masks, at, scale)) window->redrawn = std::move(even);
        LayFit fit = FitWindow(*window, under, plain.stride);
        std::vector<LayMask> const given = fit.masks; // a stroke changes nothing in the rest of a face: so all is measured without its hole
        for (LayMask& m : fit.masks)
            if (m.rx > 0) m.plane = nullptr, m.at = {};
        if (steps.ground && parts) KeepGround(fit, under, plain.stride, scale, size);
        if (steps.grain && heads.size() == fit.masks.size()) FillGrain(fit, heads, boxes, scale, size, plain, FinishPart(place, scale, size), parts);
        CutHoles(fit, given);
        return fit;
    }
}
