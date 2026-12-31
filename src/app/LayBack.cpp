#include "LayBack.h"

#include "Team.h"

#include <emmintrin.h> // four at a time: every x64 processor has it, so the outcome is the same everywhere

#include <algorithm>
#include <cmath>
#include <cstring>
#include <tuple>

namespace srup_app
{
    namespace
    {
        // Weights are whole multiples of this: sums of them have no rounding, whatever their order.
        constexpr float kWeightStep = 1.0f / 65536;
        constexpr int32_t kRows = 16; // of the result, for one thread at a time

        int32_t Right(PixelRect const& r) { return r.x + r.w; }
        int32_t Bottom(PixelRect const& r) { return r.y + r.h; }
        PixelRect Common(PixelRect const& a, PixelRect const& b)
        {
            int32_t const x = std::max(a.x, b.x), y = std::max(a.y, b.y), x1 = std::min(Right(a), Right(b)), y1 = std::min(Bottom(a), Bottom(b));
            return x < x1 && y < y1 ? PixelRect{x, y, x1 - x, y1 - y} : PixelRect{};
        }
        PixelRect Union(PixelRect const& a, PixelRect const& b)
        {
            if (!a.w) return b;
            if (!b.w) return a;
            int32_t const x = std::min(a.x, b.x), y = std::min(a.y, b.y);
            return {x, y, std::max(Right(a), Right(b)) - x, std::max(Bottom(a), Bottom(b)) - y};
        }

        // The pixels an ellipse may touch
        PixelRect Bounds(LayMask const& m)
        {
            if (m.plane) return m.at;
            if (!(m.rx > 0) || !(m.ry > 0) || !(m.none > 0)) return {};
            double const far = 1e9, w = m.rx * m.none, h = m.ry * m.none;
            auto const low = [&](double v) { return static_cast<int32_t>(std::floor(std::clamp(v, -far, far))); };
            auto const high = [&](double v) { return static_cast<int32_t>(std::ceil(std::clamp(v, -far, far))); };
            int32_t const x = low(m.cx - w), y = low(m.cy - h);
            return {x, y, high(m.cx + w) - x, high(m.cy + h) - y};
        }

        __m128 Rounded(__m128 weight) // held to 0..1, in whole steps
        {
            __m128 const held = _mm_min_ps(_mm_max_ps(weight, _mm_setzero_ps()), _mm_set1_ps(1));
            return _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtps_epi32(_mm_mul_ps(held, _mm_set1_ps(1 / kWeightStep)))), _mm_set1_ps(kWeightStep));
        }

        // Adds the weights of one row of a mask, of the pixels x0..x1, to `to`, whose first value is that of x0; up to 3 values more are written.
        void AddMask(LayMask const& m, int32_t y, int32_t x0, int32_t x1, float* to)
        {
            if (m.plane)
            {
                float const* const from = m.plane->data() + size_t(y - m.at.y) * m.at.w + (x0 - m.at.x);
                int32_t const n = x1 - x0;
                int32_t i = 0;
                for (; i + 4 <= n; i += 4) _mm_storeu_ps(to + i, _mm_add_ps(_mm_loadu_ps(to + i), Rounded(_mm_loadu_ps(from + i))));
                for (; i < n; ++i) _mm_store_ss(to + i, _mm_add_ss(_mm_load_ss(to + i), Rounded(_mm_load_ss(from + i))));
                return;
            }
            // The same for a pixel wherever the row begins: each has its place from its own x.
            double const dy = (y + 0.5 - m.cy) / m.ry, fall = std::max(m.none - m.full, 1e-6);
            __m128 const across = _mm_set1_ps(static_cast<float>(1 / m.rx)), off = _mm_set1_ps(static_cast<float>((0.5 - m.cx) / m.rx)),
                         up = _mm_set1_ps(static_cast<float>(dy * dy)), none = _mm_set1_ps(static_cast<float>(m.none / fall)),
                         steep = _mm_set1_ps(static_cast<float>(1 / fall));
            __m128i const four = _mm_set1_epi32(4);
            __m128i x = _mm_add_epi32(_mm_set1_epi32(x0), _mm_setr_epi32(0, 1, 2, 3));
            for (int32_t i = 0; i < x1 - x0; i += 4, x = _mm_add_epi32(x, four))
            {
                __m128 const dx = _mm_add_ps(_mm_mul_ps(_mm_cvtepi32_ps(x), across), off);
                __m128 const d = _mm_sqrt_ps(_mm_add_ps(_mm_mul_ps(dx, dx), up));
                __m128 weight = Rounded(_mm_sub_ps(none, _mm_mul_ps(d, steep)));
                if (i + 4 > x1 - x0) // nothing for the pixels after the last one
                    weight = _mm_and_ps(weight, _mm_castsi128_ps(_mm_cmplt_epi32(x, _mm_set1_epi32(x1))));
                _mm_storeu_ps(to + i, _mm_add_ps(_mm_loadu_ps(to + i), weight));
            }
        }

        // An order that depends on nothing but what the windows are
        int Compare(void const* a, void const* b, size_t bytes) { return a == b || !bytes ? 0 : std::memcmp(a, b, bytes); }
        template <typename T>
        int CompareAll(std::vector<T> const& a, std::vector<T> const& b)
        {
            if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
            return Compare(a.data(), b.data(), a.size() * sizeof(T));
        }
        int Compare(LayMask const& a, LayMask const& b)
        {
            auto const key = [](LayMask const& m) { return std::tuple(m.cx, m.cy, m.rx, m.ry, m.full, m.none, m.at.x, m.at.y, m.at.w, m.at.h, m.plane != nullptr); };
            if (key(a) != key(b)) return key(a) < key(b) ? -1 : 1;
            return a.plane ? CompareAll(*a.plane, *b.plane) : 0;
        }
        bool Before(LayFit const& a, LayFit const& b)
        {
            auto const key = [](LayFit const& f) { return std::tuple(f.at.y, f.at.x, f.at.h, f.at.w, f.deep, f.whole, f.step, f.masks.size()); };
            if (key(a) != key(b)) return key(a) < key(b);
            if (int const c = CompareAll(a.redrawn->px, b.redrawn->px)) return c < 0;
            if (int const c = CompareAll(a.tones, b.tones)) return c < 0;
            auto const sorted = [](std::vector<LayMask> const& masks) {
                std::vector<LayMask const*> out;
                for (LayMask const& m : masks) out.push_back(&m);
                std::sort(out.begin(), out.end(), [](LayMask const* x, LayMask const* y) { return Compare(*x, *y) < 0; });
                return out;
            };
            auto const ma = sorted(a.masks), mb = sorted(b.masks);
            for (size_t i = 0; i < ma.size(); ++i)
                if (int const c = Compare(*ma[i], *mb[i])) return c < 0;
            return false;
        }

        // Where no whole window lies, in rectangles: what the soft edge keeps away from
        std::vector<PixelRect> Gaps(std::vector<LayFit const*> const& whole, PixelSize size)
        {
            int32_t const w = static_cast<int32_t>(size.w), h = static_cast<int32_t>(size.h);
            std::vector<PixelRect> windows, out;
            std::vector<int32_t> ys{0, h};
            for (LayFit const* f : whole)
            {
                PixelRect const r = Common(f->at, {0, 0, w, h});
                if (!r.w) continue;
                windows.push_back(r), ys.push_back(r.y), ys.push_back(Bottom(r));
            }
            std::sort(ys.begin(), ys.end());
            ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
            std::sort(windows.begin(), windows.end(), [](PixelRect const& a, PixelRect const& b) { return a.x < b.x; });
            for (size_t i = 0; i + 1 < ys.size(); ++i)
            {
                int32_t x = 0;
                auto const gap = [&](int32_t to) {
                    if (to <= x) return;
                    for (size_t k = out.size(); k-- > 0 && Bottom(out[k]) >= ys[i];) // the one above goes on
                        if (Bottom(out[k]) == ys[i] && out[k].x == x && out[k].w == to - x)
                        {
                            out[k].h += ys[i + 1] - ys[i];
                            return;
                        }
                    out.push_back({x, ys[i], to - x, ys[i + 1] - ys[i]});
                };
                for (PixelRect const& r : windows)
                    if (r.y <= ys[i] && Bottom(r) > ys[i]) gap(r.x), x = std::max(x, Right(r));
                gap(w);
            }
            return out;
        }

        struct Tones // the way from a window's few tones to its pixels along one side
        {
            std::vector<int32_t> cell;
            std::vector<float> share; // of the next cell
            Tones(int32_t pixels, int32_t step) : cell(size_t(pixels)), share(size_t(pixels))
            {
                for (int32_t i = 0; i < pixels; ++i)
                {
                    double const at = (i + 0.5) / step + 0.5; // the first cell lies outside
                    cell[size_t(i)] = static_cast<int32_t>(at);
                    share[size_t(i)] = static_cast<float>(at - cell[size_t(i)]);
                }
            }
        };

        struct RowScratch
        {
            std::vector<float> sum, change, mine, tones, pixels, whole, wholeChange, soft, parts, most, one, far, edge, edges;
            std::vector<size_t> gain; // which mask's, and 1 more; 0: none
        };
    }

    std::vector<float> GaussFiltered(std::vector<float> const& from, int32_t w, int32_t h, double sigma, int32_t channels, int acrossOrder, int downOrder)
    {
        return srup::gauss_filtered(from, w, h, sigma, channels, acrossOrder, downOrder);
    }

    float GrainNoise(size_t band, int32_t x, int32_t y) { return srup::grain_noise(band, x, y); }

    LayMask HeadMask(double x0, double y0, double x1, double y1)
    {
        LayMask m;
        m.cx = (x0 + x1) / 2, m.cy = (y0 + y1) / 2, m.rx = 0.62 * (x1 - x0), m.ry = 0.62 * (y1 - y0);
        return m;
    }

    PixelRect LayReach(LayWindow const& window, double edge)
    {
        if (window.whole)
        {
            int32_t const far = static_cast<int32_t>(std::ceil(std::max(edge, 0.0)));
            return {window.at.x - far, window.at.y - far, window.at.w + 2 * far, window.at.h + 2 * far};
        }
        PixelRect all;
        for (LayMask const& m : window.masks) all = Union(all, Common(Bounds(m), window.at));
        return all;
    }

    namespace
    {
    // The broad part of a picture of w x h pixels, into `fit`. row(y, to): its rows.
    template <typename Row> void Broad(LayFit& fit, int32_t w, int32_t h, double wanted, Row const& picture)
    {
        // The blur is wide beside a pixel: means of `step` pixels are blurred and drawn out again. Both of these blur a little, too, which the
        // blur between them makes up for.
        int32_t const step = std::max(1, static_cast<int32_t>(wanted / 3));
        double between = 0;
        for (int32_t i = 0; i < step; ++i)
        {
            double const at = (i + 0.5) / step + 0.5, share = at - std::floor(at);
            between += share * (1 - share) * step;
        }
        double const own = wanted * wanted - (step * step - 1) / 12.0 - between, sigma = std::sqrt(std::max(own, 0.0)) / step;
        int32_t const cw = (w + step - 1) / step + 2, ch = (h + step - 1) / step + 2, reach = std::max(1, static_cast<int32_t>(4 * sigma + 0.5));
        fit.step = step, fit.w = cw, fit.h = ch;

        // The means, with a cell of the outermost pixels repeated on each side
        size_t const cells = size_t(cw) * 3;
        std::vector<float> small(cells * ch), row(size_t(w) * 3), sum(cells);
        float const share = 1.0f / (float(step) * step);
        for (int32_t cy = 0; cy < ch; ++cy)
        {
            std::fill(sum.begin(), sum.end(), 0.0f);
            for (int32_t k = 0; k < step; ++k)
            {
                int32_t const y = std::clamp((cy - 1) * step + k, 0, h - 1);
                picture(y, row.data());
                for (int32_t cx = 0; cx < cw; ++cx)
                    for (int32_t j = 0; j < step; ++j)
                    {
                        float const* const p = row.data() + size_t(std::clamp((cx - 1) * step + j, 0, w - 1)) * 3;
                        float* const s = sum.data() + size_t(cx) * 3;
                        s[0] += p[0], s[1] += p[1], s[2] += p[2];
                    }
                if (cy == 0 || (cy - 1) * step >= h - 1) // the same row `step` times
                {
                    for (float& s : sum) s *= float(step);
                    break;
                }
            }
            float* const to = small.data() + size_t(cy) * cells;
            for (size_t i = 0; i < cells; ++i) to[i] = sum[i] * share;
        }

        std::vector<float> weights(size_t(reach) + 1);
        double all = 0;
        for (int32_t i = 0; i <= reach; ++i) all += (i ? 2 : 1) * (weights[size_t(i)] = static_cast<float>(sigma > 0 ? std::exp(-0.5 * i * i / (sigma * sigma)) : i == 0));
        for (float& v : weights) v = static_cast<float>(v / all);
        // Down, then across
        std::vector<float> down(cells * ch), wide(cells + size_t(reach) * 6);
        for (int32_t y = 0; y < ch; ++y)
        {
            float* const to = down.data() + size_t(y) * cells;
            float const* const middle = small.data() + size_t(y) * cells;
            for (size_t i = 0; i < cells; ++i) to[i] = middle[i] * weights[0];
            for (int32_t k = 1; k <= reach; ++k)
            {
                float const *const a = small.data() + size_t(std::max(y - k, 0)) * cells, *const b = small.data() + size_t(std::min(y + k, ch - 1)) * cells;
                float const v = weights[size_t(k)];
                for (size_t i = 0; i < cells; ++i) to[i] += v * (a[i] + b[i]);
            }
        }
        fit.tones.resize(cells * ch);
        for (int32_t y = 0; y < ch; ++y)
        {
            float const* const from = down.data() + size_t(y) * cells;
            float* const middle = wide.data() + size_t(reach) * 3;
            std::memcpy(middle, from, cells * sizeof(float));
            for (int32_t k = 1; k <= reach; ++k)
                for (int c = 0; c < 3; ++c) *(middle - size_t(k) * 3 + c) = from[c], middle[cells + size_t(k - 1) * 3 + c] = from[cells - 3 + c];
            float* const to = fit.tones.data() + size_t(y) * cells;
            for (size_t i = 0; i < cells; ++i) to[i] = middle[i] * weights[0];
            for (int32_t k = 1; k <= reach; ++k)
            {
                float const *const a = middle - size_t(k) * 3, *const b = middle + size_t(k) * 3;
                float const v = weights[size_t(k)];
                for (size_t i = 0; i < cells; ++i) to[i] += v * (a[i] + b[i]);
            }
        }
    }
    }

    LayFit FitWindow(LayWindow const& window, float const* normal, size_t stride)
    {
        LayFit fit;
        fit.at = window.at, fit.redrawn = window.redrawn, fit.masks = window.masks, fit.deep = window.deep, fit.whole = window.whole;
        int32_t const w = window.at.w, h = window.at.h;
        if (!(window.sigma > 0) || w <= 0 || h <= 0) return fit;
        auto const difference = [&](int32_t y, float* to) {
            float const *const n = normal + size_t(y) * stride, *const r = window.redrawn->Row(y);
            for (size_t i = 0; i < size_t(w) * 3; ++i) to[i] = n[i] - r[i];
        };
        if (!(window.color > 0) || window.color >= window.sigma)
        {
            Broad(fit, w, h, window.sigma, difference);
            return fit;
        }
        auto const light = [](float const* p) { return 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2]; };
        LayFit tones;
        Broad(tones, w, h, window.sigma, [&](int32_t y, float* to) {
            difference(y, to);
            for (float *p = to, *end = to + size_t(w) * 3; p < end; p += 3) p[0] = p[1] = p[2] = light(p);
        });
        Broad(fit, w, h, window.color, [&](int32_t y, float* to) {
            difference(y, to);
            for (float *p = to, *end = to + size_t(w) * 3; p < end; p += 3)
            {
                float const v = light(p);
                p[0] -= v, p[1] -= v, p[2] -= v;
            }
        });
        // Both in one: the tones, at the middles of the finer cells
        auto const place = [&](int32_t cell, int32_t cells) { return std::clamp(((cell - 0.5) * fit.step) / tones.step + 0.5, 0.0, cells - 1.0); };
        for (int32_t y = 0; y < fit.h; ++y)
        {
            double const v = place(y, tones.h);
            int32_t const cy = std::min(static_cast<int32_t>(v), tones.h - 2);
            float const ty = static_cast<float>(v - cy);
            for (int32_t x = 0; x < fit.w; ++x)
            {
                double const u = place(x, tones.w);
                int32_t const cx = std::min(static_cast<int32_t>(u), tones.w - 2);
                float const tx = static_cast<float>(u - cx), *const p = tones.tones.data() + (size_t(cy) * tones.w + cx) * 3, *const q = p + size_t(tones.w) * 3;
                float const above = p[0] + tx * (p[3] - p[0]), below = q[0] + tx * (q[3] - q[0]), tone = above + ty * (below - above);
                float* const to = fit.tones.data() + (size_t(y) * fit.w + x) * 3;
                to[0] += tone, to[1] += tone, to[2] += tone;
            }
        }
        return fit;
    }

    namespace
    {
        void LayRows(Team& team, float* rgb, size_t stride, PixelRect const& piece, PixelSize size, std::vector<LayFit> const& fits, double edge)
        {
            PixelRect const seen = Common(piece, {0, 0, static_cast<int32_t>(size.w), static_cast<int32_t>(size.h)});
            if (!seen.w) return;
            // Always in the same order: sums of floats depend on it
            std::vector<LayFit const*> order, whole;
            for (LayFit const& f : fits)
                if (f.redrawn && f.at.w > 0 && f.at.h > 0) order.push_back(&f);
            std::sort(order.begin(), order.end(), [](LayFit const* a, LayFit const* b) { return Before(*a, *b); });
            for (LayFit const* f : order)
                if (f->whole) whole.push_back(f);
            std::vector<PixelRect> const gaps = whole.empty() ? std::vector<PixelRect>{} : Gaps(whole, size);
            edge = std::max(edge, 1e-3);

            struct Part // of a window, with what is the same for all of its rows
            {
                LayFit const* fit;
                PixelRect seen;
                Tones across, down;
                std::vector<std::pair<LayMask const*, PixelRect>> masks;
            };
            std::vector<Part> parts;
            for (LayFit const* f : order)
            {
                PixelRect const r = Common(f->at, seen);
                if (!r.w) continue;
                Part p{f, r, Tones(f->tones.empty() ? 0 : f->at.w, std::max(f->step, 1)), Tones(f->tones.empty() ? 0 : f->at.h, std::max(f->step, 1)), {}};
                for (LayMask const& m : f->masks)
                    if (PixelRect const b = Common(Bounds(m), r); b.w) p.masks.push_back({&m, b});
                if (f->whole || !p.masks.empty()) parts.push_back(std::move(p));
            }
            if (parts.empty()) return;
            auto const farFromBorder = [&](LayFit const& f, int32_t x, int32_t y) // the edge of the picture is no border
            {
                double d = 1e9;
                if (f.at.x > 0) d = std::min(d, x + 0.5 - f.at.x);
                if (f.at.y > 0) d = std::min(d, y + 0.5 - f.at.y);
                if (Right(f.at) < static_cast<int32_t>(size.w)) d = std::min(d, Right(f.at) - x - 0.5);
                if (Bottom(f.at) < static_cast<int32_t>(size.h)) d = std::min(d, Bottom(f.at) - y - 0.5);
                return static_cast<float>(d);
            };
            auto const depth = [&](LayFit const& f, int32_t x, int32_t y) // most for the window whose border is far, so that two are mixed in a narrow strip only
            {
                float const d = std::min(farFromBorder(f, x, y), 1024.0f) / 64, d2 = d * d;
                return d2 * d2 * d2 * d2;
            };

            team.Run(size_t((seen.h + kRows - 1) / kRows), [&](size_t band) {
                thread_local RowScratch s;
                size_t const n = size_t(seen.w);
                for (auto* v : {&s.sum, &s.mine, &s.whole, &s.soft, &s.parts}) v->resize(std::max(v->size(), n + 4));
                for (auto* v : {&s.change, &s.pixels, &s.wholeChange}) v->resize(std::max(v->size(), 3 * n + 12));
                int32_t const y0 = seen.y + static_cast<int32_t>(band) * kRows, y1 = std::min(y0 + kRows, Bottom(seen));
                std::vector<Part const*> here;
                for (Part const& p : parts)
                    if (p.seen.y < y1 && Bottom(p.seen) > y0) here.push_back(&p);
                if (here.empty()) return;
                for (int32_t y = y0; y < y1; ++y)
                {
                    float* const row = rgb + size_t(y - piece.y) * stride + size_t(seen.x - piece.x) * 3;
                    std::memset(s.sum.data(), 0, n * sizeof(float)), std::memset(s.change.data(), 0, 3 * n * sizeof(float));
                    bool anyWhole = false, anyDeep = false, any = false;
                    for (Part const* p : here) anyDeep |= p->fit->deep;
                    if (anyDeep) std::memset(s.parts.data(), 0, n * sizeof(float));
                    bool anyEdge = false; // grain that waits for the weights of all
                    for (Part const* p : here)
                    {
                        if (y < p->seen.y || y >= Bottom(p->seen)) continue;
                        LayFit const& f = *p->fit;
                        int32_t from = Right(p->seen), to = p->seen.x;
                        for (auto const& [m, b] : p->masks)
                            if (y >= b.y && y < Bottom(b)) from = std::min(from, b.x), to = std::max(to, Right(b));
                        int32_t const maskFrom = from, maskTo = to;
                        if (f.whole) from = p->seen.x, to = Right(p->seen);
                        if (from >= to) continue;
                        int32_t const wide = to - from;
                        // What it changes: redrawn + tones - normal
                        float const* const redrawn = f.redrawn->Row(y - f.at.y) + size_t(from - f.at.x) * 3;
                        float const* const normal = row + size_t(from - seen.x) * 3;
                        float* const pixels = s.pixels.data();
                        if (f.tones.empty())
                            for (int32_t i = 0; i < 3 * wide; ++i) pixels[i] = redrawn[i] - normal[i];
                        else
                        {
                            size_t const cells = size_t(f.w) * 3;
                            float const* const a = f.tones.data() + size_t(p->down.cell[size_t(y - f.at.y)]) * cells;
                            float const t = p->down.share[size_t(y - f.at.y)];
                            s.tones.resize(std::max(s.tones.size(), cells + 3));
                            float* const tones = s.tones.data();
                            for (size_t i = 0; i < cells; ++i) tones[i] = a[i] + t * (a[i + cells] - a[i]);
                            int32_t const* const cell = p->across.cell.data() + (from - f.at.x);
                            float const* const share = p->across.share.data() + (from - f.at.x);
                            for (int32_t i = 0; i < wide; ++i)
                            {
                                float const* const c = tones + size_t(cell[i]) * 3;
                                float const u = share[i];
                                pixels[3 * i] = redrawn[3 * i] + (c[0] + u * (c[3] - c[0])) - normal[3 * i];
                                pixels[3 * i + 1] = redrawn[3 * i + 1] + (c[1] + u * (c[4] - c[1])) - normal[3 * i + 1];
                                pixels[3 * i + 2] = redrawn[3 * i + 2] + (c[2] + u * (c[5] - c[2])) - normal[3 * i + 2];
                            }
                        }
                        any = true;
                        bool const edged = !f.grain.empty() && f.edgeGrain.size() == f.grain.size();
                        if (edged && !anyEdge) s.edges.assign(n, 0.0f), anyEdge = true;
                        if (edged) s.edge.assign(size_t(wide), 0.0f);
                        if (!f.grain.empty())
                        {
                            std::vector<float>&most = s.most, &one = s.one;
                            most.assign(size_t(wide) + 4, 0.0f);
                            s.gain.assign(size_t(wide), 0);
                            if (edged) s.far.assign(size_t(wide), 0.0f);
                            for (auto const& [m, b] : p->masks)
                            {
                                if (y < b.y || y >= Bottom(b)) continue;
                                one.assign(size_t(b.w) + 4, 0.0f);
                                AddMask(*m, y, b.x, Right(b), one.data());
                                double const dy = !(m->rx > 0) ? 0 : (y + 0.5 - m->cy) / m->ry;
                                for (int32_t i = 0; i < b.w; ++i)
                                    if (size_t const at = size_t(b.x + i - from); one[size_t(i)] > most[at])
                                    {
                                        most[at] = one[size_t(i)], s.gain[at] = size_t(m - f.masks.data()) + 1;
                                        if (!edged) continue;
                                        double const dx = !(m->rx > 0) ? 0 : (b.x + i + 0.5 - m->cx) / m->rx;
                                        s.far[at] = float((std::sqrt(dx * dx + dy * dy) - kEdgeFrom) / (kEdgeTo - kEdgeFrom)); // 0: inside, 1: the edge
                                    }
                            }
                            for (int32_t i = 0; i < wide; ++i)
                            {
                                size_t const which = s.gain[size_t(i)];
                                if (!which) continue;
                                float const* const gain = f.grain[which - 1].data();
                                if (edged) // later, onto the mix
                                {
                                    float const out = std::clamp(s.far[size_t(i)], 0.0f, 1.0f);
                                    float const* const rim = f.edgeGrain[which - 1].data();
                                    for (size_t b = 0; b < kGrainBands; ++b) s.edge[size_t(i)] += (gain[b] + out * (rim[b] - gain[b])) * GrainNoise(b, from + i, y);
                                    continue;
                                }
                                float* const by = pixels + size_t(i) * 3;
                                float const* const plain = normal + size_t(i) * 3;
                                float const light = 0.299f * (plain[0] + by[0]) + 0.587f * (plain[1] + by[1]) + 0.114f * (plain[2] + by[2]);
                                float const fade = std::clamp(std::min(light, 1 - light) * (255.0f / 30), 0.0f, 1.0f);
                                float more = 0;
                                for (size_t b = 0; b < kGrainBands; ++b) more += gain[b] * GrainNoise(b, from + i, y);
                                more *= fade;
                                by[0] += more, by[1] += more, by[2] += more;
                            }
                        }
                        // The weights of its pixels x0..x1, and what they change
                        float* const mine = s.mine.data();
                        auto const lay = [&](int32_t x0, int32_t x1, float* sum, float* change) {
                            float const* const by = pixels + size_t(x0 - from) * 3;
                            sum += x0 - seen.x, change += size_t(x0 - seen.x) * 3;
                            for (int32_t i = 0; i < x1 - x0; ++i)
                            {
                                float const v = mine[i];
                                sum[i] += v;
                                change[3 * i] += v * by[3 * i], change[3 * i + 1] += v * by[3 * i + 1], change[3 * i + 2] += v * by[3 * i + 2];
                            }
                            if (edged)
                                for (int32_t i = 0; i < x1 - x0; ++i) s.edges[size_t(x0 - seen.x + i)] += mine[i] * s.edge[size_t(x0 - from + i)];
                        };
                        if (maskFrom < maskTo)
                        {
                            std::memset(mine, 0, size_t(maskTo - maskFrom) * sizeof(float));
                            // (AddMask may write 3 values too far, so onto what comes there: only zeros, and the scratch is longer)
                            for (auto const& [m, b] : p->masks)
                                if (y >= b.y && y < Bottom(b)) AddMask(*m, y, b.x, Right(b), mine + (b.x - maskFrom));
                            if (!anyDeep) lay(maskFrom, maskTo, s.sum.data(), s.change.data());
                            else // `sum` stays that of the weights, `parts` is what `change` is made of
                            {
                                for (int32_t i = 0; i < maskTo - maskFrom; ++i) s.sum[size_t(maskFrom - seen.x + i)] += mine[i];
                                if (f.deep)
                                    for (int32_t i = 0; i < maskTo - maskFrom; ++i)
                                        if (mine[i] > 0) mine[i] *= depth(f, maskFrom + i, y);
                                lay(maskFrom, maskTo, s.parts.data(), s.change.data());
                            }
                        }
                        if (f.whole)
                        {
                            if (!anyWhole) std::memset(s.whole.data(), 0, n * sizeof(float)), std::memset(s.wholeChange.data(), 0, 3 * n * sizeof(float));
                            anyWhole = true;
                            for (int32_t x = from; x < to; ++x)
                            {
                                float const d = std::min(farFromBorder(f, x, y), 1024.0f) / 64, d2 = d * d;
                                mine[x - from] = d2 * d2;
                            }
                            lay(from, to, s.whole.data(), s.wholeChange.data());
                        }
                    }
                    if (!any) continue;
                    if (anyDeep)
                        for (size_t i = 0; i < n; ++i)
                        {
                            if (!(s.parts[i] > 0) || s.parts[i] == s.sum[i]) continue;
                            float const share = s.sum[i] / s.parts[i];
                            s.change[3 * i] *= share, s.change[3 * i + 1] *= share, s.change[3 * i + 2] *= share;
                            if (anyEdge) s.edges[i] *= share;
                        }
                    if (anyEdge) // of the weight w, which it has by now, it becomes sqrt(2 w - w * w): that is what w parts new and 1 - w parts old grain lack
                        for (size_t i = 0; i < n; ++i)
                        {
                            float const w = std::min(s.sum[i], 1.0f), part = 1 / std::max(1.0f, s.sum[i]);
                            if (!(w > 0) || s.edges[i] == 0) continue;
                            float const *const p = row + 3 * i, *const c = s.change.data() + 3 * i;
                            float const light = 0.299f * (p[0] + part * c[0]) + 0.587f * (p[1] + part * c[1]) + 0.114f * (p[2] + part * c[2]);
                            float const fade = std::clamp(std::min(light, 1 - light) * (255.0f / 30), 0.0f, 1.0f), more = s.edges[i] * std::sqrt((2 - w) / w) * fade;
                            s.change[3 * i] += more, s.change[3 * i + 1] += more, s.change[3 * i + 2] += more;
                        }
                    if (anyWhole) // together they are one place more, below the masks, whose weight falls towards their common edge
                    {
                        std::fill_n(s.soft.data(), n, 1.0f);
                        for (PixelRect const& g : gaps)
                        {
                            double const dy = std::max({g.y - (y + 0.5), y + 0.5 - Bottom(g), 0.0});
                            if (dy >= edge) continue;
                            int32_t const far = static_cast<int32_t>(std::ceil(edge));
                            for (int32_t x = std::max(g.x - far, seen.x), end = std::min(Right(g) + far, Right(seen)); x < end; ++x)
                            {
                                double const dx = std::max({g.x - (x + 0.5), x + 0.5 - Right(g), 0.0});
                                float const v = static_cast<float>(std::sqrt(dx * dx + dy * dy) / edge);
                                if (v < s.soft[size_t(x - seen.x)]) s.soft[size_t(x - seen.x)] = v;
                            }
                        }
                        for (size_t i = 0; i < n; ++i)
                        {
                            if (!(s.whole[i] > 0)) continue;
                            float const v = std::floor(s.soft[i] / kWeightStep + 0.5f) * kWeightStep * std::max(0.0f, 1.0f - s.sum[i]), part = v / s.whole[i];
                            s.sum[i] += v;
                            for (size_t c = 3 * i; c < 3 * i + 3; ++c) s.change[c] += part * s.wholeChange[c];
                        }
                    }
                    for (size_t i = 0; i < n; ++i)
                    {
                        float const v = s.sum[i];
                        if (!(v > 0)) continue; // not one bit
                        float const share = 1 / std::max(1.0f, v);
                        row[3 * i] += share * s.change[3 * i], row[3 * i + 1] += share * s.change[3 * i + 1], row[3 * i + 2] += share * s.change[3 * i + 2];
                    }
                }
            });
        }
    }

    void LayOn(float* rgb, size_t stride, PixelRect const& piece, PixelSize size, std::vector<LayFit> const& fits, LayOptions const& options)
    {
        Team team(options.threads);
        LayRows(team, rgb, stride, piece, size, fits, options.edge);
    }

    std::vector<LayFit> FitAll(FloatImage const& result, std::vector<LayWindow> const& windows, LayOptions const& options)
    {
        Team team(options.threads);
        std::vector<LayFit> fits(windows.size());
        PixelRect const all{0, 0, result.w, result.h};
        team.Run(windows.size(), [&](size_t i) {
            LayWindow const& w = windows[i];
            if (Stopped(options.stop) || !w.redrawn || w.at.w <= 0 || w.at.h <= 0 || !Common(w.at, all).w) return;
            if (Common(w.at, all) == w.at)
            {
                fits[i] = FitWindow(w, result.Row(w.at.y) + size_t(w.at.x) * 3, size_t(result.w) * 3);
                return;
            }
            // Past the edge of the picture the outermost difference between the two goes on, whatever was drawn there
            std::vector<float> under(size_t(w.at.w) * w.at.h * 3);
            for (int32_t y = 0; y < w.at.h; ++y)
                for (int32_t x = 0; x < w.at.w; ++x)
                {
                    int32_t const px = std::clamp(w.at.x + x, 0, result.w - 1), py = std::clamp(w.at.y + y, 0, result.h - 1);
                    float const* const normal = result.Row(py) + size_t(px) * 3;
                    float* const to = under.data() + (size_t(y) * w.at.w + x) * 3;
                    std::memcpy(to, normal, 3 * sizeof(float));
                    if (px == w.at.x + x && py == w.at.y + y) continue;
                    float const *const there = w.redrawn->Row(py - w.at.y) + size_t(px - w.at.x) * 3, *const here = w.redrawn->Row(y) + size_t(x) * 3;
                    for (int c = 0; c < 3; ++c) to[c] += here[c] - there[c];
                }
            fits[i] = FitWindow(w, under.data(), size_t(w.at.w) * 3);
        });
        return fits;
    }

    bool LayBack(FloatImage& result, std::vector<LayWindow> const& windows, LayOptions const& options)
    {
        std::vector<LayFit> const fits = FitAll(result, windows, options);
        if (Stopped(options.stop)) return false;
        LayOn(result.px.data(), size_t(result.w) * 3, {0, 0, result.w, result.h}, {static_cast<uint32_t>(result.w), static_cast<uint32_t>(result.h)}, fits, options);
        return true;
    }
}
