#include "TrueSize.h"

#include "ImageOps.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <numbers>

namespace srup_app
{
    namespace
    {
        struct Plane
        {
            int32_t w = 0, h = 0;
            std::vector<float> px;
            Plane() = default;
            Plane(int32_t width, int32_t height) : w(width), h(height), px(size_t(width) * height) {}
            float* Row(int32_t y) { return px.data() + size_t(y) * w; }
            float const* Row(int32_t y) const { return px.data() + size_t(y) * w; }
        };

        // The index mirrored at the edges, the edge pixel twice.
        int32_t Mirror(int32_t i, int32_t n)
        {
            int32_t const period = 2 * n;
            i = ((i % period) + period) % period;
            return i < n ? i : period - 1 - i;
        }

        Plane Gaussian(Plane const& in, double sigma)
        {
            int32_t const reach = int32_t(4 * sigma + 0.5);
            std::vector<double> weight(size_t(reach) + 1);
            double sum = 0;
            for (int32_t i = 0; i <= reach; ++i) sum += (weight[size_t(i)] = std::exp(-0.5 * i * i / (sigma * sigma))) * (i ? 2 : 1);
            for (double& v : weight) v /= sum;
            Plane down(in.w, in.h), out(in.w, in.h);
            ParallelFor(in.h, [&](int32_t y0, int32_t y1) {
                std::vector<double> row(size_t(in.w));
                std::vector<float> ends(size_t(in.w) + 2 * size_t(reach));
                for (int32_t y = y0; y < y1; ++y)
                {
                    float const* const here = in.Row(y);
                    for (int32_t x = 0; x < in.w; ++x) row[size_t(x)] = weight[0] * here[x];
                    for (int32_t i = 1; i <= reach; ++i)
                    {
                        float const *const a = in.Row(Mirror(y - i, in.h)), *const b = in.Row(Mirror(y + i, in.h));
                        double const k = weight[size_t(i)];
                        for (int32_t x = 0; x < in.w; ++x) row[size_t(x)] += k * (double(a[x]) + b[x]);
                    }
                    float* const d = down.Row(y);
                    for (int32_t x = 0; x < in.w; ++x) d[x] = float(row[size_t(x)]);
                    // and along the row
                    float* const s = ends.data() + reach;
                    std::copy(d, d + in.w, s);
                    for (int32_t i = 1; i <= reach; ++i) s[-i] = d[Mirror(-i, in.w)], s[in.w - 1 + i] = d[Mirror(in.w - 1 + i, in.w)];
                    for (int32_t x = 0; x < in.w; ++x) row[size_t(x)] = weight[0] * s[x];
                    for (int32_t i = 1; i <= reach; ++i)
                    {
                        double const k = weight[size_t(i)];
                        for (int32_t x = 0; x < in.w; ++x) row[size_t(x)] += k * (double(s[x - i]) + s[x + i]);
                    }
                    float* const o = out.Row(y);
                    for (int32_t x = 0; x < in.w; ++x) o[x] = float(row[size_t(x)]);
                }
            });
            return out;
        }

        // A Lanczos-3 filter widened for the reduction, the centers of the pixels on top of each other.
        struct Taps
        {
            int32_t first = 0;
            std::vector<double> weight;
        };
        std::vector<Taps> LanczosTaps(int32_t from, int32_t to)
        {
            auto const sinc = [](double x) { return x == 0 ? 1.0 : std::sin(x * std::numbers::pi) / (x * std::numbers::pi); };
            double const scale = double(from) / to, wide = std::max(1.0, scale), support = 3 * wide;
            std::vector<Taps> taps(static_cast<size_t>(to));
            for (int32_t i = 0; i < to; ++i)
            {
                double const center = (i + 0.5) * scale;
                int32_t const a = std::max(0, int32_t(center - support + 0.5)), b = std::min(from, int32_t(center + support + 0.5));
                Taps& t = taps[size_t(i)];
                t.first = a;
                double sum = 0;
                for (int32_t k = a; k < b; ++k)
                {
                    double const x = (k + 0.5 - center) / wide;
                    t.weight.push_back(x > -3 && x < 3 ? sinc(x) * sinc(x / 3) : 0.0);
                    sum += t.weight.back();
                }
                if (sum != 0)
                    for (double& v : t.weight) v /= sum;
            }
            return taps;
        }
        // To a half or a quarter.
        Plane Reduced(Plane const& in, double share)
        {
            Plane out(std::max(8, int32_t(std::nearbyint(in.w * share))), std::max(8, int32_t(std::nearbyint(in.h * share)))), across(out.w, in.h);
            std::vector<Taps> const tx = LanczosTaps(in.w, out.w), ty = LanczosTaps(in.h, out.h);
            ParallelFor(in.h, [&](int32_t y0, int32_t y1) {
                for (int32_t y = y0; y < y1; ++y)
                    for (int32_t x = 0; x < out.w; ++x)
                    {
                        Taps const& t = tx[size_t(x)];
                        float const* const s = in.Row(y) + t.first;
                        double v = 0;
                        for (size_t k = 0; k < t.weight.size(); ++k) v += s[k] * t.weight[k];
                        across.Row(y)[x] = float(v);
                    }
            });
            ParallelFor(out.h, [&](int32_t y0, int32_t y1) {
                std::vector<double> row(static_cast<size_t>(out.w));
                for (int32_t y = y0; y < y1; ++y)
                {
                    std::fill(row.begin(), row.end(), 0.0);
                    Taps const& t = ty[size_t(y)];
                    for (size_t k = 0; k < t.weight.size(); ++k)
                    {
                        float const* const s = across.Row(t.first + int32_t(k));
                        for (int32_t x = 0; x < out.w; ++x) row[size_t(x)] += s[x] * t.weight[k];
                    }
                    for (int32_t x = 0; x < out.w; ++x) out.Row(y)[x] = float(row[size_t(x)]);
                }
            });
            return out;
        }

        // The share q (0..1) of the sorted values, between two of them as far as it lies.
        double Quantile(std::vector<double> v, double q)
        {
            std::sort(v.begin(), v.end());
            double const at = q * double(v.size() - 1);
            size_t const i = size_t(at);
            return i + 1 < v.size() ? v[i] + (v[i + 1] - v[i]) * (at - double(i)) : v.back();
        }

        // Slope across and down at a pixel; one-sided at the border.
        std::pair<float, float> Slope(Plane const& p, int32_t x, int32_t y)
        {
            float const* const row = p.Row(y);
            float const gx = x == 0 ? row[1] - row[0] : x == p.w - 1 ? row[x] - row[x - 1] : (row[x + 1] - row[x - 1]) / 2;
            float const gy = y == 0 ? p.Row(1)[x] - row[x] : y == p.h - 1 ? row[x] - p.Row(y - 1)[x] : (p.Row(y + 1)[x] - p.Row(y - 1)[x]) / 2;
            return {gx, gy};
        }

        // The grain: how far the finest detail goes up and down in the flattest fifth of the blocks. `soft`: blurred by 2.
        double Grain(Plane const& p, Plane const& soft)
        {
            constexpr int32_t kBlock = 16;
            Plane const fine = Gaussian(p, 1.0);
            int32_t const across = p.w / kBlock, down = p.h / kBlock;
            std::vector<double> slope(size_t(across) * down), spread(slope.size());
            if (slope.empty()) return 0;
            ParallelFor(down, [&](int32_t b0, int32_t b1) {
                for (int32_t by = b0; by < b1; ++by)
                    for (int32_t bx = 0; bx < across; ++bx)
                    {
                        double sum = 0, squares = 0, steep = 0;
                        for (int32_t y = by * kBlock; y < (by + 1) * kBlock; ++y)
                            for (int32_t x = bx * kBlock; x < (bx + 1) * kBlock; ++x)
                            {
                                double const d = double(p.Row(y)[x]) - fine.Row(y)[x];
                                sum += d, squares += d * d;
                                auto const [gx, gy] = Slope(soft, x, y);
                                steep += std::hypot(gx, gy);
                            }
                        constexpr double n = kBlock * kBlock;
                        size_t const i = size_t(by) * across + bx;
                        slope[i] = steep / n;
                        spread[i] = std::sqrt(std::max(0.0, squares / n - sum / n * (sum / n)));
                    }
            });
            double const flat = Quantile(slope, 0.2);
            std::vector<double> of;
            for (size_t i = 0; i < slope.size(); ++i)
                if (slope[i] <= flat) of.push_back(spread[i]);
            return Quantile(std::move(of), 0.5);
        }

        // Steps blurred by known amounts, seen through the window that an edge of the photo is looked at through.
        constexpr int32_t kWidths = 22, kShifts = 7, kAcross = 33, kAlong = 5;
        struct Steps
        {
            std::array<double, kWidths> width{};
            std::array<double, kAcross> at{}, window{};
            std::array<std::array<float, kAcross>, kWidths * kShifts> matched{}; // the step times the window
            Steps()
            {
                double sum = 0;
                for (int32_t i = 0; i < kAcross; ++i) at[size_t(i)] = -8 + 0.5 * i, sum += window[size_t(i)] = std::exp(-0.5 * std::pow(at[size_t(i)] / 3.6, 2));
                for (double& v : window) v /= sum;
                for (int32_t k = 0; k < kWidths; ++k)
                {
                    width[size_t(k)] = std::nearbyint(0.36 * std::pow(1.13, k) * 1000) / 1000;
                    for (int32_t s = 0; s < kShifts; ++s)
                    {
                        std::array<double, kAcross> v{};
                        double mean = 0, square = 0;
                        for (size_t i = 0; i < kAcross; ++i) v[i] = 0.5 * std::erfc(-(at[i] - (-1.5 + 0.5 * s)) / width[size_t(k)] / std::numbers::sqrt2), mean += v[i] * window[i];
                        for (size_t i = 0; i < kAcross; ++i) v[i] -= mean, square += v[i] * v[i] * window[i];
                        for (size_t i = 0; i < kAcross; ++i) matched[size_t(k * kShifts + s)][i] = float(v[i] / std::sqrt(square) * window[i]);
                    }
                }
            }
        };

        float At(Plane const& p, double y, double x)
        {
            y = std::clamp(y, 0.0, double(p.h - 1)), x = std::clamp(x, 0.0, double(p.w - 1));
            int32_t const y0 = std::min(int32_t(y), p.h - 1), x0 = std::min(int32_t(x), p.w - 1), y1 = std::min(y0 + 1, p.h - 1), x1 = std::min(x0 + 1, p.w - 1);
            double const fy = y - y0, fx = x - x0;
            return float((p.Row(y0)[x0] * (1 - fx) + p.Row(y0)[x1] * fx) * (1 - fy) + (p.Row(y1)[x0] * (1 - fx) + p.Row(y1)[x1] * fx) * fy);
        }

        // The steepest place of each cell, if what lies across it is one clear step: its width, where that is from `least` to below `most`.
        void EdgesOf(Plane const& p, double share, int32_t cell, double least, double most, std::vector<TrueSizeEdge>& out)
        {
            static Steps const steps;
            int32_t const margin = std::max(10, int32_t(0.035 * std::max(p.w, p.h)));
            int32_t const down = (p.h - 2 * margin) / cell, across = (p.w - 2 * margin) / cell;
            if (p.h <= 2 * margin || p.w <= 2 * margin || down < 2 || across < 2) return;
            Plane const soft = Gaussian(p, 2.0);
            double const contrast = std::max(9.0, 3.0 * Grain(p, soft));
            std::vector<std::vector<TrueSizeEdge>> found(static_cast<size_t>(down));
            ParallelFor(down, [&](int32_t c0, int32_t c1) {
                for (int32_t cy = c0; cy < c1; ++cy)
                    for (int32_t cx = 0; cx < across; ++cx)
                    {
                        float steepest = -1;
                        int32_t ey = 0, ex = 0;
                        for (int32_t y = margin + cy * cell; y < margin + (cy + 1) * cell; ++y)
                            for (int32_t x = margin + cx * cell; x < margin + (cx + 1) * cell; ++x)
                                if (auto const [gx, gy] = Slope(soft, x, y); std::hypot(gx, gy) > steepest) steepest = std::hypot(gx, gy), ey = y, ex = x;
                        if (steepest <= 0.6f) continue;
                        auto const [gx, gy] = Slope(soft, ex, ey);
                        double const ux = gx / steepest, uy = gy / steepest;
                        std::array<double, kAcross> line{};
                        for (size_t i = 0; i < kAcross; ++i)
                        {
                            for (int32_t t = -kAlong; t <= kAlong; ++t) line[i] += At(p, ey + uy * steps.at[i] + ux * t, ex + ux * steps.at[i] - uy * t);
                            line[i] /= 2 * kAlong + 1;
                        }
                        double mean = 0, square = 0;
                        for (size_t i = 0; i < kAcross; ++i) mean += line[i] * steps.window[i];
                        for (size_t i = 0; i < kAcross; ++i) line[i] -= mean, square += line[i] * line[i] * steps.window[i];
                        double const spread = std::sqrt(square);
                        if (2 * spread <= contrast) continue;
                        double best = -2;
                        size_t of = 0;
                        for (size_t k = 0; k < steps.matched.size(); ++k)
                        {
                            double fit = 0;
                            for (size_t i = 0; i < kAcross; ++i) fit += line[i] * steps.matched[k][i];
                            if (fit > best) best = fit, of = k;
                        }
                        double const width = steps.width[of / kShifts];
                        if (best / std::max(spread, 1e-6) > 0.975 && width >= least && width < most) found[size_t(cy)].push_back({ey / share, ex / share, width / share});
                    }
            });
            for (auto const& row : found) out.insert(out.end(), row.begin(), row.end());
        }

        // The size at which edges of this width would be as sharp as a true photo's.
        double ShareOf(double width) { return width > 0 ? std::min(1.0, 0.45 / std::sqrt(std::max(width * width - 0.42, 0.001))) : 1.0; }
    }

    TrueSizeMeasure JudgeEdges(std::vector<TrueSizeEdge> const& edges, int32_t width, int32_t height)
    {
        TrueSizeMeasure m;
        m.edges = int32_t(edges.size());
        if (edges.size() >= 12)
        {
            std::vector<double> all;
            for (auto const& e : edges) all.push_back(e.width);
            m.fifth = Quantile(std::move(all), 0.2);
        }
        // A photo can be soft in most places and sharp where it matters: the sharpest of 24 areas may speak against the rest.
        int32_t const across = width >= height ? 6 : 4, down = width >= height ? 4 : 6;
        std::vector<std::vector<double>> areas(static_cast<size_t>(across) * down);
        for (auto const& e : edges)
            areas[size_t(std::min(int32_t(e.y * down / height), down - 1)) * across + size_t(std::min(int32_t(e.x * across / width), across - 1))].push_back(e.width);
        for (auto& a : areas)
            if (a.size() >= 8)
                if (double const w = Quantile(std::move(a), 0.3); m.area == 0 || w < m.area) m.area = w;
        m.byFifth = ShareOf(m.fifth);
        m.byArea = ShareOf(m.area);
        m.share = m.byArea > 1.3 * m.byFifth ? m.byArea : m.byFifth;
        return m;
    }

    TrueSizeMeasure MeasureTrueSize(uint8_t const* rgb, int32_t width, int32_t height, size_t stride)
    {
        if (!rgb || width < 32 || height < 32) return {};
        Plane full(width, height);
        ParallelFor(height, [&](int32_t y0, int32_t y1) {
            for (int32_t y = y0; y < y1; ++y)
            {
                uint8_t const* s = rgb + size_t(y) * stride;
                float* d = full.Row(y);
                for (int32_t x = 0; x < width; ++x, s += 3) d[x] = .299f * s[0] + .587f * s[1] + .114f * s[2];
            }
        });
        // Up to 2.4 pixels wide they are measured in the photo itself, wider ones in smaller copies, where they are as narrow.
        std::vector<TrueSizeEdge> edges;
        EdgesOf(full, 1.0, 36, 0, 2.4, edges);
        EdgesOf(Reduced(full, 0.5), 0.5, 24, 1.2, 2.4, edges);
        EdgesOf(Reduced(full, 0.25), 0.25, 24, 1.2, 9, edges);
        return JudgeEdges(edges, width, height);
    }

    TrueSizePlan PlanTrueSize(PixelSize photo, int32_t scale, TrueSizeMeasure const& measure, double share, TrueSizeTuning const& tuning, PixelSize aim)
    {
        TrueSizePlan p;
        p.photo = p.input = photo;
        p.made = p.result = Upscaled(photo, scale);
        bool const byHand = share > 0;
        if (!byHand && measure.edges < tuning.leastEdges) return p; // Unknown
        double const wanted = byHand ? share : measure.share;
        p.why = TrueSizeWhy::Sharp;
        if (wanted >= (byHand ? 1.0 : tuning.limit) || photo.w == 0 || photo.h == 0) return p;
        p.why = TrueSizeWhy::Active;
        p.asked = wanted;
        constexpr double kRound = 1e-9;
        bool const aimed = aim.w > 0 && aim.h > 0;
        double const times = aimed ? std::max(double(aim.w) / photo.w, double(aim.h) / photo.h) : scale;
        double const least = tuning.closeEnough * times;
        p.share = std::max(wanted, (aimed ? times : least) / 16);
        int32_t const factor = tuning.second >= 0 ? 4 * std::max(1, tuning.second) : p.share * 4 >= least - kRound ? 4 : p.share * 8 >= least - kRound ? 8 : 16;
        p.second = factor / 4 == 1 ? 0 : factor / 4;
        if (aimed) p.aim = aim, p.share = std::max(p.share, std::min(1.0, times / factor));
        p.raised = p.share > wanted + kRound;
        if (p.second) p.blur = p.second == 2 ? tuning.blur2 : tuning.blur4, p.timestep = p.second == 2 ? tuning.timestep2 : tuning.timestep4;
        // (rounded up where the size asked for would come out a pixel short)
        auto const side = [&](uint32_t n, uint32_t to) { return std::max({1u, uint32_t(std::lround(n * p.share)), std::min(n, (to + factor - 1) / factor)}); };
        p.input = {side(photo.w, p.aim.w), side(photo.h, p.aim.h)};
        p.made = Upscaled(p.input, factor);
        // Smaller to exactly the size asked for, but never larger: a side that came out short stays as it is.
        if (aimed) p.result = aim;
        p.result = {std::min(p.made.w, p.result.w), std::min(p.made.h, p.result.h)};
        return p;
    }

    std::string FirstPassJson(TrueSizeFirst const& first)
    {
        // The tiles as the engine's own record names them.
        char const* const tiling = first.tiling == SRUP_TILING_WHOLE ? "whole" : first.tiling == SRUP_TILING_GRID1024 ? "grid1024" : first.tiling == SRUP_TILING_FITTED ? "fitted-896-1152" : "fitted-area-2";
        char buf[64];
        if (first.timestep > 0) std::snprintf(buf, sizeof buf, ", \"t\": %.6g", first.timestep);
        else std::snprintf(buf, sizeof buf, ", \"creativity\": %d", first.creativity);
        return std::string("{\"scale\": 4") + buf + ", \"tiling\": \"" + tiling + "\"" + (first.adapter.empty() ? "" : ", \"adapter\": \"" + first.adapter + "\"") + "}";
    }

    std::string TrueSizeJson(TrueSizePlan const& p, TrueSizeMeasure const& m, int32_t scale, bool byHand, TrueSizeFirst const& first, float secondTimestep)
    {
        auto const text = [](char const* format, auto... values) {
            char buf[256];
            std::snprintf(buf, sizeof buf, format, values...);
            return std::string(buf);
        };
        std::string j = text("\"true_size\": {\"scale\": %d, \"keep\": %.6g, \"by_hand\": %s", scale, p.share, byHand ? "true" : "false");
        if (byHand && p.raised) j += text(", \"asked\": %.6g", p.asked);
        if (m.edges > 0) j += text(", \"measured\": %.5g, \"edges\": %d", m.share, m.edges);
        j += text(", \"input\": [%u, %u], \"first\": ", p.input.w, p.input.h) + FirstPassJson(first);
        if (p.second) j += text(", \"second\": {\"scale\": %d, \"blur\": %.4g, \"t\": %.6g}", p.second, p.blur, secondTimestep);
        if (p.aim.w) j += text(", \"photo\": [%u, %u], \"aim\": [%u, %u]", p.photo.w, p.photo.h, p.aim.w, p.aim.h);
        return j + text(", \"result\": [%u, %u]}", p.result.w, p.result.h);
    }
}
