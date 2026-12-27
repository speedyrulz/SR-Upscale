#include "Compose.h"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <map>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>

namespace srup_app
{
    namespace
    {
        srup_rect Clip(srup_rect r, int32_t w, int32_t h)
        {
            int32_t const x0 = std::clamp(r.x, 0, w), y0 = std::clamp(r.y, 0, h);
            int32_t const x1 = std::clamp(r.x + r.width, 0, w), y1 = std::clamp(r.y + r.height, 0, h);
            return {x0, y0, x1 - x0, y1 - y0};
        }

        srup_rect Grow(srup_rect r, int32_t m) { return {r.x - m, r.y - m, r.width + 2 * m, r.height + 2 * m}; }

        EngineError BlendInto(EngineJob const& job, srup_rect region, srup_blend_mode mode, srup_layer layer, srup_pixel_format format, void* pixels,
                              size_t stride, uint8_t* coverage, srup_cancel* cancel)
        {
            srup_blend_options o{};
            job.Api().srup_blend_options_init(&o);
            o.region = region;
            o.mode = mode;
            o.layer = layer;
            o.format = format;
            o.pixels = pixels;
            o.stride = stride;
            o.coverage = coverage;
            o.coverage_stride = coverage ? size_t(region.width) : 0;
            return job.Blend(o, cancel);
        }

        // The second pass of 16x: a pixel of the original is four times as wide there as at 4x, and so must be the Wavelet color
        // fix's split. Without it the original's own blur is laid over the result.
        PostOptions PostOf(EngineJob const& job, PostOptions post)
        {
            if (job.First())
                for (int32_t by = job.Grid().scale; by > 1; by /= 2) ++post.waveletLevels;
            return post;
        }

        // `area` of the original enlarged to the result's size, as the engine does it. For the second pass of 16x that is the
        // picture itself, not the first result: the first pass's own enlargement, made four times larger once more.
        EngineError OriginalInto(EngineJob const& job, srup_rect area, srup_blend_mode mode, FloatImage& out, srup_cancel* cancel)
        {
            out.w = area.width;
            out.h = area.height;
            out.px.assign(size_t(area.width) * area.height * 3, 0.0f);
            EngineJob const* const first = job.First();
            if (!first)
                return BlendInto(job, area, mode, SRUP_LAYER_BICUBIC, SRUP_FORMAT_RGB_F32, out.px.data(), size_t(area.width) * 12, nullptr, cancel);
            srup_grid const& g = first->Grid();
            int32_t const by = job.Grid().scale;
            srup_rect const from = Clip(Grow({area.x / by, area.y / by, area.width / by + 2, area.height / by + 2}, 2), g.output_width, g.output_height);
            std::vector<float> small(size_t(from.width) * from.height * 3);
            if (EngineError e = BlendInto(*first, from, SRUP_BLEND_FINAL, SRUP_LAYER_BICUBIC, SRUP_FORMAT_RGB_F32, small.data(), size_t(from.width) * 12, nullptr, cancel); !e.Ok())
                return e;
            // Each of four neighbours a pixel is made of: which, and how much of it.
            struct Taps { int32_t at[4]; float weight[4]; };
            auto tapsOf = [by](int32_t x0, int32_t n, int32_t start, int32_t count) {
                std::vector<Taps> taps(static_cast<size_t>(n));
                auto keys = [](double d) { return d <= 1 ? (1.5 * d - 2.5) * d * d + 1 : d < 2 ? ((-0.5 * d + 2.5) * d - 4) * d + 2 : 0.0; };
                for (int32_t i = 0; i < n; ++i)
                {
                    double const x = (x0 + i + 0.5) / by - 0.5;
                    int32_t const base = int32_t(std::floor(x)) - 1;
                    for (int32_t k = 0; k < 4; ++k)
                    {
                        taps[size_t(i)].at[k] = std::clamp(base + k - start, 0, count - 1);
                        taps[size_t(i)].weight[k] = float(keys(std::abs(x - (base + k))));
                    }
                }
                return taps;
            };
            auto const across = tapsOf(area.x, area.width, from.x, from.width), down = tapsOf(area.y, area.height, from.y, from.height);
            std::vector<float> wide(size_t(area.width) * from.height * 3, 0.0f);
            ParallelFor(from.height, [&](int32_t y0, int32_t y1) {
                for (int32_t y = y0; y < y1; ++y)
                {
                    float const* s = small.data() + size_t(y) * from.width * 3;
                    float* d = wide.data() + size_t(y) * area.width * 3;
                    for (Taps const& t : across)
                        for (int32_t c = 0; c < 3; ++c)
                            *d++ = t.weight[0] * s[t.at[0] * 3 + c] + t.weight[1] * s[t.at[1] * 3 + c] + t.weight[2] * s[t.at[2] * 3 + c] + t.weight[3] * s[t.at[3] * 3 + c];
                }
            });
            size_t const row = size_t(area.width) * 3;
            ParallelFor(area.height, [&](int32_t y0, int32_t y1) {
                for (int32_t y = y0; y < y1; ++y)
                {
                    float* d = out.px.data() + size_t(y) * row;
                    Taps const& t = down[size_t(y)];
                    for (int32_t k = 0; k < 4; ++k)
                    {
                        float const* s = wide.data() + size_t(t.at[k]) * row;
                        for (size_t x = 0; x < row; ++x) d[x] += t.weight[k] * s[x];
                    }
                }
            });
            return {};
        }

        // `region` of the result with the operations applied, as premultiplied BGRA (alpha 0 where not covered);
        // `plain`, when given, the same before Restore colors and Sharpen.
        EngineError ComposeBgra(EngineJob const& job, srup_rect region, PostOptions const& post, std::vector<uint8_t>& bgra, srup_cancel* cancel,
                                std::vector<uint8_t>* plain)
        {
            srup_grid const& g = job.Grid();
            size_t const n = size_t(region.width) * region.height;
            bgra.assign(n * 4, 0);
            std::vector<uint8_t> coverage(n, 0);
            if (post.IsIdentity())
            {
                EngineError e = BlendInto(job, region, SRUP_BLEND_PARTIAL, SRUP_LAYER_MODEL, SRUP_FORMAT_BGRA8, bgra.data(), size_t(region.width) * 4,
                                          coverage.data(), cancel);
                if (!e.Ok()) return e;
            }
            else
            {
                // The operations read up to their margin around each pixel: compose a larger area and keep the middle.
                srup_rect const area = Clip(Grow(region, OperationsMargin(post)), g.output_width, g.output_height);
                size_t const an = size_t(area.width) * area.height;
                FloatImage model, bicubic;
                model.w = bicubic.w = area.width;
                model.h = bicubic.h = area.height;
                model.px.assign(an * 3, 0.0f);
                std::vector<uint8_t> areaCoverage(an, 0);
                EngineError e = BlendInto(job, area, SRUP_BLEND_PARTIAL, SRUP_LAYER_MODEL, SRUP_FORMAT_RGB_F32, model.px.data(), size_t(area.width) * 12,
                                          areaCoverage.data(), cancel);
                if (!e.Ok()) return e;
                FillUncovered(model, areaCoverage);
                if (post.NeedsBicubic())
                {
                    e = OriginalInto(job, area, SRUP_BLEND_PARTIAL, bicubic, cancel);
                    if (!e.Ok()) return e;
                    FillUncovered(bicubic, areaCoverage);
                }
                FloatImage before;
                ApplyOperations(post, model, bicubic, plain ? &before : nullptr, {area.x, area.y, g.output_width, g.output_height});
                if (plain) plain->assign(n * 4, 0);
                for (int32_t y = 0; y < region.height; ++y)
                {
                    int32_t const ay = region.y - area.y + y;
                    float const* s = model.Row(ay) + size_t(region.x - area.x) * 3;
                    uint8_t const* c = areaCoverage.data() + size_t(ay) * area.width + (region.x - area.x);
                    uint8_t* d = bgra.data() + size_t(y) * region.width * 4;
                    std::copy(c, c + region.width, coverage.data() + size_t(y) * region.width);
                    for (int32_t x = 0; x < region.width; ++x)
                    {
                        d[x * 4] = ToByte(s[x * 3 + 2]);
                        d[x * 4 + 1] = ToByte(s[x * 3 + 1]);
                        d[x * 4 + 2] = ToByte(s[x * 3]);
                    }
                    if (!plain) continue;
                    float const* b = before.Row(ay) + size_t(region.x - area.x) * 3;
                    uint8_t* p = plain->data() + size_t(y) * region.width * 4;
                    for (int32_t x = 0; x < region.width; ++x)
                    {
                        p[x * 4] = ToByte(b[x * 3 + 2]);
                        p[x * 4 + 1] = ToByte(b[x * 3 + 1]);
                        p[x * 4 + 2] = ToByte(b[x * 3]);
                    }
                }
            }
            if (plain && plain->size() != n * 4) *plain = bgra; // no operations: the same pixels
            for (size_t i = 0; i < n; ++i)
            {
                if (coverage[i]) bgra[i * 4 + 3] = 255;
                else bgra[i * 4] = bgra[i * 4 + 1] = bgra[i * 4 + 2] = bgra[i * 4 + 3] = 0;
                if (!plain) continue;
                uint8_t* p = plain->data() + i * 4;
                if (coverage[i]) p[3] = 255;
                else p[0] = p[1] = p[2] = p[3] = 0;
            }
            return {};
        }
    }

    EngineError ComposePatch(EngineJob const& job, srup_rect changed, PostOptions const& given, double reduction, AfterPatch& out, srup_cancel* cancel,
                             bool withPlain)
    {
        PostOptions const post = PostOf(job, given);
        srup_grid const& g = job.Grid();
        int32_t const seams = g.tiling == SRUP_TILING_AREA ? 4 : 0; // a tile changes so much around itself (srup_job_blend)
        srup_rect const affected = Clip(Grow(changed, seams + (post.IsIdentity() ? 0 : OperationsMargin(post))), g.output_width, g.output_height);
        out = {};
        if (affected.width <= 0 || affected.height <= 0) return {};
        if (reduction >= 1)
        {
            out.x = uint32_t(affected.x);
            out.y = uint32_t(affected.y);
            out.w = uint32_t(affected.width);
            out.h = uint32_t(affected.height);
            return ComposeBgra(job, affected, post, out.bgra, cancel, withPlain ? &out.plain : nullptr);
        }

        // Shown reduced: each displayed pixel averages the result pixels in its footprint.
        int32_t const dw = std::max(1, int32_t(std::lround(g.output_width * reduction)));
        int32_t const dh = std::max(1, int32_t(std::lround(g.output_height * reduction)));
        double const fx = double(g.output_width) / dw, fy = double(g.output_height) / dh;
        int32_t const dx0 = std::clamp(int32_t(std::floor(affected.x / fx)), 0, dw), dy0 = std::clamp(int32_t(std::floor(affected.y / fy)), 0, dh);
        int32_t const dx1 = std::clamp(int32_t(std::ceil((affected.x + affected.width) / fx)), 0, dw);
        int32_t const dy1 = std::clamp(int32_t(std::ceil((affected.y + affected.height) / fy)), 0, dh);
        if (dx1 <= dx0 || dy1 <= dy0) return {};
        auto srcX = [&](int32_t d) { return std::clamp(int32_t(std::floor(d * fx)), 0, g.output_width); };
        auto srcY = [&](int32_t d) { return std::clamp(int32_t(std::floor(d * fy)), 0, g.output_height); };
        srup_rect const source{srcX(dx0), srcY(dy0), srcX(dx1) - srcX(dx0), srcY(dy1) - srcY(dy0)};
        std::vector<uint8_t> full, fullPlain;
        EngineError e = ComposeBgra(job, source, post, full, cancel, withPlain ? &fullPlain : nullptr);
        if (!e.Ok()) return e;
        out.x = uint32_t(dx0);
        out.y = uint32_t(dy0);
        out.w = uint32_t(dx1 - dx0);
        out.h = uint32_t(dy1 - dy0);
        auto reduce = [&](std::vector<uint8_t> const& src, std::vector<uint8_t>& reduced) {
            reduced.assign(size_t(out.w) * out.h * 4, 0);
            for (int32_t dy = dy0; dy < dy1; ++dy)
            {
                int32_t const sy0 = srcY(dy) - source.y, sy1 = std::max(sy0 + 1, srcY(dy + 1) - source.y);
                uint8_t* d = reduced.data() + size_t(dy - dy0) * out.w * 4;
                for (int32_t dx = dx0; dx < dx1; ++dx)
                {
                    int32_t const sx0 = srcX(dx) - source.x, sx1 = std::max(sx0 + 1, srcX(dx + 1) - source.x);
                    uint32_t acc[4] = {0, 0, 0, 0}, count = 0;
                    for (int32_t sy = sy0; sy < std::min(sy1, source.height); ++sy)
                    {
                        uint8_t const* s = src.data() + (size_t(sy) * source.width + sx0) * 4;
                        for (int32_t sx = sx0; sx < std::min(sx1, source.width); ++sx, s += 4)
                        {
                            acc[0] += s[0];
                            acc[1] += s[1];
                            acc[2] += s[2];
                            acc[3] += s[3];
                            ++count;
                        }
                    }
                    if (count)
                        for (int c = 0; c < 4; ++c) d[(dx - dx0) * 4 + c] = uint8_t((acc[c] + count / 2) / count);
                }
            }
        };
        reduce(full, out.bgra);
        if (withPlain) reduce(fullPlain, out.plain);
        return {};
    }

    void RecolorPlain(ColorStep const& color, uint8_t const* plain, size_t stride, int32_t fullWidth, int32_t fullHeight, AfterPatch& out)
    {
        size_t const n = size_t(out.w) * out.h;
        out.bgra.assign(n * 4, 0);
        std::vector<float> rgb(n * 3);
        for (uint32_t y = 0; y < out.h; ++y)
        {
            uint8_t const* s = plain + size_t(y) * stride;
            float* d = rgb.data() + size_t(y) * out.w * 3;
            for (uint32_t x = 0; x < out.w; ++x)
            {
                d[x * 3] = s[x * 4 + 2] / 255.0f;
                d[x * 3 + 1] = s[x * 4 + 1] / 255.0f;
                d[x * 3 + 2] = s[x * 4] / 255.0f;
            }
        }
        ApplyColorStep(color, rgb.data(), int32_t(out.w), int32_t(out.h), {int32_t(out.x), int32_t(out.y), fullWidth, fullHeight});
        for (uint32_t y = 0; y < out.h; ++y)
        {
            uint8_t const* s = plain + size_t(y) * stride;
            float const* r = rgb.data() + size_t(y) * out.w * 3;
            uint8_t* d = out.bgra.data() + size_t(y) * out.w * 4;
            for (uint32_t x = 0; x < out.w; ++x)
            {
                if (!s[x * 4 + 3]) continue; // not covered: transparent
                d[x * 4] = ToByte(r[x * 3 + 2]);
                d[x * 4 + 1] = ToByte(r[x * 3 + 1]);
                d[x * 4 + 2] = ToByte(r[x * 3]);
                d[x * 4 + 3] = 255;
            }
        }
    }

    std::shared_ptr<ImagePyramid> ColorSource(ImagePyramid const& source, SourceRect const& region, ColorStep const& color, SourceRect& placed)
    {
        if (source.levels.empty() || region.w <= 0 || region.h <= 0) return nullptr;
        size_t level = 0;
        for (double area = region.w * region.h; area > 16e6 && level + 1 < source.levels.size(); area /= 4) ++level;
        HostImage const& s = source.levels[level];
        double const fx = double(s.w) / source.Width(), fy = double(s.h) / source.Height();
        uint32_t const x0 = uint32_t(std::clamp(std::floor(region.x * fx), 0.0, s.w - 1.0)), y0 = uint32_t(std::clamp(std::floor(region.y * fy), 0.0, s.h - 1.0));
        uint32_t const x1 = uint32_t(std::clamp(std::ceil((region.x + region.w) * fx), x0 + 1.0, double(s.w)));
        uint32_t const y1 = uint32_t(std::clamp(std::ceil((region.y + region.h) * fy), y0 + 1.0, double(s.h)));
        placed = {region.x * fx - x0, region.y * fy - y0, region.w * fx, region.h * fy};
        try
        {
            auto out = std::make_shared<ImagePyramid>();
            HostImage& d = out->levels.emplace_back();
            if (!d.Allocate(x1 - x0, y1 - y0)) return nullptr;
            constexpr uint32_t kBand = 512;
            for (uint32_t y = 0; y < d.h; y += kBand)
            {
                AfterPatch band;
                band.y = y;
                band.w = d.w;
                band.h = std::min(kBand, d.h - y);
                RecolorPlain(color, s.Row(y0 + y) + size_t(x0) * 4, s.stride, int32_t(d.w), int32_t(d.h), band);
                for (uint32_t i = 0; i < band.h; ++i)
                {
                    uint8_t const* from = s.Row(y0 + y + i) + size_t(x0) * 4;
                    uint8_t const* colored = band.bgra.data() + size_t(i) * d.w * 4;
                    uint8_t* to = d.Row(y + i);
                    for (uint32_t x = 0; x < d.w; ++x)
                    {
                        uint8_t const a = from[x * 4 + 3]; // as transparent as the source
                        for (int c = 0; c < 3; ++c) to[x * 4 + c] = std::min(colored[x * 4 + c], a);
                        to[x * 4 + 3] = a;
                    }
                }
            }
            return BuildPyramid(*out, 512, [] { return false; }) ? out : nullptr;
        }
        catch (std::bad_alloc const&)
        {
            return nullptr;
        }
    }

    namespace
    {
        // The finished result in bands of rows, each composed with the operations' margin above and below; `band(y0, y1, image, top)`
        // gets the rows y0..y1, `image`'s first row being `top`. A few bands at once: it is called from several threads.
        template <class Band>
        EngineError ComposeBands(EngineJob const& job, PostOptions const& post, Band const& band, srup_cancel* cancel)
        {
            srup_grid const& g = job.Grid();
            int32_t const margin = OperationsMargin(post);
            constexpr int32_t kBand = 512, kAtOnce = 4;
            auto compose = [&](int32_t y0) {
                int32_t const y1 = std::min(g.output_height, y0 + kBand);
                srup_rect const area = Clip({0, y0 - margin, g.output_width, (y1 - y0) + 2 * margin}, g.output_width, g.output_height);
                FloatImage model, bicubic;
                model.w = bicubic.w = area.width;
                model.h = bicubic.h = area.height;
                model.px.assign(size_t(area.width) * area.height * 3, 0.0f);
                EngineError e = BlendInto(job, area, SRUP_BLEND_FINAL, SRUP_LAYER_MODEL, SRUP_FORMAT_RGB_F32, model.px.data(), size_t(area.width) * 12, nullptr,
                                          cancel);
                if (!e.Ok()) return e;
                if (post.NeedsBicubic())
                {
                    e = OriginalInto(job, area, SRUP_BLEND_FINAL, bicubic, cancel);
                    if (!e.Ok()) return e;
                }
                ApplyOperations(post, model, bicubic, nullptr, {area.x, area.y, g.output_width, g.output_height});
                band(y0, y1, model, area.y);
                return e;
            };
            int32_t const bands = (g.output_height + kBand - 1) / kBand;
            std::atomic<int32_t> next{0};
            std::mutex lock;
            EngineError failed;
            std::exception_ptr thrown;
            auto work = [&] {
                for (int32_t i; (i = next++) < bands;)
                {
                    EngineError e;
                    std::exception_ptr caught;
                    try
                    {
                        e = compose(i * kBand);
                    }
                    catch (...)
                    {
                        caught = std::current_exception();
                    }
                    if (e.Ok() && !caught) continue;
                    next = bands; // the others end with the band they are at
                    std::lock_guard<std::mutex> guard(lock);
                    if (failed.Ok()) failed = e;
                    if (!thrown) thrown = caught;
                }
            };
            std::vector<std::thread> others;
            try
            {
                for (int32_t i = 1; i < std::min(bands, kAtOnce); ++i) others.emplace_back(work);
            }
            catch (std::system_error const&)
            {
            } // fewer of them, then
            work();
            for (std::thread& t : others) t.join();
            if (thrown) std::rethrow_exception(thrown);
            return failed;
        }

        // A picture made smaller: each pixel the average of the area it covers. In bands of rows, in any order and from any thread; the
        // outcome does not depend on that.
        class Reducer
        {
        public:
            Reducer(int32_t w, int32_t h, int32_t longest) : m_w(w), m_h(h)
            {
                double const by = std::min(1.0, double(longest) / std::max(w, h));
                m_outW = std::max(1, int32_t(std::lround(w * by)));
                m_outH = std::max(1, int32_t(std::lround(h * by)));
                m_across.resize(size_t(w));
                for (int32_t x = 0; x < w; ++x) m_across[size_t(x)] = At(x, w, m_outW);
            }
            // `row(y)`: that row's pixels.
            template <class Row>
            void Band(int32_t y0, int32_t y1, Row const& row)
            {
                int32_t const first = At(y0, m_h, m_outH).at, last = std::min(At(y1 - 1, m_h, m_outH).at + 1, m_outH - 1);
                size_t const n = size_t(m_outW) * 3;
                std::vector<float> part(n * size_t(last - first + 1)), line(n);
                for (int32_t y = y0; y < y1; ++y)
                {
                    float const* s = row(y);
                    std::fill(line.begin(), line.end(), 0.0f);
                    for (int32_t x = 0; x < m_w; ++x, s += 3)
                    {
                        Place const& p = m_across[size_t(x)];
                        float* d = line.data() + size_t(p.at) * 3;
                        for (int c = 0; c < 3; ++c) d[c] += s[c] * p.here;
                        if (p.next > 0)
                            for (int c = 0; c < 3; ++c) d[3 + c] += s[c] * p.next;
                    }
                    Place const p = At(y, m_h, m_outH);
                    float* d = part.data() + n * size_t(p.at - first);
                    for (size_t i = 0; i < n; ++i) d[i] += line[i] * p.here;
                    if (p.next > 0)
                        for (size_t i = 0; i < n; ++i) d[n + i] += line[i] * p.next;
                }
                std::lock_guard<std::mutex> guard(m_lock);
                m_parts[y0] = {first, std::move(part)};
            }
            FloatImage Take()
            {
                FloatImage out;
                out.w = m_outW;
                out.h = m_outH;
                out.px.assign(size_t(m_outW) * m_outH * 3, 0.0f);
                for (auto const& [y0, band] : m_parts) // from the top
                {
                    auto const& [first, part] = band;
                    float* d = out.Row(first);
                    for (size_t i = 0; i < part.size(); ++i) d[i] += part[i];
                }
                return out;
            }

        private:
            struct Place
            {
                int32_t at;
                float here, next; // its share of the smaller picture's pixel there, and of the one after it
            };
            static Place At(int32_t i, int32_t n, int32_t to)
            {
                double const from = double(i) * to / n, until = double(i + 1) * to / n;
                int32_t const at = std::min(int32_t(from), to - 1);
                double const rest = until - (at + 1);
                return rest > 1e-9 && at + 1 < to ? Place{at, float(at + 1 - from), float(rest)} : Place{at, float(until - from), 0.0f};
            }
            int32_t m_w, m_h, m_outW = 0, m_outH = 0;
            std::vector<Place> m_across;
            std::mutex m_lock;
            std::map<int32_t, std::pair<int32_t, std::vector<float>>> m_parts; // by a band's first row: where it begins in the smaller picture, its pixels there
        };
    }

    EngineError ComposeResult(EngineJob const& job, PostOptions const& given, std::vector<uint8_t>& rgb, srup_cancel* cancel)
    {
        PostOptions const post = PostOf(job, given);
        srup_grid const& g = job.Grid();
        size_t const rowBytes = size_t(g.output_width) * 3;
        rgb.assign(rowBytes * g.output_height, 0);
        srup_rect const whole{0, 0, g.output_width, g.output_height};
        if (post.IsIdentity()) return BlendInto(job, whole, SRUP_BLEND_FINAL, SRUP_LAYER_MODEL, SRUP_FORMAT_RGB8, rgb.data(), rowBytes, nullptr, cancel);
        return ComposeBands(
            job, post,
            [&](int32_t y0, int32_t y1, FloatImage const& image, int32_t top) {
                for (int32_t y = y0; y < y1; ++y)
                {
                    float const* s = image.Row(y - top);
                    uint8_t* d = rgb.data() + size_t(y) * rowBytes;
                    for (size_t i = 0; i < rowBytes; ++i) d[i] = ToByte(s[i]);
                }
            },
            cancel);
    }

    EngineError ComposeReduced(EngineJob const& job, PostOptions const& given, int32_t longest, FloatImage& out)
    {
        srup_grid const& g = job.Grid();
        Reducer reducer(g.output_width, g.output_height, longest);
        EngineError const e = ComposeBands(
            job, PostOf(job, given),
            [&](int32_t y0, int32_t y1, FloatImage const& image, int32_t top) { reducer.Band(y0, y1, [&](int32_t y) { return image.Row(y - top); }); }, nullptr);
        out = reducer.Take();
        return e;
    }

    FloatImage ReducedCopy(uint8_t const* rgb, int32_t width, int32_t height, int32_t longest)
    {
        Reducer reducer(width, height, longest);
        std::vector<float> row(size_t(width) * 3);
        reducer.Band(0, height, [&](int32_t y) {
            uint8_t const* s = rgb + size_t(y) * row.size();
            for (size_t i = 0; i < row.size(); ++i) row[i] = s[i] / 255.0f;
            return row.data();
        });
        return reducer.Take();
    }

    ColorStats MeasureColorStats(EngineJob const& job)
    {
        ColorStats st;
        EngineApi const& api = job.Api();
        EngineJob const& original = job.First() ? *job.First() : job; // 16x: the picture the first pass was made of
        srup_image const* image = original.Image().get();
        int32_t const iw = api.srup_image_width(image), ih = api.srup_image_height(image);
        uint8_t const* rgb = api.srup_image_rgb8(image);
        srup_grid const& g = job.Grid();
        int32_t const scale = job.First() ? g.scale * original.Grid().scale : g.scale;
        // With only some tiles present the original is measured where they are: one tile's colours stretched to the
        // whole picture's would be wrong everywhere (a dark tile makes the picture burn out).
        std::vector<srup_rect> present;
        for (int32_t i = 0; i < g.tile_count; ++i)
        {
            if (!job.TileDone(i)) continue;
            srup_tile_info info{};
            info.size = sizeof(info);
            if (api.srup_grid_tile(&g, i, 0, &info) == SRUP_OK) present.push_back(info.visible);
        }
        if (present.empty()) return st;
        bool const whole = int32_t(present.size()) == g.tile_count;
        auto const measured = [&](int32_t x, int32_t y) {
            int32_t const ox = x * scale, oy = y * scale;
            return std::any_of(present.begin(), present.end(), [&](srup_rect const& r) {
                return ox >= r.x && ox < r.x + r.width && oy >= r.y && oy < r.y + r.height;
            });
        };
        double sum[3]{}, sq[3]{};
        double count = 0;
        for (int32_t y = 0; y < ih; y += 4)
            for (int32_t x = 0; x < iw; x += 4)
            {
                if (!whole && !measured(x, y)) continue;
                uint8_t const* p = rgb + (size_t(y) * iw + x) * 3;
                for (int c = 0; c < 3; ++c)
                {
                    double const v = p[c] / 255.0;
                    sum[c] += v;
                    sq[c] += v * v;
                }
                ++count;
            }
        if (count == 0) return st;
        for (int c = 0; c < 3; ++c)
        {
            st.targetMean[c] = sum[c] / count;
            st.targetStd[c] = std::sqrt(std::max(0.0, sq[c] / count - st.targetMean[c] * st.targetMean[c]));
            sum[c] = sq[c] = 0;
        }
        count = 0;

        // The model's output: every 8th row of the result, where a computed tile covers it. Blended in bands: Flash's
        // blend reads 31 rows around each region, so row by row it would cost many times the whole picture's.
        constexpr int32_t kBand = 512;
        size_t const w = size_t(g.output_width);
        std::vector<float> band(w * std::min(kBand, g.output_height) * 3);
        std::vector<uint8_t> coverage(w * std::min(kBand, g.output_height));
        for (int32_t y0 = 0; y0 < g.output_height; y0 += kBand)
        {
            srup_rect const area{0, y0, g.output_width, std::min(kBand, g.output_height - y0)};
            std::fill(coverage.begin(), coverage.end(), uint8_t(0));
            if (!BlendInto(job, area, SRUP_BLEND_PARTIAL, SRUP_LAYER_MODEL, SRUP_FORMAT_RGB_F32, band.data(), w * 12, coverage.data(), nullptr).Ok()) return st;
            for (int32_t y = 0; y < area.height; y += 8)
                for (size_t x = 0; x < w; x += 4)
                {
                    if (!coverage[y * w + x]) continue;
                    for (int c = 0; c < 3; ++c)
                    {
                        double const v = band[(y * w + x) * 3 + c];
                        sum[c] += v;
                        sq[c] += v * v;
                    }
                    ++count;
                }
        }
        if (count == 0) return st;
        for (int c = 0; c < 3; ++c)
        {
            st.sourceMean[c] = sum[c] / count;
            st.sourceStd[c] = std::sqrt(std::max(0.0, sq[c] / count - st.sourceMean[c] * st.sourceMean[c]));
        }
        st.valid = true;
        return st;
    }

    SerialWorker::SerialWorker() : m_thread([this] { Main(); }) {}

    SerialWorker::~SerialWorker()
    {
        {
            std::lock_guard lock(m_mutex);
            m_stop = true;
            m_tasks.clear();
        }
        m_wake.notify_all();
        m_thread.join();
    }

    void SerialWorker::Post(std::function<void()> fn)
    {
        {
            std::lock_guard lock(m_mutex);
            m_tasks.push_back(std::move(fn));
        }
        m_wake.notify_one();
    }

    void SerialWorker::Clear()
    {
        std::lock_guard lock(m_mutex);
        m_tasks.clear();
    }

    void SerialWorker::Main()
    {
        SetThreadDescription(GetCurrentThread(), L"SR Upscale compositor");
        for (;;)
        {
            std::function<void()> fn;
            {
                std::unique_lock lock(m_mutex);
                m_wake.wait(lock, [this] { return m_stop || !m_tasks.empty(); });
                if (m_stop) return;
                fn = std::move(m_tasks.front());
                m_tasks.pop_front();
            }
            try
            {
                fn();
            }
            catch (...) // no memory for it: this part of the "after" side stays as it was
            {
            }
        }
    }
}
