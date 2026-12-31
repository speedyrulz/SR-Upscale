#include "Compose.h"

#include "Knots.h"
#include "RedrawLayer.h"
#include "Ultra.h"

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

        // What Ultra's last pass has kept beside its picture, to be laid on it after everything else (`grain` stays empty for all others).
        EngineError GrainOf(EngineJob const& job, srup_rect const& area, srup_blend_mode mode, std::vector<float>& grain, srup_cancel* cancel)
        {
            if (!job.IsFiner()) return {};
            grain.assign(size_t(area.width) * area.height * 3, 0.0f);
            return BlendInto(job, area, mode, SRUP_LAYER_GRAIN, SRUP_FORMAT_RGB_F32, grain.data(), size_t(area.width) * 12, nullptr, cancel);
        }

        // The upscale with what has been redrawn of it, before any operation.
        EngineError ModelInto(EngineJob const& job, PostOptions const& post, srup_rect region, srup_blend_mode mode, srup_pixel_format format, void* pixels,
                              size_t stride, uint8_t* coverage, srup_cancel* cancel)
        {
            EngineError e = BlendInto(job, region, mode, SRUP_LAYER_MODEL, format, pixels, stride, coverage, cancel);
            if (!e.Ok() || !post.redrawn) return e;
            RedrawLayer const& redrawn = *post.redrawn;
            if (format == SRUP_FORMAT_RGB_F32) return redrawn.LayOnto(job, region, static_cast<float*>(pixels), stride / sizeof(float), cancel);
            // Bytes: only the pixels that it changes are worked out in float and written again; all others stay the engine's own.
            size_t const each = format == SRUP_FORMAT_BGRA8 ? 4 : 3;
            size_t const red = format == SRUP_FORMAT_BGRA8 ? 2 : 0;
            for (srup_rect const& r : redrawn.In(job, region))
            {
                size_t const row = size_t(r.width) * 3;
                std::vector<float> normal(row * r.height);
                e = BlendInto(job, r, mode, SRUP_LAYER_MODEL, SRUP_FORMAT_RGB_F32, normal.data(), row * sizeof(float), nullptr, cancel);
                if (!e.Ok()) return e;
                std::vector<float> laid = normal;
                if (e = redrawn.LayOnto(job, r, laid.data(), row, cancel); !e.Ok()) return e;
                for (int32_t y = 0; y < r.height; ++y)
                {
                    float const *a = normal.data() + size_t(y) * row, *b = laid.data() + size_t(y) * row;
                    uint8_t* d = static_cast<uint8_t*>(pixels) + size_t(r.y - region.y + y) * stride + size_t(r.x - region.x) * each;
                    for (int32_t x = 0; x < r.width; ++x, a += 3, b += 3, d += each)
                        if (a[0] != b[0] || a[1] != b[1] || a[2] != b[2]) d[red] = ToByte(b[0]), d[1] = ToByte(b[1]), d[2 - red] = ToByte(b[2]);
                }
            }
            return e;
        }

        // The second pass of 16x: a pixel of the original is four times as wide there as at 4x, and so must be the Wavelet color
        // fix's split. Without it the original's own blur is laid over the result.
        PostOptions PostOf(EngineJob const& job, PostOptions post)
        {
            if (job.First()) // (of Ultra's last pass 1: its result is no larger than an upscale of that size)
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
            // Of Ultra's last pass it is the photo, enlarged to the result at once.
            bool const finer = job.IsFiner();
            srup_grid const& g = finer ? job.Original().Grid() : first->Grid();
            int32_t const gw = finer ? g.width : g.output_width, gh = finer ? g.height : g.output_height;
            double const byX = double(job.Grid().output_width) / gw, byY = double(job.Grid().output_height) / gh;
            srup_rect const from = Clip(Grow({int32_t(area.x / byX), int32_t(area.y / byY), int32_t(area.width / byX) + 2, int32_t(area.height / byY) + 2}, 2), gw, gh);
            std::vector<float> small(size_t(from.width) * from.height * 3);
            if (finer)
            {
                uint8_t const* const photo = job.Api().srup_image_rgb8(job.Original().Image().get());
                for (int32_t y = 0; y < from.height; ++y)
                    std::transform(photo + (size_t(from.y + y) * gw + from.x) * 3, photo + (size_t(from.y + y) * gw + from.x + from.width) * 3, small.begin() + size_t(y) * from.width * 3,
                                   [](uint8_t v) { return v / 255.0f; });
            }
            else if (EngineError e = BlendInto(*first, from, SRUP_BLEND_FINAL, SRUP_LAYER_BICUBIC, SRUP_FORMAT_RGB_F32, small.data(), size_t(from.width) * 12, nullptr, cancel); !e.Ok())
                return e;
            // Each of four neighbours a pixel is made of: which, and how much of it.
            struct Taps { int32_t at[4]; float weight[4]; };
            auto tapsOf = [](double by, int32_t x0, int32_t n, int32_t start, int32_t count) {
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
            auto const across = tapsOf(byX, area.x, area.width, from.x, from.width), down = tapsOf(byY, area.y, area.height, from.y, from.height);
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
            if (post.IsIdentity() && !job.IsFiner())
            {
                EngineError e = ModelInto(job, post, region, SRUP_BLEND_PARTIAL, SRUP_FORMAT_BGRA8, bgra.data(), size_t(region.width) * 4, coverage.data(),
                                          cancel);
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
                EngineError e = ModelInto(job, post, area, SRUP_BLEND_PARTIAL, SRUP_FORMAT_RGB_F32, model.px.data(), size_t(area.width) * 12,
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
                std::vector<float> grain;
                if (e = GrainOf(job, area, SRUP_BLEND_PARTIAL, grain, cancel); !e.Ok()) return e;
                if (!grain.empty()) LayGrain(model, grain);
                if (!grain.empty() && plain) LayGrain(before, grain);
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

    EngineError ComposeKnots(EngineJob const& job, std::vector<PostOptions> const& given, PixelSize shown, int level, PixelRect const& at,
                             std::vector<std::vector<uint32_t>>& out, StopAsked const& stop)
    {
        out.clear();
        srup_grid const& g = job.Grid();
        if (at.w <= 0 || at.h <= 0 || !shown.w || !shown.h) return {};
        std::vector<PostOptions> posts;
        int32_t margin = 0;
        bool bicubics = false;
        for (PostOptions const& p : given)
        {
            posts.push_back(PostOf(job, p));
            margin = std::max(margin, OperationsMargin(posts.back()));
            bicubics = bicubics || posts.back().NeedsBicubic();
        }
        // Where the pixels begin in the result, and the last one ends (as ComposePatch and the levels below it have them).
        auto const edges = [&](int32_t from, int32_t count, uint32_t size, int32_t full) {
            std::vector<int32_t> e(size_t(count) + 1);
            for (int32_t i = 0; i <= count; ++i)
                e[size_t(i)] = std::clamp(int32_t(std::floor(double(std::min(int64_t(from + i) << level, int64_t(size))) * full / size)), 0, full);
            return e;
        };
        bool const several = level > 0 || int32_t(shown.w) < g.output_width; // the exact picture cuts each of the result's pixels before it takes their average
        std::vector<int32_t> const xs = edges(at.x, at.w, shown.w, g.output_width), ys = edges(at.y, at.h, shown.h, g.output_height);
        std::vector<std::vector<uint32_t>> made(posts.size(), std::vector<uint32_t>(size_t(at.w) * size_t(at.h)));
        // In pieces: a tile of a much reduced level is a large part of the result.
        auto const next = [](std::vector<int32_t> const& e, size_t from) {
            constexpr int32_t kMost = 1200;
            size_t to = from + 1;
            while (to + 1 < e.size() && e[to + 1] - e[from] <= kMost) ++to;
            return to;
        };
        for (size_t y0 = 0, y1; y0 < size_t(at.h); y0 = y1)
        {
            y1 = next(ys, y0);
            for (size_t x0 = 0, x1; x0 < size_t(at.w); x0 = x1)
            {
                x1 = next(xs, x0);
                if (Stopped(stop)) return {};
                srup_rect const region{xs[x0], ys[y0], xs[x1] - xs[x0], ys[y1] - ys[y0]};
                if (region.width <= 0 || region.height <= 0) continue;
                srup_rect const area = Clip(Grow(region, margin), g.output_width, g.output_height);
                size_t const n = size_t(area.width) * area.height;
                FloatImage model, bicubic;
                model.w = area.width, model.h = area.height;
                model.px.assign(n * 3, 0.0f);
                std::vector<uint8_t> coverage(n, 0);
                // (What has been redrawn differs from one of `posts` to the other as little as the job.)
                EngineError e = ModelInto(job, posts[0], area, SRUP_BLEND_PARTIAL, SRUP_FORMAT_RGB_F32, model.px.data(), size_t(area.width) * 12, coverage.data(), nullptr);
                if (!e.Ok()) return e;
                FillUncovered(model, coverage);
                if (bicubics)
                {
                    if (e = OriginalInto(job, area, SRUP_BLEND_PARTIAL, bicubic, nullptr); !e.Ok()) return e;
                    FillUncovered(bicubic, coverage);
                }
                std::vector<float> grain;
                if (e = GrainOf(job, area, SRUP_BLEND_PARTIAL, grain, nullptr); !e.Ok()) return e;
                for (size_t k = 0; k < posts.size(); ++k)
                {
                    if (Stopped(stop)) return {};
                    FloatImage image = k + 1 < posts.size() ? model : std::move(model);
                    ApplyOperations(posts[k], image, bicubic, nullptr, {area.x, area.y, g.output_width, g.output_height});
                    if (!grain.empty()) LayGrain(image, grain);
                    ParallelFor(int32_t(y1 - y0), [&](int32_t from, int32_t to) {
                        for (size_t y = y0 + size_t(from); y < y0 + size_t(to); ++y)
                            for (size_t x = x0; x < x1; ++x)
                            {
                                float sum[3] = {};
                                uint32_t count = 0, covered = 0;
                                for (int32_t sy = ys[y]; sy < ys[y + 1]; ++sy)
                                {
                                    float const* s = image.Row(sy - area.y) + size_t(xs[x] - area.x) * 3;
                                    uint8_t const* c = coverage.data() + size_t(sy - area.y) * area.width + (xs[x] - area.x);
                                    for (int32_t sx = xs[x]; sx < xs[x + 1]; ++sx, s += 3, ++c)
                                    {
                                        ++count;
                                        if (!*c) continue;
                                        ++covered;
                                        for (int32_t i = 0; i < 3; ++i) sum[i] += several ? std::clamp(s[i], 0.0f, 1.0f) : s[i];
                                    }
                                }
                                if (!covered) continue; // nothing is seen there
                                for (float& v : sum) v /= float(covered);
                                made[k][y * size_t(at.w) + x] = PackKnot(sum, float(covered) / float(count));
                            }
                    });
                }
            }
        }
        out = std::move(made);
        return {};
    }

    std::vector<srup_rect> Apart(std::vector<srup_rect> const& first, std::vector<srup_rect> const& then, int32_t most)
    {
        std::vector<int32_t> xs, ys;
        for (auto const* const group : {&first, &then})
            for (srup_rect const& r : *group)
                if (r.width > 0 && r.height > 0) xs.insert(xs.end(), {r.x, r.x + r.width}), ys.insert(ys.end(), {r.y, r.y + r.height});
        for (auto* const at : {&xs, &ys})
        {
            std::sort(at->begin(), at->end());
            at->erase(std::unique(at->begin(), at->end()), at->end());
        }
        if (xs.empty()) return {};
        size_t const across = xs.size() - 1, down = ys.size() - 1;
        auto const place = [](std::vector<int32_t> const& at, int32_t v) { return size_t(std::lower_bound(at.begin(), at.end(), v) - at.begin()); };
        std::vector<uint8_t> group(across * down, 0); // 1: in `first`, 2: only in `then`
        auto const mark = [&](std::vector<srup_rect> const& rects, uint8_t as) {
            for (srup_rect const& r : rects)
            {
                if (r.width <= 0 || r.height <= 0) continue;
                size_t const x0 = place(xs, r.x), x1 = place(xs, r.x + r.width), y1 = place(ys, r.y + r.height);
                for (size_t y = place(ys, r.y); y < y1; ++y) std::fill(group.begin() + ptrdiff_t(y * across + x0), group.begin() + ptrdiff_t(y * across + x1), as);
            }
        };
        mark(then, 2);
        mark(first, 1);
        std::vector<srup_rect> parts;
        for (uint8_t const as : {uint8_t(1), uint8_t(2)})
        {
            std::vector<srup_rect> whole;
            size_t above = 0; // the first of those that end where this row begins
            for (size_t y = 0; y < down; ++y)
            {
                size_t const row = whole.size();
                std::vector<srup_rect> going; // grown by this row
                for (size_t x = 0; x < across; ++x)
                {
                    if (group[y * across + x] != as) continue;
                    size_t const x0 = x;
                    while (x + 1 < across && group[y * across + x + 1] == as) ++x;
                    srup_rect r{xs[x0], ys[y], xs[x + 1] - xs[x0], ys[y + 1] - ys[y]};
                    for (size_t i = above; i < row; ++i)
                        if (whole[i].height > 0 && whole[i].x == r.x && whole[i].width == r.width && whole[i].y + whole[i].height == r.y)
                        {
                            r.y = whole[i].y;
                            r.height += whole[i].height;
                            whole[i].height = 0;
                        }
                    going.push_back(r);
                }
                whole.insert(whole.end(), going.begin(), going.end());
                above = row;
            }
            for (srup_rect const& r : whole)
            {
                if (r.height <= 0) continue;
                int32_t const nx = (r.width + most - 1) / most, ny = (r.height + most - 1) / most;
                for (int32_t j = 0; j < ny; ++j)
                    for (int32_t i = 0; i < nx; ++i)
                    {
                        auto const cut = [](int32_t n, int32_t of, int32_t at) { return int32_t(int64_t(n) * at / of); };
                        int32_t const x0 = cut(r.width, nx, i), y0 = cut(r.height, ny, j);
                        parts.push_back({r.x + x0, r.y + y0, cut(r.width, nx, i + 1) - x0, cut(r.height, ny, j + 1) - y0});
                    }
            }
        }
        return parts;
    }

    namespace
    {
        // Of the tiles that are there, what lies in `area`.
        std::vector<srup_rect> TilesThere(EngineJob const& job, srup_rect const& area)
        {
            std::vector<srup_rect> there;
            srup_grid const& g = job.Grid();
            for (int32_t i = 0; i < g.tile_count; ++i)
            {
                srup_tile_info info{};
                info.size = sizeof(info);
                if (job.Api().srup_grid_tile(&g, i, 0, &info) != SRUP_OK) continue;
                srup_rect const& t = info.visible;
                int32_t const x0 = std::max(t.x, area.x), y0 = std::max(t.y, area.y);
                int32_t const x1 = std::min(t.x + t.width, area.x + area.width), y1 = std::min(t.y + t.height, area.y + area.height);
                if (x0 < x1 && y0 < y1 && job.TileDone(i)) there.push_back({x0, y0, x1 - x0, y1 - y0});
            }
            return there;
        }

        // ComposeBgra, and the tiles that are in its pixels. One can come meanwhile, and then nobody knows whether it is in them: once more.
        EngineError ComposeTiles(EngineJob const& job, srup_rect const& area, PostOptions const& post, std::vector<uint8_t>& bgra, srup_cancel* cancel,
                                 std::vector<uint8_t>* plain, std::vector<srup_rect>& tiles)
        {
            tiles = TilesThere(job, area);
            for (;;)
            {
                EngineError const e = ComposeBgra(job, area, post, bgra, cancel, plain);
                if (!e.Ok()) return e;
                std::vector<srup_rect> now = TilesThere(job, area);
                if (now.size() == tiles.size()) return e;
                tiles = std::move(now);
            }
        }
    }

    EngineError ComposePatch(EngineJob const& job, srup_rect changed, PostOptions const& given, double reduction, AfterPatch& out, srup_cancel* cancel,
                             bool withPlain)
    {
        PostOptions const post = PostOf(job, given);
        srup_grid const& g = job.Grid();
        int32_t const seams = job.IsFiner() ? 20 : g.tiling == SRUP_TILING_AREA ? 4 : 0; // a tile changes so much around itself (srup_job_blend; the seams of Ultra's last pass are narrow)
        srup_rect const affected = Clip(Grow(changed, seams + (post.IsIdentity() ? 0 : OperationsMargin(post))), g.output_width, g.output_height);
        out = {};
        if (affected.width <= 0 || affected.height <= 0) return {};
        if (reduction >= 1)
        {
            out.x = uint32_t(affected.x);
            out.y = uint32_t(affected.y);
            out.w = uint32_t(affected.width);
            out.h = uint32_t(affected.height);
            std::vector<srup_rect> tiles;
            EngineError const e = ComposeTiles(job, affected, post, out.bgra, cancel, withPlain ? &out.plain : nullptr, tiles);
            for (srup_rect const& t : tiles) out.tiles.push_back({t.x, t.y, t.width, t.height});
            return e;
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
        std::vector<srup_rect> tiles;
        EngineError e = ComposeTiles(job, source, post, full, cancel, withPlain ? &fullPlain : nullptr, tiles);
        if (!e.Ok()) return e;
        out.x = uint32_t(dx0);
        out.y = uint32_t(dy0);
        out.w = uint32_t(dx1 - dx0);
        out.h = uint32_t(dy1 - dy0);
        for (srup_rect const& t : tiles)
        {
            int32_t const x0 = std::max(dx0, int32_t(std::lround(t.x / fx))), x1 = std::min(dx1, int32_t(std::lround((t.x + t.width) / fx)));
            int32_t const y0 = std::max(dy0, int32_t(std::lround(t.y / fy))), y1 = std::min(dy1, int32_t(std::lround((t.y + t.height) / fy)));
            if (x0 < x1 && y0 < y1) out.tiles.push_back({x0, y0, x1 - x0, y1 - y0});
        }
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
        ImagePlace const place{int32_t(out.x), int32_t(out.y), fullWidth, fullHeight};
        ApplyColorStep(color, rgb.data(), int32_t(out.w), int32_t(out.h), place);
        ApplyGrain(color, rgb.data(), int32_t(out.w), int32_t(out.h), place);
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

    namespace
    {
        // The touch-up and the color step on the photo, whole, as EditedInput has them: Recover tones, the touch-up's tones, the colors, the
        // touch-up's colors; then Skin tones, which leaves its hints alone. false: told to stop, or it failed.
        bool TouchPhoto(FloatImage& photo, ColorStep const& color, SourceTouch const& touch, TouchPlace const& at)
        {
            EngineApi const& api = *touch.api;
            TouchUp const& t = touch.state->touch;
            ImagePlace const all{0, 0, photo.w, photo.h};
            EngineError error;
            std::shared_ptr<srup_touch_measure const> light;
            if (t.tones.Before())
            {
                light = touch.input ? touch.light->Of(api, *touch.input, error) : touch.light->Of(api, photo.px.data(), photo.w, photo.h, error);
                if (!error.Ok()) return false;
            }
            if (Stopped(touch.stop)) return false; // while a slider moves, one after the other is asked for
            ApplyToneStep(color.tone, photo.px.data(), photo.w, photo.h, all);
            if (Stopped(touch.stop)) return false;
            if (light) error = ApplyTouchTones(api, *light, t.tones, photo.px.data(), photo.w, photo.h);
            if (!error.Ok() || Stopped(touch.stop)) return false;
            ColorStep colors = color, skin;
            colors.tone = {};
            colors.skin = {};
            ApplyColorStep(colors, photo.px.data(), photo.w, photo.h, all);
            skin.skin = color.skin;
            if (t.tones.After() || t.HasLayers())
            {
                TouchedPicture made; // (Recolor strength is in the colors already)
                if (!ApplyTouchColors(api, t, at, nullptr, 1, photo, made, touch.stop).Ok()) return false;
                skin.hints = made.hints;
            }
            ApplyColorStep(skin, photo.px.data(), photo.w, photo.h, all);
            return !Stopped(touch.stop);
        }
    }

    namespace
    {
        // The pixels of a level that show a part of a picture; of more than `most` a reduced level's.
        struct PartAt
        {
            size_t level = 0;
            double fx = 1, fy = 1; // its pixels for one of the picture
            uint32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
            PartAt(ImagePyramid const& source, SourceRect const& region, double most)
            {
                for (double area = region.w * region.h; area > most && level + 1 < source.levels.size(); area /= 4) ++level;
                HostImage const& s = source.levels[level];
                fx = double(s.w) / source.Width(), fy = double(s.h) / source.Height();
                x0 = uint32_t(std::clamp(std::floor(region.x * fx), 0.0, s.w - 1.0)), y0 = uint32_t(std::clamp(std::floor(region.y * fy), 0.0, s.h - 1.0));
                x1 = uint32_t(std::clamp(std::ceil((region.x + region.w) * fx), x0 + 1.0, double(s.w)));
                y1 = uint32_t(std::clamp(std::ceil((region.y + region.h) * fy), y0 + 1.0, double(s.h)));
            }
            FloatImage Floats(HostImage const& s) const
            {
                FloatImage out;
                out.w = int32_t(x1 - x0);
                out.h = int32_t(y1 - y0);
                out.px.resize(size_t(out.w) * out.h * 3);
                ParallelFor(out.h, [&](int32_t from, int32_t to) {
                    for (int32_t y = from; y < to; ++y)
                    {
                        uint8_t const* p = s.Row(y0 + uint32_t(y)) + size_t(x0) * 4;
                        float* r = out.Row(y);
                        for (int32_t x = 0; x < out.w; ++x)
                            for (int c = 0; c < 3; ++c) r[x * 3 + c] = p[x * 4 + 2 - c] / 255.0f;
                    }
                });
                return out;
            }
        };
    }

    SliderPositionPtr LightOf::Position(EngineApi const& api, ToneSliders const& sliders) const
    {
        EngineError error;
        std::shared_ptr<srup_touch_measure const> measure = light->Made();
        if (!measure && input) measure = light->Of(api, *input, error);
        else if (!measure && photo && !photo->levels.empty() && region.w > 0 && region.h > 0)
        {
            PartAt const part(*photo, region, 4e6); // a smaller copy says the same
            FloatImage const rgb = part.Floats(photo->levels[part.level]);
            measure = light->Of(api, rgb.px.data(), rgb.w, rgb.h, error);
        }
        return measure ? PositionOf(api, *measure, sliders, error) : nullptr;
    }

    std::shared_ptr<ImagePyramid> ColorSource(ImagePyramid const& source, SourceRect const& region, ColorStep const& color, SourceRect& placed, SourceTouch const& touch)
    {
        if (source.levels.empty() || region.w <= 0 || region.h <= 0) return nullptr;
        PartAt const part(source, region, 16e6);
        HostImage const& s = source.levels[part.level];
        double const fx = part.fx, fy = part.fy;
        uint32_t const x0 = part.x0, y0 = part.y0, x1 = part.x1, y1 = part.y1;
        placed = {region.x * fx - x0, region.y * fy - y0, region.w * fx, region.h * fy};
        try
        {
            auto out = std::make_shared<ImagePyramid>();
            HostImage& d = out->levels.emplace_back();
            if (!d.Allocate(x1 - x0, y1 - y0)) return nullptr;
            FloatImage touched;
            if (touch.state)
            {
                touched = part.Floats(s);
                TouchPlace const at{{x0 / fx, y0 / fy, d.w / fx, d.h / fy}, {source.Width(), source.Height()}, {d.w, d.h}};
                if (!TouchPhoto(touched, color, touch, at)) return nullptr;
            }
            constexpr uint32_t kBand = 512;
            for (uint32_t y = 0; y < d.h; y += kBand)
            {
                AfterPatch band;
                band.y = y;
                band.w = d.w;
                band.h = std::min(kBand, d.h - y);
                if (!touch.state) RecolorPlain(color, s.Row(y0 + y) + size_t(x0) * 4, s.stride, int32_t(d.w), int32_t(d.h), band);
                for (uint32_t i = 0; i < band.h; ++i)
                {
                    uint8_t const* from = s.Row(y0 + y + i) + size_t(x0) * 4;
                    uint8_t const* colored = touch.state ? nullptr : band.bgra.data() + size_t(i) * d.w * 4;
                    float const* rgb = touch.state ? touched.Row(int32_t(y + i)) : nullptr;
                    uint8_t* to = d.Row(y + i);
                    for (uint32_t x = 0; x < d.w; ++x)
                    {
                        uint8_t const a = from[x * 4 + 3]; // as transparent as the source
                        for (int c = 0; c < 3; ++c) to[x * 4 + c] = std::min(rgb ? ToByte(rgb[x * 3 + 2 - c]) : colored[x * 4 + c], a);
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
        EngineError ComposeBands(EngineJob const& job, PostOptions const& post, Band const& band, srup_cancel* cancel, int32_t reach = 0)
        {
            srup_grid const& g = job.Grid();
            int32_t const margin = OperationsMargin(post) + reach;
            constexpr int32_t kBand = 512, kAtOnce = 4;
            auto compose = [&](int32_t y0) {
                int32_t const y1 = std::min(g.output_height, y0 + kBand);
                srup_rect const area = Clip({0, y0 - margin, g.output_width, (y1 - y0) + 2 * margin}, g.output_width, g.output_height);
                FloatImage model, bicubic;
                model.w = bicubic.w = area.width;
                model.h = bicubic.h = area.height;
                model.px.assign(size_t(area.width) * area.height * 3, 0.0f);
                EngineError e =
                    ModelInto(job, post, area, SRUP_BLEND_FINAL, SRUP_FORMAT_RGB_F32, model.px.data(), size_t(area.width) * 12, nullptr, cancel);
                if (!e.Ok()) return e;
                if (post.NeedsBicubic())
                {
                    e = OriginalInto(job, area, SRUP_BLEND_FINAL, bicubic, cancel);
                    if (!e.Ok()) return e;
                }
                ApplyOperations(post, model, bicubic, nullptr, {area.x, area.y, g.output_width, g.output_height});
                std::vector<float> grain;
                if (e = GrainOf(job, area, SRUP_BLEND_FINAL, grain, cancel); !e.Ok()) return e;
                if (!grain.empty()) LayGrain(model, grain);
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
        if (post.IsIdentity() && !job.IsFiner()) return ModelInto(job, post, whole, SRUP_BLEND_FINAL, SRUP_FORMAT_RGB8, rgb.data(), rowBytes, nullptr, cancel);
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

    EngineError ComposeFloat(EngineJob const& job, PostOptions const& given, int32_t reach, FloatBand const& band, srup_cancel* cancel)
    {
        return ComposeBands(job, PostOf(job, given), band, cancel, reach);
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
        EngineJob const& original = job.Original(); // of several passes the picture the first was made of
        srup_image const* image = original.Image().get();
        int32_t const iw = api.srup_image_width(image), ih = api.srup_image_height(image);
        uint8_t const* rgb = api.srup_image_rgb8(image);
        srup_grid const& g = job.Grid();
        double const scaleX = double(g.output_width) / iw, scaleY = double(g.output_height) / ih;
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
            int32_t const ox = int32_t(x * scaleX), oy = int32_t(y * scaleY);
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
