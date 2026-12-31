// Test driver over the app's own ImageOps.cpp, Sizes.cpp, Grey.cpp and Modes.cpp, for test_ops.py. Images are raw
// files (float32 or uint8, interleaved RGB). The .inc files are parts of Compose.cpp, cut out by the
// test; the few types they need are stood in for here.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "Blur.h"
#include "Grey.h"
#include "ImageOps.h"
#include "Modes.h"

using namespace srup_app;

// ---- stand-ins for the engine, every tile present ----
struct srup_image { int32_t w, h; uint8_t const* rgb; };

namespace srup_app
{
    struct EngineApi
    {
        static int32_t srup_image_width(::srup_image const* i) { return i->w; }
        static int32_t srup_image_height(::srup_image const* i) { return i->h; }
        static uint8_t const* srup_image_rgb8(::srup_image const* i) { return i->rgb; }
        static srup_status srup_grid_tile(srup_grid const* g, int32_t, int32_t, srup_tile_info* info)
        {
            info->visible.x = info->visible.y = 0;
            info->visible.width = g->output_width;
            info->visible.height = g->output_height;
            return SRUP_OK;
        }
    };

    struct Holder
    {
        ::srup_image const* p;
        ::srup_image const* get() const { return p; }
    };

    struct EngineJob
    {
        EngineApi api;
        ::srup_image image;
        srup_grid grid{};
        float const* model;
        EngineJob const* first = nullptr; // 16x: the first pass
        EngineApi const& Api() const { return api; }
        Holder Image() const { return {&image}; }
        srup_grid const& Grid() const { return grid; }
        bool TileDone(int32_t) const { return true; }
        EngineJob const* First() const { return first; }
        EngineJob const& Original() const { return first ? first->Original() : *this; }
        bool finer = false; // Ultra upscale's last pass
        bool IsFiner() const { return finer; }
    };

    struct EngineError { bool Ok() const { return true; } };

    // Whole rows only.
    EngineError BlendInto(EngineJob const& job, srup_rect area, int, int, int, float* out, size_t, uint8_t* coverage, void*)
    {
        size_t const w = size_t(area.width);
        std::memcpy(out, job.model + size_t(area.y) * w * 3, w * area.height * 12);
        if (coverage) std::memset(coverage, 1, w * area.height);
        return {};
    }

#include "clip.inc"          // Clip, Grow
#include "original_into.inc" // OriginalInto
#include "reducer.inc"       // Reducer
#include "measure_stats.inc" // MeasureColorStats
}

template <class T>
static std::vector<T> Load(char const* path, size_t n)
{
    std::vector<T> v(n);
    FILE* f = std::fopen(path, "rb");
    if (!f || std::fread(v.data(), sizeof(T), n, f) != n) std::exit(2);
    std::fclose(f);
    return v;
}

template <class T>
static void Save(char const* path, std::vector<T> const& v)
{
    FILE* f = std::fopen(path, "wb");
    if (!f || std::fwrite(v.data(), sizeof(T), v.size(), f) != v.size()) std::exit(3);
    std::fclose(f);
}

int main(int argc, char** argv)
{
    std::string const cmd = argc > 1 ? argv[1] : "";
    auto num = [&](int i) { return std::atof(argv[i]); };
    auto integer = [&](int i) { return std::atoi(argv[i]); };

    if (cmd == "post") // w h fix fidelity sharpen method image bicubic|- source|- sw sh out levels lightness measured|-
    {
        int const w = integer(2), h = integer(3);
        size_t const n = size_t(w) * h * 3;
        PostOptions post;
        post.colorFix = static_cast<ColorFix>(integer(4));
        post.fidelity = num(5);
        post.sharpen = num(6);
        post.sharpenMethod = static_cast<SharpenMethod>(integer(7));
        post.waveletLevels = integer(14);
        post.waveletLightness = integer(15) != 0;
        FloatImage image{w, h, Load<float>(argv[8], n)}, bicubic;
        if (std::strcmp(argv[9], "-")) bicubic = {w, h, Load<float>(argv[9], n)};
        if (post.colorFix == ColorFix::AdaIN)
        {
            int const sw = integer(11), sh = integer(12);
            auto const source = Load<uint8_t>(argv[10], size_t(sw) * sh * 3);
            auto const measured = std::strcmp(argv[16], "-") ? Load<float>(argv[16], n) : image.px;
            EngineJob job{{}, {sw, sh, source.data()}, {}, measured.data()};
            job.grid.tile_count = 1;
            job.grid.scale = 1;
            job.grid.output_width = w;
            job.grid.output_height = h;
            post.stats = MeasureColorStats(job);
        }
        ApplyOperations(post, image, bicubic);
        Save(argv[13], image.px);
    }
    else if (cmd == "bw") // w h image
    {
        int const w = integer(2), h = integer(3);
        auto const rgb = Load<uint8_t>(argv[4], size_t(w) * h * 3);
        BwMeasure const m = MeasureBlackAndWhite(rgb.data(), w, h, size_t(w) * 3);
        std::printf("%.17g %.17g %d %d %d\n", m.residue, m.bandResidue, m.blackAndWhite, m.colourless, m.neutral);
    }
    else if (cmd == "blur") // w h sigma floats? image out: between two passes
    {
        int const w = integer(2), h = integer(3);
        size_t const n = size_t(w) * h * 3;
        std::vector<uint8_t> out(n);
        if (integer(5))
        {
            FloatImage const image{w, h, Load<float>(argv[6], n)};
            BlurRows(image, 0, h, 0, h, num(4), out);
        }
        else
            out = BlurRgb8(Load<uint8_t>(argv[6], n), w, h, num(4));
        Save(argv[7], out);
    }
    else if (cmd == "enlarge") // w h finer? width height image out: the original of a second pass, or of Ultra upscale's last one
    {
        int const w = integer(2), h = integer(3), width = integer(5), height = integer(6);
        size_t const n = size_t(w) * h * 3;
        bool const finer = integer(4) != 0;
        std::vector<float> small;
        std::vector<uint8_t> photo;
        if (finer) photo = Load<uint8_t>(argv[7], n);
        else small = Load<float>(argv[7], n);
        EngineJob first{{}, {w, h, photo.data()}, {}, small.data()}, job{};
        first.grid.width = first.grid.output_width = w;
        first.grid.height = first.grid.output_height = h;
        job.grid.output_width = width; // OriginalInto takes the factor from the two sizes
        job.grid.output_height = height;
        job.first = &first;
        job.finer = finer;
        FloatImage out;
        OriginalInto(job, {0, 0, width, height}, SRUP_BLEND_FINAL, out, nullptr);
        Save(argv[8], out.px);
    }
    else if (cmd == "reduce") // w h longest image out
    {
        int const w = integer(2), h = integer(3);
        FloatImage const image{w, h, Load<float>(argv[5], size_t(w) * h * 3)};
        Reducer reducer(w, h, integer(4));
        reducer.Band(0, h, [&](int32_t y) { return image.Row(y); });
        FloatImage const out = reducer.Take();
        std::printf("%d %d\n", out.w, out.h);
        Save(argv[6], out.px);
    }
    else if (cmd == "resize") // sw sh mode width height fit condition image out
    {
        int const sw = integer(2), sh = integer(3);
        auto const rgb = Load<uint8_t>(argv[9], size_t(sw) * sh * 3);
        ResizeSettings r;
        r.mode = static_cast<ResizeMode>(integer(4));
        r.width = integer(5);
        r.height = integer(6);
        r.fit = static_cast<FitMode>(integer(7));
        r.condition = static_cast<ResizeCondition>(integer(8));
        PixelSize const size{uint32_t(sw), uint32_t(sh)};
        PixelSize const in = PreResize(size, r);
        SourceRect const region = SourceRegion(size, r);
        PixelSize const back = OriginalSize(size, r);
        std::printf("%u %u %u %u\n", in.w, in.h, back.w, back.h);
        // As MainWindow.Run.cpp: the source itself when nothing changes.
        if (in == size && region.x == 0 && region.y == 0 && region.w == size.w && region.h == size.h) Save(argv[10], rgb);
        else Save(argv[10], ResizeRgb8(rgb.data(), sw, sh, region, int32_t(in.w), int32_t(in.h)));
        Save(argv[11], ResizeRgbF(rgb.data(), sw, sh, region, int32_t(in.w), int32_t(in.h)).px);
    }
    else if (cmd == "plan") // stdin: w h mode
    {
        int w, h;
        std::string mode;
        while (std::cin >> w >> h >> mode)
        {
            srup_video::SourceInfo s;
            s.width = w;
            s.height = h;
            srup_video::OutputPlan p;
            srup_video::OutputMode m{};
            srup_video::ParseMode(mode, m);
            auto const st = srup_video::PlanOutput(s, m, p);
            if (!st) std::printf("ERR %s\n", st.message.c_str());
            else std::printf("%d %d %d %.17g\n", p.engineScale, p.resampleWidth, p.resampleHeight, p.ratio);
        }
    }
    else if (cmd == "step") // stdin: ratio creativity, then x1 x2 x4 baked as "count values..."
    {
        double ratio;
        int creativity;
        while (std::cin >> ratio >> creativity)
        {
            srup_video::TimestepTable t;
            for (auto* v : {&t.x1, &t.x2, &t.x4, &t.baked})
            {
                size_t n;
                std::cin >> n;
                v->resize(n);
                for (auto& f : *v) std::cin >> f;
            }
            std::printf("%.9g\n", srup_video::SnapToBaked(srup_video::TimestepForRatio(ratio, creativity, t), t.baked));
        }
    }
    else
        return 1;
    return 0;
}
