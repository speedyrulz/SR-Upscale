// Test driver over the app's own face code, for test_faces.py. Pictures are raw files (float32 or uint8, interleaved RGB). The test compiles
// this with FaceRules, SmallFaces, Redraw, FaceFinish, LayBack, RedEyes and what those need, and with FaceFinder.cpp, in which it changes how the file is
// opened, for a wide path is only for Windows. json.inc is ParseJson, cut out of Restore.cpp by the test.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "FaceFinder.h"
#include "FaceFinish.h"
#include "SoftParts.h"
#include "RedEyes.h"
#include "Restore.h"
#include "SmallFaces.h"

namespace srup_app
{
#include "json.inc"
}
using namespace srup_app;

template <class T>
static std::vector<T> read(std::string const& path)
{
    std::ifstream f(path, std::ios::binary);
    std::vector<char> const bytes(std::istreambuf_iterator<char>(f), {});
    std::vector<T> out(bytes.size() / sizeof(T));
    std::memcpy(out.data(), bytes.data(), out.size() * sizeof(T));
    return out;
}
template <class T>
static void write(std::string const& path, std::vector<T> const& data)
{
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<char const*>(data.data()), std::streamsize(data.size() * sizeof(T)));
}
static void print(std::vector<FaceBox> const& boxes)
{
    for (FaceBox const& b : boxes) std::printf("face %.9g %.9g %.9g %.9g %.9g\n", b.x0, b.y0, b.x1, b.y1, b.score);
}
static void print(SmallFaces const& f)
{
    std::printf("crowd %zu\n", f.crowd);
    for (HeadBox const& h : f.soft.heads) std::printf("soft %.9g %.9g %.9g %.9g\n", h.x0, h.y0, h.x1, h.y1);
    for (HeadBox const& h : f.heads) std::printf("head %.9g %.9g %.9g %.9g\n", h.x0, h.y0, h.x1, h.y1);
    for (FaceWindow const& w : f.windows)
    {
        std::printf("window %d %d %d %d", w.at.x, w.at.y, w.at.w, w.at.h);
        for (uint32_t i : w.heads) std::printf(" %u", i);
        std::printf("\n");
    }
}

int main(int argc, char** argv)
{
    std::string const what = argv[1];
    auto const number = [&](int i) { return std::atoi(argv[i]); };
    int const w = number(2), h = number(3);
    std::shared_ptr<FaceNet const> net;
    auto const load = [&](char const* path) {
        std::string error, name = path;
        net = FaceNet::Load(std::wstring(name.begin(), name.end()), error);
        if (!net) std::fprintf(stderr, "%s\n", error.c_str()), std::exit(2);
    };
    if (what == "find") // photo, net, enlarged, sure
    {
        load(argv[5]);
        auto const rgb = read<uint8_t>(argv[4]);
        FaceSearch how;
        how.enlarged = std::atof(argv[6]), how.sure = float(std::atof(argv[7]));
        std::vector<FaceBox> found;
        if (!net->Find(PhotoOf(rgb.data(), w, h, size_t(w) * 3, 3, false), how, found)) return 3;
        print(found);
    }
    else if (what == "red") // photo, result, net, or "-" and the faces on standard input
    {
        auto rgb = read<uint8_t>(argv[4]);
        std::vector<RedEye> eyes;
        if (std::string(argv[6]) != "-")
        {
            load(argv[6]);
            if (!FindRedEyes(*net, rgb.data(), w, h, eyes)) return 3;
        }
        else
        {
            std::vector<FaceBox> faces;
            for (FaceBox f; std::cin >> f.x0 >> f.y0 >> f.x1 >> f.y1;) faces.push_back(f);
            eyes = RedEyesIn(rgb.data(), w, h, faces);
        }
        for (RedEye const& e : eyes) std::printf("eye %.9g %.9g %.9g %.9g %.9g\n", e.x, e.y, e.r, e.low, e.high);
        FixRedEyes(rgb.data(), w, h, eyes);
        write(argv[5], rgb);
    }
    else if (what == "small") // scale, and on standard input: the faces; those of the extra look; for each window how many more; and those
    {
        std::vector<FaceBox> faces;
        size_t n = 0;
        std::cin >> n;
        auto const some = [&](size_t count) {
            std::vector<FaceBox> out(count);
            for (FaceBox& f : out) std::cin >> f.x0 >> f.y0 >> f.x1 >> f.y1 >> f.score;
            return out;
        };
        std::vector<FaceBox> const first = some(n);
        std::cin >> n;
        SmallFaces plan = FacesOf(first, {uint32_t(w), uint32_t(h)}, number(4), some(n));
        std::vector<std::vector<FaceBox>> more;
        while (std::cin >> n) more.push_back(some(n));
        if (!more.empty())
        {
            plan = WithMore(std::move(plan), more, number(4));
            std::vector<bool> laid;
            for (size_t i = 0; i < plan.windows.size(); ++i) laid.push_back(i % 3 != 1);
            if (auto settled = Settled(plan, laid)) plan = std::move(*settled);
        }
        print(plan);
    }
    else if (what == "fit")
    {
        // scale, the result, the folder of the drawings (8 times the photo's size, <number>.f32) and of source.u8 (4 times, 8 bits), a map of soft parts
        // (its cells x, y, w, h and the file of the weights; "-": none), and the faces on standard input
        int const scale = number(4);
        std::vector<FaceBox> faces;
        for (FaceBox f; std::cin >> f.x0 >> f.y0 >> f.x1 >> f.y1 >> f.score;) faces.push_back(f);
        PixelSize const photo{uint32_t(w), uint32_t(h)}, whole{uint32_t(w * scale), uint32_t(h * scale)};
        SmallFaces const plan = FacesOf(faces, photo, scale);
        std::vector<float> result = read<float>(argv[5]);
        std::vector<uint8_t> const four = read<uint8_t>(std::string(argv[6]) + "/source.u8");
        size_t const stride = size_t(w) * scale * 3;
        std::vector<RedrawPlace> places = PlacesOf(plan, {});
        if (std::string(argv[7]) != "-")
        {
            SoftMap soft;
            soft.cells = {number(8), number(9), number(10), number(11)}, soft.mask = read<float>(argv[7]);
            std::printf("covered %zu\n", LeaveCovered(places, plan, soft, scale));
        }
        std::vector<LayFit> fits;
        for (size_t i = 0; i < plan.windows.size(); ++i)
        {
            PixelRect const at = plan.windows[i].at, part = SourcePart(at, photo);
            FloatImage large, normal;
            large.w = at.w * 8, large.h = at.h * 8, large.px = read<float>(std::string(argv[6]) + "/" + std::to_string(i) + ".f32");
            normal.w = at.w * scale, normal.h = at.h * scale;
            for (int y = 0; y < normal.h; ++y)
            {
                float const* const row = result.data() + size_t(at.y * scale + y) * stride + size_t(at.x) * scale * 3;
                normal.px.insert(normal.px.end(), row, row + size_t(normal.w) * 3);
            }
            std::vector<uint8_t> source;
            for (int y = part.y; y < part.y + part.h; ++y)
                source.insert(source.end(), four.begin() + (ptrdiff_t(y) * w * 4 + part.x) * 3, four.begin() + (ptrdiff_t(y) * w * 4 + part.x + part.w) * 3);
            auto cut = std::make_shared<RedrawnCut>();
            double const share = KeepDrawing(large, source, part, at, scale, *cut);
            bool const haze = cut->haze;
            cut->haze = false;
            std::printf("shares %.9g %.9g %d %d\n", FineShare(scale > 2 ? Reduced(normal, scale / 2) : normal), share, haze, OutOfFocus(normal, scale));
            auto const fit = places[i].heads.empty() ? std::nullopt : FitFaces(places[i], cut, scale, whole, {{0, 0, w * scale, h * scale}, result.data(), stride});
            std::printf("place %zu %d\n", places[i].heads.size(), fit.has_value());
            if (!fit) continue;
            for (size_t k = 0; k < fit->masks.size(); ++k)
                std::printf("grain %.9g %.9g %.9g %.9g %.9g %.9g\n", fit->grain[k][0], fit->grain[k][1], fit->grain[k][2], fit->edgeGrain[k][0], fit->edgeGrain[k][1], fit->edgeGrain[k][2]);
            fits.push_back(*fit);
        }
        LayOn(result.data(), stride, {0, 0, w * scale, h * scale}, whole, fits);
        write(argv[5], result);
    }
    else if (what == "soft")
    {
        // The folder of what would be measured of each tile (blur.f32, seen.f32: mask, both blurs, detail and means of its whole cells, one after the
        // other) and of means.f32, those of the 2x upscale for all cells of the photo; and on standard input the heads, the tiles and their grain
        std::string const folder = std::string(argv[4]) + "/";
        SoftWish wish;
        wish.input = {uint32_t(w), uint32_t(h)};
        int n = 0;
        std::cin >> n;
        for (int i = 0; i < n; ++i)
        {
            HeadBox head;
            std::cin >> head.x0 >> head.y0 >> head.x1 >> head.y1;
            wish.heads.push_back(head);
        }
        std::cin >> n;
        std::vector<SoftTile> tiles;
        std::vector<float> grain;
        for (int i = 0; i < n; ++i)
        {
            SoftTile t;
            float g = 0;
            std::cin >> t.at.x >> t.at.y >> t.at.w >> t.at.h >> g;
            t.ready = true, tiles.push_back(t), grain.push_back(g);
        }
        SoftKnown known;
        SoftState state;
        for (;;)
        {
            state = SoftNext(wish, tiles, known);
            std::printf("wants %zu %zu", state.wantPhoto.size(), state.wantTiles.size());
            for (int32_t const t : state.wantPhoto) std::printf(" %d", t);
            for (int32_t const t : state.wantTiles) std::printf(" %d", t);
            std::printf("\n");
            if (state.wantPhoto.empty() && state.wantTiles.empty()) break;
            for (int32_t const t : state.wantPhoto)
                known.photo[t] = std::make_shared<SoftBlur const>(SoftBlurOf(tiles[size_t(t)].at, wish.input, read<float>(folder + std::to_string(t) + "blur.f32")));
            for (int32_t const t : state.wantTiles)
            {
                std::vector<float> const all = read<float>(folder + std::to_string(t) + "seen.f32");
                size_t const count = all.size() / 7;
                auto const part = [&](size_t from, size_t to) { return std::vector<float>(all.begin() + ptrdiff_t(from * count), all.begin() + ptrdiff_t(to * count)); };
                SoftSeen m;
                m.mask = part(0, 1), m.blurTwice = part(1, 2), m.blurLarge = part(2, 3), m.detail = part(3, 4), m.means = part(4, 7), m.grain = grain[size_t(t)];
                known.tiles[t] = std::make_shared<SoftSeen const>(SoftSeenOf(tiles[size_t(t)].at, wish.input, m));
            }
        }
        for (HeadBox const& f : state.flagged) std::printf("flagged %.9g %.9g %.9g %.9g\n", f.x0, f.y0, f.x1, f.y1);
        for (int32_t const t : state.laid) std::printf("laid %d\n", t);
        for (SoftSheet const& sheet : SoftSheetsOf(state))
        {
            SoftMeans const means{{0, 0, w / 2, h / 2}, read<float>(folder + "means.f32")};
            SoftMap const map = SoftMapOf(wish, tiles, known, state, sheet, means);
            std::printf("map %d %d %d %d\n", map.cells.x, map.cells.y, map.cells.x + map.cells.w, map.cells.y + map.cells.h);
            write(folder + "map.f32", map.mask), write(folder + "grain.f32", map.grain), write(folder + "tone.f32", map.tone);
        }
    }
    else if (what == "tiles") // x, y, w, h of a window, and on standard input the tiles: those that its source depends on; the engine is not there
    {
        static std::vector<srup_rect> tiles;
        for (srup_rect r; std::cin >> r.x >> r.y >> r.width >> r.height;) tiles.push_back(r);
        srup_grid grid{};
        grid.tile_count = int32_t(tiles.size());
        auto const tile = [](srup_grid const*, int32_t i, int64_t, srup_tile_info* out) { return out->visible = tiles[size_t(i)], SRUP_OK; };
        for (int32_t const i : SourceTiles(grid, {number(4), number(5), number(6), number(7)}, {uint32_t(w), uint32_t(h)}, tile)) std::printf("tile %d\n", i);
    }
    else if (what == "cut") // the 4x upscale, result, and the window: x, y, w, h
    {
        PixelRect const cut{number(6), number(7), number(8), number(9)}, part = SourcePart(cut, {uint32_t(w), uint32_t(h)});
        std::vector<uint8_t> const four = read<uint8_t>(argv[4]);
        std::vector<uint8_t> px;
        for (int y = part.y; y < part.y + part.h; ++y) px.insert(px.end(), four.begin() + (ptrdiff_t(y) * w * 4 + part.x) * 3, four.begin() + (ptrdiff_t(y) * w * 4 + part.x + part.w) * 3);
        write(argv[5], EnlargedSource(px, part, cut));
    }
    return 0;
}
