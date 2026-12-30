// Test driver over the app's own face code, for test_faces.py. Pictures are raw files (float32 or uint8, interleaved RGB). The test compiles
// this with FaceRules, SmallFaces, Redraw, LayBack, RedEyes and what those need, and with FaceFinder.cpp, in which it changes how the file is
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
    else if (what == "small") // scale, and on standard input: the faces; for each window how many more; and those. Without that: the first plan
    {
        std::vector<FaceBox> faces;
        size_t n = 0;
        std::cin >> n;
        auto const some = [&](size_t count) {
            std::vector<FaceBox> out(count);
            for (FaceBox& f : out) std::cin >> f.x0 >> f.y0 >> f.x1 >> f.y1 >> f.score;
            return out;
        };
        SmallFaces plan = FacesOf(some(n), {uint32_t(w), uint32_t(h)}, number(4));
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
    else if (what == "lay") // scale, the result, the folder of the drawings (8 times the photo's size, <number>.f32), and the faces on standard input
    {
        int const scale = number(4);
        std::vector<FaceBox> faces;
        for (FaceBox f; std::cin >> f.x0 >> f.y0 >> f.x1 >> f.y1 >> f.score;) faces.push_back(f);
        SmallFaces const plan = FacesOf(faces, {uint32_t(w), uint32_t(h)}, scale);
        FloatImage result;
        result.w = w * scale, result.h = h * scale, result.px = read<float>(argv[5]);
        std::vector<RedrawnCutPtr> drawn;
        std::vector<LayWindow> windows;
        std::vector<RedrawPlace> const places = PlacesOf(plan, {});
        for (size_t i = 0; i < plan.windows.size(); ++i)
        {
            PixelRect const at = plan.windows[i].at;
            FloatImage large, normal;
            large.w = at.w * 8, large.h = at.h * 8, large.px = read<float>(std::string(argv[6]) + "/" + std::to_string(i) + ".f32");
            normal.w = at.w * scale, normal.h = at.h * scale;
            for (int y = 0; y < normal.h; ++y)
            {
                float const* const row = result.Row(at.y * scale + y) + size_t(at.x) * scale * 3;
                normal.px.insert(normal.px.end(), row, row + size_t(normal.w) * 3);
            }
            auto cut = std::make_shared<RedrawnCut>();
            cut->picture = Reduced(large, 8 / scale);
            std::printf("shares %.9g %.9g\n", FineShare(scale > 2 ? Reduced(normal, scale / 2) : normal), FineShare(scale == 2 ? cut->picture : Reduced(large, 4)));
            if (auto window = FaceWindowOf(places[i], cut, scale)) windows.push_back(std::move(*window));
        }
        LayBack(result, windows, {});
        write(argv[5], result.px);
    }
    else if (what == "cut") // photo, result, x, y, w, h
        write(argv[5], CutOut(read<uint8_t>(argv[4]).data(), {uint32_t(w), uint32_t(h)}, {number(6), number(7), number(8), number(9)}, 2));
    return 0;
}
