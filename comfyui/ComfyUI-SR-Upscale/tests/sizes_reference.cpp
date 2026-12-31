// Test driver over the app's own OutputSize.cpp, TrueSize.cpp and Ultra.cpp, for test_sizes.py.
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "OutputSize.h"
#include "TrueSize.h"
#include "Ultra.h"

using namespace srup_app;

static void Print(PixelSize s) { std::printf(" %u %u", s.w, s.h); }

int main(int argc, char** argv)
{
    std::string const cmd = argc > 1 ? argv[1] : "";
    if (cmd == "measure") // w h image: a raw file
    {
        int const w = std::stoi(argv[2]), h = std::stoi(argv[3]);
        std::vector<uint8_t> rgb(size_t(w) * h * 3);
        std::ifstream(argv[4], std::ios::binary).read(reinterpret_cast<char*>(rgb.data()), std::streamsize(rgb.size()));
        TrueSizeMeasure const m = MeasureTrueSize(rgb.data(), w, h, size_t(w) * 3);
        std::printf("%d %.17g\n", m.edges, m.share);
        return 0;
    }
    // stdin: photo w h, scale, output mode and pixels, resize mode width height fit condition, edges, measured share, share by hand
    PixelSize photo;
    int scale, mode, pixels, resize, width, height, fit, condition, edges;
    double share, hand;
    while (std::cin >> photo.w >> photo.h >> scale >> mode >> pixels >> resize >> width >> height >> fit >> condition >> edges >> share >> hand)
    {
        OutputSettings out;
        out.mode = static_cast<OutputMode>(mode), out.pixels = out.area = pixels;
        ResizeSettings r;
        r.mode = static_cast<ResizeMode>(resize), r.width = width, r.height = height;
        r.fit = static_cast<FitMode>(fit), r.condition = static_cast<ResizeCondition>(condition);
        PixelSize const in = PreResize(photo, r);
        Print(OutputTarget(photo, r, out));
        Print(OutputOf(photo, r, out, in, scale));
        std::printf(" %d %d", int(Reaches(in, scale, out)), PickScale(in, out, 7));
        TrueSizeMeasure m;
        m.edges = edges, m.share = share;
        for (int of : {scale, 4}) // 4: before Ultra upscale
        {
            TrueSizePlan const p = PlanTrueSize(photo, of, m, hand, {}, of == scale ? TrueSizeAim(photo, scale, out) : PixelSize{});
            std::printf(" %d", int(p.Active()));
            Print(p.input), Print(p.made);
            std::printf(" %d %.9g %.9g", p.second, p.blur, double(p.timestep));
            Print(p.Active() ? TrueSizeResult(p, scale, out) : PixelSize{});
            UltraPlan const u = PlanUltra(photo, scale, p);
            Print(u.result);
            std::printf(" %d", u.shrink);
        }
        std::printf("\n");
    }
    return 0;
}
