// Finds the faces in a photo, also very small ones, for rebuilding those that are too small to come out well. The network is YuNet (MIT; see
// THIRD_PARTY_NOTICES.md), run on the processor. Plain C++ without WinRT and without the engine, testable on its own.
//
// It looks at a copy of the photo enlarged three times, 24 million pixels too: the copy goes through the network from the top down, a strip at a
// time, and of each step's outcome only the rows stay that the next ones still need. The copy of a wide photo goes through in bands from left to
// right, which overlap by more than the network sees around a cell. So there are no pieces with borders where a face could be found twice or missed,
// the outcome is that of the whole copy at once, to the bit, and the memory has a limit whatever the size and the shape of the photo.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "FaceRules.h" // FaceBox
#include "ForEach.h"   // StopAsked
#include "ImageOps.h"  // FloatImage

namespace srup_app
{
    // A photo, read row by row, from several threads at once: `row` writes the pixels x0..x1 of a row, RGB, 0 to 255.
    struct FacePhoto
    {
        int32_t w = 0, h = 0;
        std::function<void(int32_t y, int32_t x0, int32_t x1, float* rgb)> row;
    };
    // Of pixels that stay where they are meanwhile. 8 bits: `channels` bytes a pixel, red first or (`bgr`) blue first.
    FacePhoto PhotoOf(uint8_t const* px, int32_t w, int32_t h, size_t stride, int channels, bool bgr);
    FacePhoto PhotoOf(FloatImage const& picture); // 0 to 1

    struct FaceSearch
    {
        double enlarged = 3;     // how much larger the copy is. Below 1 it is smaller, each of its pixels a mean of the photo's: 0.75 for what was
                                 // drawn at 4x, to look at 3x of the photo again
        float sure = 0.5f;       // the least score
        float overlap = 0.3f;    // of two boxes with more in common than this (of what they cover together) the surer one stays
        size_t threads = 8;      // 0: as 1
        int32_t widest = 12288;  // pixels of the copy that go through side by side: what the memory grows with. Wider copies go in bands.
        bool plain = false;      // without AVX2 (for the tests)
        StopAsked stop;
    };

    class FaceNet
    {
    public:
        // Reads the model file, a safetensors file of kind "face-finder", format 1. nullptr: `error` says why, for the log.
        static std::shared_ptr<FaceNet const> Load(std::wstring const& path, std::string& error);

        // Any thread, several at once. The surest face first. false: stopped, or the photo is empty, and `found` is empty. Find and FindAll throw
        // std::bad_alloc where the memory is not there.
        bool Find(FacePhoto const& photo, FaceSearch const& how, std::vector<FaceBox>& found) const;

        // The same for several pictures, side by side: the second search in the windows that were drawn again.
        bool FindAll(std::vector<FacePhoto> const& photos, FaceSearch const& how, std::vector<std::vector<FaceBox>>& found) const;

        // The memory that Find takes for such a photo, in bytes, without the list of what it finds
        size_t Memory(PixelSize photo, FaceSearch const& how) const;

        // The network's own answers for a picture whose sides are multiples of 32, not enlarged: for each cell of 8, then 16, then 32 pixels six
        // numbers: class and object before the sigmoid, then the box. For the tests.
        std::vector<float> Answers(FacePhoto const& photo, bool plain) const;

        struct Unit // a step of the network: every channel from all of the last, then each with its neighbors
        {
            int in = 0, out = 0;
            std::vector<float> pointW, pointB, depthW, depthB; // laid out as FaceLanes.h has them
        };

    private:
        FaceNet() = default;
        std::map<std::string, Unit> m_units;
        struct Run;
    };

    // The extra look at a photo, after the first search: at its own size, and a little easier to please. The first one, at three times that size, misses most
    // blurred faces of a black-and-white, brown or grainy photo. Only for the soft parts at 4x (FacesOf in SmallFaces.h): these finds are never rebuilt, nor counted.
    // `how`: its threads and `stop` count. false: stopped. Without the memory for it `blurred` is empty: the small faces do not depend on this.
    bool FindBlurred(FaceNet const& net, FacePhoto const& photo, FaceSearch how, std::vector<FaceBox>& blurred);
}
