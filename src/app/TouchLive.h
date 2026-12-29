// What the viewer lays over its pictures while the user draws: the color and the light of the strokes, before the upscale has them. Each picture
// has some strokes in its pixels already ("was") and is to have others ("now"); the difference is laid on when a part of it goes to the
// graphics card. The pictures themselves stay as they are. Plain C++ without WinRT and without the engine, testable on its own.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

#include "ImageDecode.h"
#include "Sizes.h"
#include "TouchUp.h"

namespace srup_app
{
    // The two layers at some pixels of a picture. An empty vector: nothing of that kind.
    struct TouchSample
    {
        int32_t w = 0, h = 0;
        std::vector<float> color; // w * h * 3: a* and b*, each times the weight, and the weight
        std::vector<float> light; // w * h: stops
        bool Empty() const { return color.empty() && light.empty(); }
    };

    // The level a picture is drawn from: `perSource` pixels of the screen for one of level 0.
    int LevelFor(double perSource, size_t levels);
    // Where a level of a picture lies on the photo. `shown`: the part of the photo in the viewer; `fills`: the part of the picture's level 0 that
    // is laid over it.
    TouchPlace LevelPlace(SourceRect const& shown, PixelSize photo, SourceRect const& fills, PixelSize level0, PixelSize level);
    // The pixels of `to` that a change of `r` in `from` can change: outward, and one pixel of the coarser of the two more on each side. Cut to `to`.
    PixelRect PixelsOf(TouchPlace const& from, PixelRect const& r, TouchPlace const& to);
    SourceRect PhotoRect(TouchPlace const& place, PixelRect const& r); // where these pixels lie on the photo
    PixelRect PixelsAt(TouchPlace const& place, SourceRect const& photo); // and the pixels that touch a part of the photo; cut to the place

    // The layers at the pixels `r` of a picture that lies as `to` says: means where it is smaller, linear between the pixels where it is larger.
    // 0 outside the part of the photo that `drawn` has. false, and `out` empty: nothing there. A pixel's values are the same whatever else is in
    // `r`. On the calling thread alone, as all of these: the viewer does several tiles at once.
    bool SampleTouch(TouchDrawn const& drawn, TouchPlace const& to, PixelRect const& r, TouchSample& out);
    // One stroke on top of others, as TouchLayers does it. `stroke` was drawn alone on nothing, a color at 100 %: its weight is what it covers, and it has
    // so much `strength`, 0..1. An Eraser as a Brush without color: its weight is what it takes away.
    void LayStroke(TouchSample& on, TouchSample const& stroke, TouchTool tool, float strength = 1.0f);

    struct Pixels // premultiplied BGRA
    {
        uint8_t const* px = nullptr;
        size_t stride = 0;
    };
    // `was`: the layers that `from` has in it; `now`: those that `to` is to have; either may be empty. `under`: the picture without any layers
    // at the same pixels, for the color where a hint is taken away; without it that is gray there.
    void MixTouch(Pixels from, uint8_t* to, size_t toStride, int32_t w, int32_t h, TouchSample const& was, TouchSample const& now, Pixels under);
    bool NeedsUnder(TouchSample const& was, TouchSample const& now); // whether `under` counts for any pixel
    // The same where the sliders change, too, between taking away and laying on: in place in linear light, w x h x 3, 1 = white, with the alpha taken
    // out. `under`: such pixels, too, or nullptr.
    void MixTouch(float* rgb, int32_t w, int32_t h, TouchSample const& was, TouchSample const& now, float const* under);
    void ToLinear(Pixels from, int32_t w, int32_t h, float* rgb);
    // And back, with the alpha of `like`. A byte that has only been there and back is the same.
    void FromLinear(float const* rgb, Pixels like, int32_t w, int32_t h, uint8_t* to, size_t toStride);
    // `r` of a picture that lies as `at` says, taken from another one (`picture`, of whose level 0 `fills` lies over `shown`): for `under`.
    bool PictureAt(ImagePyramid const& picture, SourceRect const& fills, SourceRect const& shown, PixelSize photo, TouchPlace const& at, PixelRect const& r,
                   std::vector<uint8_t>& bgra);
}
