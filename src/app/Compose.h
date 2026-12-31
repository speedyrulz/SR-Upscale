// The upscaled picture made from a job: the engine's blend of the tiles present, then the application's own operations
// after the model (Fidelity, Color fix, Sharpen; UI design 3.3 and 5.3). Used for the viewer's "after" side,
// piece by piece as tiles finish, and for the result that is saved. Plain C++ over the engine's thread-safe job calls;
// runs on worker threads.
#pragma once

#include "Engine.h"
#include "ImageDecode.h"
#include "ImageOps.h"
#include "Sizes.h"
#include "TouchShow.h"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace srup_app
{
    // A piece of the viewer's "after" side: premultiplied BGRA, transparent where no computed tile covers a pixel.
    struct AfterPatch
    {
        uint32_t x = 0, y = 0, w = 0, h = 0; // in displayed pixels (the result times the reduction)
        std::vector<uint8_t> bgra;           // w * h * 4
        std::vector<uint8_t> plain;          // the same area before Restore colors and Sharpen, when asked (else empty)
        bool due = false;                    // one of those that make the picture whole (MainWindow: m_patchesDue)
        bool failed = false;                 // no memory: there is nothing in it
        std::vector<PixelRect> tiles;        // where it has pixels of a tile, ...
        TouchMade touched;                   // ... and what these were made with, of the touch-up (TouchShow.h)
        bool over = false;                   // where it has nothing (alpha 0), what is on screen stays
        // Made for it on the compositor's thread, so that the one that draws only has to take it over (AfterPicture.h): a copy of the side `nextFor`,
        // or a clear one where there is none; `laid`: with this patch on it already, `whole`: of this patch alone, in the place of any.
        std::shared_ptr<ImagePyramid> next;
        std::weak_ptr<ImagePyramid const> nextFor;
        bool laid = false, whole = false;
        std::shared_ptr<HostImage> nextPlain; // a clear one for `plain`
        bool strengthInside = false;          // of `plain`: Recolor strength is in the tiles already (TouchedPicture)
    };

    // Composes the part of the result that `changed` (output pixels) affects, at `reduction` (1, or below 1 when the
    // result is shown reduced, UI design 5.5). The operations reach `OperationsMargin` pixels around a change, so the
    // patch is that much larger than `changed`.
    EngineError ComposePatch(EngineJob const& job, srup_rect changed, PostOptions const& post, double reduction, AfterPatch& out,
                             srup_cancel* cancel = nullptr, bool withPlain = false);

    // What the graphics card mixes while a slider of the options pane moves (Knots.h): the pixels `at` of a level of the viewer's "after" picture, whose level 0 has the
    // size `shown`, once with each of `posts`, w * h of PackKnot. Each is the average of the result's pixels that it stands for, each of these cut to 0..1 first; one
    // that stands for a single pixel is not cut.
    // `out` is empty when it was stopped.
    EngineError ComposeKnots(EngineJob const& job, std::vector<PostOptions> const& posts, PixelSize shown, int level, PixelRect const& at,
                             std::vector<std::vector<uint32_t>>& out, StopAsked const& stop = {});

    // The union of `first` and `then` in rectangles that do not overlap, none with a side above `most`: what lies in `first` before the rest,
    // each from the top down.
    std::vector<srup_rect> Apart(std::vector<srup_rect> const& first, std::vector<srup_rect> const& then, int32_t most);

    // `out` (its x, y, w and h set by the caller) from a patch's `plain` pixels (w * h BGRA, rows `stride` bytes
    // apart): Restore colors applied, Sharpen not. The viewer's instant answer to a change of the colour settings,
    // at the size shown (fullWidth x fullHeight: the whole picture's, for a colorizer's chroma); the exact patches follow.
    void RecolorPlain(ColorStep const& color, uint8_t const* plain, size_t stride, int32_t fullWidth, int32_t fullHeight, AfterPatch& out);

    // The part `region` of a source picture in `color`, whose chroma lies over that part: what the viewer shows where no
    // tile is computed yet. At the source's own size (a very large one at a reduced level's), with its reduced levels.
    // `placed` is where the region lies in the picture returned; nullptr when it does not fit in memory. `touch`: the photo's touch-up, laid on
    // in the order of EditedInput (PhotoEdits.h), at the size of the picture returned; nullptr also when that is told to stop, or fails.
    struct SourceTouch
    {
        EngineApi const* api = nullptr;
        TouchStatePtr state;               // nullptr: none
        std::shared_ptr<PhotoLight> light; // for its tones, ...
        EngineImage input;                 // ... measured on this, the engine's input; nullptr, before there is one: on the source itself
        StopAsked stop;
    };
    std::shared_ptr<ImagePyramid> ColorSource(ImagePyramid const& source, SourceRect const& region, ColorStep const& color, SourceRect& placed,
                                              SourceTouch const& touch = {});
    // What the touch-up's sliders have to know of a photo, measured by whoever asks first (PhotoLight): of the engine's input, and before there is one
    // of the photo itself, the part `region` of it. On a worker thread. Throws std::bad_alloc.
    struct LightOf
    {
        std::shared_ptr<PhotoLight> light;
        EngineImage input;
        std::shared_ptr<ImagePyramid const> photo;
        SourceRect region;
        SliderPositionPtr Position(EngineApi const& api, ToneSliders const& sliders) const; // PositionOf; nullptr also when it has failed
    };

    // The whole result as 8-bit RGB (rows of width * 3 bytes), every tile present. Without operations it is the
    // engine's own final blend, byte for byte (but where a part of it has been redrawn, and with the grain of Ultra's last pass).
    EngineError ComposeResult(EngineJob const& job, PostOptions const& post, std::vector<uint8_t>& rgb, srup_cancel* cancel = nullptr);
    // The same in float, in bands: band(y0, y1, image, top) gets the rows y0..y1 of the result, and `reach` more above and below them
    // where there are any; `top` is the first row of `image`. Not cut to 0..1. From several threads, a few bands at once.
    using FloatBand = std::function<void(int32_t y0, int32_t y1, FloatImage const& image, int32_t top)>;
    EngineError ComposeFloat(EngineJob const& job, PostOptions const& post, int32_t reach, FloatBand const& band, srup_cancel* cancel = nullptr);

    // The same no longer than `longest` on its long side, each pixel the average of those it covers; a smaller result as it is. In bands:
    // the whole one is never in memory. And of 8-bit RGB (rows of width * 3 bytes).
    EngineError ComposeReduced(EngineJob const& job, PostOptions const& post, int32_t longest, FloatImage& out);
    FloatImage ReducedCopy(uint8_t const* rgb, int32_t width, int32_t height, int32_t longest);

    // AdaIN's statistics (UI design 5.3): the model output's over the tiles present, and the input's over the same area
    // (with every tile present, the whole picture), sampled. Without what has been redrawn: a stroke on one face must not change the others.
    // (At 16x that is part of the picture the second pass was made of, and moves the colors of the whole by a hair.)
    ColorStats MeasureColorStats(EngineJob const& job);

    // One worker thread running functions in the order given: the viewer's patches must not overtake one another.
    class SerialWorker
    {
    public:
        SerialWorker();
        ~SerialWorker(); // finishes the running function, drops the rest
        SerialWorker(SerialWorker const&) = delete;
        SerialWorker& operator=(SerialWorker const&) = delete;
        void Post(std::function<void()> fn);
        void Clear(); // drops what has not started

    private:
        void Main();
        std::mutex m_mutex;
        std::condition_variable m_wake;
        std::deque<std::function<void()>> m_tasks;
        bool m_stop = false;
        std::thread m_thread;
    };
}
