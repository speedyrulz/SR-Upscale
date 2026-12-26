// The upscaled picture made from a job: the engine's blend of the tiles present, then the application's own operations
// after the model (Fidelity, Color fix, Sharpen; UI design 3.3 and 5.3). Used for the viewer's "after" side,
// piece by piece as tiles finish, and for the result that is saved. Plain C++ over the engine's thread-safe job calls;
// runs on worker threads.
#pragma once

#include "Engine.h"
#include "ImageDecode.h"
#include "ImageOps.h"
#include "Sizes.h"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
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
    };

    // Composes the part of the result that `changed` (output pixels) affects, at `reduction` (1, or below 1 when the
    // result is shown reduced, UI design 5.5). The operations reach `OperationsMargin` pixels around a change, so the
    // patch is that much larger than `changed`.
    EngineError ComposePatch(EngineJob const& job, srup_rect changed, PostOptions const& post, double reduction, AfterPatch& out,
                             srup_cancel* cancel = nullptr, bool withPlain = false);

    // `out` (its x, y, w and h set by the caller) from a patch's `plain` pixels (w * h BGRA, rows `stride` bytes
    // apart): Restore colors applied, Sharpen not. The viewer's instant answer to a change of the colour settings,
    // at the size shown (fullWidth x fullHeight: the whole picture's, for a colorizer's chroma); the exact patches follow.
    void RecolorPlain(ColorStep const& color, uint8_t const* plain, size_t stride, int32_t fullWidth, int32_t fullHeight, AfterPatch& out);

    // The part `region` of a source picture in `color`, whose chroma lies over that part: what the viewer shows where no
    // tile is computed yet. At the source's own size (a very large one at a reduced level's), with its reduced levels.
    // `placed` is where the region lies in the picture returned; nullptr when it does not fit in memory.
    std::shared_ptr<ImagePyramid> ColorSource(ImagePyramid const& source, SourceRect const& region, ColorStep const& color, SourceRect& placed);

    // The whole result as 8-bit RGB (rows of width * 3 bytes), every tile present. Without operations it is the
    // engine's own final blend, byte for byte.
    EngineError ComposeResult(EngineJob const& job, PostOptions const& post, std::vector<uint8_t>& rgb, srup_cancel* cancel = nullptr);

    // The same no longer than `longest` on its long side, each pixel the average of those it covers; a smaller result as it is. In bands:
    // the whole one is never in memory. And of 8-bit RGB (rows of width * 3 bytes).
    EngineError ComposeReduced(EngineJob const& job, PostOptions const& post, int32_t longest, FloatImage& out);
    FloatImage ReducedCopy(uint8_t const* rgb, int32_t width, int32_t height, int32_t longest);

    // AdaIN's statistics (UI design 5.3): the model output's over the tiles present, and the input's over the same area
    // (with every tile present, the whole picture), sampled.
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
