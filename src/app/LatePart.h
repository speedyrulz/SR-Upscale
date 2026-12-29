// A part of a picture that a thread paints beside the one that draws (ViewRenderer). It has pixels in memory and nothing of the graphics card: Direct2D's objects may only
// be used, and freed, by the thread that draws, and a part is freed by whoever has it last. So this header knows neither Direct2D nor Direct3D.
#pragma once

#include "ImageDecode.h"
#include "TouchShow.h"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>

namespace srup_app
{
    // Large memory not of the heap: there its lock is held for as long as other threads get or free theirs.
    struct FreePages
    {
        void operator()(uint8_t* p) const { VirtualFree(p, 0, MEM_RELEASE); }
    };
    using Pages = std::unique_ptr<uint8_t[], FreePages>;
    inline Pages NewPages(size_t bytes) { return Pages(static_cast<uint8_t*>(VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE))); }

    // `at` of a level of `picture`, which fills `fills`, into `to`. false: nothing is to be laid over it.
    using PaintLayer = std::function<bool(ViewLayer layer, ImagePyramid const& picture, SourceRect const& fills, int level, PixelRect const& at, uint8_t* to, size_t stride)>;

    struct LatePart
    {
        std::shared_ptr<ImagePyramid const> src;
        ViewLayer layer = ViewLayer::Before;
        SourceRect region;
        int level = 0;
        PixelRect at;
        PaintLayer paint;
        Pages px;
        bool painted = false, failed = false; // once it is done
        std::atomic<bool> done{false};

        // On any thread. (New pixels may be laid into the picture meanwhile: ViewRenderer::Laying.)
        void Make()
        {
            constexpr int32_t kRowsAtATime = 64;
            size_t const row = size_t(at.w) * 4;
            px = NewPages(size_t(at.h) * row);
            failed = !px;
            HostImage const& own = src->levels[size_t(level)];
            try
            {
                for (int32_t y = 0; px && y < at.h; y += kRowsAtATime)
                {
                    PixelRect const r{at.x, at.y + y, at.w, std::min(kRowsAtATime, at.h - y)};
                    uint8_t* const to = px.get() + size_t(y) * row;
                    if (paint && paint(layer, *src, region, level, r, to, row)) painted = true;
                    else
                        for (int32_t i = 0; i < r.h; ++i) std::memcpy(to + size_t(i) * row, own.Row(uint32_t(r.y + i)) + size_t(r.x) * 4, row);
                }
            }
            catch (...)
            {
                failed = true;
            }
            done = true;
        }
    };
}
