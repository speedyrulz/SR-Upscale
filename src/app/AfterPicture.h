// The viewer's "after" side, made away from the thread that draws: that one only takes it over. Plain C++, tested without a window.
#pragma once

#include "Compose.h"
#include "ImageDecode.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace srup_app
{
    // The patch's `pixels` (its bgra or its plain) into a picture of the size shown. With `over` what is there stays where they have nothing.
    // Only its rows [y0, y1).
    void LayPatch(HostImage& image, AfterPatch const& patch, std::vector<uint8_t> const& pixels, uint32_t y0, uint32_t y1);

    // A copy with threads of the pool: only for a thread that may wait. nullptr: out of memory.
    std::shared_ptr<ImagePyramid> CopyOfPyramid(ImagePyramid const& from);

    // A finished part on its way into the picture, for the thread that lays them, one after the other: the thread that draws may read the picture meanwhile, and does so
    // again once it is told.
    struct Laying
    {
        std::shared_ptr<AfterPatch const> patch;
        std::shared_ptr<ImagePyramid> on;      // none: one of w x h is made
        bool kept = false;                     // `on` belongs to a version as well: it goes into a copy
        uint32_t w = 0, h = 0;
        std::shared_ptr<HostImage> plain;      // for the patch's own; none: made as well
        bool withPlain = false;
        std::shared_ptr<std::mutex> plainLock; // others read `plain`
    };
    struct Laid
    {
        bool fine = false;                    // else out of memory, or not of this size; `patch` failed
        bool noCopy = false;                  // that was for want of memory for a copy, and nothing has changed
        std::shared_ptr<ImagePyramid> picture; // `on`, or what takes its place
        std::shared_ptr<HostImage> plain;
    };
    Laid Lay(Laying const& of);

    // The picture (w x h) as it is once `patch` lies on it, with its smaller levels: from the patch alone where it has every pixel, else from `under`,
    // which nobody may change meanwhile. nullptr: from neither, or out of memory. Then the patch is laid as it is.
    std::shared_ptr<ImagePyramid> WithPatch(ImagePyramid const* under, AfterPatch const& patch, uint32_t w, uint32_t h);
}
