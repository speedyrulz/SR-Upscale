#include "AfterPicture.h"
#include "WorkPool.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <new>

namespace srup_app
{
    namespace
    {
        constexpr uint32_t kRows = 128; // in one piece of work

        void InRows(uint32_t h, std::function<void(uint32_t, uint32_t)> const& fn)
        {
            Workers().Run((h + kRows - 1) / kRows, [&](size_t i) {
                uint32_t const y0 = uint32_t(i) * kRows;
                fn(y0, std::min(h, y0 + kRows));
            });
        }
    }

    void LayPatch(HostImage& image, AfterPatch const& patch, std::vector<uint8_t> const& pixels, uint32_t y0, uint32_t y1)
    {
        for (uint32_t y = y0; y < std::min(y1, patch.h); ++y)
        {
            uint8_t* const to = image.Row(patch.y + y) + size_t(patch.x) * 4;
            uint8_t const* const from = pixels.data() + size_t(y) * patch.w * 4;
            if (!patch.over)
            {
                std::memcpy(to, from, size_t(patch.w) * 4);
                continue;
            }
            for (size_t x = 0; x < size_t(patch.w) * 4; x += 4)
                if (from[x + 3] == 255 || to[x + 3] == 0) std::memcpy(to + x, from + x, 4);
        }
    }

    std::shared_ptr<ImagePyramid> CopyOfPyramid(ImagePyramid const& from)
    {
        auto copy = std::make_shared<ImagePyramid>();
        for (HostImage const& level : from.levels)
        {
            HostImage to;
            if (!to.Allocate(level.w, level.h)) return nullptr;
            InRows(level.h, [&](uint32_t y0, uint32_t y1) {
                for (uint32_t y = y0; y < y1; ++y) std::memcpy(to.Row(y), level.Row(y), size_t(level.w) * 4);
            });
            copy->levels.push_back(std::move(to));
        }
        return copy;
    }

    Laid Lay(Laying const& of)
    {
        AfterPatch const& patch = *of.patch;
        Laid laid{false, false, of.on, of.plain};
        if (patch.w == 0 || patch.h == 0)
        {
            laid.fine = !patch.failed;
            return laid;
        }
        auto const fits = [](auto const& picture, uint32_t w, uint32_t h) { return picture && picture->Width() == w && picture->Height() == h; };
        uint32_t const w = of.on ? of.on->Width() : of.w, h = of.on ? of.on->Height() : of.h;
        if (patch.x + patch.w > w || patch.y + patch.h > h) return laid;
        try
        {
            bool const next = fits(patch.next, w, h);
            bool there = false; // the patch is in it
            if (!of.on)
            {
                laid.picture = !patch.laid && next ? patch.next : std::make_shared<ImagePyramid>();
                if (laid.picture != patch.next && !AllocatePyramid(*laid.picture, w, h, 512)) return laid;
            }
            else if (patch.laid && next && (patch.whole || patch.nextFor.lock() == of.on)) laid.picture = patch.next, there = true;
            else if (of.kept)
            {
                laid.picture = !patch.laid && next && patch.nextFor.lock() == of.on ? patch.next : CopyOfPyramid(*of.on);
                if (!laid.picture)
                {
                    laid.noCopy = true;
                    return laid;
                }
            }
            if (!there)
            {
                LayPatch(laid.picture->levels[0], patch, patch.bgra, 0, patch.h);
                UpdatePyramid(*laid.picture, patch.x, patch.y, patch.x + patch.w, patch.y + patch.h);
            }
            if (of.withPlain && !patch.plain.empty())
            {
                auto const is = [&](std::shared_ptr<HostImage> const& p) { return p && p->w == w && p->h == h; };
                if (!is(laid.plain)) laid.plain = is(patch.nextPlain) ? patch.nextPlain : std::make_shared<HostImage>();
                if (!is(laid.plain) && !laid.plain->AllocateClear(w, h)) laid.plain = nullptr;
                for (uint32_t y = 0; laid.plain && y < patch.h; y += kRows)
                {
                    std::lock_guard guard(*of.plainLock);
                    LayPatch(*laid.plain, patch, patch.plain, y, y + kRows);
                }
            }
            laid.fine = true;
        }
        catch (std::bad_alloc const&)
        {
        }
        return laid;
    }

    std::shared_ptr<ImagePyramid> WithPatch(ImagePyramid const* under, AfterPatch const& patch, uint32_t w, uint32_t h)
    {
        if (patch.w == 0 || patch.h == 0 || patch.x + patch.w > w || patch.y + patch.h > h || patch.bgra.size() < size_t(patch.w) * patch.h * 4) return nullptr;
        if (patch.w == w && patch.h == h)
        {
            auto whole = std::make_shared<ImagePyramid>();
            HostImage level;
            if (!level.Allocate(w, h)) return nullptr;
            std::atomic<bool> all{true};
            InRows(h, [&](uint32_t y0, uint32_t y1) {
                for (uint32_t y = y0; y < y1 && all; ++y)
                {
                    uint8_t const* const from = patch.bgra.data() + size_t(y) * w * 4;
                    uint8_t least = 255;
                    for (size_t x = 3; x < size_t(w) * 4; x += 4) least &= from[x];
                    if (least != 255) all = false;
                    std::memcpy(level.Row(y), from, size_t(w) * 4);
                }
            });
            if (all)
            {
                whole->levels.push_back(std::move(level));
                return BuildPyramid(*whole, 512, {}) ? whole : nullptr;
            }
        }
        if (!under || under->Width() != w || under->Height() != h) return nullptr;
        auto copy = CopyOfPyramid(*under);
        if (!copy) return nullptr;
        LayPatch(copy->levels[0], patch, patch.bgra, 0, patch.h);
        UpdatePyramid(*copy, patch.x, patch.y, patch.x + patch.w, patch.y + patch.h);
        return copy;
    }
}
