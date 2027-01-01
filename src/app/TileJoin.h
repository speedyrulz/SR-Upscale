// Joins a job's tiles (srup_job_blend) on the graphics card that JoinOn has named, or on the processor: without one, before it is open, and when it fails.
// The pixels are the same. By the engine's plain names, as SoftCard. No WinRT. Any thread but the one that draws.
#pragma once

#include <srup.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "Buckets.h"

namespace srup_app
{
    class MaskSteps;
    class SoftCard;
    void JoinOn(std::shared_ptr<SoftCard> card); // nullptr: the processor from now on. Also for the final adjustments (FinishWith, ImageOps.h)
    // As srup_job_blend; `options->card` is set here.
    srup_status JoinTiles(srup_job const* job, srup_blend_options const* options, srup_cancel* cancel);
    using BlendCall = srup_status (*)(srup_job const*, srup_blend_options const*, srup_cancel*);
    srup_status JoinTilesBy(BlendCall engine, srup_job const* job, srup_blend_options const* options, srup_cancel* cancel); // srup_job_blend of the engine that made the job

    // ResampleBox8 (Buckets.h) on that card, or on the processor: the same bytes.
    std::vector<uint8_t> ResampleBox8Fast(uint8_t const* src, int32_t sw, int32_t sh, size_t stride, int32_t channels, CropBox box, int32_t dw, int32_t dh);
    // For the masks of strokes (TouchMerge.h). While there is no card each step says false.
    MaskSteps* MasksOnCard();
    // A photo with its colors on it (srup_photo_paint_make), the same bytes as the processor makes. False: nothing was done.
    bool PaintOnCard(srup_photo_paint const& paint, int32_t w, int32_t h, srup_image*& out);

    // For the command line: a card on `device` for as long as this is here; it goes before the engine does.
    class JoinHere
    {
    public:
        explicit JoinHere(int32_t device);
        ~JoinHere() { JoinOn(nullptr); }
        JoinHere(JoinHere const&) = delete;
        JoinHere& operator=(JoinHere const&) = delete;
    };
}
