// The graphics card for the soft parts (SoftParts.h), beside the upscaler: how blurred a photo is and where its 4x upscale is too sharp (Blur, Compare), and
// the 2x pixels laid over it there (Apply); for the colors of strokes (ColorMatch.h: Match, Lighten); and for the blur between two
// passes (TwoPasses.h: Between). It holds one handle on a card and one on the processor. It calls the engine by its plain names: the
// application forwards them (EngineBridge.cpp), the command line links them. No WinRT. One for the application, one for a picture on the command line.
//
// The one who measures is a worker thread, one at a time. The others are for any thread but the one that draws, and never wait for a measurement, nor for an
// upscaler that is just taking its memory. Without a card, or when that fails, it do the same on the processor: Apply gives the same bits, about as fast.
#pragma once

#include <srup.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <vector>

#include "EngineApi.h" // EngineError

namespace srup_app
{
    // (And for the joining of tiles: TileJoin.h.)
    // As CaptureError, by the engine's plain names. On the thread that made the call.
    EngineError SoftError(srup_status status);

    class SoftCard
    {
    public:
        SoftCard() = default;
        ~SoftCard(); // no call may be under way
        SoftCard(SoftCard const&) = delete;
        SoftCard& operator=(SoftCard const&) = delete;

        // How often the devices were released so far. Whoever is about to measure asks for it while a model is loaded, and hands it to Open: when the model
        // has gone since, Open says SRUP_CANCELLED and does not bring the process back onto a card that was just given free.
        uint64_t Releases() const;
        bool Lost() const; // the card was, as a call here has noticed, and nobody has released the devices since
        // Worker thread: the handle on `device` (-1: the processor, for tests), for Blur, Compare and from then on Apply. It stays until the release. After
        // the card was lost: SRUP_E_DEVICE_LOST until then.
        EngineError Open(int32_t device, uint64_t releases);
        // As srup_soft_blur and srup_soft_compare. Never on the processor instead: no room on the card is a failure.
        EngineError Blur(float const* rgb, int32_t w, int32_t h, int64_t stride, int32_t unit, float* blur, size_t count);
        EngineError Compare(float const* twice, int64_t twiceStride, float const* large, int64_t largeStride, int32_t w, int32_t h, srup_soft_seen& out);
        std::atomic<bool> failsForTests{false}; // Apply does, on the processor too
        // As srup_soft_apply.
        EngineError Apply(srup_soft_layer const& layer, float* rgb, int32_t w, int32_t h, int64_t stride, int32_t x, int32_t y);

        // As srup_color_match and srup_lighter_apply; the three planes get their sizes here, `made` is the caller's to destroy.
        EngineError Match(float const* rgb, float const* before, float const* after, int32_t w, int32_t h, std::vector<srup_match_layer> const& layers, std::vector<srup_match_piece>& pieces,
                          std::vector<float>& planes, std::vector<float>& covered, std::vector<float>& gray, srup_lighter*& made);
        EngineError Lighten(srup_lighter const& by, float* rgb, int32_t w, int32_t h, int32_t x, int32_t y, int32_t fullWidth, int32_t fullHeight);

        // As srup_between_blur. When the card fails, a processor does the same, and `byProcessor` says so.
        EngineError Between(srup_between const& between, srup_cancel* cancel, bool& byProcessor);

        // As srup_job_blend, on the card; without one, or when that fails, by the processor.
        srup_status Join(srup_status (*engine)(srup_job const*, srup_blend_options const*, srup_cancel*), srup_job const* job, srup_blend_options const* options, srup_cancel* cancel);

        // As srup_resize8. Never on the processor instead: false, the caller does it.
        bool Resize(uint8_t const* pixels, int32_t w, int32_t h, int64_t stride, int32_t channels, srup_resize_side const& across, srup_resize_side const& down, uint8_t* out);

        // As srup_finish_apply, the same way.
        bool Finish(srup_finish const& finish, float* rgb, int32_t w, int32_t h);

        // As srup_mask_do, the same way.
        bool Mask(srup_mask_step& step);
        // As srup_photo_paint_make, the same way.
        bool Paint(srup_photo_paint const& paint, int32_t w, int32_t h, srup_image*& out);

        void Release(); // takes the handle off the card; what runs on it ends first
        // The same, then `fn` (the release of the devices), with no Open in between. `used`: the devices it was on since the last time.
        void ReleaseAround(std::function<void(std::vector<int32_t> const& used)> const& fn);

    private:
        class Use; // the handle on the card, which stays as long as this does
        void Free(std::unique_lock<std::mutex>& lock);
        EngineError Measured(srup_status status);
        srup_card* Processor(EngineError& error); // nullptr: no memory
        EngineError Here(std::function<srup_status(srup_card*)> const& fn); // on the card, or without one, or when that fails, on the processor
        std::mutex m_opening; // held by the one who makes the handle, and by the one who releases the devices; before m_lock
        mutable std::mutex m_lock; // of all below; held for moments only
        std::condition_variable m_free;
        srup_card* m_card = nullptr;
        int32_t m_device = -1;
        int32_t m_users = 0; // calls that have m_card
        bool m_closing = false, m_lost = false;
        uint64_t m_releases = 0;
        std::vector<int32_t> m_used;
        srup_card* m_processor = nullptr;
    };
}
