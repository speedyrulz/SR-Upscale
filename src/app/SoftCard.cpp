#include "SoftCard.h"

#include <algorithm>
#include <utility>

namespace srup_app
{
    EngineError SoftError(srup_status status)
    {
        EngineError e;
        e.status = status;
        if (status == SRUP_OK) return e;
        if (char const* const m = srup_last_error_message()) e.message = m;
        if (status == SRUP_E_DEVICE_OUT_OF_MEMORY) srup_last_error_memory(&e.neededBytes, &e.freeBytes);
        return e;
    }

    class SoftCard::Use
    {
    public:
        explicit Use(SoftCard& of) : m_of(of)
        {
            std::lock_guard<std::mutex> guard(of.m_lock);
            if (!of.m_card || of.m_closing || of.m_lost) return;
            m_card = of.m_card;
            ++of.m_users;
        }
        ~Use()
        {
            if (!m_card) return;
            std::lock_guard<std::mutex> guard(m_of.m_lock);
            if (--m_of.m_users == 0) m_of.m_free.notify_all();
        }
        Use(Use const&) = delete;
        Use& operator=(Use const&) = delete;
        srup_card* Card() const { return m_card; }

    private:
        SoftCard& m_of;
        srup_card* m_card = nullptr;
    };

    SoftCard::~SoftCard()
    {
        Release();
        srup_card_destroy(std::exchange(m_processor, nullptr));
    }

    uint64_t SoftCard::Releases() const
    {
        std::lock_guard<std::mutex> guard(m_lock);
        return m_releases;
    }

    bool SoftCard::Lost() const
    {
        std::lock_guard<std::mutex> guard(m_lock);
        return m_lost;
    }

    // m_opening and `lock` are held. New calls do without the card from now on; those that have it end first.
    void SoftCard::Free(std::unique_lock<std::mutex>& lock)
    {
        m_closing = true;
        m_free.wait(lock, [&] { return m_users == 0; });
        srup_card* const card = std::exchange(m_card, nullptr);
        m_closing = false;
        if (!card) return;
        lock.unlock();
        srup_card_destroy(card);
        lock.lock();
    }

    EngineError SoftCard::Open(int32_t device, uint64_t releases)
    {
        std::lock_guard<std::mutex> opening(m_opening);
        std::unique_lock<std::mutex> lock(m_lock);
        EngineError e;
        if (releases != m_releases) e.status = SRUP_CANCELLED;
        else if (m_lost) e.status = SRUP_E_DEVICE_LOST;
        if (!e.Ok() || (m_card && m_device == device)) return e;
        Free(lock);
        if (device >= 0 && std::find(m_used.begin(), m_used.end(), device) == m_used.end()) m_used.push_back(device); // (it is used also when this fails)
        lock.unlock();
        srup_card* made = nullptr;
        srup_status const s = srup_card_create(device, &made);
        if (s != SRUP_OK) return Measured(s);
        lock.lock();
        m_card = made;
        m_device = device;
        return e;
    }

    EngineError SoftCard::Measured(srup_status status)
    {
        EngineError const e = SoftError(status);
        if (status != SRUP_E_DEVICE_LOST) return e;
        std::lock_guard<std::mutex> guard(m_lock);
        m_lost = true; // nobody gets the handle any more; it goes with the release of the devices
        return e;
    }

    EngineError SoftCard::Blur(float const* rgb, int32_t w, int32_t h, int64_t stride, int32_t unit, float* blur, size_t count)
    {
        Use const use(*this);
        return use.Card() ? Measured(srup_soft_blur(use.Card(), rgb, w, h, stride, unit, blur, count)) : EngineError{SRUP_E_NO_DEVICE};
    }

    EngineError SoftCard::Compare(float const* twice, int64_t twiceStride, float const* large, int64_t largeStride, int32_t w, int32_t h, srup_soft_seen& out)
    {
        Use const use(*this);
        return use.Card() ? Measured(srup_soft_compare(use.Card(), twice, twiceStride, large, largeStride, w, h, &out)) : EngineError{SRUP_E_NO_DEVICE};
    }

    EngineError SoftCard::Apply(srup_soft_layer const& layer, float* rgb, int32_t w, int32_t h, int64_t stride, int32_t x, int32_t y)
    {
        if (failsForTests)
        {
            EngineError e;
            e.status = SRUP_E_INTERNAL;
            e.message = "a test wants it to fail";
            return e;
        }
        return Here([&](srup_card* c) { return srup_soft_apply(c, &layer, rgb, w, h, stride, x, y); });
    }

    EngineError SoftCard::Match(float const* rgb, float const* before, float const* after, int32_t w, int32_t h, std::vector<srup_match_layer> const& layers, std::vector<srup_match_piece>& pieces,
                                std::vector<float>& planes, std::vector<float>& covered, std::vector<float>& gray, srup_lighter*& made)
    {
        size_t const n = size_t(w) * h;
        planes.resize(2 * n), covered.resize(n), gray.resize(n);
        return Here([&](srup_card* c) {
            return srup_color_match(c, rgb, before, after, w, h, layers.data(), int32_t(layers.size()), pieces.data(), int32_t(pieces.size()), planes.data(), covered.data(), gray.data(), &made);
        });
    }

    EngineError SoftCard::Lighten(srup_lighter const& by, float* rgb, int32_t w, int32_t h, int32_t x, int32_t y, int32_t fullWidth, int32_t fullHeight)
    {
        // Not a second time when it fails: part of the rows may be done. It goes on on the processor by itself, and a lost card is only noted.
        if (Use const use(*this); use.Card())
        {
            EngineError const e = Measured(srup_lighter_apply(use.Card(), &by, rgb, w, h, 0, x, y, fullWidth, fullHeight));
            return e.status == SRUP_E_DEVICE_LOST ? EngineError{} : e;
        }
        EngineError e;
        srup_card* const processor = Processor(e);
        return processor ? SoftError(srup_lighter_apply(processor, &by, rgb, w, h, 0, x, y, fullWidth, fullHeight)) : e;
    }

    EngineError SoftCard::Between(srup_between const& between, srup_cancel* cancel, bool& byProcessor)
    {
        byProcessor = false;
        if (Use const use(*this); use.Card())
            if (EngineError const e = Measured(srup_between_blur(use.Card(), &between, cancel)); e.Ok() || e.Cancelled()) return e;
        byProcessor = true;
        EngineError e;
        srup_card* const processor = Processor(e);
        return processor ? SoftError(srup_between_blur(processor, &between, cancel)) : e;
    }

    srup_status SoftCard::Join(srup_status (*engine)(srup_job const*, srup_blend_options const*, srup_cancel*), srup_job const* job, srup_blend_options const* options, srup_cancel* cancel)
    {
        if (Use const use(*this); use.Card() && options && !failsForTests)
        {
            srup_blend_options on = *options;
            on.card = use.Card();
            srup_status const s = engine(job, &on, cancel);
            if (s == SRUP_OK || s == SRUP_CANCELLED || s == SRUP_E_TILES_MISSING) return s;
            Measured(s);
        }
        return engine(job, options, cancel); // all of it: some pixels may have been written
    }

    bool SoftCard::Resize(uint8_t const* pixels, int32_t w, int32_t h, int64_t stride, int32_t channels, srup_resize_side const& across, srup_resize_side const& down, uint8_t* out)
    {
        Use const use(*this);
        return use.Card() && !failsForTests && Measured(srup_resize8(use.Card(), pixels, w, h, stride, channels, &across, &down, out, 0)).Ok();
    }

    bool SoftCard::Finish(srup_finish const& finish, float* rgb, int32_t w, int32_t h)
    {
        Use const use(*this);
        return use.Card() && !failsForTests && Measured(srup_finish_apply(use.Card(), &finish, rgb, w, h)).Ok();
    }

    bool SoftCard::Mask(srup_mask_step& step)
    {
        Use const use(*this);
        return use.Card() && !failsForTests && Measured(srup_mask_do(use.Card(), &step)).Ok();
    }

    bool SoftCard::Paint(srup_photo_paint const& paint, int32_t w, int32_t h, srup_image*& out)
    {
        Use const use(*this);
        return use.Card() && !failsForTests && Measured(srup_photo_paint_make(use.Card(), &paint, w, h, &out)).Ok();
    }

    EngineError SoftCard::Here(std::function<srup_status(srup_card*)> const& fn)
    {
        if (Use const use(*this); use.Card())
            if (Measured(fn(use.Card())).Ok()) return {}; // (they write nothing when they fail)
        EngineError e;
        srup_card* const processor = Processor(e);
        return processor ? SoftError(fn(processor)) : e;
    }

    srup_card* SoftCard::Processor(EngineError& error)
    {
        std::lock_guard<std::mutex> guard(m_lock);
        if (!m_processor)
            if (srup_status const s = srup_card_create(-1, &m_processor); s != SRUP_OK) error = SoftError(s);
        return m_processor;
    }

    void SoftCard::Release()
    {
        std::lock_guard<std::mutex> opening(m_opening);
        std::unique_lock<std::mutex> lock(m_lock);
        Free(lock);
    }

    void SoftCard::ReleaseAround(std::function<void(std::vector<int32_t> const& used)> const& fn)
    {
        std::lock_guard<std::mutex> opening(m_opening);
        std::vector<int32_t> used;
        {
            std::unique_lock<std::mutex> lock(m_lock);
            Free(lock);
            m_lost = false;
            ++m_releases;
            used = std::exchange(m_used, {});
        }
        fn(used);
    }
}
