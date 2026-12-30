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
        if (Use const use(*this); use.Card())
            if (Measured(srup_soft_apply(use.Card(), &layer, rgb, w, h, stride, x, y)).Ok()) return {}; // (it writes nothing when it fails)
        srup_card* processor = nullptr;
        {
            std::lock_guard<std::mutex> guard(m_lock);
            if (!m_processor)
                if (srup_status const s = srup_card_create(-1, &m_processor); s != SRUP_OK) return SoftError(s);
            processor = m_processor;
        }
        return SoftError(srup_soft_apply(processor, &layer, rgb, w, h, stride, x, y));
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
