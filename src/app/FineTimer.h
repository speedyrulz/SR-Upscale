// Windows' fine timer for as long as a pointer moves a slider. Where the framework gets no signal of the screen's refresh (Remote Desktop, Windows 10) it waits for the
// next frame with Sleep, and by the usual timer that is 31 ms where 17 are meant: a frame that is drawn quickly then comes later than a slow one. A fine timer costs power:
// what was asked for is given back in each case. No WinRT: the unit tests compile it.
#pragma once

#include <functional>
#include <utility>

namespace srup_app
{
    class FineTimer
    {
    public:
        FineTimer() = default;
        FineTimer(FineTimer const&) = delete;
        FineTimer& operator=(FineTimer const&) = delete;
        ~FineTimer() { Rests(); }

        // How Windows is asked, false: it refuses; and how it is given back.
        void Use(std::function<bool()> ask, std::function<void()> giveBack)
        {
            Rests();
            m_ask = std::move(ask), m_giveBack = std::move(giveBack);
        }
        // The slider that is held has moved.
        void Moves()
        {
            if (!m_on && m_ask) m_on = m_ask();
        }
        // It was let go, or nothing moves in the next frame, or the window closes.
        void Rests()
        {
            if (std::exchange(m_on, false)) m_giveBack();
        }
        bool On() const { return m_on; }

    private:
        std::function<bool()> m_ask;
        std::function<void()> m_giveBack;
        bool m_on = false;
    };
}
