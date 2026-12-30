// The whole upscaled side in new colors, some rows after the others, while tiles may come as well. Plain C++, tested without a window.
#pragma once

#include <cstdint>
#include <utility>

namespace srup_app
{
    class RecolorRun
    {
    public:
        uint64_t Begin() // its number; one that is on its way stops
        {
            m_open = true, m_again = false;
            return ++m_number;
        }
        // Before its next rows. With tiles still to come (`due`) it stops: the pixels it goes by are older than theirs. It begins again once they are there.
        bool Goes(uint64_t number, bool due)
        {
            if (number != m_number || !m_open) return false;
            if (due) Again();
            return !due;
        }
        void Again() { m_open = false, m_again = true; }                  // begin it when all tiles are there
        bool Begins(bool due) { return !due && std::exchange(m_again, false); } // now
        void Ends(uint64_t number) // finished, or it cannot be
        {
            if (number == m_number) m_open = false;
        }
        void Fails(bool due) // some of its rows can't be had
        {
            if (std::exchange(m_open, false)) m_again = due;
        }
        void Stops() { m_open = m_again = false, ++m_number; } // the picture is another
        bool Open() const { return m_open || m_again; }        // the side on screen may have the colors before in some places

    private:
        uint64_t m_number = 0;
        bool m_open = false, m_again = false;
    };
}
