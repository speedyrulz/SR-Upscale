// How fine the pictures are painted while a slider moves. Its moves are to be on screen within 33 ms; where that takes longer the drag goes on with
// pictures of half the width and height (ViewRenderer::Moving). No WinRT and no engine: the unit tests compile it.
#pragma once

#include <algorithm>

namespace srup_app
{
    class DragPace
    {
    public:
        static constexpr double kSlow = 28; // ms, a little less than the goal, for not all frames take the same time
        static constexpr double kFirst = 6; // so much longer the first one of a drag may take: the graphics driver wakes up
        // A frame while a slider moves is about to be drawn, or one while none does. `zoom`: what the time of a drag tells is good for the next at the same.
        void Frame(bool moves, double zoom)
        {
            if (moves && zoom != m_zoom) m_down = false, m_slow = 0, m_full = 0, m_begin = false, m_zoom = zoom;
            if (moves && !m_moves) m_down = m_begin, m_slow = 0;
            m_moves = moves;
        }
        bool Down() const { return m_moves && m_down; }
        // The frame is on screen, so many ms after the first move that it shows; it took `frame` of them, `painting` of these for the pixels. `lighter`: so
        // many times fewer pixels were painted than without Down. Within a drag it never becomes finer again: that would flicker. The next one begins
        // with what the last two frames say of its first.
        void Took(double since, double frame, double painting, double lighter)
        {
            if (!m_moves || painting <= 0) return;
            double const full = frame - painting + painting * lighter;
            m_begin = std::min(full, m_full) > kSlow - kFirst;
            m_full = full;
            m_slow = since > kSlow ? m_slow + 1 : 0; // (one alone may have been held up by something else)
            if (m_slow >= 2) m_down = true;
        }

    private:
        bool m_moves = false, m_down = false;
        bool m_begin = false; // the next drag begins with the smaller pictures
        int m_slow = 0;
        double m_full = 0; // what the frame before would have taken without Down
        double m_zoom = 0;
    };
}
