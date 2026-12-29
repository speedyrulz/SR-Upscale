// Which of the two ways the sliders of Touch-up take into the viewer's pictures: a shader on the graphics card (SliderPass.h), or the processor (TouchShow::
// Paint), which can always do it. No WinRT and no engine: the unit tests compile it.
#pragma once

namespace srup_app
{
    enum class SliderWay
    {
        Automatic, // the card, unless it is none, or slower than the processor
        Processor,
        Card, // unless it cannot
    };

    class CardPace
    {
    public:
        static constexpr double kSlow = 20; // ms for the pictures of a frame: less is good enough, whatever the processor would take
        static constexpr int kFrames = 3;   // so many one after the other say that it is so

        // `software`: the "card" is a program on the processor.
        void Choose(SliderWay way, bool software) { m_way = way, m_software = software; }
        // A frame is about to be drawn, while a slider moves or not. In each drag the card has another chance: what made it slow may be over.
        void Frame(bool moves)
        {
            if (moves && !m_moves) m_state = State::Card, m_slow = m_tried = 0, m_processor = 0;
            m_moves = moves;
        }
        bool Card() const
        {
            if (m_way != SliderWay::Automatic) return m_way == SliderWay::Card;
            return !m_software && (!m_moves || m_state == State::Card || m_state == State::Settled);
        }
        // What the pictures of a frame of this drag took the card; that is known some frames later.
        void CardTook(double ms)
        {
            if (!m_moves || m_state != State::Card) return;
            m_card = ms;
            m_slow = ms > kSlow ? m_slow + 1 : 0;
            if (m_slow >= kFrames && m_way == SliderWay::Automatic) m_state = State::Trial;
        }
        // And the processor, in a frame that it has made alone.
        void ProcessorTook(double ms)
        {
            if (!m_moves || m_state != State::Trial) return;
            m_processor += ms / kFrames;
            if (++m_tried == kFrames) m_state = m_processor < m_card ? State::Processor : State::Settled;
        }

    private:
        enum class State
        {
            Card,
            Trial,     // the processor, to see whether it is faster
            Processor, // it was: for the rest of the drag
            Settled,   // it was not: the card for the rest of the drag
        };
        SliderWay m_way = SliderWay::Automatic;
        State m_state = State::Card;
        bool m_software = false, m_moves = false;
        int m_slow = 0, m_tried = 0;
        double m_card = 0, m_processor = 0; // ms for a frame
    };
}
