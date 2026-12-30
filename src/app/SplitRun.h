// The decisions of a run that this PC and a rented GPU share: how long the rented GPU still needs, and which of its pictures this PC
// takes next. Plain C++ without WinUI or windows.h; the times are seconds since the yes to the rental, given by the caller.
//
// The rented GPU has the pictures from the first one on, in the order of the list. This PC takes those that it has not begun, from
// the last one on, one at a time as it has room. So neither waits for the other, whichever is faster.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

#include "RemoteRun.h"

namespace srup_app
{
    // Work is counted in tiles of 1024 x 1024: a picture's tiles, each by its area.

    // How fast the rented GPU is: by the offer's estimate until it has shown that itself. And how fast its results come: with large ones, or
    // on a slow line, it has made them long before they are here.
    class SplitPace
    {
    public:
        // `estimated`: seconds from renting to destroying, for `work`; `perWork`: of those, for one unit of it.
        void Begin(double estimated, double work, double perWork);
        // The rented GPU has done so much of this picture.
        void Progress(uint64_t id, double work, double now) { m_made.Progress(id, work, now); }
        // So much of this picture's result has come. `more`: of it or of another one there is more to come already; if not, the time until
        // the next is not the line's.
        void Arrived(uint64_t id, double work, double now, bool more)
        {
            m_come.Progress(id, work, now);
            m_come.on = more;
        }
        // So much of this picture is done on this PC.
        void Here(uint64_t id, double work, double now) { m_here.Progress(id, work, now); }
        void HereIdle() { m_here.on = false; } // until the next of these it does nothing, or something else
        bool Working() const { return m_made.begun; }
        bool Arriving() const { return m_come.PerWork(0) > 0; } // it is known how fast
        double PerWork() const { return m_made.PerWork(m_perWork); } // seconds for one unit
        // The same on this PC, with what lies between two pictures; `otherwise`: until it is measured.
        double PerWorkHere(double otherwise) const { return m_here.PerWork(otherwise); }
        // Until it has done `work` that is not done yet, begun or not, and the results of `coming` are here: that work, and what is made.
        double Left(double work, double coming, double now) const;

    private:
        struct Speed
        {
            bool begun = false;
            bool on = false;                 // measured since `last`
            double last = 0;                 // when the latest progress came
            double done = 0, seconds = 0;    // what was measured
            std::map<uint64_t, double> of;   // done, by picture
            void Progress(uint64_t id, double work, double now);
            double PerWork(double otherwise) const; // `otherwise`: until enough is done to go by
        };
        double m_start = 0, m_perWork = 0; // estimated: until it works, and then
        Speed m_made, m_come, m_here;
    };

    // A picture that the rented GPU has not begun.
    struct SplitPicture
    {
        uint64_t id = 0;
        double hereSeconds = 0; // on this PC; 0: not known yet
    };

    struct SplitNow
    {
        bool hereIdle = true;  // this PC has nothing left to do
        double hereBusy = 0;   // seconds that it needs for what it has; negative: not known
        double thereLeft = 0;  // seconds until the results of all that the rented GPU has are here (SplitPace::Left)
        size_t thereHas = 0;   // how many pictures that is
        bool hereAhead = false; // this PC has done one of the run already, and the rented GPU has not begun any
        double thereNext = 0;   // seconds until the result of the first in `waiting` would be here, from the rented GPU; 0: not known
    };

    // The one that this PC takes from `waiting`, which has the rented GPU's order; 0: none now. A picture is taken only when this PC is
    // done with it before the rented GPU has done all it has: else the run would end later for it. While this PC's speed is not known,
    // it takes one at a time, and leaves the rented GPU at least one unless it is ahead of it.
    uint64_t SplitTake(std::vector<SplitPicture> const& waiting, SplitNow const& now);

    // Whether this PC takes all of `waiting` at once: it is done with the last of them before the rented GPU's result of the first would be
    // here. That is the end of a run whose results come slowly: the rented GPU would make some more, and this PC would wait for them.
    bool SplitTakesAll(std::vector<SplitPicture> const& waiting, SplitNow const& now);

    // Whether this PC tries a picture that failed on the rented GPU. Not one whose result this PC had no memory for.
    bool SplitRetries(RunError failure);
}
