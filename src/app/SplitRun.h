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

    // How fast the rented GPU is: by the offer's estimate until it has shown that itself.
    class SplitPace
    {
    public:
        // `estimated`: seconds from renting to destroying, for `work`; `perWork`: of those, for one unit of it.
        void Begin(double estimated, double work, double perWork);
        // The rented GPU has done so much of this picture.
        void Progress(uint64_t id, double work, double now);
        bool Working() const { return m_working; }
        double PerWork() const; // seconds for one unit
        // Until it has done `work` that is not done yet, begun or not.
        double Left(double work, double now) const;

    private:
        double m_start = 0, m_perWork = 0; // estimated: until it works, and then
        bool m_working = false;
        double m_first = 0, m_firstWork = 0; // when the first progress came, and what was done then
        double m_last = 0, m_done = 0;       // the same of the latest
        std::map<uint64_t, double> m_of;     // done, by picture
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
        double thereLeft = 0;  // seconds that the rented GPU needs for all it has (SplitPace::Left)
        size_t thereHas = 0;   // how many pictures that is
        bool hereAhead = false; // this PC has done one of the run already, and the rented GPU has not begun any
    };

    // The one that this PC takes from `waiting`, which has the rented GPU's order; 0: none now. A picture is taken only when this PC is
    // done with it before the rented GPU has done all it has: else the run would end later for it. While this PC's speed is not known,
    // it takes one at a time, and leaves the rented GPU at least one unless it is ahead of it.
    uint64_t SplitTake(std::vector<SplitPicture> const& waiting, SplitNow const& now);

    // Whether this PC tries a picture that failed on the rented GPU. Not one whose result this PC had no memory for.
    bool SplitRetries(RunError failure);
}
