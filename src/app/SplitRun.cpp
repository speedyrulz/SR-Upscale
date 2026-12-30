#include "SplitRun.h"

#include <algorithm>

namespace srup_app
{
    namespace
    {
        constexpr double kMeasured = 3;    // so much work is done, or has come, before the rented GPU's own speed counts
        constexpr double kStillStarts = 60; // one that is late: at least so long from now
    }

    void SplitPace::Begin(double estimated, double work, double perWork)
    {
        *this = {};
        m_perWork = std::max(perWork, 0.0);
        m_start = std::max(estimated - std::max(work, 0.0) * m_perWork, 0.0);
    }

    void SplitPace::Speed::Progress(uint64_t id, double work, double now)
    {
        double& known = of[id];
        if (work > known)
        {
            done += work - known;
            known = work;
            last = std::max(last, now);
        }
        if (begun) return;
        begun = true;
        first = last = now;
        firstWork = done;
    }

    double SplitPace::Speed::PerWork(double otherwise) const
    {
        double const work = done - firstWork, seconds = last - first;
        return work >= kMeasured && seconds > 0 ? seconds / work : otherwise;
    }

    double SplitPace::Left(double work, double coming, double now) const
    {
        double const starts = Working() ? 0 : std::max(m_start - now, kStillStarts);
        return std::max(starts + std::max(work, 0.0) * PerWork(), std::max(coming, 0.0) * m_come.PerWork(0));
    }

    uint64_t SplitTake(std::vector<SplitPicture> const& waiting, SplitNow const& now)
    {
        for (auto p = waiting.rbegin(); p != waiting.rend(); ++p)
        {
            if (p->hereSeconds <= 0 || now.hereBusy < 0)
            {
                if (now.hereIdle && (now.thereHas > 1 || now.hereAhead)) return p->id;
                continue; // the speed at another scale may be known
            }
            if (now.hereBusy + p->hereSeconds < now.thereLeft) return p->id;
        }
        return 0;
    }

    bool SplitTakesAll(std::vector<SplitPicture> const& waiting, SplitNow const& now)
    {
        if (waiting.empty() || now.hereBusy < 0 || now.thereNext <= 0) return false;
        double seconds = now.hereBusy;
        for (SplitPicture const& p : waiting)
        {
            if (p.hereSeconds <= 0) return false;
            seconds += p.hereSeconds;
        }
        return seconds <= now.thereNext;
    }

    bool SplitRetries(RunError failure)
    {
        return failure != RunError::None && failure != RunError::NoMemoryHere;
    }
}
