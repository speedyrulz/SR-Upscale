#include "SplitRun.h"

#include <algorithm>

namespace srup_app
{
    namespace
    {
        constexpr double kMeasured = 3;    // so much work is done before the rented GPU's own speed counts
        constexpr double kStillStarts = 60; // one that is late: at least so long from now
    }

    void SplitPace::Begin(double estimated, double work, double perWork)
    {
        *this = {};
        m_perWork = std::max(perWork, 0.0);
        m_start = std::max(estimated - std::max(work, 0.0) * m_perWork, 0.0);
    }

    void SplitPace::Progress(uint64_t id, double work, double now)
    {
        double& of = m_of[id];
        if (work > of)
        {
            m_done += work - of;
            of = work;
            m_last = std::max(m_last, now);
        }
        if (m_working) return;
        m_working = true;
        m_first = m_last = now;
        m_firstWork = m_done;
    }

    double SplitPace::PerWork() const
    {
        double const work = m_done - m_firstWork, seconds = m_last - m_first;
        return work >= kMeasured && seconds > 0 ? seconds / work : m_perWork;
    }

    double SplitPace::Left(double work, double now) const
    {
        double const starts = m_working ? 0 : std::max(m_start - now, kStillStarts);
        return starts + std::max(work, 0.0) * PerWork();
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

    bool SplitRetries(RunError failure)
    {
        return failure != RunError::None && failure != RunError::NoMemoryHere;
    }
}
