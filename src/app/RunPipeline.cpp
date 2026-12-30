#include "RunPipeline.h"

#include <algorithm>

namespace srup_app
{
    void RunPipeline::Start(std::vector<uint64_t> ids)
    {
        Clear();
        m_ids = std::move(ids);
        for (uint64_t id : m_ids) m_state[id] = State::Pending;
        m_active = true;
    }

    void RunPipeline::Clear()
    {
        m_ids.clear();
        m_state.clear();
        m_runPos = m_prefetchPos = m_writing = 0;
        m_running = 0;
        m_active = m_open = false;
    }

    bool RunPipeline::Append(uint64_t id)
    {
        if (!m_active || !id) return false;
        if (auto const known = m_state.find(id); known != m_state.end())
        {
            State const s = known->second;
            if (s != State::Done && s != State::Failed && s != State::Removed) return false;
            // Its place from before goes, or it would be there twice.
            auto const pos = std::find(m_ids.begin(), m_ids.end(), id);
            size_t const at = size_t(pos - m_ids.begin());
            if (at < m_runPos) --m_runPos;
            if (at < m_prefetchPos) --m_prefetchPos;
            m_ids.erase(pos);
        }
        m_ids.push_back(id);
        m_state[id] = State::Pending;
        return true;
    }

    bool RunPipeline::Wants(size_t slots) const
    {
        return m_active && m_prefetchPos == m_ids.size() && InFlightCount() < std::max<size_t>(1, slots);
    }

    size_t RunPipeline::InFlightCount() const
    {
        // Files asked to be prepared and not yet on the GPU count until they get there, also when they failed or were
        // removed meanwhile; the next Pump moves past them.
        return (m_running ? 1 : 0) + (m_prefetchPos - m_runPos) + m_writing;
    }

    bool RunPipeline::InFlight(uint64_t id) const
    {
        auto it = m_state.find(id);
        if (it == m_state.end()) return false;
        return it->second == State::Preparing || it->second == State::Ready || it->second == State::Running || it->second == State::Writing;
    }

    std::vector<RunPipeline::Step> RunPipeline::Pump(size_t slots)
    {
        std::vector<Step> steps;
        if (!m_active) return steps;
        slots = std::max<size_t>(1, slots);
        for (;;)
        {
            if (m_running == 0 && m_runPos < m_prefetchPos)
            {
                uint64_t const id = m_ids[m_runPos];
                State& s = m_state[id];
                if (s == State::Failed || s == State::Removed)
                {
                    ++m_runPos;
                    continue;
                }
                if (s == State::Ready)
                {
                    ++m_runPos;
                    s = State::Running;
                    m_running = id;
                    steps.push_back({Action::Run, id});
                    continue;
                }
            }
            if (m_prefetchPos < m_ids.size() && InFlightCount() < slots)
            {
                uint64_t const id = m_ids[m_prefetchPos++];
                State& s = m_state[id];
                if (s == State::Pending)
                {
                    s = State::Preparing;
                    steps.push_back({Action::Prepare, id});
                }
                continue;
            }
            break;
        }
        if (!m_open && m_runPos >= m_ids.size() && m_running == 0 && m_writing == 0)
        {
            m_active = false;
            steps.push_back({Action::Finish, 0});
        }
        return steps;
    }

    void RunPipeline::Prepared(uint64_t id, bool ok)
    {
        auto it = m_state.find(id);
        if (it != m_state.end() && it->second == State::Preparing) it->second = ok ? State::Ready : State::Failed;
    }

    void RunPipeline::Reprepare(uint64_t id)
    {
        auto it = m_state.find(id);
        if (it == m_state.end() || it->second != State::Running || m_running != id) return;
        it->second = State::Preparing;
        m_running = 0;
        // It is the head again: the files after it keep their places.
        auto pos = std::find(m_ids.begin(), m_ids.end(), id);
        m_runPos = size_t(pos - m_ids.begin());
    }

    void RunPipeline::RunEnded(uint64_t id, bool ok, bool writing)
    {
        auto it = m_state.find(id);
        if (it == m_state.end() || it->second != State::Running) return;
        if (m_running == id) m_running = 0;
        if (ok && writing)
        {
            it->second = State::Writing;
            ++m_writing;
        }
        else it->second = ok ? State::Done : State::Failed;
    }

    void RunPipeline::Written(uint64_t id)
    {
        auto it = m_state.find(id);
        if (it == m_state.end() || it->second != State::Writing) return;
        it->second = State::Done;
        --m_writing;
    }

    void RunPipeline::Removed(uint64_t id)
    {
        auto it = m_state.find(id);
        if (it == m_state.end()) return;
        if (it->second == State::Pending || it->second == State::Preparing || it->second == State::Ready) it->second = State::Removed;
    }
}
