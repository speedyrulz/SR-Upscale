// Threads that stay, for what is done anew for every frame while a slider moves: to start them for each would take as long as some of the work.
// No WinRT and no engine: the unit tests compile it.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace srup_app
{
    class Team
    {
    public:
        // So many with the thread that calls Run; they are started by the first Run that has work for them.
        explicit Team(size_t threads) : m_size(threads) {}
        ~Team()
        {
            {
                std::lock_guard lock(m_lock);
                m_ends = true;
            }
            m_wake.notify_all();
            for (std::thread& t : m_threads) t.join();
        }
        Team(Team const&) = delete;
        Team& operator=(Team const&) = delete;

        // Calls fn(i) for i in [0, n), in any order. The first exception goes to the caller, when all threads have ended. One call at a time.
        void Run(size_t n, std::function<void(size_t)> const& fn)
        {
            if (n > 1) Start();
            if (n <= 1 || m_threads.empty())
            {
                for (size_t i = 0; i < n; ++i) fn(i);
                return;
            }
            {
                std::lock_guard lock(m_lock);
                m_fn = &fn, m_n = n, m_first = nullptr;
                m_next = 0;
                ++m_round;
            }
            m_wake.notify_all();
            Work(fn);
            // A thread that wakes up only now is not waited for: there is nothing left for it.
            std::unique_lock lock(m_lock);
            m_fn = nullptr;
            m_done.wait(lock, [&] { return m_busy == 0; });
            if (m_first) std::rethrow_exception(m_first);
        }

    private:
        void Start()
        {
            if (m_started) return;
            m_started = true;
            size_t const cores = std::thread::hardware_concurrency(), most = cores && cores < m_size ? cores : m_size;
            try
            {
                m_threads.reserve(most);
                for (size_t k = 1; k < most; ++k) m_threads.emplace_back([this] { Wait(); });
            }
            catch (...) // fewer threads do as well
            {
            }
        }
        void Work(std::function<void(size_t)> const& fn)
        {
            try
            {
                for (size_t i; (i = m_next.fetch_add(1)) < m_n;) fn(i);
            }
            catch (...)
            {
                std::lock_guard lock(m_lock);
                if (!m_first) m_first = std::current_exception();
                m_next = m_n;
            }
        }
        void Wait()
        {
            for (size_t round = 0;;)
            {
                std::function<void(size_t)> const* fn = nullptr; // (kept: m_fn goes as soon as no piece is left)
                {
                    std::unique_lock lock(m_lock);
                    m_wake.wait(lock, [&] { return m_ends || m_round != round; });
                    if (m_ends) return;
                    round = m_round;
                    fn = m_fn;
                    if (!fn) continue; // too late
                    ++m_busy;
                }
                Work(*fn);
                std::lock_guard lock(m_lock);
                if (--m_busy == 0) m_done.notify_one();
            }
        }

        size_t const m_size;
        bool m_started = false;
        std::vector<std::thread> m_threads;
        std::mutex m_lock;
        std::condition_variable m_wake, m_done;
        std::function<void(size_t)> const* m_fn = nullptr;
        size_t m_n = 0, m_busy = 0, m_round = 0;
        std::atomic<size_t> m_next{0};
        std::exception_ptr m_first;
        bool m_ends = false;
    };
}
