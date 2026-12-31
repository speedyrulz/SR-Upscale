// The threads of ParallelFor: one set for the whole program, which stays. To start new ones for each call takes long on a processor that is busy with
// other programs, and each call waited for the one that got its turn last. A caller below normal priority gets at most half of them, at its own priority, so
// that what somebody waits for finds the others free. The unit tests compile it.
#pragma once

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

namespace srup_app
{
#ifdef _WIN32
    constexpr int kUsualPriority = THREAD_PRIORITY_NORMAL;
    inline int OwnPriority() { return GetThreadPriority(GetCurrentThread()); }
    inline void SetOwnPriority(int priority) { SetThreadPriority(GetCurrentThread(), priority); }
#else // the command-line program on Linux lowers none
    constexpr int kUsualPriority = 0;
    inline int OwnPriority() { return kUsualPriority; }
    inline void SetOwnPriority(int) {}
#endif

    class Shares
    {
    public:
        explicit Shares(size_t threads) : m_size(threads) {}
        ~Shares()
        {
            {
                std::lock_guard lock(m_lock);
                m_ends = true;
            }
            m_wake.notify_all();
            for (std::thread& t : m_threads) t.join();
        }
        Shares(Shares const&) = delete;
        Shares& operator=(Shares const&) = delete;

        // Calls fn(i) for i in [0, n), in any order, from any number of threads at once, also from within fn. The one that calls works along: a thread that has not
        // begun when nothing is left is not waited for. The first exception goes to the caller, when all have ended.
        void Run(size_t n, std::function<void(size_t)> const& fn)
        {
            if (n == 0) return;
            auto const of = std::make_shared<Call>();
            of->fn = &fn, of->n = n;
            of->priority = OwnPriority();
            if (n > 1) Ask(of, of->priority < kUsualPriority ? std::min(n - 1, (m_size + 1) / 2) : n - 1);
            Work(*of);
            std::unique_lock lock(of->lock);
            of->over = true;
            of->done.wait(lock, [&] { return of->busy == 0; });
            if (of->first) std::rethrow_exception(of->first);
        }

    private:
        struct Call
        {
            std::function<void(size_t)> const* fn = nullptr; // (of the caller: not to be used once `over`)
            size_t n = 0, busy = 0;
            std::atomic<size_t> next{0};
            std::mutex lock;
            std::condition_variable done;
            std::exception_ptr first;
            bool over = false;
            int priority = kUsualPriority;
        };
        void Ask(std::shared_ptr<Call> const& of, size_t helpers)
        {
            {
                std::lock_guard lock(m_lock);
                try
                {
                    while (m_threads.size() < m_size) m_threads.emplace_back([this] { Wait(); });
                }
                catch (...) // fewer do as well
                {
                }
                try
                {
                    for (size_t k = 0; k < helpers && k < m_threads.size(); ++k) m_calls.push_back(of);
                }
                catch (...) // or the caller alone
                {
                }
            }
            m_wake.notify_all();
        }
        static void Work(Call& of)
        {
            try
            {
                for (size_t i; (i = of.next.fetch_add(1)) < of.n;) (*of.fn)(i);
            }
            catch (...)
            {
                std::lock_guard lock(of.lock);
                if (!of.first) of.first = std::current_exception();
                of.next = of.n;
            }
        }
        void Wait()
        {
            for (;;)
            {
                std::shared_ptr<Call> of;
                {
                    std::unique_lock lock(m_lock);
                    m_wake.wait(lock, [&] { return m_ends || !m_calls.empty(); });
                    if (m_ends) return;
                    of = std::move(m_calls.front());
                    m_calls.pop_front();
                }
                {
                    std::lock_guard lock(of->lock);
                    if (of->over) continue; // too late
                    ++of->busy;
                }
                bool const low = of->priority < kUsualPriority;
                int const own = low ? OwnPriority() : 0;
                if (low) SetOwnPriority(std::min(own, of->priority));
                Work(*of);
                if (low) SetOwnPriority(own);
                std::lock_guard lock(of->lock);
                if (--of->busy == 0) of->done.notify_all();
            }
        }

        size_t const m_size;
        bool m_ends = false;
        std::mutex m_lock;
        std::condition_variable m_wake;
        std::deque<std::shared_ptr<Call>> m_calls;
        std::deque<std::thread> m_threads; // the last one: they use all of the above
    };
}
