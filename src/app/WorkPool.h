// The threads that share out the work on pictures. They stay: one change of a slider is some 30 loops for each of its patches, and to start up
// to 16 threads for each loop made hundreds of them, which the thread that draws had to wait for.
// Any number of callers at the same time, also from inside a piece of work. No WinRT and no engine: the unit tests compile it.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace srup_app
{
    class WorkPool
    {
    public:
        // So many threads besides those that call Run; the first Run that has work for them starts them.
        explicit WorkPool(size_t threads) : m_size(threads) {}
        ~WorkPool()
        {
            {
                std::lock_guard lock(m_lock);
                m_ends = true;
            }
            m_wake.notify_all();
            for (std::thread& t : m_threads) t.join();
        }
        WorkPool(WorkPool const&) = delete;
        WorkPool& operator=(WorkPool const&) = delete;

        // Calls fn(i) for i in [0, n), in any order, and returns when all have ended. The first exception goes to the caller; the other pieces
        // are done all the same. The caller works too and waits only for pieces that are being done, so a call from inside a piece cannot block.
        void Run(size_t n, std::function<void(size_t)> const& fn)
        {
            if (n == 0) return;
            Job job{&fn, n};
            size_t wake = 0;
            if (n > 1)
            {
                std::lock_guard lock(m_lock);
                Start();
                wake = std::min(n - 1, m_threads.size());
                if (wake > 0) m_jobs.push_back(&job);
            }
            for (size_t i = 0; i < wake; ++i) m_wake.notify_one();
            for (size_t k; (k = job.next.fetch_add(1)) < n;) Do(job, k);
            if (wake > 0)
            {
                std::unique_lock lock(m_lock);
                std::erase(m_jobs, &job);
                job.done.wait(lock, [&] { return job.busy == 0; });
            }
            if (job.first) std::rethrow_exception(job.first);
        }

    private:
        struct Job
        {
            std::function<void(size_t)> const* fn;
            size_t n;
            std::atomic<size_t> next{0};
            size_t busy = 0; // threads of the pool at it; with m_lock
            std::condition_variable done;
            std::mutex lock;
            std::exception_ptr first;
        };

        void Start() // with m_lock
        {
            if (m_threads.size() == m_size || std::chrono::steady_clock::now() < m_again) return;
            try
            {
                m_threads.reserve(m_size);
                while (m_threads.size() < m_size) m_threads.emplace_back([this] { Wait(); });
            }
            catch (...) // fewer threads do as well, for now
            {
                m_again = std::chrono::steady_clock::now() + std::chrono::seconds(1);
            }
        }
        static void Do(Job& job, size_t piece)
        {
            try
            {
                (*job.fn)(piece);
            }
            catch (...)
            {
                std::lock_guard lock(job.lock);
                if (!job.first) job.first = std::current_exception();
            }
        }
        void Wait()
        {
            std::unique_lock lock(m_lock);
            for (;;)
            {
                m_wake.wait(lock, [&] { return m_ends || !m_jobs.empty(); });
                if (m_ends) return;
                // One piece at a time, of the job with the fewest threads, of these the oldest: a picture that is saved does not keep all from the viewer's.
                auto const at = std::min_element(m_jobs.begin(), m_jobs.end(), [](Job const* a, Job const* b) { return a->busy < b->busy; });
                Job& job = **at;
                size_t const piece = job.next.fetch_add(1);
                if (piece >= job.n)
                {
                    m_jobs.erase(at); // all of it is given out
                    continue;
                }
                ++job.busy;
                lock.unlock();
                Do(job, piece);
                lock.lock();
                if (--job.busy == 0) job.done.notify_one(); // with the lock: the job is gone as soon as its caller has it
            }
        }

        size_t const m_size;
        bool m_ends = false;
        std::chrono::steady_clock::time_point m_again{}; // no try before then
        std::vector<std::thread> m_threads;
        std::mutex m_lock;
        std::condition_variable m_wake;
        std::deque<Job*> m_jobs;
    };

    // The one of the application. Never taken down: its threads end with the process, and nothing waits for them there.
    inline WorkPool& Workers()
    {
        static WorkPool& pool = *new WorkPool(std::clamp(std::thread::hardware_concurrency(), 2u, 64u) - 1);
        return pool;
    }
}
