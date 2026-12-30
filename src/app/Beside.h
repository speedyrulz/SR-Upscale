// Threads that work beside the one that calls: it never waits for them, but looks whether they are done (Team: it works along and waits). Plain C++.
#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace srup_app
{
    class Beside
    {
    public:
        // `begin`: each thread calls it first. `hurry`: called for each of them with true when a task has waited, or been worked at, for longer than kPatience, and with
        // false when none has any more: threads of a lower priority get no turn at all on a processor that is full.
        explicit Beside(size_t threads, void (*begin)() = nullptr, void (*hurry)(std::thread&, bool) = nullptr) : m_size(threads), m_begin(begin), m_hurry(hurry) {}
        static constexpr std::chrono::milliseconds kPatience{100};
        ~Beside()
        {
            {
                std::lock_guard lock(m_lock);
                m_ends = true;
                m_tasks.clear();
            }
            m_wake.notify_all();
            m_look.notify_all();
            if (m_watcher.joinable()) m_watcher.join(); // (first: it uses the others)
            for (std::thread& t : m_threads) t.join();
        }
        Beside(Beside const&) = delete;
        Beside& operator=(Beside const&) = delete;

        // In this order. The tasks must not throw. false: there is no thread for them, and none has been taken.
        bool Add(std::vector<std::function<void()>> tasks)
        {
            Start();
            if (m_threads.empty()) return false;
            {
                std::lock_guard lock(m_lock);
                auto const now = std::chrono::steady_clock::now();
                for (auto& t : tasks) m_tasks.push_back({std::move(t), now});
            }
            m_wake.notify_all();
            m_look.notify_all();
            return true;
        }
        // Those that no thread has begun are forgotten. (What they hold is freed by one of the threads: that can take time.)
        void Clear()
        {
            std::lock_guard lock(m_lock);
            if (m_tasks.empty()) return;
            auto const gone = std::make_shared<std::deque<Task>>(std::exchange(m_tasks, {}));
            m_tasks.push_back({[gone] { gone->clear(); }, std::chrono::steady_clock::now()});
        }
        void Wait() // for all of them: for tests
        {
            std::unique_lock lock(m_lock);
            m_done.wait(lock, [&] { return m_tasks.empty() && m_busy == 0; });
        }

    private:
        using Time = std::chrono::steady_clock::time_point;
        struct Task
        {
            std::function<void()> run;
            Time from;
        };
        void Start()
        {
            if (!m_threads.empty()) return; // (where none could be had it is tried again)
            size_t const cores = std::thread::hardware_concurrency(), most = cores && cores < m_size ? cores : m_size;
            try
            {
                m_threads.reserve(most);
                for (size_t k = 0; k < most; ++k) m_threads.emplace_back([this] { Work(); });
                if (m_hurry) m_watcher = std::thread([this] { Watch(); });
            }
            catch (...) // fewer threads do as well
            {
            }
        }
        void Work()
        {
            if (m_begin) m_begin();
            std::unique_lock lock(m_lock);
            for (Time from;;)
            {
                m_wake.wait(lock, [&] { return m_ends || !m_tasks.empty(); });
                if (m_ends) return;
                {
                    Task const task = std::move(m_tasks.front());
                    m_tasks.pop_front();
                    ++m_busy;
                    m_begun.push_back(task.from);
                    lock.unlock();
                    task.run();
                    from = task.from;
                    // (what it holds is freed here, before the lock)
                }
                lock.lock();
                m_begun.erase(std::find(m_begun.begin(), m_begun.end(), from));
                if (--m_busy == 0 && m_tasks.empty()) m_done.notify_all();
            }
        }

        void Watch()
        {
            std::unique_lock lock(m_lock);
            for (bool hurries = false; !m_ends;)
            {
                if (m_tasks.empty() && m_begun.empty() && !hurries)
                {
                    m_look.wait(lock, [&] { return m_ends || !m_tasks.empty() || !m_begun.empty(); });
                    continue;
                }
                Time oldest = m_tasks.empty() ? Time::max() : m_tasks.front().from;
                for (Time const& t : m_begun) oldest = std::min(oldest, t);
                bool const late = oldest != Time::max() && std::chrono::steady_clock::now() - oldest >= kPatience;
                if (late || hurries) // (each time: one may have begun only now)
                    for (std::thread& t : m_threads) m_hurry(t, late);
                hurries = late;
                m_look.wait_for(lock, kPatience / 4, [&] { return m_ends; });
            }
        }

        size_t const m_size;
        void (*const m_begin)();
        void (*const m_hurry)(std::thread&, bool);
        bool m_ends = false;
        size_t m_busy = 0;
        std::mutex m_lock;
        std::condition_variable m_wake, m_done, m_look;
        std::deque<Task> m_tasks;
        std::vector<Time> m_begun; // of those that are worked at
        std::vector<std::thread> m_threads; // the last ones: they use all of the above
        std::thread m_watcher;
    };
}
