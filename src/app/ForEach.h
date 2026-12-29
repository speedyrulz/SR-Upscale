// Work on several threads, one piece after another. Plain C++.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace srup_app
{
    // Whether to stop, asked from any of the threads. Once true, it stays so: whoever gave it asks it again at the end, to know whether what
    // has come out is whole. Empty: never.
    using StopAsked = std::function<bool()>;
    inline bool Stopped(StopAsked const& stop) { return stop && stop(); }

    // Calls fn(i, scratch) for i in [0, n) on several threads, each with a scratch of its own, in any order. The first exception goes to
    // the caller, when all threads have ended.
    template <typename Scratch, typename F>
    void ForEach(size_t n, F const& fn, StopAsked const& stop = {})
    {
        size_t const count = std::min<size_t>(n, std::clamp(std::thread::hardware_concurrency(), 1u, 16u));
        std::atomic<size_t> next{0};
        std::exception_ptr first;
        std::mutex m;
        auto const run = [&] {
            try
            {
                Scratch scratch;
                for (size_t i; (i = next.fetch_add(1)) < n && !Stopped(stop);) fn(i, scratch);
            }
            catch (...)
            {
                std::lock_guard lock(m);
                if (!first) first = std::current_exception();
                next.store(n);
            }
        };
        std::vector<std::thread> threads;
        try
        {
            for (size_t k = 1; k < count; ++k) threads.emplace_back(run);
        }
        catch (...) // fewer threads do as well
        {
        }
        run();
        for (auto& t : threads) t.join();
        if (first) std::rethrow_exception(first);
    }
}
