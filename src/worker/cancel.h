// A cancel request between threads.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <utility>

namespace srup {

class Cancel {
public:
    void request() {  // any thread, any time
        std::lock_guard lk(m_);
        if (requested_.exchange(true)) return;
        cv_.notify_all();
        if (hook_) hook_();
    }
    bool requested() const { return requested_.load(); }
    // Sleeps for up to `time`; true as soon as a cancel is requested.
    bool wait(std::chrono::milliseconds time) {
        std::unique_lock lk(m_);
        return cv_.wait_for(lk, time, [&] { return requested_.load(); });
    }
    // Called once at the request (at once if it was made before), until it is replaced with null; it never runs after
    // that.
    void set_hook(std::function<void()> hook) {
        std::lock_guard lk(m_);
        hook_ = std::move(hook);
        if (hook_ && requested_) hook_();
    }

private:
    std::mutex m_;
    std::condition_variable cv_;
    std::atomic<bool> requested_{false};
    std::function<void()> hook_;
};

}  // namespace srup
