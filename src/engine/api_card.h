// The handle of what works on finished pictures without a model (srup_card), for the files that take one.
#pragma once

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>

#include "api_internal.h"
#include "between_blur.h"
#include "blend_card.h"
#include "color_match.h"
#include "finish_card.h"
#include "device.h"
#include "picture_resize.h"
#include "soft_mix.h"

struct srup_lighter {
    srup::Lighter by;
};

struct srup_card {
    std::unique_ptr<srup::SoftCard> card;  // none: the processor, which needs no locks
    std::mutex seeing;                     // blur and compare; the growth gate is waited for with it held
    std::mutex laying;                     // apply, which must not wait for those
    std::mutex matching;                   // the color match
    std::mutex lightening;                 // the lightness, which must not wait for that
    std::mutex between;                    // the blur between two passes
    std::mutex resizing;                   // srup_resize8
    std::mutex finishing;                  // srup_finish_apply
    std::unique_ptr<srup::FinishCard> finish; // from its first call on
    bool no_finish = false;                // the card had no room for it: not asked again, for that waits for the upscaler
    std::unique_ptr<srup::MatchCard> match; // from the first match on; with both of these held it changes
    std::mutex joining;                     // one piece of a blend
    std::unique_ptr<srup::JoinCard> join;   // none: the card had no room for it
    std::atomic<bool> lost{false};         // the device: every later call says so at once
    std::mutex door;                       // the calls that have begun: srup_card_destroy waits for those that wait for a lock above, too
    std::condition_variable empty;
    int inside = 0;
};

namespace srup {

// One call with a handle.
class Inside {
public:
    explicit Inside(srup_card& c) : c_(c) {
        std::lock_guard<std::mutex> lock(c_.door);
        ++c_.inside;
    }
    ~Inside() {
        std::lock_guard<std::mutex> lock(c_.door);  // held while it tells: afterwards the handle may be gone
        if (--c_.inside == 0) c_.empty.notify_all();
    }
    Inside(const Inside&) = delete;
    Inside& operator=(const Inside&) = delete;

private:
    srup_card& c_;
};

// Runs f with the lock and the device of the handle (its thread's current one from then on, as with the other small networks), or without.
template <typename F>
void on_device(srup_card& c, std::mutex& busy, F&& f) {
    const auto alive = [&] {
        if (c.lost) throw ApiError(SRUP_E_DEVICE_LOST, "the device was lost in an earlier call");
    };
    alive();
    std::lock_guard<std::mutex> lock(busy);
    alive();
    try {
        select_device(c.card->device());
        cudaGetLastError();  // what an earlier call of this thread left there is not a failure of this one
        f(*c.card);
    } catch (const CudaError& e) {
        if (is_sticky_cuda_error(e.code())) c.lost = true;
        throw;
    }
}

}  // namespace srup
