// The card's side of the joining of tiles (srup_job_blend with a card): memory of its own, taken when it is made and never later, so a blend waits for no
// gate; a stream of its own. One piece of the result at a time, for one thread at a time.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "blend_kernels.h"
#include "parallel.h"

namespace srup {

constexpr int kJoinPiece = 768, kJoinRoom = 51;                               // the side of a piece, and what its steps read around it: 31 + 20
constexpr size_t kJoinPixels = static_cast<size_t>(kJoinPiece + 2 * kJoinRoom) * (kJoinPiece + 2 * kJoinRoom);
constexpr size_t kJoinPlanes = 15;                                            // floats for each pixel
constexpr size_t kJoinSent = kJoinPixels * 12 + (4u << 20);                   // bytes: a tile's part, or the photo's, and what goes with it

class JoinCard {
public:
    explicit JoinCard(int device);  // the thread's current device
    ~JoinCard();
    void begin();  // before each piece: what an earlier one left running, after a failure, is over
    float* planes() const;
    uint8_t* flags() const;  // two for each pixel
    // Room for `bytes` that go to the card: filled here, then sent() gives their place there. What was sent before may be overwritten by then: all steps
    // that read it have been started.
    uint8_t* room(size_t bytes);
    const uint8_t* sent(size_t bytes);
    template <typename Step>
    void each(const Step& step, int w, int h) { join::run(step, w, h, stream_); }
    void zero(void* p, size_t bytes);
    uint8_t* packed() const;                // on the card
    const uint8_t* fetched(size_t bytes);   // the first bytes of packed(), here
    const uint8_t* fetched_flags(size_t bytes);

private:
    struct Impl;
    int device_;
    cudaStream_t stream_ = nullptr;
    std::unique_ptr<Impl> impl_;
};

// The same steps on the processor, for the tests.
class JoinProcessor {
public:
    JoinProcessor() : planes_(kJoinPlanes * kJoinPixels), flags_(2 * kJoinPixels), sent_(kJoinSent), packed_(static_cast<size_t>(kJoinPiece) * kJoinPiece * 12) {}
    void begin() {}
    float* planes() { return planes_.data(); }
    uint8_t* flags() { return flags_.data(); }
    uint8_t* room(size_t) { return sent_.data(); }
    const uint8_t* sent(size_t) { return sent_.data(); }
    template <typename Step>
    void each(const Step& step, int w, int h) {
        parallel_strided(h, 4, [&](int y) {
            for (int x = 0; x < w; ++x) step(x, y);
        });
    }
    void zero(void* p, size_t bytes) { std::memset(p, 0, bytes); }
    uint8_t* packed() { return packed_.data(); }
    const uint8_t* fetched(size_t) { return packed_.data(); }
    const uint8_t* fetched_flags(size_t) { return flags_.data(); }

private:
    std::vector<float> planes_;
    std::vector<uint8_t> flags_, sent_, packed_;
};

}  // namespace srup
