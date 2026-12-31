// What the last pass of a picture made of a tile (finer.h), brought to what is kept of it: made smaller by 2, matched to the picture (match_tile.h), made
// smaller again where the result is, and packed (FinerPicture::stored). On the card, right after the model, or on the processor when that has no room:
// the same steps in the same order (finer_math.h).
#pragma once

#include <cstddef>
#include <cstdint>

#include "device.h"
#include "finer.h"

namespace srup {

// made: planar -1..1 in FP16 or BF16, twice the tile's size.
void finish_tile(const FinerTile& t, const uint16_t* made, bool f16, uint16_t* kept);

class FinisherOnCard {
public:
    FinisherOnCard() = default;
    ~FinisherOnCard();
    FinisherOnCard(const FinisherOnCard&) = delete;
    FinisherOnCard& operator=(const FinisherOnCard&) = delete;
    // Queued on `s`; `kept` may be `made`. It works in `arena`. k: 0 or 1, by turns: the tile before the last must be through. DeviceOutOfMemory: nothing was done.
    void finish(const FinerTile& t, const uint16_t* made, bool f16, uint16_t* kept, int k, SharedArena& arena, cudaStream_t s);
    void free();
    static size_t table_bytes();  // what it holds on the card between the tiles

private:
    DeviceBuffer tables_;
    void* up_[2] = {nullptr, nullptr};  // pinned: a copy from other memory waits for all that its stream has to do
    size_t up_bytes_[2] = {0, 0};
};

}  // namespace srup
