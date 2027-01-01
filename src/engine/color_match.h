// A painted color closer to the picked one (srup.h, "color match"), on a card (MatchCard) and on the processor; the arithmetic of both is
// match_math.h's.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "match_math.h"

namespace srup {

struct MatchPiece {
    int layer = 0;
    const uint8_t* thing = nullptr;   // what it is on, 0 or 1
    const uint8_t* stroke = nullptr;  // what it covers itself
    float a = 0.0f, b = 0.0f, light = -1.0f;  // the picked color, L* 0..100; below 0: nothing is corrected
    float raise = 1.0f;  // the model was asked for a*, b* so many times as strong
    float answer = 0.0f, moved = 0.0f, lighter = 0.0f;  // out: how strongly the model answered, how far it was moved, 0
};
struct MatchLayer {
    const float* mask = nullptr;  // 0..1
    bool gray = false;
    float grow = -1.0f, feather = -1.0f;  // how much further it reaches, and over how much it fades, in pixels at a long side of 1024; below 0: by itself
};
// How much lighter or darker the pieces are to be, for a photo of any size.
struct Lighter {
    int w = 0, h = 0;  // of the planes
    std::vector<match::LightPiece> pieces;
    std::vector<float> cells;
};
struct MatchMade {
    std::vector<float> planes, covered, gray;  // a* and b*; where any layer is; where a gray one has the last word
    Lighter lighter;
};
struct MatchPlanes {
    const float *rgb, *before, *after;  // the photo, interleaved, 0..1; a* and b* without and with the strokes
    int w, h;                           // the longer one at most kMostMatchSide
};
constexpr int kMostMatchSide = 4096;

MatchMade color_match(const MatchPlanes& in, const std::vector<MatchLayer>& layers, std::vector<MatchPiece>& pieces);

// A part of a picture, sRGB 0..1, in place: w x h at left, top of full_w x full_h. Rows [first, h).
struct LightPart {
    float* rgb;
    size_t stride;  // floats
    int w, h, left, top, full_w, full_h;
};
void lighten(const Lighter& by, const LightPart& part, int first = 0);
match::Lighten lighten_step(const Lighter& by, const LightPart& part);  // of one pixel of the part; it points into `by`

// The same on a card: for one thread at a time.
class MatchCard {
public:
    explicit MatchCard(int device);  // the thread's current device
    ~MatchCard();
    MatchMade match(const MatchPlanes& in, const std::vector<MatchLayer>& layers, std::vector<MatchPiece>& pieces);
    // Two threads may be in these two at the same time, one in each.
    // done: the rows that are finished, all of them unless it throws. Those before it have changed, the others not. It takes no memory on the card but what the
    // last match left there for it, and never waits for an upscaler; false: that is not enough, and nothing is done.
    bool lighten(const Lighter& by, const LightPart& part, int& done);

private:
    struct Impl;
    int device_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace srup
