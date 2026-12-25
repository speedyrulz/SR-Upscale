// Colouring a black-and-white picture with an adapter by the recipe "colorize-two-pass" (adapter.h): the 4B model runs
// once over the whole picture at a reduced size and chooses the colours, then over tiles at the full size, each with
// those colours laid on it, and fits them to the borders of things. The first pass alone bleeds over borders at full
// size, so it is never the result. Only the CIELAB a*b* of the model's output is used; the lightness stays the picture's.
// "colorize-guided" is the same from the tiles on: its first pass is adapter_pass, on the photo in colour.
//
// A plain version: one stage at a time on one device, the picture's arithmetic on the CPU.
#pragma once

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "adapter.h"

namespace srup {

class Transformer;
class Vae;
struct RestoreCurve;

// How a picture is cut: the sizes in pixels, each a multiple of 16 (what the model is given).
struct AdapterPlan {
    int first_w = 0, first_h = 0;  // the whole picture's pass
    int tile_w = 0, tile_h = 0;
    int tiles = 0;
};
AdapterPlan adapter_plan(const AdapterRecipe& recipe, int width, int height, bool fixed_tiles);
// The size of the first pass's a*b*.
void adapter_first_size(const AdapterRecipe& recipe, int width, int height, int& w, int& h);

// The colours of a part of the picture as they are so far.
struct AdapterColors {
    int full_w = 0, full_h = 0;  // the size the picture is coloured at, always the same: its own, or larger for a small one
    int x = 0, y = 0, w = 0, h = 0;
    const float *a = nullptr, *b = nullptr;  // rows of w
};

// What a run has made so far: one that was cancelled goes on from there when the next gets the same object, for the same
// picture. Empty before the first run, and after one that came to its end. About 12 bytes for every pixel.
struct AdapterColorProgress {
    struct State;
    std::unique_ptr<State> state;
    AdapterColorProgress();
    ~AdapterColorProgress();
};

struct AdapterColorizeOptions {
    // the upscaler's fitted tiles (896 to 1152 pixels), or exactly the recipe's tile side, as the adapter was tested
    bool fixed_tiles = false;
    bool first_only = false;  // stop after the first pass: `ab` takes its a*b*, adapter_first_size each
    // "colorize-guided" only, and there needed: the first pass's a*, then b* (guided_fields), first_w x first_h each. It counts
    // as a step that is done.
    const float* first_ab = nullptr;
    int first_w = 0, first_h = 0;
    const RestoreCurve* curve = nullptr;  // the same recipe, for tests: the tiles see the picture on this curve, as the training's reference
    int focus_x = -1, focus_y = -1;  // the tiles nearest this point of the picture first; -1: from the top left
    // The first pass and every tile; going on from `progress`, the first call says how many of them are there already.
    std::function<void(int done, int total)> on_step;
    AdapterColorProgress* progress = nullptr;  // may be null
    std::string adapter;                       // its id: `progress` of another one is not used
    // For a preview, before each on_step: the first pass over the whole picture, a band of rows at a time, then every
    // tile laid softly into it, with what it changes around it; going on from `progress`, first the whole with its tiles.
    // After the last tile this is the result, but for rounding.
    std::function<void(const AdapterColors&)> on_colors;
    // For tests: receives "pass1", "tile_corner", "tile_inner" (the model's input and output as RGB and latent, and the
    // a*b* taken from it) and "whole" (the enlarged first pass, the blended tiles, the result, the tile origins).
    std::map<std::string, SafeTensorsWriter>* dump = nullptr;
};

struct AdapterColorizeStats {
    int tiles = 0, tile_w = 0, tile_h = 0;
    double first_s = 0, tiles_s = 0, model_s = 0, total_s = 0;
    // how far neighbouring tiles' a*b* differ where they overlap (averages of 16 x 16 pixels): mean, worst tenth
    double gap_mean = 0, gap_p90 = 0;
};

// rgb: interleaved float RGB, 0..1; its mean is coloured. ab: planar a* then b*, width x height each, for colorize_apply. The transformer
// holds the adapter (Transformer::set_adapter). Runs on the calling thread's device; polls current_cancel() between tiles.
// The order of the tiles does not change the result, not even by rounding.
void adapter_colorize(Transformer& tr, Vae& vae, const AdapterRecipe& recipe, const float* rgb, int width, int height,
                      const AdapterColorizeOptions& o, float* ab, AdapterColorizeStats* stats = nullptr);

}  // namespace srup
