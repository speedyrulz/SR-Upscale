// The one step of a tone or restoration adapter (recipes "tone-fields" and "restore-guided", adapter.h) and of one that
// paints a photo before its upscale ("paint-photo"), and the first of "colorize-guided": the whole photo seen small, in its own colours. What follows from it is arithmetic on the CPU
// (adapter_fields.h); with "colorize-guided", the tiles too (adapter_colorize.h).
#pragma once

#include "adapter.h"
#include "adapter_fields.h"

namespace srup {

class SafeTensorsWriter;
class Transformer;
class Vae;

// The size of an adapter's pass over the whole photo, the first or the only one, for a picture of this size.
void adapter_first_size(const AdapterRecipe& recipe, int width, int height, int& w, int& h);

// What such an adapter is shown of a black-and-white or toned photo (grey); its colours, for the kinds that need them.
SeenAs adapter_sees(AdapterKind kind, bool grey);
inline bool adapter_takes_grey(AdapterKind kind) { return kind == AdapterKind::Tone || kind == AdapterKind::Paint; }
// The message when one that must not see a photo's colours (AdapterRecipe::grey_only) would.
inline std::string adapter_needs_grey(const std::string& id) {
    return "\"" + id + "\" was taught with black-and-white photos only: it is shown every photo without its colors (grey = 1)";
}

// rgb: interleaved float RGB, 0..1. grey: the model is shown the photo without its colours (tone and paint, for
// black-and-white and toned ones). seen, made: what it was shown and what it painted, interleaved, 0..1, of adapter_first_size. The
// transformer holds the adapter. Runs on the calling thread's device. dump (tests): the step's pictures and latents.
void adapter_pass(Transformer& tr, Vae& vae, const AdapterRecipe& recipe, const float* rgb, int width, int height, bool grey,
                  float* seen, float* made, SafeTensorsWriter* dump = nullptr);

// The step alone: `seen` of w x h as it is shown, `made`.
void adapter_step_on(Transformer& tr, Vae& vae, const AdapterRecipe& recipe, int w, int h, const float* seen, float* made,
                     SafeTensorsWriter* dump = nullptr);

// For tests: when set, srup_engine_adapter_pass on this thread writes the step's pictures and latents here.
inline thread_local SafeTensorsWriter* adapter_pass_dump = nullptr;

}  // namespace srup
