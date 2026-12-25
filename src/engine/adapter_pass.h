// The one step of a tone or restoration adapter (recipes "tone-fields" and "restore-guided", adapter.h), and the first of
// "colorize-guided": the whole photo seen small, in its own colours. What follows from it is arithmetic on the CPU
// (adapter_fields.h); with "colorize-guided", the tiles too (adapter_colorize.h).
#pragma once

#include "adapter.h"

namespace srup {

class SafeTensorsWriter;
class Transformer;
class Vae;

// rgb: interleaved float RGB, 0..1. grey: the model is shown the photo without its colours (tone, for black-and-white and
// toned ones). seen, made: what it was shown and what it painted, interleaved, 0..1, of adapter_first_size. The
// transformer holds the adapter. Runs on the calling thread's device. dump (tests): the step's pictures and latents.
void adapter_pass(Transformer& tr, Vae& vae, const AdapterRecipe& recipe, const float* rgb, int width, int height, bool grey,
                  float* seen, float* made, SafeTensorsWriter* dump = nullptr);

// For tests: when set, srup_engine_adapter_pass on this thread writes the step's pictures and latents here.
inline thread_local SafeTensorsWriter* adapter_pass_dump = nullptr;

}  // namespace srup
