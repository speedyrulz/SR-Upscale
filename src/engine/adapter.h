// Adapter files: small additions to the 4B transformer, with the recipe they are run by. An adapter runs beside the
// weights, never merged into them, so a pass can use it and the next one not (Transformer::set_adapter,
// Transformer::predict). It has one of two forms:
//   Lora    low-rank additions to the linear layers: y = W x + b + strength * (alpha / rank) * B (A x);
//   Signal  additions to two tables the model reads its strength from, the blocks' modulation and their
//           cross-attention bias: table[timestep] + strength * signal, the same whatever the timestep.
// A LoRA that paints the whole photo ("paint-photo") is what the application calls a style. LoRAs of every other recipe belong
// to the earlier colour methods and are refused by a build without those (old_color.h).
#pragma once

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "safetensors.h"
#include "stroke_colors.h"

namespace srup {

// What an adapter is for, told by the name of its recipe:
//   Colorize  "colorize-two-pass" (adapter_colorize.h): a first pass over the whole picture chooses the colours, tiles
//             at the full size fit them to the borders of things, and the broad colour is taken from the first pass again.
//   Tone      "tone-fields" (adapter_fields.h): one pass over the whole photo paints back what burnt-out and blocked
//             parts lost; what it changed is laid on the picture as smooth fields.
//   Restore   "restore-guided" (adapter_fields.h): one pass gives a faded photo its colours back; a tone curve and
//             functions of the photo's own colours carry them over to the picture.
//   Guided    "colorize-guided": as Colorize, but the first pass sees the photo in its own colours, however faded or tinted,
//             and is guided by them (adapter_pass.h). From there on the photo is black-and-white: so it is upscaled, and the
//             tiles go over that. If wanted, its tones take the contrast the first pass proposes, by one curve.
//   Paint     "paint-photo": one pass over the whole photo, in its own colours or without them, paints its colours; they are
//             laid on the photo before its upscale, whose tiles fit them to the borders of things. No pass after that. From
//             version 2 of the recipe on it may take the photo's lightness from the pass as well ("take"): a blurred print
//             drawn anew, a black-and-white photo with its tones put right. With "strokes" it was taught with lines of color on
//             black-and-white photos as well, and gives each thing the color of the line on it (adapter_paint_strokes).
//   Strokes   "paint-strokes": colors a gray photo too, and gives each thing the color of the stroke on it (stroke_colors.h). For the
//             colors a user asks for by hand, whatever colors the rest of the photo.
//   Upscale   "upscale-painted": runs in the tiles of the upscale of a photo painted that way. The broad colour is then taken
//             from the paint again (color_hold.h).
enum class AdapterKind { Colorize = 0, Tone = 1, Restore = 2, Guided = 3, Paint = 4, Upscale = 5, Strokes = 6 };

enum class AdapterForm { Lora = 0, Signal = 1 };

// The numbers of "tone-fields".
struct ToneNumbers {
    double from = 1.5, to = 5.0;               // L*: changes below `from` are left out, above `to` taken whole
    int radius = 10;                           // of the filter that keeps the clear edges of a change, pixels of the pass
    int lay_radius = 3;                        // of the one that ties the change to the photo's own edges
    double color_from = 4.0, color_to = 12.0;  // L* of change between which a healed place takes the new colour
};

// The numbers of "restore-guided".
struct RestoreNumbers {
    int steps = 33;              // of the tone curve
    int radius = 40;             // the neighbourhood, pixels of the pass
    double eps = 6.0;            // differences of the photo smaller than this (L*a*b*) are not colour of its own
    int remainder = 6;           // radius of the broad part that such a function cannot say; 0: without
    double saturation = 1.0;
};

struct AdapterRecipe {
    std::string name;
    AdapterKind kind = AdapterKind::Colorize;
    int version = 0;
    float strength = 1.0f;
    float first_t = 0.0f;       // timestep of the first pass (of Tone, Restore and Paint: the only one; Upscale has none)
    int first_long_side = 0;    // pixels
    // Colorize and Guided only:
    float tile_t = 0.0f;        // timestep of the tiles
    int tile_side = 0, tile_overlap = 0;
    int min_long_side = 0;      // smaller pictures are enlarged to this for the tiles
    // Upscale too: what is broader than sigma (pixels) comes from the first pass
    double keep_sigma = 0.0, keep_gain = 0.0;
    int curve_steps = 0;        // Guided and Paint: of the tone curve
    // Paint, from version 2 on: the photo is drawn anew as well, in tiles of the photo enlarged, with the same adapter (api_draw.cpp).
    bool draws = false;
    double tone_share = 0.0;    // how far its lightness goes towards the pass's before that (paint_tones)
    double tone_sigma = 0.0;    // what is broader than this (pixels of the pass) of the pass's lightness is taken beside the curve
    int draw_scale = 0, draw_least = 0, draw_most = 0;  // the enlargement, and the long side it stays between
    bool neutral = false;       // the result is black-and-white
    bool grey_only = false;     // Paint: taught with black-and-white photos only, so its pass never sees a photo's colours
    bool sees_own = false;      // Paint: taught with toned prints as they are, so its pass sees them with their tone
    std::vector<int> scales;    // Upscale: the scales it was made for
    ToneNumbers tone;
    RestoreNumbers restore;
    StrokeRule strokes;
    double strokes_shown = 0.0;  // Paint: "strokes.shown", the share of a line's color that it was taught with; 0: it never saw a line

    bool two_passes() const { return kind == AdapterKind::Colorize || kind == AdapterKind::Guided; }
    bool whole_photo() const { return kind != AdapterKind::Upscale; }  // it has a pass over the whole photo
    bool in_tiles() const { return kind == AdapterKind::Upscale || draws; }  // the tiles of a job can run with it
};

struct AdapterInfo {
    std::string id, name, description, base_model, license;
    AdapterForm form = AdapterForm::Lora;
    std::map<std::string, double> alphas;  // Lora: layer name -> alpha
    AdapterRecipe recipe;
    bool flash = false;                    // made for the 2B model (Flash), not for the 4B
    bool light = false;                    // Signal: it brings the numbers for the lightness (kSignalLightModulation)
};

// The file is an adapter of a format, base model or recipe this version does not know or run (a file that is not an adapter,
// or a damaged one, gives a plain std::runtime_error).
class AdapterUnsupported : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// The two tensors of a signal, a row for each block.
inline constexpr const char* kSignalModulation = "visual_modulation_table";
inline constexpr const char* kSignalBias = "xattn_bias_table";
// A signal that draws photos anew may bring two more: other numbers, for drawing the lightness of a blurred print from a grey
// copy of it (api_draw.cpp). Everything else runs with the first two.
inline constexpr const char* kSignalLightModulation = "light.visual_modulation_table";
inline constexpr const char* kSignalLightBias = "light.xattn_bias_table";

// Reads and checks the header: the form, the format, the base model, the recipe with every number in it, and that the
// tensors are exactly the two halves of each layer in `alphas`, or a signal's two (or four). Shapes are checked against the
// transformer when the adapter is put beside it.
AdapterInfo read_adapter_info(const SafeTensors& st);

}  // namespace srup
