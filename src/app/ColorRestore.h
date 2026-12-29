// Colour restoration of faded prints in the application: the colour models found in res\color\, the estimate made
// once per picture, the weight a mode gives it, and its part of the parameter record. Plain C++ with no WinRT
// dependency, so it can be tested on its own; the engine's functions come in through EngineApi.
//
// The model looks at the whole picture the engine upscales (after the pre-resize) and returns one colour transform;
// ApplyOperations (ImageOps.h) applies it after Fidelity and before Sharpen, so a change of mode, model weight or
// keep tint is reapplied at once with no GPU work.
#pragma once

#include <srup.h>

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "EngineApi.h"
#include "ImageOps.h"
#include "Settings.h"

namespace srup_app
{
    // Below this residual chroma a picture is monochrome (black and white, or a toned print): nothing to restore, so
    // it is never corrected, in Auto or in Always. The engine's own Auto uses the same bound (kAutoMonochrome).
    inline constexpr float kColorMonochromeResidual = 1.0f;

    // What a colour model said about one picture.
    struct ColorEstimate
    {
        bool valid = false;
        std::string modelId;            // the model that made it
        srup_color_transform transform{}; // the engine's, filled by srup_color_predict
    };

    // The estimates of one picture, by model id.
    using ColorEstimates = std::map<std::string, ColorEstimate>;
    // The estimate by the model `id`, or nullptr.
    ColorEstimate const* FindEstimate(ColorEstimates const& estimates, std::string const& id);

    bool IsMonochrome(srup_color_transform const& t);

    // The share of the correction applied: 0 for Never, without an estimate, or for a monochrome picture; the
    // estimate's auto_weight for Auto; 1 for Always.
    double ColorWeight(ColorRestoreMode mode, ColorEstimate const& estimate);

    // Whether a guided colorizer (Adapters.h) colours a picture, 1 or 0: it puts all its colours anew, so there is no share. In
    // Auto those that are black-and-white (`residue`: MeasureBlackAndWhite, Grey.h) or faded, as a colour model's `estimate`
    // (may be null) has it.
    double GuidedWeight(ColorRestoreMode mode, double residue, ColorEstimate const* estimate);
    // The same for a signal or a style, which paints a picture or does not. One that was taught with black-and-white photos only
    // (`greyOnly`) is for those and for toned prints in Auto, never for faded ones.
    double PaintWeight(ColorRestoreMode mode, double residue, ColorEstimate const* estimate, bool greyOnly);

    // "never", "auto", "always" (the settings file and the record use the same words).
    char const* ColorRestoreKey(ColorRestoreMode mode);
    bool ColorRestoreFromKey(std::string_view key, ColorRestoreMode& out);

    // The record's "color_restore" object in the application's options: {"mode": "never"} when off, otherwise
    // {"mode": ..., "model": ..., "weight": <the weight applied>, "keep_tint": ...}.
    // With a restoration adapter (Adapters.h), `adapter` its fields: also {"recipe": ..., "recipe_version": ..., "sha256": ...}, and
    // `afterTone`: with "after_tone": true, made of the picture with its tones recovered.
    std::string ColorRecordJson(ColorRestoreMode mode, std::string const& modelId, double weight, double keepTint,
                                AdapterFields const* adapter = nullptr, bool afterTone = false);
    // The record's "tone" object: {"model": ..., "highlights": ..., "shadows": ..., "recipe": ..., "recipe_version": ..., "sha256": ...}.
    // "before_upscale": true, for earlier builds laid the tones on the finished upscale.
    std::string ToneRecordJson(AdapterFields const& adapter, double highlights, double shadows);
    // The colours a photo was painted in before its upscale ("colorize", as the command line writes it). `contrast`: nullptr when
    // none goes with them, for a photo painted from its black-and-white copy. `strength`: 0..1 (Recolor strength; 0 for one made black-and-white). `input`: Colors, if
    // it was not Auto. `filmGrain`: 0 when none was kept.
    std::string PaintRecordJson(AdapterFields const& adapter, double strength, double const* contrast, bool afterTone, ColorInput input, double filmGrain = 0);

    // The colour models of a folder, loaded on the CPU (device -1): no CUDA context, no GPU memory, nothing to release
    // before a device is. Loaded once; the list does not change while the application runs.
    class ColorModels
    {
    public:
        struct Entry
        {
            std::wstring path;
            std::string id;    // "faded-prints-1"
            std::string name;  // "Faded prints" (UTF-8)
            srup_color_model* model = nullptr;
            std::unique_ptr<std::mutex> lock; // the engine allows one prediction at a time per model
        };

        ColorModels() = default;
        ColorModels(ColorModels const&) = delete;
        ColorModels& operator=(ColorModels const&) = delete;
        ~ColorModels();

        // Loads every *.safetensors of `folder` (with a trailing backslash) that is a colour model, in name order; with
        // `detectorOnly` just the one below. Files of another kind are skipped. Returns how many loaded.
        size_t Load(EngineApi const& api, std::wstring const& folder, bool detectorOnly = false);

        std::vector<Entry> const& Entries() const { return m_entries; }
        // The model that tells Auto whether a photo is faded, whatever restores it ("faded-prints-1"); nullptr when it is not here.
        Entry const* Detector() const;
        // The model with this id; an empty id or one not found gives the first model; nullptr when there is none.
        Entry const* Find(std::string const& id) const;

        // The estimate of `image` by the model `id` (as Find picks it). False when there is no model or it failed.
        bool Predict(std::string const& id, srup_image const* image, ColorEstimate& out) const;
        // Adds to `estimates` those of `image` by every model not in it yet, at most `threads` models at a time, so
        // that a change of model needs no new estimate. A model that fails is left out.
        void PredictAll(srup_image const* image, int32_t threads, ColorEstimates& estimates) const;

    private:
        EngineApi const* m_api = nullptr;
        std::vector<Entry> m_entries;
    };
}
