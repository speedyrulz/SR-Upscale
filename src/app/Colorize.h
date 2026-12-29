// Colorize in the application: the colorizers found in res\colorize\ (black-and-white photographs given colours),
// listed from their files' metadata, loaded on the graphics card at their first use, and the weight a Restore colors
// mode gives them. Plain C++ with no WinRT dependency; the engine's functions come in through EngineApi.
//
// A colorizer looks at the whole picture the engine upscales (after the pre-resize), squashed to 512 x 512, and
// predicts its chroma once (2 x 512 x 512 floats, about 10 ms on the card; a colorizer trained for the hinted local pass
// colours 3 x 3 tiles again, about 90 ms, and its chroma comes at the picture's own size). The upscaler works on the picture
// as it is; ApplyOperations (ImageOps.h) puts the chroma on the result in the place of Restore colors, after Fidelity
// and before Sharpen, so a change of mode or of Keep tone is reapplied at once with no GPU work, and a change
// of colorizer needs one new prediction and no new upscale. A colorizer and a colour restoration model share the
// Color model list: one or the other.
#pragma once

#include <srup.h>

#include <functional>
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
    // Auto: the share of the colours given by the picture's black-and-white measure (Grey.h, MeasureBlackAndWhite).
    // At or below kColorizeAll (the measure's own black-and-white bound) all of it; from kColorizeNone none; linear in
    // between. On 400 black-and-white and 400 colour pictures of the PastVu set (2026-12-20): 99% of the black-and-
    // white ones measure 1.8 or less, the lowest colour ones 2.4 (faded slides, plainly colour), 95% above 3.4.
    inline constexpr double kColorizeAll = 2.0;
    inline constexpr double kColorizeNone = 2.6;

    // Never: 0; Always: 1; Auto: by `residue` as above (a negative residue, not measured: 0).
    double ColorizeWeight(ColorRestoreMode mode, double residue);

    // One metadata string of a safetensors file, read from its header only; empty when it has none, or is no such file.
    std::string SafetensorsMetadata(std::wstring const& path, std::string_view key);
    // The file is as long as its header says: a copy that was broken off is not.
    bool SafetensorsComplete(std::wstring const& path);

    // The chroma a colorizer predicted for one picture (ImageOps.h).
    using ChromaMap = std::shared_ptr<ChromaPlanes const>;
    using ChromaMaps = std::map<std::string, ChromaMap>; // by colorizer id

    // The record's "colorize" object, as the command line writes it: {"model": ..., "strength": ..., "tone": ...}, the
    // strength being the share of the predicted colours in the result (the weight, less Keep tone), the tone the tone
    // matching of the network's input (srup_colorize_options.tone; the app predicts with the engine's default), "local"
    // whether the hinted local pass ran (the app leaves it to the model and the engine), with "local_batch" when it ran
    // or "local_skipped": "memory" when it did not fit: the command line's keys (srup_colorize_get_last).
    // For an adapter's chroma (Adapters.h): {"model": ..., "strength": ..., "recipe": ..., "recipe_version": ...,
    // "tiles": ..., "sha256": ...}, a guided one's with "contrast": 0..1. `afterTone`: with "after_tone": true, chosen
    // on the picture with its tones recovered.
    std::string ColorizeRecordJson(std::string const& modelId, double strength, ChromaPlanes const& chroma, bool afterTone = false,
                                   double tone = SRUP_COLORIZE_TONE, double const* contrast = nullptr);

    class Colorizers
    {
    public:
        struct Entry
        {
            std::wstring path;
            std::string id;          // "ddcolor-artistic"
            std::string name;        // "Artistic" (UTF-8)
            std::string description; // may be empty
        };

        // Whether the file is a colorizer this version can run, from its header only, and what it says of itself. `newer`: it
        // is a colorizer, but needs a newer version.
        static bool Identify(std::wstring const& path, Entry& e, bool* newer = nullptr);

        Colorizers() = default;
        Colorizers(Colorizers const&) = delete;
        Colorizers& operator=(Colorizers const&) = delete;
        ~Colorizers(); // frees the loaded model: before the device is released

        // Lists every *.safetensors of `folder` (with a trailing backslash) whose metadata says it is a colorizer, in
        // name order, from the file header only (nothing is loaded). Returns how many. Called again (a colorizer
        // downloaded), it adds the new files and keeps the entries there; UI thread only, safe beside a prediction.
        size_t Scan(EngineApi const& api, std::wstring const& folder);

        std::vector<Entry> const& Entries() const { return m_entries; }
        // The colorizer with exactly this id, or nullptr.
        Entry const* Find(std::string const& id) const;

        // The chroma of `image` by the colorizer `id` on the CUDA device `device`. Loads that colorizer first when
        // another or none is loaded (about 0.8 s; 0.45 GiB of weights and 0.3 GiB of working memory at the first
        // prediction), and keeps it. One prediction at a time; other threads wait. Null on failure (`status` says why).
        ChromaMap Predict(std::string const& id, int32_t device, srup_image const* image, srup_status* status = nullptr);
        // Frees the loaded colorizer's memory on the card (before the upscaler loads, or when no colorizer is in use).
        // Waits for a prediction under way.
        void Release();
        // Frees it and runs `fn` (the release of the devices) with no prediction able to load it again meanwhile.
        void ReleaseAround(std::function<void()> const& fn);
        bool Loaded();

    private:
        EngineApi const* m_api = nullptr;
        std::vector<Entry> m_entries;
        std::mutex m_lock;
        srup_colorize_model* m_model = nullptr;
        std::string m_loadedId;
        int32_t m_device = -1;
    };
}
