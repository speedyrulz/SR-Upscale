// The adapters in the application: small additions to the upscaler itself, listed from their files' headers.
//
// res\signals\ has the signals (SRUP_ADAPTER_SIGNAL, under 2 MB each): for colours, for tones, for the tiles. res\styles\ has the
// styles, LoRA adapters that paint a photo's colours as the colour signals do, where a signal is too weak for the look. Both
// work before the upscale: MainWindow.Paint.cpp.
//
// res\adapters\ has the LoRA adapters of the earlier methods, in a build with those only (OldColor.h). What follows is about
// them. The upscaler runs one, so the work goes through Engine::Colorize and in turn with the upscales; an upscale never uses
// it. Its result is a chroma like a colorizer's (Colorize.h), at the result's own size, in the same Color model list and with
// the same mode, weight, Keep tone and record.
//
// Such an adapter colours the finished upscale, not the source, so its colours follow the result's own borders: they are
// made once every tile is there, kept with the picture, and made again only for another adapter or another upscale.
//
// A guided colorizer (SRUP_ADAPTER_GUIDED) is for faded and tinted colour photos. It makes its colours in a first pass on the
// photo as it is, led by what is left of its own; what is upscaled then is the photo's black-and-white copy, so that no tint
// comes through, and the tiles put the colours on that. So the job is another one than without it (MainWindow::JobKey).
// Plain C++ with no WinRT dependency; the engine's functions come in through EngineApi.
#pragma once

#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "EngineApi.h"

namespace srup_app
{
    // Whether adapter `a` is a later version than `b`, by the number that ends an id ("tone-10" is later than "tone-9").
    // Only for adapters of one kind and purpose; the same number: by the rest of the id, so that there is always one latest.
    bool LaterVersion(std::string_view a, std::string_view b);

    class Adapters
    {
    public:
        struct Entry
        {
            std::wstring path;
            srup_adapter_info info{}; // id, name, recipe, memory: as srup_adapter_identify gives them
            bool Signal() const { return info.form == SRUP_ADAPTER_SIGNAL; }
            bool Paints() const { return info.kind == SRUP_ADAPTER_PAINT; }                 // an entry of the Color model list
            bool GreyOnly() const { return info.pass_input == SRUP_PASS_INPUT_GREY; }       // taught with black-and-white photos only
        };

        // Lists every *.safetensors of `folder` (with a trailing backslash) that is an adapter this engine can run and belongs
        // into that folder, in name order, from the file header only. Called again (one downloaded), it adds the new files and
        // keeps the entries there. Two files may have one id when they are for different models. UI thread only.
        enum class Folder { Signals, Styles, Earlier };
        size_t Scan(EngineApi const& api, std::wstring const& folder, Folder holds);
        void Add(Entry e); // one that is not there yet

        // The model in use (srup_variant): of two files for one thing, that model's is taken.
        void UseModel(int32_t variant) { m_variant = variant; }

        std::vector<Entry> const& Entries() const { return m_entries; }
        // The adapter with exactly this id, or nullptr. Not kept beyond the next Scan.
        Entry const* Find(std::string const& id) const;
        bool Has(std::string_view id, int32_t variant) const; // the file for that model
        // The latest version of the adapters for tones, signals or LoRAs, or nullptr. Earlier ones stay in the folder, unused.
        Entry const* LatestTone(bool signal) const { return Latest(SRUP_ADAPTER_TONE, signal); }
        // The same of the signals for the tiles of a painted photo. A LoRA for them runs only when the settings file names it
        // (Settings::upscaleAdapter).
        Entry const* LatestUpscale() const { return Latest(SRUP_ADAPTER_UPSCALE, true); }

        // The file's SHA-256 for the parameter record, read once (about 300 MB: not on the UI thread). Any thread.
        std::string Sha256(std::wstring const& path);

    private:
        Entry const* Latest(srup_adapter_kind kind, bool signal) const;
        std::vector<Entry> m_entries;
        int32_t m_variant = SRUP_VARIANT_4B;
        std::mutex m_lock;
        std::map<std::wstring, std::string> m_sha256;
    };

    // An entry of the Color model list: a colour signal, or a style.
    struct ColorChoice
    {
        std::string id;
        std::string name; // the file's own, and the model: "Vintage colors 2 (4B)"; without it for a signal that is here for both
        std::string description;
        int32_t variant = 0; // the model it needs (srup_variant); 0: there is a file for each
        bool style = false;
        bool greyOnly = false;
        bool RunsOn(int32_t model) const { return !variant || variant == model; }
    };
    // What the list shows of the adapters here: the colour signals, one entry for each id, then the styles, one for each file. Both by
    // name, the latest version of a look first.
    std::vector<ColorChoice> ColorChoices(std::vector<Adapters::Entry> const& entries);
    // " (4B)", " (2B)".
    char const* ModelMark(int32_t variant);
    // Whether look `a` (name and id) comes before `b` in such a list.
    bool LookBefore(std::string const& nameA, std::string const& idA, std::string const& nameB, std::string const& idB);
}
