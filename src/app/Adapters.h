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
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "EngineApi.h"
#include "TouchPanel.h" // LookPalette

namespace srup_app
{
    // Whether adapter `a` is a later version than `b`, by the number that ends an id ("tone-10" is later than "tone-9").
    // Only for adapters of one kind and purpose; the same number: by the rest of the id, so that there is always one latest.
    bool LaterVersion(std::string_view a, std::string_view b);

    // One that paints a photo and then draws it anew, in tiles, before the upscale (srup_engine_draw_photo): a blurred print, a clean
    // black-and-white photo. It does so with any photo, whether its colours need it or not; their strength is not to be changed after that.
    inline bool RedrawsPhoto(srup_adapter_info const& info) { return info.kind == SRUP_ADAPTER_PAINT && info.numbers[1] > 0; }
    inline bool MakesBlackAndWhite(srup_adapter_info const& info) { return RedrawsPhoto(info) && info.numbers[3] > 0; }

    class Adapters
    {
    public:
        struct Entry
        {
            std::wstring path;
            srup_adapter_info info{}; // id, name, recipe, memory: as srup_adapter_identify gives them
            std::shared_ptr<LookPalette const> palette; // of one that paints: its colors for strokes; null: it brings none
            // The file told from the other model's, whose id is the same: "signal-tones-2#2b". What a pass gave is kept under it, and a job names its
            // signals so. (No id has a #.)
            std::string Key() const { return std::string(info.id) + (info.variant == SRUP_VARIANT_FLASH ? "#2b" : "#4b"); }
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

        // The model in use (srup_variant): only its files are taken for a run.
        void UseModel(int32_t variant) { m_variant = variant; }

        std::vector<Entry> const& Entries() const { return m_entries; }
        // The adapter with exactly this id, or nullptr; for its name and what it does. The model's in use before the other one's. With a Key: that file.
        // Not kept beyond the next Scan.
        Entry const* Find(std::string const& id) const;
        // The same for a run: only a file for the model in use.
        Entry const* ForRun(std::string const& id) const;
        bool Has(std::string_view id, int32_t variant) const; // the file for that model
        // The latest version of the adapters for tones, signals or LoRAs, for the model in use, or nullptr. Earlier ones stay in the folder, unused.
        Entry const* LatestTone(bool signal) const { return Latest(SRUP_ADAPTER_TONE, signal); }
        // The same of the signals for the tiles of a painted photo. A LoRA for them runs only when the settings file names it
        // (Settings::upscaleAdapter).
        Entry const* LatestUpscale() const { return Latest(SRUP_ADAPTER_UPSCALE, true); }
        // And of those that color what the touch-up's strokes and fills ask for (StrokeWishes.h).
        Entry const* LatestStrokes() const { return Latest(SRUP_ADAPTER_STROKES, true); }

        // The signal that finds what a gray stroke is on (GrayStrokes.h), for all looks one: its own file, or Modern colors 5, or `look` itself.
        Entry const* GrayHelper(Entry const& look) const;

        // The file's SHA-256 for the parameter record, read once (about 300 MB: not on the UI thread). Any thread.
        std::string Sha256(std::wstring const& path);

    private:
        Entry const* Latest(srup_adapter_kind kind, bool signal) const;
        std::vector<Entry> m_entries;
        int32_t m_variant = SRUP_VARIANT_4B;
        std::mutex m_lock;
        std::map<std::wstring, std::string> m_sha256;
    };

    // The id of an Entry::Key.
    inline std::string_view IdOf(std::string_view key) { return key.substr(0, key.find('#')); }

    // A signal that only finds what gray strokes are on (Adapters::GrayHelper): no look, and not in the list.
    bool FindsGray(std::string_view id);

    // An entry of the Color model list: a colour signal, or a style.
    struct ColorChoice
    {
        std::string id;
        std::string name; // the file's own, and the model: "Vintage colors 2 (4B)"; without it for a signal that is here for both
        std::string description;
        int32_t variant = 0; // the model it needs (srup_variant); 0: there is a file for each
        bool style = false;
        bool greyOnly = false;
        bool redraws = false;     // draws the photo anew (RedrawsPhoto): never the choice of a new installation
        bool RunsOn(int32_t model) const { return !variant || variant == model; }
    };
    // The signal that has taken the place of the shipped signal `id`; "" when none has. An update leaves the old file on the disk: it is not listed
    // when the new one is there (Scan), and never offered as a download.
    std::string_view ReplacedBy(std::string_view id);
    // What the list shows of the adapters here: the colour signals, one entry for each id, then the styles, one for each file. Both in the
    // order of NameBefore.
    std::vector<ColorChoice> ColorChoices(std::vector<Adapters::Entry> const& entries);
    // The choice of a new installation: the latest version of the first look that colours; "" with no entry.
    std::string FirstColorChoice(std::vector<ColorChoice> const& choices);
    // The signal or style `id`; when it is not here, the latest version of the same look that is ("signal-bw-1": "signal-bw-2"), else `id`.
    std::string InstalledVersion(std::vector<Adapters::Entry> const& entries, std::string const& id);
    // " (4B)", " (2B)".
    char const* ModelMark(int32_t variant);
    // Whether `a` comes before `b` in a list the user sees: alphabetically by the name shown there, never by id or file name (owner's rule).
    // Numbers count as numbers: 9 before 10. The ids decide only between two names that are the same.
    bool NameBefore(std::wstring const& nameA, std::string const& idA, std::wstring const& nameB, std::string const& idB);
}
