// The colour adapters in the application: the files of res\adapters\ (small additions to the 4B upscaler itself, each
// with a look of its own), listed from their headers. The upscaler runs one, so the work goes through Engine::Colorize
// and in turn with the upscales; an upscale never uses it. Its result is a chroma like a colorizer's (Colorize.h), at
// the result's own size, in the same Color model list and with the same mode, weight, Keep tone and record.
//
// An adapter colours the finished upscale, not the source, so its colours follow the result's own borders: they are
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
        };

        // Lists every *.safetensors of `folder` (with a trailing backslash) that is an adapter this engine can run, in
        // name order, from the file header only. Called again (one downloaded), it adds the new files and keeps the
        // entries there. UI thread only.
        size_t Scan(EngineApi const& api, std::wstring const& folder);

        std::vector<Entry> const& Entries() const { return m_entries; }
        // The adapter with exactly this id, or nullptr. Not kept beyond the next Scan.
        Entry const* Find(std::string const& id) const;
        // The latest version of the adapters for tones, or nullptr. Earlier ones stay in the folder, unused.
        Entry const* LatestTone() const;

        // The file's SHA-256 for the parameter record, read once (about 300 MB: not on the UI thread). Any thread.
        std::string Sha256(std::wstring const& path);

    private:
        std::vector<Entry> m_entries;
        std::mutex m_lock;
        std::map<std::wstring, std::string> m_sha256;
    };
}
