// The project's page, https://huggingface.co/aoleg/colorize, read as a list for the downloads: signals, styles, the selection model. Which
// files it holds comes from the page (path, size, SHA-256), what each one is from its own header, by the same code that lists
// the files here. So a new one only has to be put into its folder on the page; the other folders are for earlier versions of
// the application. Nothing on the page is trusted: plain file names only, a limit on every size, the folder chosen by kind,
// and a finished download checked against its SHA-256.
// Plain C++ with no WinRT dependency; the engine's functions come in through EngineApi.
#pragma once

#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "Downloader.h"
#include "EngineApi.h"

namespace srup_app
{
    // A file of the page that this version can use; AddPageFile (Downloader.h) makes a download of it.
    struct PageListing
    {
        bool ok = false;
        std::wstring error;          // why not: the system's text, or "HTTP 503"
        std::vector<PageFile> files; // group by group
        int newer = 0;               // files left out because this version cannot run them
    };

    class ModelPage
    {
    public:
        // `host`: another server that answers like https://huggingface.co, for tests (SRUP_MODEL_PAGE).
        ModelPage(std::wstring userAgent, std::wstring host);

        // Reads the page: one request for the list, one or two for each file not seen before (its header, about 100 KB).
        // Takes seconds: not on the UI thread. One call at a time; others wait.
        PageListing Read(EngineApi const& api);

    private:
        enum class Verdict { Usable, NeedsNewer, Unusable };
        struct Known
        {
            Verdict verdict = Verdict::Unusable;
            PageFile file; // what the header says: kind, group, id, name, note
        };

        static Verdict Identify(EngineApi const& api, std::wstring const& path, PageFile& f);

        std::wstring m_userAgent, m_host;
        std::mutex m_lock;
        std::map<std::string, Known> m_known; // by the file's SHA-256
    };
}
