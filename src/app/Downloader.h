// Downloads of the official model files (UI design 7): Windows' own HTTP stack (WinHTTP, the system's proxy
// settings), one file at a time on a worker thread, written as "<name>.part" and resumed with a range request after a
// pause or a dropped connection, free disk space checked first, and the SHA-256 checked at the end against a hash
// built into the application, or given by the project's page (Windows CNG). Plain C++: no WinRT, so it can be tested on its own.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace srup_app
{
    // The files the application offers for download (UI design 7). The upscalers and the VAEs are one catalogue built in,
    // whose URLs name the upstream commit, so the files cannot change under the hashes. Everything for colours and tones
    // comes from the project's page (ModelPage.h, owner 2026-12-23) and is added as it is read there.
    // Upscalers and the VAE go to the models and VAE folders; signals and styles to the application's own signals\ and styles\
    // folders, where Adapters::Scan lists them (owner, 2026-12-20: never the models folder); the selection model, which Fill
    // needs, to its selection\ folder (SelectionModel.h).
    enum class DownloadKind { Upscaler, Vae, Signal, Style, Selection };

    // What a file of the page is for: the headings of its list, in this order.
    enum class PageGroup { None, Colors, Tones, Styles, Selection };

    // A file of the page that this version can run (ModelPage::Read).
    struct PageFile
    {
        DownloadKind kind = DownloadKind::Signal;
        PageGroup group = PageGroup::None;
        std::string id;
        std::wstring name, note; // from the file's own metadata; the name with the model, as the Color model list has it
        std::string look;        // the name as the file has it
        int32_t variant = 0;     // srup_variant: the model it was made for; 0: it runs without one
        std::wstring url, fileName;
        uint64_t bytes = 0;
        std::string sha256;
    };

    struct DownloadFile
    {
        char const* id;          // stable name: "int8", "flash-int8", "bf16", "vae", "taef1"; a file's of the page is its metadata id
        wchar_t const* nameKey;  // resource key of the display name ("INT8 model")
        wchar_t const* noteKey;  // resource key of the line under the choice, with {0} the graphics memory; may be null
        DownloadKind kind;
        wchar_t const* url;
        wchar_t const* fileName; // saved under this name: upstream, two of the files are "diffusion_pytorch_model.safetensors"
        uint64_t bytes;
        char const* sha256;      // 64 lower-case hex digits
        uint64_t deviceBytes;    // graphics memory the engine's estimate gives for it with the other default choices (0: a VAE)
        char const* needs;       // id of the file it cannot run without (the VAE; an adapter: its model, "int8" or "flash-int8", or any other file of that), or null (a VAE, the selection model)
        bool firstRun;           // offered in the first-run banner's menu
        // A file of the page only (AddPageFile); its nameKey and noteKey are null.
        wchar_t const* name = nullptr;
        wchar_t const* note = nullptr;
        PageGroup group = PageGroup::None;
        int32_t variant = 0;
        int key = -1;
    };

    // Whether two files of the page are one row of its list: a signal that is there for both models.
    inline bool SameRow(DownloadFile const& a, DownloadFile const& b)
    {
        return a.kind == DownloadKind::Signal && b.kind == DownloadKind::Signal && a.group == b.group && std::string_view(a.id) == b.id;
    }

    // The catalogue, in the order the lists show it: the suggested upscaler first, the VAE after the upscalers (it comes
    // with the first one). A download's key (Downloader::Request::key) is its index here; the page's files have their own.
    std::vector<DownloadFile> const& DownloadFiles();
    // Adds a file of the page, or finds it when it is there already. The entry stays for the life of the process, also
    // when the page no longer lists it: a download may be under way. These functions are for the UI thread.
    DownloadFile const& AddPageFile(PageFile f);
    DownloadFile const* FindDownload(std::string_view id); // of the catalogue or the page
    DownloadFile const& DownloadAt(int key);
    int DownloadKey(DownloadFile const& f);

    // The system's text for a WinHTTP or Win32 error, without the closing period.
    std::wstring WinHttpErrorText(uint32_t error);

    class Downloader
    {
    public:
        enum class State
        {
            Queued,      // waits for the one before it
            Connecting,
            Downloading,
            Verifying,   // the SHA-256 of the whole file
            Paused,      // the .part is kept; Start resumes it
            Done,
            Failed,      // the .part is kept unless the file was damaged; Start tries again
        };
        enum class Failure
        {
            None,
            Network,     // no connection, or it dropped and the retries failed; `detail` has the system's text
            Http,        // the server answered with an error; `httpStatus`
            DiskFull,    // `needed` and `available`
            CannotWrite, // the folder or the file cannot be created or written; `detail`
            Damaged,     // the file's size or SHA-256 is not the expected one; the .part was deleted
        };

        struct Request
        {
            int key = 0;             // the caller's name for the download; one entry per key
            std::wstring url;        // http:// or https://
            std::wstring folder;
            bool createFolder = false; // made if missing (the application's own models folder only); else the download fails
            std::wstring fileName;
            uint64_t bytes = 0;      // expected size
            std::string sha256;      // expected hash, lower-case hex
        };

        struct Status
        {
            int key = 0;
            State state = State::Queued;
            uint64_t done = 0;       // bytes in the .part (Downloading) or hashed (Verifying)
            uint64_t total = 0;
            double rate = 0;         // bytes per second over the last few seconds (Downloading)
            Failure failure = Failure::None;
            uint32_t httpStatus = 0;
            uint64_t needed = 0, available = 0; // DiskFull
            std::wstring detail;
            std::wstring folder, fileName;
            std::wstring path;       // Done: the final file
        };

        using Post = std::function<void(std::function<void()>)>;

        // `post` runs a function on the caller's thread (the UI thread's dispatcher); `changed` is called there with
        // every change of an entry (`removed`: cancelled or forgotten). Progress is reported at most four times a second.
        using Changed = std::function<void(Status const&, bool removed)>;
        Downloader(std::wstring userAgent, Post post, Changed changed);
        // Stops the transfer under way and waits for the worker; the .part stays for the next start.
        ~Downloader();
        Downloader(Downloader const&) = delete;
        Downloader& operator=(Downloader const&) = delete;

        // Queues a download. An entry with the same key that is paused or failed is started again from its .part; one
        // that is queued or running is left as it is.
        void Start(Request request);
        // Stops a queued or running download and keeps its .part.
        void Pause(int key);
        // Stops a download, deletes its .part and forgets the entry.
        void Cancel(int key);
        // Forgets a finished or failed entry (its file stays).
        void Forget(int key);

        // The caller's copy, kept up to date by the posted changes: read it on the caller's thread only.
        std::optional<Status> Find(int key) const;
        std::vector<Status> All() const { return m_view; }
        bool Busy() const; // something queued, running or verifying (caller's thread)

        // The name of the partial file of a download.
        static std::wstring PartName(std::wstring const& fileName) { return fileName + L".part"; }

    private:
        struct Entry
        {
            Request request;
            Status status;
            bool pause = false, cancel = false;
        };

        void Worker();
        void Run(std::shared_ptr<Entry> const& e);
        bool Transfer(std::shared_ptr<Entry> const& e, std::wstring const& partPath, uint64_t& have);
        bool Verify(std::shared_ptr<Entry> const& e, std::wstring const& partPath);
        bool Stopping(std::shared_ptr<Entry> const& e);
        void Report(std::shared_ptr<Entry> const& e, bool force);
        void Apply(Status const& s, bool erase);
        void CloseRequestHandle();

        std::wstring m_userAgent;
        Post m_post;
        Changed m_changed;

        mutable std::mutex m_mutex;
        std::condition_variable m_wake;
        std::deque<std::shared_ptr<Entry>> m_queue;
        std::shared_ptr<Entry> m_current;
        void* m_request = nullptr; // the HINTERNET of the transfer under way, closed from another thread to stop it
        bool m_quit = false;
        std::thread m_thread;
        std::shared_ptr<bool> m_alive; // the posted changes check it: none runs after the destructor

        // Worker-only.
        uint64_t m_lastReport = 0;
        std::deque<std::pair<uint64_t, uint64_t>> m_samples; // (ms, bytes)

        // Caller's thread only.
        std::vector<Status> m_view;
    };
}
