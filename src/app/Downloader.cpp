#include "Downloader.h"

#include "srup.h"

#include <windows.h>
#include <bcrypt.h>
#include <winhttp.h>

#include <algorithm>
#include <chrono>
#include <filesystem>

namespace fs = std::filesystem;

namespace srup_app
{
    // Hashes from the upstream commits named in the URLs (the 4B files and the VAE checked against the files downloaded
    // on 2026-12-16, Flash's against the file read for docs/FLASH-ASSESSMENT.md). deviceBytes: the engine's
    // srup_estimate_memory for the file with the official VAE, FlashAttention-2 and the fused INT8 path, rounded to
    // MiB, without a grid (9792 and 6259 MiB); for Flash the plan's figure (about 4.1 GiB) until the engine knows it.
    std::vector<DownloadFile> const& DownloadFiles()
    {
        static std::vector<DownloadFile> const files = {
            {"int8", L"DownloadNameInt8", L"DownloadNoteInt8", DownloadKind::Upscaler,
             L"https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot/resolve/6765eaa767918e1745f2c3f3138d00782a05fd65/"
             L"Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors",
             L"Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors", 4002479920ull,
             "0235bdb16fa3c6c1169975b247f70f52127ceecae76b58399955a2172ddaf084", 6259ull << 20, "vae", true},
            {"flash-int8", L"DownloadNameFlash", L"DownloadNoteFlash", DownloadKind::Upscaler,
             L"https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot/resolve/b20680de1a5f756a0fa0c4f25683c656460263e2/"
             L"Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot.safetensors",
             L"Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot.safetensors", 2077009336ull,
             "8f40eb1821cf3391f54a688fa955c701d06cd577b27ac5b191636b6bd85f38d9", 4198ull << 20, "vae", true},
            {"bf16", L"DownloadNameBf16", L"DownloadNoteBf16", DownloadKind::Upscaler,
             L"https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/resolve/124c46dec91d01085e2f13cb791bb8ca04ff5722/"
             L"transformer/diffusion_pytorch_model.safetensors",
             L"Kandinsky-ImageSR-2.0-BF16.safetensors", 7929931224ull,
             "ec04f8d456b197bb0281d0ea7bb263f096d4ba3899233fa5c2ff8aceea8796af", 9792ull << 20, "vae", true},
            {"vae", L"DownloadNameVae", L"DownloadNoteVae", DownloadKind::Vae,
             L"https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/resolve/124c46dec91d01085e2f13cb791bb8ca04ff5722/"
             L"vae/diffusion_pytorch_model.safetensors",
             L"Kandinsky-ImageSR-2.0-VAE.safetensors", 167666902ull,
             "f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3", 0, nullptr, false},
            // TAEF1, the optional fast VAE of Settings > Engine (madebyollin/taef1, MIT; checked against the file
            // downloaded on 2026-12-20). A VAE: saved into the VAE folder, but listed apart from the VAE.
            {"taef1", L"DownloadNameTaef1", L"DownloadNoteTaef1", DownloadKind::Vae,
             L"https://huggingface.co/madebyollin/taef1/resolve/b1b2d00e9e440cfbf3dedb34266864da86016ceb/"
             L"diffusion_pytorch_model.safetensors",
             L"taef1.safetensors", 9848636ull, "47a6c2bff850da04b267cab70fe3553fef57255eb9a8e76852baa0a87850e54d", 0,
             nullptr, false},
        };
        return files;
    }

    namespace
    {
        // The page's files, each with the strings its entry points to. A deque: entries stay where they are.
        struct PageEntry
        {
            PageFile own;
            DownloadFile file{};
        };
        std::deque<PageEntry>& Held()
        {
            static std::deque<PageEntry> held;
            return held;
        }
        constexpr int kPageKeys = 1000; // their keys start here, after the catalogue's

        std::wstring SystemText(DWORD error);
    }

    DownloadFile const* FindDownload(std::string_view id)
    {
        for (auto const& f : DownloadFiles())
            if (id == f.id) return &f;
        for (auto h = Held().rbegin(); h != Held().rend(); ++h) // the latest one with this id
            if (id == h->file.id) return &h->file;
        return nullptr;
    }

    DownloadFile const& DownloadAt(int key)
    {
        return key >= kPageKeys ? Held().at(static_cast<size_t>(key - kPageKeys)).file : DownloadFiles().at(static_cast<size_t>(key));
    }

    int DownloadKey(DownloadFile const& f) { return f.key >= 0 ? f.key : static_cast<int>(&f - DownloadFiles().data()); }

    DownloadFile const& AddPageFile(PageFile f)
    {
        for (auto const& h : Held())
            if (h.own.sha256 == f.sha256 && h.own.url == f.url) return h.file;
        PageEntry& h = Held().emplace_back();
        h.own = std::move(f);
        PageFile const& o = h.own;
        h.file = {o.id.c_str(), nullptr, nullptr, o.kind, o.url.c_str(), o.fileName.c_str(), o.bytes, o.sha256.c_str(), 0,
                  o.kind == DownloadKind::Selection ? nullptr : o.variant == SRUP_VARIANT_FLASH ? "flash-int8" : "int8", false};
        h.file.name = o.name.c_str();
        h.file.note = o.note.c_str();
        h.file.group = o.group;
        h.file.variant = o.variant;
        h.file.key = kPageKeys + static_cast<int>(Held().size()) - 1;
        return h.file;
    }

    std::wstring WinHttpErrorText(uint32_t error) { return SystemText(error); }

    namespace
    {
        constexpr uint64_t kDiskMargin = 64ull << 20; // left free beyond the file itself
        constexpr int kRetries = 3;                   // reconnections in a row without progress before giving up
        constexpr DWORD kBuffer = 1u << 20;

        uint64_t NowMs() { return GetTickCount64(); }

        std::wstring SystemText(DWORD error)
        {
            wchar_t* text = nullptr;
            DWORD flags = FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS;
            HMODULE winhttp = (error >= WINHTTP_ERROR_BASE && error <= WINHTTP_ERROR_LAST) ? GetModuleHandleW(L"winhttp.dll") : nullptr;
            if (winhttp) flags |= FORMAT_MESSAGE_FROM_HMODULE;
            DWORD n = FormatMessageW(flags, winhttp, error, 0, reinterpret_cast<wchar_t*>(&text), 0, nullptr);
            std::wstring s = n ? std::wstring(text, n) : L"error " + std::to_wstring(error);
            if (text) LocalFree(text);
            while (!s.empty() && (s.back() == L'\n' || s.back() == L'\r' || s.back() == L' ' || s.back() == L'.')) s.pop_back();
            return s;
        }

        uint64_t FileBytes(std::wstring const& path)
        {
            WIN32_FILE_ATTRIBUTE_DATA a{};
            if (!GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &a)) return 0;
            return (uint64_t(a.nFileSizeHigh) << 32) | a.nFileSizeLow;
        }

        std::wstring QueryHeader(HINTERNET request, DWORD info)
        {
            DWORD bytes = 0;
            WinHttpQueryHeaders(request, info, WINHTTP_HEADER_NAME_BY_INDEX, nullptr, &bytes, WINHTTP_NO_HEADER_INDEX);
            if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || bytes == 0) return {};
            std::wstring s(bytes / sizeof(wchar_t), L'\0');
            if (!WinHttpQueryHeaders(request, info, WINHTTP_HEADER_NAME_BY_INDEX, s.data(), &bytes, WINHTTP_NO_HEADER_INDEX)) return {};
            s.resize(bytes / sizeof(wchar_t));
            return s;
        }

        struct Handle
        {
            HINTERNET h = nullptr;
            ~Handle()
            {
                if (h) WinHttpCloseHandle(h);
            }
        };
    }

    Downloader::Downloader(std::wstring userAgent, Post post, Changed changed)
        : m_userAgent(std::move(userAgent)), m_post(std::move(post)), m_changed(std::move(changed)), m_alive(std::make_shared<bool>(true))
    {
        m_thread = std::thread([this] { Worker(); });
    }

    Downloader::~Downloader()
    {
        {
            std::lock_guard lock(m_mutex);
            m_quit = true;
            CloseRequestHandle();
        }
        m_wake.notify_all();
        if (m_thread.joinable()) m_thread.join();
        *m_alive = false;
    }

    // ---- the caller's side -------------------------------------------------------------------------------------

    void Downloader::Start(Request request)
    {
        std::lock_guard lock(m_mutex);
        if (m_current && m_current->request.key == request.key && !m_current->pause && !m_current->cancel) return;
        for (auto const& q : m_queue)
            if (q->request.key == request.key) return;
        auto e = std::make_shared<Entry>();
        e->status.key = request.key;
        e->status.state = State::Queued;
        e->status.total = request.bytes;
        e->status.done = FileBytes((fs::path(request.folder) / PartName(request.fileName)).wstring());
        e->status.folder = request.folder;
        e->status.fileName = request.fileName;
        e->request = std::move(request);
        m_queue.push_back(e);
        Status const s = e->status;
        m_post([this, alive = m_alive, s] {
            if (*alive) Apply(s, false);
        });
        m_wake.notify_all();
    }

    void Downloader::Pause(int key)
    {
        std::lock_guard lock(m_mutex);
        if (m_current && m_current->request.key == key)
        {
            m_current->pause = true;
            CloseRequestHandle();
            m_wake.notify_all();
            return;
        }
        for (auto it = m_queue.begin(); it != m_queue.end(); ++it)
            if ((*it)->request.key == key)
            {
                Status s = (*it)->status;
                s.state = State::Paused;
                m_queue.erase(it);
                m_post([this, alive = m_alive, s] {
                    if (*alive) Apply(s, false);
                });
                return;
            }
    }

    void Downloader::Cancel(int key)
    {
        std::wstring part;
        {
            std::lock_guard lock(m_mutex);
            if (m_current && m_current->request.key == key)
            {
                m_current->cancel = true; // the worker deletes the .part once the transfer has stopped
                CloseRequestHandle();
                m_wake.notify_all();
                return;
            }
            for (auto it = m_queue.begin(); it != m_queue.end(); ++it)
                if ((*it)->request.key == key)
                {
                    part = (fs::path((*it)->request.folder) / PartName((*it)->request.fileName)).wstring();
                    m_queue.erase(it);
                    break;
                }
        }
        if (part.empty())
            for (auto const& v : m_view)
                if (v.key == key && v.state != State::Done) part = (fs::path(v.folder) / PartName(v.fileName)).wstring();
        if (!part.empty()) DeleteFileW(part.c_str());
        Status s;
        s.key = key;
        m_post([this, alive = m_alive, s] {
            if (*alive) Apply(s, true);
        });
    }

    void Downloader::Forget(int key)
    {
        Status s;
        s.key = key;
        Apply(s, true);
    }

    std::optional<Downloader::Status> Downloader::Find(int key) const
    {
        for (auto const& v : m_view)
            if (v.key == key) return v;
        return std::nullopt;
    }

    bool Downloader::Busy() const
    {
        for (auto const& v : m_view)
            if (v.state == State::Queued || v.state == State::Connecting || v.state == State::Downloading || v.state == State::Verifying) return true;
        return false;
    }

    void Downloader::Apply(Status const& s, bool erase)
    {
        auto it = std::find_if(m_view.begin(), m_view.end(), [&](Status const& v) { return v.key == s.key; });
        if (erase)
        {
            if (it == m_view.end()) return;
            m_view.erase(it);
        }
        else if (it == m_view.end()) m_view.push_back(s);
        else *it = s;
        if (m_changed) m_changed(s, erase);
    }

    void Downloader::CloseRequestHandle()
    {
        // Closing the request handle is WinHTTP's way to stop a call that waits for the network (m_mutex is held).
        if (m_request)
        {
            WinHttpCloseHandle(m_request);
            m_request = nullptr;
        }
    }

    // ---- the worker --------------------------------------------------------------------------------------------

    void Downloader::Worker()
    {
        SetThreadDescription(GetCurrentThread(), L"SR Upscale downloads");
        for (;;)
        {
            std::shared_ptr<Entry> e;
            {
                std::unique_lock lock(m_mutex);
                m_wake.wait(lock, [this] { return m_quit || !m_queue.empty(); });
                if (m_quit) return;
                e = m_queue.front();
                m_queue.pop_front();
                m_current = e;
            }
            Run(e);
            std::lock_guard lock(m_mutex);
            m_current.reset();
        }
    }

    bool Downloader::Stopping(std::shared_ptr<Entry> const& e)
    {
        std::lock_guard lock(m_mutex);
        return e->pause || e->cancel || m_quit;
    }

    void Downloader::Report(std::shared_ptr<Entry> const& e, bool force)
    {
        uint64_t const now = NowMs();
        if (!force && now - m_lastReport < 250) return;
        m_lastReport = now;
        Status s = e->status;
        if (s.state == State::Downloading)
        {
            m_samples.emplace_back(now, s.done);
            while (m_samples.size() > 2 && now - m_samples.front().first > 3000) m_samples.pop_front();
            uint64_t const span = m_samples.back().first - m_samples.front().first;
            s.rate = span >= 500 ? double(m_samples.back().second - m_samples.front().second) * 1000.0 / double(span) : 0.0;
            e->status.rate = s.rate;
        }
        m_post([this, alive = m_alive, s] {
            if (*alive) Apply(s, false);
        });
    }

    void Downloader::Run(std::shared_ptr<Entry> const& e)
    {
        Request const& r = e->request;
        Status& st = e->status;
        auto fail = [&](Failure f, std::wstring detail) {
            st.state = State::Failed;
            st.failure = f;
            st.detail = std::move(detail);
            st.rate = 0;
            Report(e, true);
        };
        auto stopped = [&](std::wstring const& part) {
            bool cancel;
            {
                std::lock_guard lock(m_mutex);
                cancel = e->cancel;
            }
            if (cancel)
            {
                DeleteFileW(part.c_str());
                Status s;
                s.key = r.key;
                m_post([this, alive = m_alive, s] {
                    if (*alive) Apply(s, true);
                });
                return;
            }
            st.state = State::Paused;
            st.rate = 0;
            Report(e, true);
        };

        st.state = State::Connecting;
        st.failure = Failure::None;
        st.detail.clear();
        st.total = r.bytes;
        Report(e, true);

        std::error_code ec, folderError;
        if (r.createFolder) fs::create_directories(r.folder, ec);
        // A drive that is not ready or a share that is gone is an error here, not an exception on this thread.
        if (!fs::is_directory(r.folder, folderError))
        {
            if (!ec) ec = folderError;
            return fail(Failure::CannotWrite, ec ? SystemText(DWORD(ec.value())) : SystemText(ERROR_PATH_NOT_FOUND));
        }
        std::wstring const part = (fs::path(r.folder) / PartName(r.fileName)).wstring();
        std::wstring const final = (fs::path(r.folder) / r.fileName).wstring();

        uint64_t have = FileBytes(part);
        if (have > r.bytes)
        {
            DeleteFileW(part.c_str());
            have = 0;
        }
        st.done = have;

        if (have < r.bytes)
        {
            ULARGE_INTEGER avail{};
            if (GetDiskFreeSpaceExW(r.folder.c_str(), &avail, nullptr, nullptr) && avail.QuadPart < r.bytes - have + kDiskMargin)
            {
                st.needed = r.bytes - have + kDiskMargin;
                st.available = avail.QuadPart;
                return fail(Failure::DiskFull, {});
            }
            int attempts = 0;
            for (;;)
            {
                uint64_t const before = have;
                if (Transfer(e, part, have)) break;
                if (Stopping(e)) return stopped(part);
                if (st.failure == Failure::Damaged) DeleteFileW(part.c_str());
                if (st.failure != Failure::Network) return fail(st.failure, st.detail);
                if (have > before) attempts = 0;
                if (++attempts > kRetries) return fail(Failure::Network, st.detail);
                // A dropped connection: wait a moment and continue from what was written.
                st.state = State::Connecting;
                Report(e, true);
                std::unique_lock lock(m_mutex);
                if (m_wake.wait_for(lock, std::chrono::seconds(2 * attempts), [&] { return e->pause || e->cancel || m_quit; }))
                {
                    lock.unlock();
                    return stopped(part);
                }
            }
        }

        if (!Verify(e, part))
        {
            if (Stopping(e)) return stopped(part);
            if (st.failure == Failure::Damaged) DeleteFileW(part.c_str());
            return fail(st.failure, st.detail);
        }
        if (!MoveFileExW(part.c_str(), final.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            return fail(Failure::CannotWrite, SystemText(GetLastError()));
        st.state = State::Done;
        st.done = st.total;
        st.path = final;
        st.rate = 0;
        Report(e, true);
    }

    // One connection: from `have` to the end, appended to the .part. False with st.failure set when it stops early
    // (Network: worth retrying).
    bool Downloader::Transfer(std::shared_ptr<Entry> const& e, std::wstring const& partPath, uint64_t& have)
    {
        Request const& r = e->request;
        Status& st = e->status;
        auto network = [&](DWORD error) {
            st.failure = Failure::Network;
            st.detail = SystemText(error);
            return false;
        };
        st.failure = Failure::None;

        URL_COMPONENTS uc{};
        uc.dwStructSize = sizeof(uc);
        wchar_t host[256]{}, path[4096]{};
        uc.lpszHostName = host;
        uc.dwHostNameLength = DWORD(std::size(host));
        uc.lpszUrlPath = path;
        uc.dwUrlPathLength = DWORD(std::size(path));
        if (!WinHttpCrackUrl(r.url.c_str(), 0, 0, &uc))
        {
            st.failure = Failure::Http;
            st.detail = SystemText(GetLastError());
            return false;
        }
        bool const secure = uc.nScheme == INTERNET_SCHEME_HTTPS;

        Handle session;
        session.h = WinHttpOpen(m_userAgent.c_str(), WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
        if (!session.h) session.h = WinHttpOpen(m_userAgent.c_str(), WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
        if (!session.h) return network(GetLastError());
        Handle connect;
        connect.h = WinHttpConnect(session.h, host, uc.nPort, 0);
        if (!connect.h) return network(GetLastError());
        HINTERNET request = WinHttpOpenRequest(connect.h, L"GET", path, nullptr, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES,
                                               secure ? WINHTTP_FLAG_SECURE : 0);
        if (!request) return network(GetLastError());
        {
            std::lock_guard lock(m_mutex);
            m_request = request;
            if (e->pause || e->cancel || m_quit) CloseRequestHandle();
        }
        // Whoever closes it first: Pause, Cancel and the destructor close it to stop a waiting call.
        struct Closer
        {
            Downloader* self;
            HINTERNET request;
            ~Closer()
            {
                std::lock_guard lock(self->m_mutex);
                if (self->m_request == request) self->CloseRequestHandle();
            }
        } closer{this, request};

        WinHttpSetTimeouts(request, 30000, 30000, 30000, 60000);
        if (have > 0)
        {
            std::wstring const range = L"Range: bytes=" + std::to_wstring(have) + L"-";
            WinHttpAddRequestHeaders(request, range.c_str(), DWORD(-1), WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE);
        }
        if (!WinHttpSendRequest(request, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0)) return network(GetLastError());
        if (!WinHttpReceiveResponse(request, nullptr)) return network(GetLastError());

        DWORD code = 0, codeBytes = sizeof(code);
        WinHttpQueryHeaders(request, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX, &code, &codeBytes,
                            WINHTTP_NO_HEADER_INDEX);
        uint64_t start = 0;
        if (code == 206)
        {
            // "bytes 100-199/200": the part must continue where the file ends.
            std::wstring const range = QueryHeader(request, WINHTTP_QUERY_CONTENT_RANGE);
            size_t const space = range.find(L' ');
            start = space == std::wstring::npos ? UINT64_MAX : _wcstoui64(range.c_str() + space + 1, nullptr, 10);
            if (start != have)
            {
                st.failure = Failure::Http;
                st.httpStatus = code;
                st.detail = L"Content-Range: " + range;
                return false;
            }
        }
        else if (code == 416 && have > 0)
        {
            // The server does not accept the range (the .part is not what it serves): start over.
            DeleteFileW(partPath.c_str());
            have = 0;
            st.done = 0;
            return network(ERROR_WINHTTP_INVALID_SERVER_RESPONSE);
        }
        else if (code == 429 || code >= 500)
        {
            // Busy or a passing server fault: worth another try.
            st.failure = Failure::Network;
            st.httpStatus = code;
            st.detail = L"HTTP " + std::to_wstring(code);
            return false;
        }
        else if (code != 200)
        {
            st.failure = Failure::Http;
            st.httpStatus = code;
            st.detail.clear();
            return false;
        }
        // A page instead of the file (a login or an error page answered with 200) has another length.
        std::wstring const length = QueryHeader(request, WINHTTP_QUERY_CONTENT_LENGTH);
        if (!length.empty() && _wcstoui64(length.c_str(), nullptr, 10) != r.bytes - start)
        {
            st.failure = Failure::Http;
            st.httpStatus = code;
            st.detail = L"Content-Length: " + length;
            return false;
        }

        // No FILE_SHARE_DELETE: with it, Cancel in another window that was refused this file would delete it.
        HANDLE file = CreateFileW(partPath.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, OPEN_ALWAYS,
                                  FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE)
        {
            st.failure = Failure::CannotWrite;
            st.detail = SystemText(GetLastError());
            return false;
        }
        struct FileCloser
        {
            HANDLE h;
            ~FileCloser() { CloseHandle(h); }
        } fileCloser{file};
        LARGE_INTEGER at{};
        at.QuadPart = LONGLONG(start);
        if (!SetFilePointerEx(file, at, nullptr, FILE_BEGIN) || !SetEndOfFile(file))
        {
            st.failure = Failure::CannotWrite;
            st.detail = SystemText(GetLastError());
            return false;
        }
        have = start;
        st.done = have;
        st.state = State::Downloading;
        m_samples.clear();
        Report(e, true);

        std::vector<uint8_t> buffer(kBuffer);
        while (have < r.bytes)
        {
            if (Stopping(e)) return false;
            DWORD got = 0;
            if (!WinHttpReadData(request, buffer.data(), kBuffer, &got)) return network(GetLastError());
            if (got == 0) return network(ERROR_WINHTTP_CONNECTION_ERROR); // closed before the end
            if (have + got > r.bytes)
            {
                st.failure = Failure::Damaged;
                st.detail.clear();
                return false;
            }
            DWORD written = 0;
            if (!WriteFile(file, buffer.data(), got, &written, nullptr) || written != got)
            {
                DWORD const error = GetLastError();
                st.failure = error == ERROR_DISK_FULL || error == ERROR_HANDLE_DISK_FULL ? Failure::DiskFull : Failure::CannotWrite;
                st.detail = SystemText(error);
                ULARGE_INTEGER avail{};
                if (st.failure == Failure::DiskFull && GetDiskFreeSpaceExW(r.folder.c_str(), &avail, nullptr, nullptr))
                {
                    st.needed = r.bytes - have + kDiskMargin;
                    st.available = avail.QuadPart;
                }
                return false;
            }
            have += got;
            st.done = have;
            Report(e, false);
        }
        return true;
    }

    bool Downloader::Verify(std::shared_ptr<Entry> const& e, std::wstring const& partPath)
    {
        Request const& r = e->request;
        Status& st = e->status;
        st.state = State::Verifying;
        st.done = 0;
        st.rate = 0;
        Report(e, true);
        if (FileBytes(partPath) != r.bytes)
        {
            st.failure = Failure::Damaged;
            return false;
        }
        // DELETE without FILE_SHARE_DELETE: another window cannot open the file for the same check, which would keep this one
        // from renaming it.
        HANDLE file = CreateFileW(partPath.c_str(), GENERIC_READ | DELETE, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                  FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (file == INVALID_HANDLE_VALUE)
        {
            st.failure = Failure::CannotWrite;
            st.detail = SystemText(GetLastError());
            return false;
        }
        struct FileCloser
        {
            HANDLE h;
            ~FileCloser() { CloseHandle(h); }
        } fileCloser{file};
        BCRYPT_HASH_HANDLE hash = nullptr;
        if (!BCRYPT_SUCCESS(BCryptCreateHash(BCRYPT_SHA256_ALG_HANDLE, &hash, nullptr, 0, nullptr, 0, 0)))
        {
            st.failure = Failure::CannotWrite;
            st.detail = SystemText(ERROR_NOT_SUPPORTED);
            return false;
        }
        struct HashCloser
        {
            BCRYPT_HASH_HANDLE h;
            ~HashCloser() { BCryptDestroyHash(h); }
        } hashCloser{hash};
        std::vector<uint8_t> buffer(4u << 20);
        for (;;)
        {
            if (Stopping(e)) return false;
            DWORD got = 0;
            if (!ReadFile(file, buffer.data(), DWORD(buffer.size()), &got, nullptr))
            {
                st.failure = Failure::CannotWrite;
                st.detail = SystemText(GetLastError());
                return false;
            }
            if (got == 0) break;
            BCryptHashData(hash, buffer.data(), got, 0);
            st.done += got;
            Report(e, false);
        }
        uint8_t digest[32];
        BCryptFinishHash(hash, digest, sizeof(digest), 0);
        static char const digits[] = "0123456789abcdef";
        std::string hex;
        for (uint8_t b : digest)
        {
            hex += digits[b >> 4];
            hex += digits[b & 15];
        }
        if (_stricmp(hex.c_str(), r.sha256.c_str()) != 0)
        {
            st.failure = Failure::Damaged;
            st.detail.clear();
            return false;
        }
        return true;
    }
}
