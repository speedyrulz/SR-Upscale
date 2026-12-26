#include "VastWin.h"

#include <windows.h>
#include <bcrypt.h>
#include <wincred.h>
#include <winhttp.h>

#include <algorithm>
#include <iterator>
#include <memory>

#include "Downloader.h" // WinHttpErrorText

namespace srup_app
{
    namespace
    {
        constexpr size_t kReplyLimit = 16u << 20;
        constexpr DWORD kDeadlineMs = 60000; // for a whole call

        void Wipe(std::string& s)
        {
            if (!s.empty()) SecureZeroMemory(s.data(), s.size());
            s.clear();
        }

        // The first 16 hex digits of the SHA-256 of these words and the key. It is in the notes of rentals on the users' disks: with
        // other words every one of them would be of another key.
        std::string MarkOf(std::string const& key)
        {
            std::string text = "SR Upscale vast.ai key ";
            text.reserve(text.size() + key.size()); // no copy of the key stays behind
            text += key;
            UCHAR digest[32] = {}; // zeros if Windows fails: a key like no other, so that no machine is taken for gone
            if (!BCRYPT_SUCCESS(BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, reinterpret_cast<PUCHAR>(text.data()), ULONG(text.size()), digest, sizeof(digest))))
                std::fill(std::begin(digest), std::end(digest), UCHAR(0));
            Wipe(text);
            std::string mark;
            for (size_t i = 0; i < 8; ++i) (mark += "0123456789abcdef"[digest[i] >> 4]) += "0123456789abcdef"[digest[i] & 15];
            return mark;
        }

        std::string Utf8(std::wstring const& w)
        {
            int const n = WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), nullptr, 0, nullptr, nullptr);
            std::string s(size_t(std::max(n, 0)), '\0');
            if (n > 0) WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), s.data(), n, nullptr, nullptr);
            return s;
        }

        std::wstring Widened(std::string const& ascii) { return std::wstring(ascii.begin(), ascii.end()); }

        // What WinHTTP reports about the request, from a thread of its own, and the memory it uses meanwhile. It lives until
        // the last report, which can come after the call has been given up.
        struct Progress
        {
            HANDLE step = CreateEventW(nullptr, FALSE, FALSE, nullptr);  // the call under way has ended
            HANDLE closed = CreateEventW(nullptr, TRUE, FALSE, nullptr); // nothing is reported after this
            std::atomic<bool> sending{false}; // from here on the server may have the request
            DWORD error = 0, bytes = 0;       // of the step
            std::string body;
            char buffer[32768];
            std::shared_ptr<Progress> self; // while there are reports to come

            Progress() = default;
            Progress(Progress const&) = delete;
            Progress& operator=(Progress const&) = delete;
            ~Progress()
            {
                if (step) CloseHandle(step);
                if (closed) CloseHandle(closed);
            }
        };

        void CALLBACK Report(HINTERNET, DWORD_PTR context, DWORD status, LPVOID info, DWORD infoBytes)
        {
            auto* const p = reinterpret_cast<Progress*>(context);
            if (!p) return;
            switch (status)
            {
            case WINHTTP_CALLBACK_STATUS_SENDING_REQUEST: p->sending = true; break;
            case WINHTTP_CALLBACK_STATUS_READ_COMPLETE: p->bytes = infoBytes; SetEvent(p->step); break;
            case WINHTTP_CALLBACK_STATUS_SENDREQUEST_COMPLETE:
            case WINHTTP_CALLBACK_STATUS_HEADERS_AVAILABLE: SetEvent(p->step); break;
            case WINHTTP_CALLBACK_STATUS_REQUEST_ERROR:
                p->error = static_cast<WINHTTP_ASYNC_RESULT*>(info)->dwError;
                SetEvent(p->step);
                break;
            case WINHTTP_CALLBACK_STATUS_HANDLE_CLOSING:
            {
                auto const last = std::move(p->self);
                SetEvent(p->closed);
                break;
            }
            default: break;
            }
        }

        struct Handle
        {
            HINTERNET h = nullptr;
            ~Handle() { Close(); }
            void Close() // stops whatever a request waits for
            {
                if (h) WinHttpCloseHandle(h);
                h = nullptr;
            }
        };
    }

    VastWinHttp::VastWinHttp(std::string key) : VastWinHttp(std::move(key), Loopback{}) {}

    VastWinHttp::VastWinHttp(std::string key, Loopback test) : m_key(std::move(key)), m_test(test)
    {
        if (!CleanVastKey(m_key)) Wipe(m_key);
        else m_mark = MarkOf(m_key);
        DWORD const access = m_test.port ? WINHTTP_ACCESS_TYPE_NO_PROXY : WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY;
        m_session = WinHttpOpen(L"SRUpscale", access, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, WINHTTP_FLAG_ASYNC);
        if (!m_session) m_session = WinHttpOpen(L"SRUpscale", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, WINHTTP_FLAG_ASYNC);
    }

    VastWinHttp::~VastWinHttp()
    {
        if (m_session) WinHttpCloseHandle(m_session);
        Wipe(m_key);
    }

    VastReply VastWinHttp::Call(char const* method, std::string const& path, std::string const& body, VastStop const& stop)
    {
        VastReply r;
        auto const shared = std::make_shared<Progress>();
        Progress& progress = *shared;
        progress.body = body;
        Handle connect, request;
        bool reports = false;
        auto const failed = [&](DWORD error) {
            // Only after its last report is it settled that a request was not sent.
            request.Close();
            bool const settled = !reports || WaitForSingleObject(progress.closed, 1000) == WAIT_OBJECT_0;
            r.state = settled && !progress.sending ? VastReply::State::NotSent : VastReply::State::Unknown;
            r.status = 0;
            r.body.clear();
            r.error = Utf8(WinHttpErrorText(error));
            return r;
        };
        if (m_key.empty())
        {
            r.error = "no usable key";
            return r;
        }
        if (stop) return failed(ERROR_CANCELLED);
        if (!m_session || !progress.step || !progress.closed) return failed(ERROR_NOT_ENOUGH_MEMORY);

        bool const secure = m_test.port == 0;
        connect.h = WinHttpConnect(m_session, secure ? L"console.vast.ai" : L"127.0.0.1",
                                   secure ? INTERNET_PORT(INTERNET_DEFAULT_HTTPS_PORT) : m_test.port, 0);
        if (!connect.h) return failed(GetLastError());
        request.h = WinHttpOpenRequest(connect.h, Widened(method).c_str(), Widened(path).c_str(), nullptr, WINHTTP_NO_REFERER,
                                       WINHTTP_DEFAULT_ACCEPT_TYPES, secure ? WINHTTP_FLAG_SECURE : 0);
        if (!request.h) return failed(GetLastError());

        // No redirects: the key goes to this host only. No kept connections: WinHTTP sends a request again by itself when
        // such a connection turns out to be dead, and a rental must never be asked for twice. So a proxy that wants an NTLM
        // sign-in, which needs one connection for several requests, does not work: every call answers 407.
        DWORD off = WINHTTP_DISABLE_REDIRECTS | WINHTTP_DISABLE_COOKIES | WINHTTP_DISABLE_KEEP_ALIVE;
        DWORD_PTR context = reinterpret_cast<DWORD_PTR>(&progress);
        if (!WinHttpSetOption(request.h, WINHTTP_OPTION_DISABLE_FEATURE, &off, sizeof(off)) ||
            !WinHttpSetOption(request.h, WINHTTP_OPTION_CONTEXT_VALUE, &context, sizeof(context)) ||
            !WinHttpSetTimeouts(request.h, 15000, 15000, 30000, 45000))
            return failed(GetLastError());
        progress.self = shared;
        if (WinHttpSetStatusCallback(request.h, Report,
                                     WINHTTP_CALLBACK_FLAG_ALL_COMPLETIONS | WINHTTP_CALLBACK_FLAG_SEND_REQUEST | WINHTTP_CALLBACK_FLAG_HANDLES,
                                     0) == WINHTTP_INVALID_STATUS_CALLBACK)
        {
            DWORD const error = GetLastError();
            progress.self.reset();
            return failed(error);
        }
        reports = true;

        std::wstring headers = L"Authorization: Bearer " + Widened(m_key);
        if (!body.empty()) headers += L"\r\nContent-Type: application/json";
        BOOL const added = WinHttpAddRequestHeaders(request.h, headers.c_str(), DWORD(-1), WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE);
        DWORD const addError = GetLastError();
        SecureZeroMemory(headers.data(), headers.size() * sizeof(wchar_t));
        if (!added) return failed(addError);

        // Waits for the step that was started: 0, or why it failed.
        ULONGLONG const end = GetTickCount64() + (m_test.deadlineMs ? m_test.deadlineMs : kDeadlineMs);
        auto const finish = [&](BOOL started) -> DWORD {
            if (!started) return GetLastError();
            while (WaitForSingleObject(progress.step, 50) != WAIT_OBJECT_0)
            {
                if (stop) return ERROR_CANCELLED;
                if (GetTickCount64() >= end) return ERROR_WINHTTP_TIMEOUT;
            }
            return progress.error;
        };
        DWORD const size = DWORD(progress.body.size());
        void* const data = size ? progress.body.data() : WINHTTP_NO_REQUEST_DATA;
        if (DWORD const e = finish(WinHttpSendRequest(request.h, WINHTTP_NO_ADDITIONAL_HEADERS, 0, data, size, size, context))) return failed(e);
        if (DWORD const e = finish(WinHttpReceiveResponse(request.h, nullptr))) return failed(e);

        DWORD code = 0, bytes = sizeof(code);
        if (!WinHttpQueryHeaders(request.h, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX, &code, &bytes,
                                 WINHTTP_NO_HEADER_INDEX))
            return failed(GetLastError());
        DWORD length = 0;
        bytes = sizeof(length);
        bool const known = WinHttpQueryHeaders(request.h, WINHTTP_QUERY_CONTENT_LENGTH | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX, &length,
                                               &bytes, WINHTTP_NO_HEADER_INDEX) != FALSE;
        size_t const limit = m_test.replyLimit ? m_test.replyLimit : kReplyLimit;
        for (;;)
        {
            if (DWORD const e = finish(WinHttpReadData(request.h, progress.buffer, sizeof(progress.buffer), nullptr))) return failed(e);
            if (progress.bytes == 0) break;
            if (r.body.size() + progress.bytes > limit) return failed(ERROR_FILE_TOO_LARGE);
            r.body.append(progress.buffer, progress.bytes);
        }
        if (known && r.body.size() != length) return failed(ERROR_WINHTTP_CONNECTION_ERROR); // cut short
        // A server that repeats the key in its answer must not bring it into an error text.
        for (size_t at = 0; (at = r.body.find(m_key, at)) != std::string::npos; at += 3) r.body.replace(at, m_key.size(), "***");
        r.state = VastReply::State::Answered;
        r.status = int(code);
        return r;
    }

    // ---- the key -------------------------------------------------------------------------------------------------

    uint32_t SaveVastKey(std::string key, wchar_t const* target)
    {
        DWORD error = ERROR_INVALID_PARAMETER;
        if (CleanVastKey(key))
        {
            wchar_t user[] = L"API key";
            CREDENTIALW c{};
            c.Type = CRED_TYPE_GENERIC;
            c.TargetName = const_cast<wchar_t*>(target);
            c.CredentialBlobSize = DWORD(key.size());
            c.CredentialBlob = reinterpret_cast<BYTE*>(key.data());
            c.Persist = CRED_PERSIST_LOCAL_MACHINE;
            c.UserName = user;
            error = CredWriteW(&c, 0) ? 0 : GetLastError();
        }
        Wipe(key);
        return error;
    }

    VastKeyState LoadVastKey(std::string& key, wchar_t const* target)
    {
        Wipe(key);
        CREDENTIALW* c = nullptr;
        if (!CredReadW(target, CRED_TYPE_GENERIC, 0, &c)) return GetLastError() == ERROR_NOT_FOUND ? VastKeyState::None : VastKeyState::Failed;
        key.assign(reinterpret_cast<char const*>(c->CredentialBlob), c->CredentialBlobSize);
        if (c->CredentialBlobSize) SecureZeroMemory(c->CredentialBlob, c->CredentialBlobSize);
        CredFree(c);
        if (CleanVastKey(key)) return VastKeyState::Found;
        Wipe(key); // edited by hand
        return VastKeyState::Failed;
    }

    bool DeleteVastKey(wchar_t const* target) { return CredDeleteW(target, CRED_TYPE_GENERIC, 0) || GetLastError() == ERROR_NOT_FOUND; }
}
