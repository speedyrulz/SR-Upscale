#include "ModelPage.h"

#include <windows.h>
#include <winhttp.h>
#include <winioctl.h>

#include <algorithm>
#include <cstring>

#include "Adapters.h"
#include "Colorize.h"
#include "Restore.h"
#include "SelectionModel.h"

namespace srup_app
{
    namespace
    {
        constexpr wchar_t kRepository[] = L"aoleg/colorize";
        // The folders of the page that this version reads, and the largest file taken from each. The others hold the files of
        // earlier versions, which look for them there; nothing of them is asked for.
        struct PageFolder
        {
            char const* path;
            DownloadKind holds; // a file of another kind in it is not listed
            uint64_t largest;
        };
        constexpr PageFolder kFolders[] = {{"signals/", DownloadKind::Signal, 16ull << 20},
                                           {"adapters_v2/", DownloadKind::Style, 512ull << 20},
                                           {"selection/", DownloadKind::Selection, 256ull << 20}};
        constexpr size_t kListLimit = 8u << 20;    // of the list; about 400 bytes a file
        constexpr size_t kFirstBytes = 128u << 10; // the first request for a header: enough for today's
        constexpr size_t kHeaderLimit = 4u << 20;  // of a header; today's have up to 104 KB

        struct Handle
        {
            HINTERNET h = nullptr;
            ~Handle()
            {
                if (h) WinHttpCloseHandle(h);
            }
        };

        struct Reply
        {
            uint32_t status = 0; // 0: no answer, `error` says why
            std::wstring error;
            std::string body;
        };

        // GET, following redirects; the first `limit` bytes of the answer, asked for as a range when `range`. An answer
        // longer than that is cut off there.
        Reply Get(HINTERNET session, std::wstring const& url, size_t limit, bool range)
        {
            Reply r;
            auto failed = [&r] {
                r.status = 0;
                r.error = WinHttpErrorText(GetLastError());
                r.body.clear();
                return r;
            };
            URL_COMPONENTS uc{};
            uc.dwStructSize = sizeof(uc);
            wchar_t host[256]{}, path[2048]{};
            uc.lpszHostName = host;
            uc.dwHostNameLength = DWORD(std::size(host));
            uc.lpszUrlPath = path;
            uc.dwUrlPathLength = DWORD(std::size(path));
            if (!WinHttpCrackUrl(url.c_str(), 0, 0, &uc)) return failed();
            Handle connect{WinHttpConnect(session, host, uc.nPort, 0)};
            if (!connect.h) return failed();
            Handle request{WinHttpOpenRequest(connect.h, L"GET", path, nullptr, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES,
                                              uc.nScheme == INTERNET_SCHEME_HTTPS ? WINHTTP_FLAG_SECURE : 0)};
            if (!request.h) return failed();
            WinHttpSetTimeouts(request.h, 10000, 10000, 15000, 20000);
            std::wstring const header = range ? L"Range: bytes=0-" + std::to_wstring(limit - 1) : std::wstring();
            if (range) WinHttpAddRequestHeaders(request.h, header.c_str(), DWORD(-1), WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE);
            if (!WinHttpSendRequest(request.h, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0)) return failed();
            if (!WinHttpReceiveResponse(request.h, nullptr)) return failed();
            DWORD code = 0, codeBytes = sizeof(code);
            if (!WinHttpQueryHeaders(request.h, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX, &code,
                                     &codeBytes, WINHTTP_NO_HEADER_INDEX))
                return failed();
            char buffer[32768];
            while (r.body.size() < limit)
            {
                DWORD got = 0;
                DWORD const want = DWORD(std::min(sizeof(buffer), limit - r.body.size()));
                if (!WinHttpReadData(request.h, buffer, want, &got)) return failed();
                if (got == 0) break;
                r.body.append(buffer, got);
            }
            r.status = code;
            return r;
        }

        // A path of plain folder and file names that ends in .safetensors. Anything else on the page is left alone.
        bool PlainPath(std::string const& path)
        {
            if (path.size() > 200 || !path.ends_with(".safetensors")) return false;
            for (size_t at = 0; at <= path.size();)
            {
                size_t const end = std::min(path.find('/', at), path.size());
                std::string const part = path.substr(at, end - at);
                if (part.empty() || part.size() > 120 || part.front() == '.' || part.back() == '.') return false;
                for (char c : part)
                    if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-')) return false;
                // Names that are devices on Windows, whatever follows the point.
                std::string stem = part.substr(0, part.find('.'));
                for (char& c : stem) c = char(c >= 'a' && c <= 'z' ? c - 32 : c);
                for (char const* device : {"CON", "PRN", "AUX", "NUL"})
                    if (stem == device) return false;
                if (stem.size() == 4 && (stem.starts_with("COM") || stem.starts_with("LPT")) && stem[3] >= '0' && stem[3] <= '9') return false;
                at = end + 1;
            }
            return true;
        }

        bool IsSha256(std::string const& s)
        {
            return s.size() == 64 && std::all_of(s.begin(), s.end(), [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
        }

        struct Listed
        {
            std::string path, sha256;
            uint64_t bytes = 0;
            DownloadKind holds = DownloadKind::Signal; // of its folder
        };

        // The page's answer: an array of {"type": "file", "path": ..., "size": ..., "lfs": {"oid": <SHA-256>, "size": ...}}. Of it
        // the files of kFolders.
        bool ParseList(std::string const& text, std::vector<Listed>& out)
        {
            JsonValue root;
            if (!ParseJson(text, root) || root.type != JsonValue::Type::Array) return false;
            for (JsonValue const& item : root.items)
            {
                JsonValue const* const path = item.Find("path");
                JsonValue const* const oid = item.Path({"lfs", "oid"});
                JsonValue const* const size = item.Path({"lfs", "size"});
                if (!path || path->type != JsonValue::Type::String || !oid || oid->type != JsonValue::Type::String || !size ||
                    size->type != JsonValue::Type::Number)
                    continue;
                if (!PlainPath(path->string) || !IsSha256(oid->string) || !(size->number >= 16)) continue;
                for (PageFolder const& folder : kFolders)
                    if (path->string.starts_with(folder.path) && size->number <= double(folder.largest))
                        out.push_back({path->string, oid->string, uint64_t(size->number), folder.holds});
            }
            return true;
        }

        // A file of the listed size with only its beginning written (sparse: it takes no more space than that), gone with
        // this object: what identifies the files here can so read one that is not here.
        class HeaderFile
        {
        public:
            HeaderFile(std::string const& sha256, std::string const& bytes, uint64_t size)
            {
                wchar_t folder[MAX_PATH + 1]{};
                if (!GetTempPathW(DWORD(std::size(folder)), folder)) return;
                std::wstring const path = std::wstring(folder) + L"SRUpscale-" + std::to_wstring(GetCurrentProcessId()) + L"-" +
                                          std::wstring(sha256.begin(), sha256.begin() + 16) + L".safetensors";
                HANDLE const h = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_TEMPORARY, nullptr);
                if (h == INVALID_HANDLE_VALUE) return;
                m_path = path;
                DWORD done = 0;
                LARGE_INTEGER end{};
                end.QuadPart = LONGLONG(size);
                m_ok = DeviceIoControl(h, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &done, nullptr) &&
                       WriteFile(h, bytes.data(), DWORD(bytes.size()), &done, nullptr) && done == bytes.size() &&
                       SetFilePointerEx(h, end, nullptr, FILE_BEGIN) && SetEndOfFile(h);
                CloseHandle(h);
            }
            ~HeaderFile()
            {
                if (!m_path.empty()) DeleteFileW(m_path.c_str());
            }
            HeaderFile(HeaderFile const&) = delete;
            HeaderFile& operator=(HeaderFile const&) = delete;
            bool Ok() const { return m_ok; }
            std::wstring const& Path() const { return m_path; }

        private:
            std::wstring m_path;
            bool m_ok = false;
        };

        std::wstring Wide(char const* s)
        {
            int const n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
            std::wstring w(size_t(std::max(n, 1)) - 1, L'\0');
            if (n > 1) MultiByteToWideChar(CP_UTF8, 0, s, -1, w.data(), n);
            return w;
        }
    }

    ModelPage::ModelPage(std::wstring userAgent, std::wstring host) : m_userAgent(std::move(userAgent)), m_host(std::move(host)) {}

    // What a file is, from its header alone, with the code that lists the files here (Adapters, SelectionModel.h).
    ModelPage::Verdict ModelPage::Identify(EngineApi const& api, std::wstring const& path, PageFile& f)
    {
        std::string const kind = SafetensorsMetadata(path, "srup.kind");
        if (kind == "selection")
        {
            SelectionFile s;
            bool newer = false;
            if (!IdentifySelectionModel(path, s, &newer)) return newer ? Verdict::NeedsNewer : Verdict::Unusable;
            // Texts no longer than an adapter's.
            if (s.id.empty() || s.id.size() >= sizeof(srup_adapter_info::id) || s.name.empty() || s.name.size() >= sizeof(srup_adapter_info::name) ||
                s.description.size() >= sizeof(srup_adapter_info::description))
                return Verdict::Unusable;
            f.kind = DownloadKind::Selection;
            f.group = PageGroup::Selection;
            f.id = s.id;
            f.look = s.name;
            f.name = Wide(s.name.c_str());
            f.note = Wide(s.description.c_str());
            return Verdict::Usable;
        }
        if (kind != "signal" && kind != "adapter") // of an earlier method; or one of ours, of a kind made since
            return kind.empty() || kind == "colorize" || kind == "color-restore" ? Verdict::Unusable : Verdict::NeedsNewer;
        if (kind == "adapter") // a LoRA of an earlier method, which no newer version will use either
        {
            std::string const recipe = SafetensorsMetadata(path, "recipe");
            for (char const* const name : {"colorize-two-pass", "tone-fields", "restore-guided", "colorize-guided", "upscale-painted"})
                if (recipe.find("\"" + std::string(name) + "\"") != std::string::npos) return Verdict::Unusable;
        }
        srup_adapter_info info{};
        api.srup_adapter_info_init(&info);
        srup_status const st = api.srup_adapter_identify(path.c_str(), &info);
        if (st != SRUP_OK) return st == SRUP_E_UNSUPPORTED_SETTING ? Verdict::NeedsNewer : Verdict::Unusable;
        bool const signal = info.form == SRUP_ADAPTER_SIGNAL;
        if (!ReplacedBy(info.id).empty()) return Verdict::Unusable;
        if (info.kind == SRUP_ADAPTER_PAINT) f.group = signal ? PageGroup::Colors : PageGroup::Styles;
        else if (info.kind == SRUP_ADAPTER_TONE && signal) f.group = PageGroup::Tones;
        else return Verdict::Unusable; // a signal for the tiles, which comes with the application
        f.kind = signal ? DownloadKind::Signal : DownloadKind::Style;
        f.id = info.id;
        f.look = info.name;
        f.name = Wide(info.name);
        f.note = Wide(info.description);
        f.variant = info.variant;
        return Verdict::Usable;
    }

    PageListing ModelPage::Read(EngineApi const& api)
    {
        std::lock_guard<std::mutex> guard(m_lock);
        PageListing out;
        Handle session{WinHttpOpen(m_userAgent.c_str(), WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0)};
        if (!session.h) session.h = WinHttpOpen(m_userAgent.c_str(), WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
        if (!session.h)
        {
            out.error = WinHttpErrorText(GetLastError());
            return out;
        }
        auto failed = [&out](Reply const& r) {
            out.error = r.status ? L"HTTP " + std::to_wstring(r.status) : r.error;
            out.files.clear();
            return out;
        };
        Reply const list = Get(session.h, m_host + L"/api/models/" + kRepository + L"/tree/main?recursive=true", kListLimit, false);
        if (list.status != 200) return failed(list);
        std::vector<Listed> listed;
        if (!ParseList(list.body, listed))
        {
            out.error = WinHttpErrorText(ERROR_WINHTTP_INVALID_SERVER_RESPONSE);
            return out;
        }
        for (Listed const& l : listed)
        {
            auto known = m_known.find(l.sha256);
            std::wstring const url = m_host + L"/" + kRepository + L"/resolve/main/" + std::wstring(l.path.begin(), l.path.end());
            if (known == m_known.end())
            {
                // The header: its length (8 bytes, little-endian), then that much JSON.
                size_t want = size_t(std::min<uint64_t>(kFirstBytes, l.bytes));
                Reply head = Get(session.h, url, want, true);
                uint64_t length = 0;
                auto good = [&head] { return head.status == 200 || head.status == 206; };
                if (good() && head.body.size() >= 8) std::memcpy(&length, head.body.data(), 8);
                bool const plausible = length >= 2 && length <= kHeaderLimit && 8 + length <= l.bytes;
                if (good() && plausible && 8 + length > want)
                {
                    want = size_t(8 + length);
                    head = Get(session.h, url, want, true);
                }
                // No connection, or a server that is busy: no list rather than half of one. A file it does not give is left out.
                if (head.status == 0 || head.status == 429 || head.status >= 500) return failed(head);
                if (!good()) continue;
                Known k;
                if (plausible && head.body.size() >= 8 + length)
                {
                    head.body.resize(size_t(8 + length));
                    HeaderFile const file(l.sha256, head.body, l.bytes);
                    if (!file.Ok()) continue;
                    k.verdict = Identify(api, file.Path(), k.file);
                }
                known = m_known.emplace(l.sha256, std::move(k)).first;
            }
            if (known->second.verdict == Verdict::NeedsNewer) ++out.newer;
            if (known->second.verdict != Verdict::Usable) continue;
            PageFile f = known->second.file;
            if (f.kind != l.holds) continue; // in another's folder
            // There twice: once.
            if (std::any_of(out.files.begin(), out.files.end(), [&](PageFile const& o) { return o.id == f.id && o.variant == f.variant; })) continue;
            f.url = url;
            f.fileName = std::wstring(l.path.begin() + std::ptrdiff_t(l.path.find_last_of('/') + 1), l.path.end()); // npos + 1 = 0
            f.bytes = l.bytes;
            f.sha256 = l.sha256;
            out.files.push_back(std::move(f));
        }
        // The model at the end of the name, as in that list: not of a signal that is there for both, nor of the selection model,
        // which needs none.
        std::vector<PageFile> const& files = out.files;
        std::vector<bool> both;
        for (PageFile const& f : files)
            both.push_back(f.kind == DownloadKind::Signal && std::count_if(files.begin(), files.end(), [&](PageFile const& o) { return o.kind == f.kind && o.id == f.id; }) > 1);
        for (size_t i = 0; i < out.files.size(); ++i)
            if (!both[i] && out.files[i].kind != DownloadKind::Selection) out.files[i].name += Wide(ModelMark(out.files[i].variant));
        std::stable_sort(out.files.begin(), out.files.end(), [](PageFile const& a, PageFile const& b) {
            if (a.group != b.group) return a.group < b.group;
            if (a.group == PageGroup::Tones || a.group == PageGroup::Selection) return LaterVersion(a.id, b.id); // the latest first: it is the one to have
            return NameBefore(a.name, a.id, b.name, b.id); // as in the Color model list
        });
        out.ok = true;
        return out;
    }
}
