#include "pch.h" // for AppContext.h

#include "RemoteHost.h"

#include <shlobj.h>

#include <atomic>
#include <filesystem>
#include <iterator>
#include <memory>
#include <optional>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "AppContext.h"
#include "RemoteFake.h"
#include "SshLink.h"

namespace srup_app
{
    namespace fs = std::filesystem;

    namespace
    {
        // A key that does not stay in memory.
        struct Key
        {
            std::string text;

            Key() = default;
            Key(Key const&) = delete;
            Key& operator=(Key const&) = delete;
            ~Key() { Wipe(text); }

            static void Wipe(std::string& s)
            {
                s.resize(s.capacity()); // also what is behind its end
                SecureZeroMemory(s.data(), s.size());
                s.clear();
            }
        };

        // Nothing can be noted, so nothing is rented.
        class NoJournal : public VastJournal
        {
        public:
            NoJournal() : VastJournal(fs::path()) {}
            VastError Open() override { return {VastError::Kind::Journal, 0, "there is no folder for it"}; }
        };

        // A folder of this Windows user, for all copies of the application. Empty: Windows does not name the place.
        fs::path LocalFolder(wchar_t const* name)
        {
            static fs::path const local = [] {
                wchar_t* p = nullptr;
                fs::path folder;
                if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_LocalAppData, KF_FLAG_DEFAULT, nullptr, &p)) && p) folder = p;
                CoTaskMemFree(p);
                return folder;
            }();
            if (local.empty()) return {};
            return local / L"SRUpscale" / name;
        }

        // One for all copies: two of them cannot rent at once. The stand-in has its own, so that nothing made up hides or
        // replaces a real rental.
        fs::path RealJournalFolder() { return LocalFolder(L"rentals"); }
        fs::path JournalFolder() { return RemoteBackend() == RemoteMode::Test ? LocalFolder(L"rentals-test") : RealJournalFolder(); }

        bool HasRentals(fs::path const& folder)
        {
            if (folder.empty()) return false; // nothing could be noted
            // As VastJournal names them: "srup-", 16 digits of the install, "-" and 16 of the rental.
            constexpr std::wstring_view kBefore = L"srup-", kAfter = L".json";
            constexpr size_t kLength = 5 + 16 + 1 + 16 + 5;
            std::error_code ec;
            for (fs::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec))
            {
                std::wstring const name = it->path().filename().native();
                if (name.size() == kLength && name.starts_with(kBefore) && name.ends_with(kAfter)) return true;
            }
            return ec && ec != std::errc::no_such_file_or_directory;
        }

        RemoteFake::Script FakeScript()
        {
            wchar_t text[256] = {};
            DWORD const n = GetEnvironmentVariableW(L"SRUP_REMOTE_FAKE", text, DWORD(std::size(text)));
            std::string words;
            for (DWORD i = 0; i < n && n < std::size(text); ++i) words += text[i] < 0x80 ? static_cast<char>(text[i]) : '?';
            return RemoteFake::ReadScript(words);
        }

        void HostOfFake(RunHost& host, fs::path const& folder)
        {
            auto const fake = std::make_shared<RemoteFake>(FakeScript());
            host.transport = [fake] { return fake->Transport(); };
            host.ssh = [fake](std::string&) { return std::optional<RunSsh>(fake->Ssh()); };
            if (!folder.empty()) host.journal = fake->Journal(folder);
        }

        // From here on it is real money.
        void HostOfVast(RunHost& host, fs::path const& folder)
        {
            host.transport = []() -> std::unique_ptr<VastTransport> {
                Key key;
                if (LoadVastKey(key.text) != VastKeyState::Found) return nullptr;
                return std::make_unique<VastWinHttp>(key.text);
            };
            host.ssh = [root = fs::path(Ctx().homeDir)](std::string& problem) -> std::optional<RunSsh> {
                std::shared_ptr<SshKeys> const keys = SshKeys::Make(root, problem);
                if (!keys) return std::nullopt;
                RunSsh ssh;
                ssh.publicKey = keys->PublicKey();
                ssh.link = [keys](std::vector<VastSsh> const& addresses) -> std::unique_ptr<RemoteLink> {
                    return std::make_unique<SshLink>(keys, addresses);
                };
                return ssh;
            };
            if (!folder.empty()) host.journal = std::make_shared<VastJournal>(folder);
        }
    }

    RemoteMode RemoteBackend()
    {
        static RemoteMode const mode = [] {
            wchar_t text[16] = {};
            SetLastError(ERROR_SUCCESS);
            DWORD const n = GetEnvironmentVariableW(L"SRUP_REMOTE_BACKEND", text, DWORD(std::size(text)));
            DWORD const error = GetLastError();
            if (n == 0) return error == ERROR_SUCCESS || error == ERROR_ENVVAR_NOT_FOUND ? RemoteMode::Real : RemoteMode::Refused;
            return n < std::size(text) && std::wstring_view(text, n) == L"fake" ? RemoteMode::Test : RemoteMode::Refused;
        }();
        return mode;
    }

    bool RemoteImportFails()
    {
        if (RemoteBackend() != RemoteMode::Test) return false;
        static std::atomic<bool> next{FakeScript().nomemory};
        return next.exchange(false);
    }

    VastKeyState RemoteKey()
    {
        switch (RemoteBackend())
        {
        case RemoteMode::Real:
        {
            Key key;
            return LoadVastKey(key.text);
        }
        case RemoteMode::Test: return VastKeyState::Found;
        case RemoteMode::Refused: break;
        }
        return VastKeyState::None;
    }

    bool RemoteJournalHasRentals() { return HasRentals(JournalFolder()); }

    bool RemoteRealRentalNoted() { return RemoteBackend() != RemoteMode::Real && HasRentals(RealJournalFolder()); }

    fs::path RemoteRecordsFolder() { return LocalFolder(RemoteBackend() == RemoteMode::Test ? L"runs-test" : L"runs"); }

    void CleanRemoteLeftovers()
    {
        if (RemoteBackend() == RemoteMode::Real) CleanSshLeftovers(Ctx().homeDir);
    }

    RunHost MakeRemoteHost(std::function<void()> notify)
    {
        RunHost host;
        host.notify = std::move(notify);
        host.session.app = "SR Upscale " SRUP_VERSION_STRING;
        fs::path const folder = JournalFolder();
        switch (RemoteBackend())
        {
        case RemoteMode::Real: HostOfVast(host, folder); break;
        case RemoteMode::Test: HostOfFake(host, folder); break;
        case RemoteMode::Refused: break; // without a transport there is no key, and nothing is done
        }
        if (!host.journal) host.journal = std::make_shared<NoJournal>();
        if (RemoteBackend() != RemoteMode::Refused)
        {
            host.records = RemoteRecordsFolder();
            host.version = SRUP_VERSION_STRING;
            host.test = RemoteBackend() == RemoteMode::Test;
        }
        return host;
    }

    RemoteKeyTest TestRemoteKey(std::string given, VastStop const& stop)
    {
        Key key;
        key.text = given;
        Key::Wipe(given);
        RemoteKeyTest result;
        std::unique_ptr<VastTransport> transport;
        switch (RemoteBackend())
        {
        case RemoteMode::Real:
            if (key.text.empty() ? LoadVastKey(key.text) == VastKeyState::Found : CleanVastKey(key.text)) transport = std::make_unique<VastWinHttp>(key.text);
            break;
        case RemoteMode::Test: transport = RemoteFake(RemoteFake::Script{}).Transport(); break;
        case RemoteMode::Refused: break;
        }
        if (!transport)
        {
            result.error = {VastError::Kind::KeyRejected, 0, "there is no usable key"};
            return result;
        }
        VastSystemClock clock;
        VastJournal journal{fs::path()}; // the client wants one; TestKey does not use it, and it is never opened
        result.error = VastClient(*transport, clock, journal).TestKey(result.account, stop);
        return result;
    }
}
