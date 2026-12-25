// Tests of the connection to a rented machine (SshLink.cpp). ssh.exe is played by this program itself, started again with
// "--fake-ssh": it echoes, floods, hangs or ends as told. Where Windows has the OpenSSH client and server, the real ones are
// used as well: an sshd started as an ordinary process on 127.0.0.1, which lets in only the user running the tests. What was
// left out is printed as "NOT TESTED".
#include <winsock2.h>
#include <ws2tcpip.h>

#include <windows.h>
#include <aclapi.h>
#include <sddl.h>
#include <shellapi.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "SshLink.h"
#include "test.h"

using namespace srup_app;
namespace fs = std::filesystem;
using Failure = RemoteLink::Failure;
using Clock = std::chrono::steady_clock;

namespace
{
    // ---- the stand-in for ssh.exe, ssh-keygen.exe and the program on the machine ------------------------------------

    std::string Narrow(std::wstring const& w)
    {
        int const n = WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), nullptr, 0, nullptr, nullptr);
        std::string s(size_t(n), '\0');
        WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), s.data(), n, nullptr, nullptr);
        return s;
    }

    // With an OVERLAPPED they work on both kinds of handles: sshd gives its programs overlapped pipes.
    size_t Take(HANDLE h, void* into, size_t size)
    {
        for (;;)
        {
            OVERLAPPED o{};
            o.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            DWORD n = 0;
            BOOL ok = ReadFile(h, into, DWORD(size), nullptr, &o);
            if (ok || GetLastError() == ERROR_IO_PENDING) ok = GetOverlappedResult(h, &o, &n, TRUE);
            CloseHandle(o.hEvent);
            if (!ok || n) return ok ? n : 0;
        }
    }

    bool Put(HANDLE h, void const* from, size_t size)
    {
        auto const* p = static_cast<char const*>(from);
        while (size)
        {
            OVERLAPPED o{};
            o.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            DWORD n = 0;
            BOOL ok = WriteFile(h, p, DWORD(size), nullptr, &o);
            if (ok || GetLastError() == ERROR_IO_PENDING) ok = GetOverlappedResult(h, &o, &n, TRUE);
            CloseHandle(o.hEvent);
            if (!ok) return false;
            p += n;
            size -= n;
        }
        return true;
    }

    std::wstring Self()
    {
        wchar_t path[2048] = {};
        GetModuleFileNameW(nullptr, path, 2048);
        return path;
    }

    // Bytes that can be made again at any place: every value, CR LF and 0x1A among them.
    void Fill(std::vector<uint8_t>& block, uint64_t number)
    {
        uint64_t x = number * 0x9E3779B97F4A7C15ull + 1;
        for (size_t i = 0; i + 8 <= block.size(); i += 8)
        {
            x ^= x << 13, x ^= x >> 7, x ^= x << 17;
            std::memcpy(block.data() + i, &x, 8);
        }
    }

    constexpr size_t kBlock = 64 << 10;

    void WriteFile8(fs::path const& path, std::string const& text) { std::ofstream(path, std::ios::binary) << text; }

    void Echo(HANDLE in, HANDLE out)
    {
        std::vector<char> buffer(256 << 10);
        while (size_t const n = Take(in, buffer.data(), buffer.size()))
            if (!Put(out, buffer.data(), n)) break;
    }

    [[noreturn]] void Fake(std::vector<std::string> const& a)
    {
        HANDLE const in = GetStdHandle(STD_INPUT_HANDLE), out = GetStdHandle(STD_OUTPUT_HANDLE), err = GetStdHandle(STD_ERROR_HANDLE);
        auto const say = [](HANDLE h, std::string const& s) { Put(h, s.data(), s.size()); };
        std::string mode = a.size() > 2 ? a[2] : "";
        int exitCode = 0;
        if (a[1] == "-q") // ssh-keygen
        {
            WriteFile8("key", "the private key\n");
            WriteFile8("key.pub", "ssh-ed25519 AAAAFAKE sr-upscale\r\n");
            ExitProcess(0);
        }
        if (mode == "port") // what happens depends on the address
        {
            std::string port;
            for (size_t i = 3; i + 1 < a.size(); ++i)
                if (a[i] == "-p") port = a[i + 1];
            bool const known = GetFileAttributesW(L"known_hosts") != INVALID_FILE_ATTRIBUTES;
            mode = port == "1" || (port == "4" && known) ? "refused" : port == "3" ? "changed" : "echo";
        }
        if (mode == "pipe") Echo(in, out); // on the machine
        if (mode == "sink")
        {
            std::vector<char> buffer(256 << 10);
            uint64_t left = std::stoull(a[3]);
            for (size_t n; left && (n = Take(in, buffer.data(), buffer.size())) != 0;) left -= n;
            say(out, "ok");
        }
        if (mode == "source")
        {
            std::vector<uint8_t> block(kBlock);
            for (uint64_t i = 0; i < std::stoull(a[3]) / kBlock; ++i)
            {
                Fill(block, i);
                if (!Put(out, block.data(), block.size())) break;
            }
        }
        if (mode == "exit" || mode == "authexit")
        {
            if (mode == "authexit") WriteFile8("known_hosts", "machine key");
            say(err, a[4]);
            exitCode = std::stoi(a[3]);
        }
        if (mode == "refused")
        {
            say(err, "ssh: connect to host x port 1: Connection refused\r\n");
            exitCode = 255;
        }
        if (mode == "changed")
        {
            say(err, "@@@@@@@\r\nHost key verification failed.\r\n");
            exitCode = 255;
        }
        if (mode == "unnoted") say(out, "x"), Sleep(INFINITE);
        if (mode == "echo" || mode == "flood" || mode == "floodexit")
        {
            if (mode != "floodexit") WriteFile8("known_hosts", "machine key");
            std::thread noise;
            if (mode != "echo")
                noise = std::thread([&] {
                    std::string junk(100000, 'x'); // a line without end, then many short ones
                    for (int i = 0; i < 100; ++i) say(err, junk);
                    for (int i = 0; i < 100000; ++i) say(err, "\x1b[31mline\x07 " + std::to_string(i) + "\n");
                    say(err, "last \xff\xc3\xa9\n");
                });
            if (mode == "floodexit") exitCode = 255;
            else Echo(in, out);
            if (noise.joinable()) noise.join();
        }
        if (mode == "arguments")
        {
            WriteFile8("known_hosts", "machine key");
            std::string text;
            for (size_t i = 3; i < a.size(); ++i) text += a[i] + "\n";
            for (wchar_t const* name : {L"SSH_ASKPASS", L"SSH_AUTH_SOCK", L"c28fc6f98a2c44abbbd89d6a3037d0d9_POSIX_FD_STATE", L"SRUP_KEPT"})
                text += GetEnvironmentVariableW(name, nullptr, 0) ? "set\n" : "none\n";
            say(out, text + "end\n");
        }
        if (mode == "hang") // with a child of its own
        {
            WriteFile8("known_hosts", "machine key");
            STARTUPINFOW s{};
            s.cb = sizeof(s);
            PROCESS_INFORMATION p{};
            std::wstring line = L"\"" + Self() + L"\" --fake-ssh sleep";
            CreateProcessW(Self().c_str(), line.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &s, &p);
            say(out, std::to_string(GetCurrentProcessId()) + " " + std::to_string(p.dwProcessId) + "\n");
            Sleep(INFINITE);
        }
        if (mode == "sleep") Sleep(INFINITE);
        if (mode == "app") // an application that starts a hanging ssh and crashes
        {
            WriteFile8("known_hosts", "machine key");
            SshTest test;
            test.ssh = test.keygen = Self();
            test.before = {"--fake-ssh", "hang"};
            test.local = fs::path(std::u8string(a[3].begin(), a[3].end()));
            std::string problem;
            SshLink link(SshKeys::Make(test.local, problem, test), {{"h", 1}}, test);
            auto const pipe = link.Connect({});
            uint8_t buffer[100];
            size_t const n = pipe ? pipe->Read(buffer) : 0;
            Put(out, buffer, n);
            TerminateProcess(GetCurrentProcess(), 1);
        }
        ExitProcess(UINT(exitCode));
    }

    bool const g_notFake = [] {
        int n = 0;
        wchar_t** const w = CommandLineToArgvW(GetCommandLineW(), &n);
        std::vector<std::string> a;
        for (int i = 0; i < n; ++i) a.push_back(Narrow(w[i]));
        LocalFree(w);
        if (a.size() > 1 && (a[1] == "--fake-ssh" || a[1] == "-q")) Fake(a);
        return true;
    }();

    // ---- helpers -------------------------------------------------------------------------------------------------

    bool IsWine() { return GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "wine_get_version") != nullptr; }

    std::wstring OpenSsh(wchar_t const* name)
    {
        wchar_t system[MAX_PATH] = {};
        GetSystemDirectoryW(system, MAX_PATH);
        std::wstring const path = std::wstring(system) + L"\\OpenSSH\\" + name;
        return GetFileAttributesW(path.c_str()) == INVALID_FILE_ATTRIBUTES ? L"" : path;
    }

    // A folder whose every new file could be read and changed by everyone, with a name that is hard to pass on.
    struct Folder
    {
        fs::path path = fs::temp_directory_path() / (L"srup ssh \u00FC\u6F22 %TEMP% " + std::to_wstring(GetCurrentProcessId()));
        Folder()
        {
            fs::remove_all(path);
            void* d = nullptr;
            ConvertStringSecurityDescriptorToSecurityDescriptorW(L"D:(A;OICI;FA;;;WD)(A;OICI;FA;;;AU)(A;OICI;FA;;;BU)", SDDL_REVISION_1, &d, nullptr);
            SECURITY_ATTRIBUTES s{sizeof(s), d, FALSE};
            CHECK(CreateDirectoryW(path.c_str(), &s));
            LocalFree(d);
        }
        ~Folder()
        {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
        size_t Count() const { return size_t(std::distance(fs::directory_iterator(path), fs::directory_iterator())); }
    };

    SshTest FakeSsh(Folder const& folder, std::vector<std::string> mode)
    {
        SshTest t;
        t.ssh = Self();
        if (OpenSsh(L"ssh-keygen.exe").empty()) t.keygen = Self();
        t.before = std::move(mode);
        t.before.insert(t.before.begin(), "--fake-ssh");
        t.local = folder.path / L"local";
        return t;
    }

    std::shared_ptr<SshKeys> Keys(Folder const& folder, SshTest const& test)
    {
        std::string problem;
        auto keys = SshKeys::Make(folder.path, problem, test);
        CHECK(keys);
        if (!keys) std::printf("  %s\n", problem.c_str());
        return keys;
    }

    std::string ReadAll(RemotePipe& pipe)
    {
        std::string s;
        uint8_t buffer[4096];
        while (size_t const n = pipe.Read(buffer)) s.append(reinterpret_cast<char*>(buffer), n);
        return s;
    }

    std::string ReadLine(RemotePipe& pipe)
    {
        std::string s;
        for (uint8_t c; pipe.Read({&c, 1}) && c != '\n';) s += char(c);
        return s;
    }

    bool Text(RemotePipe& pipe, std::string const& s) { return pipe.Write({reinterpret_cast<uint8_t const*>(s.data()), s.size()}); }

    bool Eventually(std::function<bool()> const& what)
    {
        for (int i = 0; i < 200; ++i, Sleep(25))
            if (what()) return true;
        return false;
    }

    bool Runs(DWORD id)
    {
        HANDLE const p = OpenProcess(SYNCHRONIZE, FALSE, id);
        bool const runs = p && WaitForSingleObject(p, 0) == WAIT_TIMEOUT;
        if (p) CloseHandle(p);
        return runs;
    }

    double Since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

    // Sends `total` bytes through an echo while it checks what comes back.
    void BothWays(RemotePipe& pipe, uint64_t total)
    {
        std::thread writer([&] {
            std::vector<uint8_t> block(kBlock);
            for (uint64_t i = 0; i < total / kBlock; ++i)
            {
                Fill(block, i);
                if (!pipe.Write(block)) return;
            }
        });
        std::vector<uint8_t> got(kBlock), expected(kBlock);
        bool same = true;
        uint64_t blocks = 0;
        for (; same && blocks < total / kBlock; ++blocks)
        {
            size_t have = 0;
            while (have < kBlock)
            {
                size_t const n = pipe.Read({got.data() + have, kBlock - have});
                if (!n) break;
                have += n;
            }
            Fill(expected, blocks);
            same = have == kBlock && got == expected;
        }
        CHECK(same);
        if (!same) pipe.Close();
        writer.join();
    }
}

// ---- parts ---------------------------------------------------------------------------------------------------------

TEST(SshLinkQuotesArguments)
{
    std::vector<std::wstring> const all = {L"", L"a", L"a b", L"a\"b", L"a\\", L"a b\\", L"a\\\"b",
                                           L"\\\\s\\x y\\\\", L"\"", L"tab\there", L"\u00FC %PATH% ^&|"};
    std::wstring line = L"program";
    for (auto const& a : all) line += L" " + QuoteArgument(a);
    int n = 0;
    wchar_t** const parsed = CommandLineToArgvW(line.c_str(), &n);
    CHECK(n == int(all.size()) + 1);
    for (int i = 1; i < n && i <= int(all.size()); ++i) CHECK(parsed[i] == all[size_t(i) - 1]);
    LocalFree(parsed);
}

TEST(SshLinkRefusesHostileAddresses)
{
    for (char const* good : {"203.0.113.7", "ssh4.vast.ai", "2001:db8::1", "::1"}) CHECK(UsableSshAddress({good, 22}));
    for (char const* bad : {"", "-oProxyCommand=calc", "a b", "a\"b", "a@b", "a%h", "a/b", "a\n", "[::1]", ".a", "a\\b", "\xc3\xbc"})
        CHECK(!UsableSshAddress({bad, 22}));
    for (int port : {0, -1, 65536}) CHECK(!UsableSshAddress({"a", port}));

    Folder folder;
    SshTest const test = FakeSsh(folder, {"echo"});
    SshLink link(Keys(folder, test), {{"-oProxyCommand=calc", 22}, {"a", 0}}, test);
    CHECK(!link.Connect({}));
    CHECK(link.LastFailure() == Failure::NotReady && !link.LastProblem().empty());
}

TEST(SshLinkTellsFailuresApart)
{
    using L = std::vector<std::string>;
    CHECK(SshFailure(255, L{"@@@", "Host key verification failed."}) == Failure::HostKey);
    CHECK(SshFailure(255, L{"root@1.2.3.4: Permission denied (publickey)."}) == Failure::Rejected);
    CHECK(SshFailure(255, L{"Load key \"key\": bad permissions", "root@1.2.3.4: Permission denied (publickey)."}) == Failure::NoProgram);
    CHECK(SshFailure(255, L{"command-line: line 0: Bad configuration option: foo"}) == Failure::NoProgram);
    CHECK(SshFailure(255, L{"command-line line 0: unsupported option \"accept-new\"."}) == Failure::NoProgram);
    CHECK(SshFailure(0xC0000135, L{}) == Failure::NoProgram);
    for (char const* s : {"ssh: connect to host 1.2.3.4 port 22: Connection refused", "ssh: connect to host 1.2.3.4 port 22: Connection timed out",
                          "kex_exchange_identification: read: Connection reset", "ssh: Could not resolve hostname x: No such host is known.",
                          "Welcome to vast.ai. If authentication fails, try again after a few seconds, and double check your ssh key."})
        CHECK(SshFailure(255, L{s}) == Failure::NotReady);
    CHECK(SshFailure(1, L{"srup-worker: cannot connect to /run/srup/worker.sock: No such file or directory"}) == Failure::NotReady);
    CHECK(SshFailure(1, L{"Host key verification failed."}) == Failure::NotReady); // said by the machine, not by ssh

    CHECK(CleanSshLine("a\x1b[31mb\x07\tc\r") == "a [31mb c");
    CHECK(CleanSshLine("\xc3\xa9\xe2\x80\xae\xc2\x9b!") == "\xc3\xa9 !");
}

// ---- the key pair ---------------------------------------------------------------------------------------------------

TEST(SshLinkKeysArePrivateAndDeleted)
{
    Folder folder;
    SshTest const test = FakeSsh(folder, {"echo"});
    auto keys = Keys(folder, test);
    if (!keys) return;
    std::string const pub = keys->PublicKey();
    CHECK(pub.starts_with("ssh-ed25519 AAAA") && pub.ends_with(" sr-upscale") && pub.find('\n') == std::string::npos);
    CHECK(keys->Folder().parent_path() == test.local); // not beside the program, which may be synced

    HANDLE token = nullptr;
    OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token);
    alignas(TOKEN_USER) uint8_t user[256];
    DWORD bytes = 0;
    CHECK(GetTokenInformation(token, TokenUser, user, sizeof(user), &bytes));
    CloseHandle(token);
    for (fs::path const& p : {keys->Folder(), keys->Folder() / "key"})
    {
        PACL list = nullptr;
        PSECURITY_DESCRIPTOR d = nullptr;
        CHECK(GetNamedSecurityInfoW(p.c_str(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, &list, nullptr, &d) == ERROR_SUCCESS);
        CHECK(list && list->AceCount >= 1);
        for (DWORD i = 0; list && i < list->AceCount; ++i)
        {
            void* ace = nullptr;
            GetAce(list, i, &ace);
            PSID const sid = &static_cast<ACCESS_ALLOWED_ACE*>(ace)->SidStart;
            // Wine makes the list up from the Unix rights, and adds the system.
            CHECK(EqualSid(sid, reinterpret_cast<TOKEN_USER*>(user)->User.Sid) || (IsWine() && IsWellKnownSid(sid, WinLocalSystemSid)));
        }
        SECURITY_DESCRIPTOR_CONTROL control = 0;
        DWORD revision = 0;
        GetSecurityDescriptorControl(d, &control, &revision);
        if (!IsWine()) CHECK(control & SE_DACL_PROTECTED);
        LocalFree(d);
    }

    // A second pair does not disturb the first, and cleaning up leaves both alone while they are in use.
    auto const second = Keys(folder, test);
    CHECK(second && second->Folder() != keys->Folder());
    CleanSshLeftovers(folder.path, test);
    CHECK(fs::exists(keys->Folder() / "key") && fs::exists(second->Folder() / "key.pub"));
    fs::path const gone = keys->Folder();
    keys.reset();
    CHECK(!fs::exists(gone) && fs::exists(second->Folder()));
}

TEST(SshLinkKeysGoElsewhereWithoutRights)
{
    Folder folder;
    SshTest const test = FakeSsh(folder, {"echo"});
    std::string problem;
    // No drive with rights, no path of its own, too long for ssh.
    for (fs::path const& local : {fs::path(L"\\\\127.0.0.1\\none\\x"), fs::path(L"relative"), folder.path / std::wstring(200, L'x')})
    {
        SshTest other = test;
        other.local = local;
        auto const keys = SshKeys::Make(folder.path, problem, other);
        CHECK(keys && keys->Folder().parent_path() == folder.path && problem.empty());
    }
    CHECK(folder.Count() == 0);
    CHECK(SshKeys::Make({}, problem, test)); // nor is one needed
    SshTest none = test;
    none.keygen = folder.path / L"missing.exe";
    CHECK(!SshKeys::Make(folder.path, problem, none) && !problem.empty());
    CHECK(folder.Count() == 1); // only "local": nothing is left of a failure
}

TEST(SshLinkCleansOnlyItsOwn)
{
    Folder folder;
    SshTest const test = FakeSsh(folder, {"echo"});
    auto const make = [&](std::wstring const& name, std::vector<char const*> files) {
        fs::path const p = folder.path / name;
        fs::create_directories(p);
        for (char const* f : files) WriteFile8(p / f, "x");
        return p;
    };
    fs::path const old = make(L"srup-ssh-0123456789abcdef", {"key", "key.pub", "known_hosts"});
    fs::path const mixed = make(L"srup-ssh-1123456789abcdef", {"key", "holiday.jpg"});
    std::vector<fs::path> const foreign = {make(L"srup-ssh-", {"key"}), make(L"srup-ssh-0123456789ABCDEF0", {"key"}),
                                           make(L"srup-ssh-backup-of-mine", {"key"}), make(L"other", {"key", "known_hosts"})};
    WriteFile8(folder.path / L"srup-ssh-2123456789abcdef", "a file");
    CleanSshLeftovers(folder.path, test);
    CHECK(!fs::exists(old));
    CHECK(fs::exists(mixed / "holiday.jpg") && !fs::exists(mixed / "key"));
    for (fs::path const& f : foreign) CHECK(fs::exists(f / "key"));
    CHECK(fs::exists(folder.path / L"srup-ssh-2123456789abcdef"));
}

// ---- the pipe -------------------------------------------------------------------------------------------------------

TEST(SshLinkPassesArguments)
{
    Folder folder;
    SshTest test = FakeSsh(folder, {"arguments"});
    SetEnvironmentVariableW(L"SSH_ASKPASS", L"x");
    SetEnvironmentVariableW(L"SSH_AUTH_SOCK", L"x");
    SetEnvironmentVariableW(L"c28fc6f98a2c44abbbd89d6a3037d0d9_POSIX_FD_STATE", L"x");
    SetEnvironmentVariableW(L"SRUP_KEPT", L"x");
    SshLink link(Keys(folder, test), {{"203.0.113.7", 40022}}, test);
    auto const pipe = link.Connect({});
    std::string const text = pipe ? ReadAll(*pipe) : "";
    for (wchar_t const* name : {L"SSH_ASKPASS", L"SSH_AUTH_SOCK", L"c28fc6f98a2c44abbbd89d6a3037d0d9_POSIX_FD_STATE", L"SRUP_KEPT"})
        SetEnvironmentVariableW(name, nullptr);

    CHECK(text.starts_with("-F\nnone\n-T\n-i\nkey\n-p\n40022\n-l\nroot\n-o\n"));
    CHECK(text.find("\n-o\nStrictHostKeyChecking=accept-new\n203.0.113.7\n"
                    "/opt/srup/bin/srup-worker connect --socket /run/srup/worker.sock\n") != std::string::npos);
    CHECK(text.ends_with("\nnone\nnone\nnone\nset\nend\n"));
    CHECK(link.LastFailure() == Failure::None);
    // The machine has shown its key: no other from now on.
    auto const again = link.Connect({});
    CHECK(again && ReadAll(*again).find("\n-o\nStrictHostKeyChecking=yes\n") != std::string::npos);
}

TEST(SshLinkCarriesAnyBytes)
{
    Folder folder;
    SshTest const test = FakeSsh(folder, {"flood"});
    SshLink link(Keys(folder, test), {{"h", 1}}, test);
    auto const pipe = link.Connect({});
    CHECK(pipe);
    if (!pipe) return;
    std::string const text = "\r\n\n\r\x1a\x04\x03~.\r\n~.\n" + std::string(3, '\0') + "\xff";
    CHECK(Text(*pipe, text));
    std::string back(text.size(), ' ');
    for (size_t have = 0; have < back.size();)
    {
        size_t const n = pipe->Read({reinterpret_cast<uint8_t*>(back.data()) + have, back.size() - have});
        if (!n) break;
        have += n;
    }
    CHECK(back == text);
    BothWays(*pipe, 100 << 20); // while 11 MB of errors come in
    CHECK(pipe->Problem().empty());
    // The end of the input ends the echo; what ssh said until then is kept short.
    pipe->Close();
    CHECK(pipe->Problem().empty());
    CHECK(!Text(*pipe, "x"));
    CHECK(link.LastFailure() == Failure::None);
}

TEST(SshLinkCloseEndsBlockedCalls)
{
    Folder folder;
    SshTest const test = FakeSsh(folder, {"hang"});
    SshLink link(Keys(folder, test), {{"h", 1}}, test);
    auto const pipe = link.Connect({});
    CHECK(pipe);
    if (!pipe) return;
    std::string const ids = ReadLine(*pipe);
    DWORD const child = std::stoul("0" + ids), grandchild = std::stoul("0" + ids.substr(ids.find(' ') + 1));
    CHECK(Runs(child) && Runs(grandchild));

    std::atomic<int> back{0};
    std::thread reader([&] {
        uint8_t b[10];
        CHECK(pipe->Read(b) == 0);
        ++back;
    });
    std::thread writer([&] {
        CHECK(!pipe->Write(std::vector<uint8_t>(10 << 20)));
        ++back;
    });
    Sleep(300);
    CHECK(back == 0);
    auto const start = Clock::now();
    std::thread closer([&] { pipe->Close(); });
    pipe->Close();
    reader.join();
    writer.join();
    closer.join();
    CHECK(Since(start) < 3);
    CHECK(Eventually([&] { return !Runs(child) && !Runs(grandchild); }));
    uint8_t b[10];
    CHECK(pipe->Read(b) == 0);
}

TEST(SshLinkEndsWithACrash)
{
    Folder folder;
    SshTest const test = FakeSsh(folder, {"app", Narrow(folder.path / L"crashed")});
    SshLink link(Keys(folder, test), {{"h", 1}}, test);
    auto const app = link.Connect({});
    CHECK(app);
    if (!app) return;
    std::string const ids = ReadLine(*app);
    CHECK(ids.find(' ') != std::string::npos);
    DWORD const child = std::stoul("0" + ids), grandchild = std::stoul("0" + ids.substr(ids.find(' ') + 1));
    CHECK(Eventually([&] { return !Runs(child) && !Runs(grandchild); }));
    CHECK(fs::exists(folder.path / L"crashed") && !fs::is_empty(folder.path / L"crashed"));
    CleanSshLeftovers(folder.path / L"crashed", test);
    CHECK(fs::is_empty(folder.path / L"crashed"));
}

TEST(SshLinkSaysWhyItEnded)
{
    Folder folder;
    auto const keys = Keys(folder, FakeSsh(folder, {}));
    auto const end = [&](std::vector<std::string> mode, std::string& problem) {
        SshTest const test = FakeSsh(folder, std::move(mode));
        SshLink link(keys, {{"h", 1}}, test);
        auto const pipe = link.Connect({});
        CHECK(pipe && ReadAll(*pipe).empty());
        problem = pipe ? pipe->Problem() : "";
        CHECK(problem == link.LastProblem());
        return link.LastFailure();
    };
    std::string problem;
    CHECK(end({"exit", "255", "Warning: Permanently added 'x'\r\nroot@h: Permission denied (publickey).\r\n"}, problem) == Failure::Rejected);
    CHECK(problem == "root@h: Permission denied (publickey).");
    CHECK(end({"exit", "255", "ssh: connect to host h port 1: Connection timed out"}, problem) == Failure::NotReady);
    CHECK(end({"exit", "255", "command-line: line 0: Bad configuration option: x\n"}, problem) == Failure::NoProgram);
    CHECK(end({"exit", "1", "Welcome to vast.ai.\nHave fun!\nsrup-worker: cannot connect to /run/srup/worker.sock\n"}, problem) == Failure::NotReady);
    CHECK(problem == "srup-worker: cannot connect to /run/srup/worker.sock");
    CHECK(end({"exit", "7", ""}, problem) == Failure::NotReady && problem.find('7') != std::string::npos);
    CHECK(end({"floodexit"}, problem) == Failure::NotReady);
    CHECK(problem == "[31mline  99998\n[31mline  99999\nlast \xef\xbf\xbd\xc3\xa9");
    CHECK(end({"unnoted"}, problem) == Failure::NotReady && problem.find("noted") != std::string::npos);

    SshTest missing = FakeSsh(folder, {"echo"});
    missing.ssh = folder.path / L"missing.exe";
    SshLink link(keys, {{"h", 1}}, missing);
    CHECK(!link.Connect({}) && link.LastFailure() == Failure::NoProgram && !link.LastProblem().empty());
    std::atomic<bool> stop{true};
    CHECK(!link.Connect(stop) && link.LastFailure() == Failure::Cancelled);
}

TEST(SshLinkChoosesTheAddress)
{
    Folder folder;
    SshTest const test = FakeSsh(folder, {"port"}); // port 1: refused, 2: works, 3: another host key, 4: works once
    auto const attempt = [](SshLink& link) {
        auto const pipe = link.Connect({});
        uint8_t b[1];
        if (pipe) Text(*pipe, "x");
        if (pipe) (void)pipe->Read(b);
        return link.LastFailure();
    };
    {
        SshLink link(Keys(folder, test), {{"h", 1}, {"h", 2}}, test);
        CHECK(attempt(link) == Failure::NotReady); // the direct way
        CHECK(attempt(link) == Failure::None);     // the other
        CHECK(attempt(link) == Failure::None);     // which is kept
    }
    {
        // The machine is known from its first address. Something else at the second one is no reason to give it up, but is
        // not tried again.
        SshLink link(Keys(folder, test), {{"h", 4}, {"h", 3}}, test);
        CHECK(attempt(link) == Failure::None);
        CHECK(attempt(link) == Failure::NotReady);
        CHECK(attempt(link) == Failure::NotReady && link.LastProblem().find("key") != std::string::npos);
        for (int i = 0; i < 2; ++i) CHECK(attempt(link) == Failure::NotReady && link.LastProblem().find("refused") != std::string::npos);
    }
    {
        SshLink link(Keys(folder, test), {{"h", 3}}, test);
        CHECK(attempt(link) == Failure::HostKey);
    }
}

TEST(SshLinkLeaksNothing)
{
    Folder folder;
    SshTest const test = FakeSsh(folder, {"echo"});
    auto const rounds = [&](int n) {
        for (int i = 0; i < n; ++i)
        {
            SshLink link(Keys(folder, test), {{"h", 1}}, test);
            auto const pipe = link.Connect({});
            uint8_t b[1];
            CHECK(pipe && Text(*pipe, "x") && pipe->Read(b) == 1);
        }
        DWORD count = 0;
        GetProcessHandleCount(GetCurrentProcess(), &count);
        return count;
    };
    DWORD const before = rounds(5), after = rounds(25);
    CHECK(after <= before + 3);
    if (after > before + 3) std::printf("  %lu handles, then %lu\n", before, after);
    CHECK(fs::is_empty(test.local) && folder.Count() == 1);
}

// ---- Windows' own OpenSSH -------------------------------------------------------------------------------------------

namespace
{
    uint16_t FreePort()
    {
        SOCKET const s = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        int size = sizeof(a);
        bind(s, reinterpret_cast<sockaddr*>(&a), size);
        getsockname(s, reinterpret_cast<sockaddr*>(&a), &size);
        closesocket(s);
        return ntohs(a.sin_port);
    }

    bool AnswersSsh(uint16_t port)
    {
        SOCKET const s = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons(port);
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        char text[4] = {};
        DWORD const wait = 3000;
        setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<char const*>(&wait), sizeof(wait));
        bool const yes = connect(s, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0 && recv(s, text, 4, 0) == 4 && std::memcmp(text, "SSH-", 4) == 0;
        closesocket(s);
        return yes;
    }

    // sshd.exe with a host key of its own, ended with this object.
    struct Sshd
    {
        HANDLE job = CreateJobObjectW(nullptr, nullptr);
        PROCESS_INFORMATION process{};
        fs::path log;
        bool answers = false;

        Sshd(fs::path const& dir, std::string const& name, uint16_t port, SshKeys const& hostKey, std::string const& allowed)
        {
            log = dir / (name + ".log");
            auto const text = [](fs::path const& p) {
                std::u8string const u = p.generic_u8string();
                return "\"" + std::string(u.begin(), u.end()) + "\"";
            };
            WriteFile8(dir / (name + ".keys"), allowed + "\n");
            WriteFile8(dir / (name + ".conf"), "Port " + std::to_string(port) + "\nListenAddress 127.0.0.1\nHostKey " + text(hostKey.Folder() / "key") +
                                                   "\nAuthorizedKeysFile " + text(dir / (name + ".keys")) + "\nPidFile none\nStrictModes no\nLogLevel DEBUG\n" +
                                                   "PasswordAuthentication no\nPubkeyAuthentication yes\n");
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof(limits));
            std::wstring const program = OpenSsh(L"sshd.exe");
            std::wstring line = QuoteArgument(program) + L" -D -f " + QuoteArgument(dir / (name + ".conf")) + L" -E " + QuoteArgument(log);
            STARTUPINFOW s{};
            s.cb = sizeof(s);
            if (!CreateProcessW(program.c_str(), line.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW | CREATE_SUSPENDED, nullptr, nullptr, &s, &process))
                return;
            AssignProcessToJobObject(job, process.hProcess);
            ResumeThread(process.hThread);
            answers = Eventually([&] { return AnswersSsh(port) || !Runs(process.dwProcessId); }) && Runs(process.dwProcessId);
        }
        ~Sshd()
        {
            TerminateJobObject(job, 1);
            WaitForSingleObject(process.hProcess, 5000);
            CloseHandle(job);
            CloseHandle(process.hThread);
            CloseHandle(process.hProcess);
        }
        void PrintLog() const
        {
            std::ifstream f(log, std::ios::binary);
            std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            std::printf("  ---- the end of sshd's log ----\n%s\n  ----\n", s.substr(s.size() > 6000 ? s.size() - 6000 : 0).c_str());
        }
    };
}

TEST(SshLinkRealClient)
{
    if (OpenSsh(L"ssh.exe").empty() || OpenSsh(L"ssh-keygen.exe").empty())
    {
        std::printf("  NOT TESTED: Windows' ssh.exe is not here\n");
        return;
    }
    std::string const version = SshVersion();
    std::printf("  %s\n", version.c_str());
    CHECK(version.starts_with("OpenSSH"));
    WSADATA data;
    WSAStartup(MAKEWORD(2, 2), &data);
    Folder folder;
    auto const keys = Keys(folder, {});
    auto const end = [&](VastSsh const& address, SshTest const& test) {
        SshLink link(keys, {address}, test);
        auto const pipe = link.Connect({});
        CHECK(pipe && ReadAll(*pipe).empty());
        if (pipe) std::printf("  %s\n", pipe->Problem().c_str());
        return link.LastFailure();
    };
    SshTest unknown;
    unknown.before = {"-o", "NoSuchOption=1"};
    CHECK(end({"127.0.0.1", FreePort()}, {}) == Failure::NotReady);
    CHECK(end({"no-such-host.invalid", 22}, {}) == Failure::NotReady);
    CHECK(end({"127.0.0.1", FreePort()}, unknown) == Failure::NoProgram);
    WSACleanup();
}

TEST(SshLinkRealServer)
{
    if (OpenSsh(L"ssh.exe").empty() || OpenSsh(L"sshd.exe").empty())
    {
        std::printf("  NOT TESTED: Windows' sshd.exe is not here\n");
        return;
    }
    WSADATA data;
    WSAStartup(MAKEWORD(2, 2), &data);
    int const failuresBefore = srup_test::failures;
    Folder folder;
    fs::path const plain = fs::temp_directory_path() / (L"srup_sshd_" + std::to_wstring(GetCurrentProcessId())); // for sshd's own files
    fs::create_directories(plain);
    std::string problem;
    auto const keys = Keys(folder, {}), stranger = Keys(folder, {});
    SshTest here;
    here.local = plain;
    auto host = SshKeys::Make(plain, problem, here), otherHost = SshKeys::Make(plain, problem, here);
    CHECK(keys && stranger && host && otherHost);
    if (!keys || !stranger || !host || !otherHost) return;
    uint16_t const port = FreePort();
    auto server = std::make_unique<Sshd>(plain, "first", port, *host, keys->PublicKey());
    if (!server->answers)
    {
        std::printf("  NOT TESTED: sshd.exe does not start as an ordinary program\n");
        server->PrintLog();
    }
    else
    {
        wchar_t name[256] = {};
        DWORD size = 256;
        GetUserNameW(name, &size);
        auto const on = [&](std::string const& mode) {
            SshTest t;
            t.user = Narrow(name);
            t.command = "\"" + Narrow(Self()) + "\" --fake-ssh " + mode;
            return t;
        };
        std::vector<VastSsh> const address = {{"127.0.0.1", port}};
        {
            SshLink link(keys, address, on("pipe"));
            for (int round = 0; round < 2; ++round) // the second time with the host key known
            {
                auto const pipe = link.Connect({});
                CHECK(pipe);
                if (!pipe) break;
                auto const start = Clock::now();
                BothWays(*pipe, 100 << 20);
                std::printf("  100 MB there and back at once: %.1f s\n", Since(start));
                CHECK(link.LastFailure() == Failure::None);
                if (srup_test::failures != failuresBefore)
                {
                    std::printf("  %s\n", pipe->Problem().c_str());
                    break;
                }
                // Closed in the middle of a transfer.
                std::thread writer([&] {
                    std::vector<uint8_t> block(kBlock);
                    while (pipe->Write(block)) {}
                });
                Sleep(200);
                auto const closing = Clock::now();
                pipe->Close();
                writer.join();
                CHECK(Since(closing) < 3);
            }
            // The same address with another host key.
            server.reset();
            server = std::make_unique<Sshd>(plain, "second", port, *otherHost, keys->PublicKey());
            CHECK(server->answers);
            auto const pipe = link.Connect({});
            CHECK(pipe && ReadAll(*pipe).empty() && link.LastFailure() == Failure::HostKey);
            if (pipe) std::printf("  %s\n", pipe->Problem().c_str());
        }
        {
            SshLink link(keys, address, on("sink 104857600"));
            auto const pipe = link.Connect({});
            auto const start = Clock::now();
            std::vector<uint8_t> const block(1 << 20);
            for (int i = 0; pipe && i < 100; ++i) CHECK(pipe->Write(block));
            CHECK(pipe && ReadAll(*pipe) == "ok");
            std::printf("  100 MB to the machine: %.0f Mbit/s\n", 838.9 / Since(start));
        }
        {
            SshLink link(keys, address, on("source 104857600"));
            auto const pipe = link.Connect({});
            auto const start = Clock::now();
            std::vector<uint8_t> block(1 << 20);
            uint64_t total = 0;
            while (size_t const n = pipe ? pipe->Read(block) : 0) total += n;
            CHECK(total == 104857600);
            std::printf("  100 MB from the machine: %.0f Mbit/s\n", 838.9 / Since(start));
        }
        {
            SshLink link(stranger, address, on("pipe"));
            auto const pipe = link.Connect({});
            CHECK(pipe && ReadAll(*pipe).empty() && link.LastFailure() == Failure::Rejected);
            if (pipe) std::printf("  %s\n", pipe->Problem().c_str());
        }
        {
            SshLink link(keys, address, on("exit 1 not-ready"));
            auto const pipe = link.Connect({});
            CHECK(pipe && ReadAll(*pipe).empty() && link.LastFailure() == Failure::NotReady);
            CHECK(pipe && pipe->Problem() == "not-ready");
        }
        if (srup_test::failures != failuresBefore) server->PrintLog();
    }
    server.reset();
    std::error_code ec;
    for (char const* f : {"first.log", "first.conf", "first.keys", "second.log", "second.conf", "second.keys"}) fs::remove(plain / f, ec);
    host.reset();
    otherHost.reset();
    fs::remove(plain, ec);
    WSACleanup();
}
