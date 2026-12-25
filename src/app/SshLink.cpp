#include "SshLink.h"

#include <windows.h>
#include <aclapi.h>
#include <sddl.h>
#include <shlobj.h>

#include <algorithm>
#include <atomic>
#include <cwchar>
#include <deque>
#include <initializer_list>
#include <mutex>
#include <random>
#include <thread>
#include <utility>

#include "Downloader.h" // WinHttpErrorText: any Windows error

namespace srup_app
{
    namespace fs = std::filesystem;
    using Failure = RemoteLink::Failure;

    namespace
    {
        constexpr wchar_t kFolderPrefix[] = L"srup-ssh-";
        constexpr size_t kFolderDigits = 16;
        constexpr wchar_t kKey[] = L"key", kPublic[] = L"key.pub", kKnownHosts[] = L"known_hosts", kLock[] = L"lock";
        constexpr UINT kKilled = 0x53534821;    // the exit code of a program ended by us
        constexpr DWORD kPipeBuffer = 256 << 10;
        constexpr DWORD kExitMs = 5000;         // for ssh to end by itself once its output has ended
        constexpr size_t kLineBytes = 400, kLines = 24;

        std::wstring Wide(std::string const& s)
        {
            int const n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
            std::wstring w(size_t(std::max(n, 0)), L'\0');
            if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), w.data(), n);
            return w;
        }

        std::string Utf8(std::wstring const& w)
        {
            int const n = WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), nullptr, 0, nullptr, nullptr);
            std::string s(size_t(std::max(n, 0)), '\0');
            if (n > 0) WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), s.data(), n, nullptr, nullptr);
            return s;
        }

        std::string ErrorText(DWORD error) { return Utf8(WinHttpErrorText(error)); }

        class Handle
        {
        public:
            Handle() = default;
            explicit Handle(HANDLE h) : m_h(h == INVALID_HANDLE_VALUE ? nullptr : h) {}
            Handle(Handle&& o) noexcept : m_h(std::exchange(o.m_h, nullptr)) {}
            Handle& operator=(Handle&& o) noexcept
            {
                std::swap(m_h, o.m_h);
                return *this;
            }
            ~Handle() { Close(); }
            void Close()
            {
                if (m_h) CloseHandle(m_h);
                m_h = nullptr;
            }
            HANDLE Get() const { return m_h; }
            HANDLE Release() { return std::exchange(m_h, nullptr); }
            explicit operator bool() const { return m_h != nullptr; }

        private:
            HANDLE m_h = nullptr;
        };

        struct LocalMemory
        {
            void* p = nullptr;
            ~LocalMemory() { LocalFree(p); }
        };

        std::wstring RandomHex(size_t digits)
        {
            std::random_device random;
            std::wstring s;
            while (s.size() < digits) s += L"0123456789abcdef"[random() & 15];
            return s;
        }

        // ---- the programs --------------------------------------------------------------------------------------------

        std::wstring KnownFolder(REFKNOWNFOLDERID id)
        {
            wchar_t* p = nullptr;
            std::wstring s;
            if (SUCCEEDED(SHGetKnownFolderPath(id, KF_FLAG_DEFAULT, nullptr, &p)) && p) s = p;
            CoTaskMemFree(p);
            return s;
        }

        // Windows' own, or the one the OpenSSH project's installer puts under Program Files. Only administrators can write
        // to either; PATH and the current folder are not searched.
        std::wstring FindProgram(wchar_t const* name)
        {
            wchar_t system[MAX_PATH] = {};
            UINT const n = GetSystemDirectoryW(system, MAX_PATH);
            for (std::wstring const& place : {n && n < MAX_PATH ? std::wstring(system) : std::wstring(), KnownFolder(FOLDERID_ProgramFiles)})
            {
                if (place.empty()) continue;
                std::wstring const path = place + L"\\OpenSSH\\" + name;
                DWORD const a = GetFileAttributesW(path.c_str());
                if (a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY)) return path;
            }
            return {};
        }

        constexpr char kMissing[] = "Windows' OpenSSH client is missing. It can be added in the Windows settings under Optional features.";

        // The environment without what steers ssh: SSH_*, and what the Windows port and its crypto library look at.
        std::wstring Environment()
        {
            std::wstring block;
            wchar_t* const all = GetEnvironmentStringsW();
            if (!all) return std::wstring(2, L'\0');
            for (wchar_t const* p = all; *p; p += wcslen(p) + 1)
            {
                auto const starts = [&](wchar_t const* with) { return _wcsnicmp(p, with, wcslen(with)) == 0; };
                if (starts(L"SSH_") || starts(L"c28fc6f98a2c44abbbd89d6a3037d0d9_") || starts(L"DISPLAY=") || starts(L"SHELL=") ||
                    starts(L"OPENSSL_CONF="))
                    continue;
                block.append(p).push_back(L'\0');
            }
            FreeEnvironmentStringsW(all);
            if (block.empty()) block.push_back(L'\0');
            block.push_back(L'\0');
            return block;
        }

        // A pipe whose end for us can be waited on together with other things, which anonymous pipes cannot. The child's end
        // is an ordinary one, as ssh expects.
        DWORD MakePipe(bool weRead, Handle& ours, Handle& childs)
        {
            std::wstring const name = L"\\\\.\\pipe\\srup-ssh-" + std::to_wstring(GetCurrentProcessId()) + L"-" + RandomHex(32);
            DWORD const direction = weRead ? PIPE_ACCESS_INBOUND : PIPE_ACCESS_OUTBOUND;
            ours = Handle(CreateNamedPipeW(name.c_str(), direction | FILE_FLAG_OVERLAPPED | FILE_FLAG_FIRST_PIPE_INSTANCE,
                                           PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS, 1, kPipeBuffer, kPipeBuffer, 0,
                                           nullptr));
            if (!ours) return GetLastError();
            SECURITY_ATTRIBUTES inherit{sizeof(inherit), nullptr, TRUE};
            childs = Handle(CreateFileW(name.c_str(), weRead ? GENERIC_WRITE | FILE_READ_ATTRIBUTES : GENERIC_READ | FILE_WRITE_ATTRIBUTES, 0, &inherit,
                                        OPEN_EXISTING, 0, nullptr));
            return childs ? 0 : GetLastError();
        }

        struct Child
        {
            Handle job, process; // closing the job ends the process, also when Windows closes it after a crash
        };

        // Starts a program without a window, with these three handles and no others.
        DWORD Start(std::wstring const& program, std::vector<std::string> const& arguments, fs::path const& folder, HANDLE in, HANDLE out, HANDLE err,
                    Child& child)
        {
            child.job = Handle(CreateJobObjectW(nullptr, nullptr));
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            if (!child.job || !SetInformationJobObject(child.job.Get(), JobObjectExtendedLimitInformation, &limits, sizeof(limits))) return GetLastError();

            std::vector<HANDLE> handles{in, out};
            if (err != out) handles.push_back(err);
            SIZE_T size = 0;
            InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
            std::vector<uint8_t> memory(size);
            auto* const list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(memory.data());
            if (!InitializeProcThreadAttributeList(list, 1, 0, &size)) return GetLastError();
            STARTUPINFOEXW s{};
            s.StartupInfo.cb = sizeof(s);
            s.StartupInfo.dwFlags = STARTF_USESTDHANDLES | STARTF_FORCEOFFFEEDBACK;
            s.StartupInfo.hStdInput = in;
            s.StartupInfo.hStdOutput = out;
            s.StartupInfo.hStdError = err;
            s.lpAttributeList = list;

            std::wstring line = QuoteArgument(program);
            for (std::string const& a : arguments) line += L" " + QuoteArgument(Wide(a));
            std::wstring environment = Environment();
            PROCESS_INFORMATION p{};
            // Suspended until it is in the job, so that it cannot outlive the application.
            BOOL const started =
                UpdateProcThreadAttribute(list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handles.data(), handles.size() * sizeof(HANDLE), nullptr, nullptr) &&
                CreateProcessW(program.c_str(), line.data(), nullptr, nullptr, TRUE,
                               CREATE_NO_WINDOW | CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT, environment.data(),
                               folder.empty() ? nullptr : folder.c_str(), &s.StartupInfo, &p);
            DWORD error = started ? 0 : GetLastError();
            DeleteProcThreadAttributeList(list);
            if (!started) return error;
            child.process = Handle(p.hProcess);
            Handle const thread(p.hThread);
            if (!AssignProcessToJobObject(child.job.Get(), p.hProcess) || ResumeThread(p.hThread) == DWORD(-1))
            {
                error = GetLastError();
                TerminateProcess(p.hProcess, kKilled);
                return error;
            }
            return 0;
        }

        // Waits for a read or write that was started, unless `stop` or the end of `process` comes first. Whatever happens, the
        // system no longer uses the buffer when this returns. False with 0 bytes: the pipe is broken, or it was stopped.
        bool Finished(HANDLE pipe, BOOL started, OVERLAPPED& o, HANDLE stop, HANDLE process, DWORD& bytes)
        {
            bytes = 0;
            if (!started && GetLastError() != ERROR_IO_PENDING) return false;
            HANDLE const wait[] = {o.hEvent, stop, process};
            // What a process wrote before it ended has completed the read before its end shows.
            if (WaitForMultipleObjects(process ? 3 : 2, wait, FALSE, INFINITE) != WAIT_OBJECT_0) CancelIoEx(pipe, &o);
            return GetOverlappedResult(pipe, &o, &bytes, TRUE) != FALSE;
        }

        // Runs a program to its end and returns what it wrote, both outputs together.
        DWORD Run(std::wstring const& program, std::vector<std::string> const& arguments, fs::path const& folder, std::string& output, DWORD& exitCode)
        {
            SECURITY_ATTRIBUTES inherit{sizeof(inherit), nullptr, TRUE};
            Handle const nothing(CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit, OPEN_EXISTING, 0, nullptr));
            Handle const event(CreateEventW(nullptr, TRUE, FALSE, nullptr)), late(CreateWaitableTimerW(nullptr, TRUE, nullptr));
            LARGE_INTEGER due;
            due.QuadPart = -30LL * 10000000; // 30 seconds from now
            if (!nothing || !event || !late || !SetWaitableTimer(late.Get(), &due, 0, nullptr, nullptr, FALSE)) return GetLastError();
            Handle ours, childs;
            if (DWORD const e = MakePipe(true, ours, childs)) return e;
            Child child;
            if (DWORD const e = Start(program, arguments, folder, nothing.Get(), childs.Get(), childs.Get(), child)) return e;
            childs.Close();
            char buffer[2048];
            for (;;)
            {
                OVERLAPPED o{};
                o.hEvent = event.Get();
                DWORD n = 0;
                BOOL const started = ReadFile(ours.Get(), buffer, sizeof(buffer), nullptr, &o);
                if (!Finished(ours.Get(), started, o, late.Get(), child.process.Get(), n)) break;
                if (output.size() < 8192) output.append(buffer, n);
            }
            HANDLE const wait[] = {child.process.Get(), late.Get()};
            if (WaitForMultipleObjects(2, wait, FALSE, INFINITE) != WAIT_OBJECT_0)
            {
                TerminateJobObject(child.job.Get(), kKilled);
                return ERROR_TIMEOUT;
            }
            return GetExitCodeProcess(child.process.Get(), &exitCode) ? 0 : GetLastError();
        }

        // ---- folders and rights -------------------------------------------------------------------------------------

        struct UserSid
        {
            std::vector<uint8_t> memory; // a TOKEN_USER
            PSID Get() const { return memory.empty() ? nullptr : reinterpret_cast<TOKEN_USER const*>(memory.data())->User.Sid; }
            std::wstring Text() const
            {
                LocalMemory text;
                return Get() && ConvertSidToStringSidW(Get(), reinterpret_cast<wchar_t**>(&text.p)) ? static_cast<wchar_t*>(text.p) : L"";
            }
        };

        UserSid CurrentUser()
        {
            UserSid user;
            HANDLE raw = nullptr;
            if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &raw)) return user;
            Handle const token(raw);
            DWORD bytes = 0;
            GetTokenInformation(raw, TokenUser, nullptr, 0, &bytes);
            user.memory.resize(bytes);
            if (bytes == 0 || !GetTokenInformation(raw, TokenUser, user.memory.data(), bytes, &bytes)) user.memory.clear();
            return user;
        }

        // Nobody but the user, the system and administrators has a right to it: ssh's own rule for a private key.
        bool IsPrivate(fs::path const& path, UserSid const& user)
        {
            PACL list = nullptr;
            LocalMemory descriptor;
            DWORD const error = GetNamedSecurityInfoW(path.c_str(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, &list, nullptr, &descriptor.p);
            if (error != ERROR_SUCCESS || !list || !user.Get()) return false;
            for (DWORD i = 0; i < list->AceCount; ++i)
            {
                void* ace = nullptr;
                if (!GetAce(list, i, &ace)) return false;
                if (static_cast<ACE_HEADER*>(ace)->AceType == ACCESS_DENIED_ACE_TYPE) continue;
                if (static_cast<ACE_HEADER*>(ace)->AceType != ACCESS_ALLOWED_ACE_TYPE) return false;
                PSID const sid = &static_cast<ACCESS_ALLOWED_ACE*>(ace)->SidStart;
                if (!EqualSid(sid, user.Get()) && !IsWellKnownSid(sid, WinLocalSystemSid) && !IsWellKnownSid(sid, WinBuiltinAdministratorsSid)) return false;
            }
            return true;
        }

        // Rights for the user alone, not taken from the folder above but handed down to the files inside.
        struct PrivateRights
        {
            LocalMemory descriptor;
            explicit PrivateRights(UserSid const& user)
            {
                std::wstring const sid = user.Text();
                if (!sid.empty())
                    ConvertStringSecurityDescriptorToSecurityDescriptorW((L"O:" + sid + L"D:P(A;OICI;FA;;;" + sid + L")").c_str(), SDDL_REVISION_1,
                                                                         &descriptor.p, nullptr);
            }
            bool SetOnFile(fs::path const& file) const
            {
                BOOL present = FALSE, defaulted = FALSE;
                PACL list = nullptr;
                SECURITY_INFORMATION const what = DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION;
                return GetSecurityDescriptorDacl(descriptor.p, &present, &list, &defaulted) && present && list &&
                       SetNamedSecurityInfoW(const_cast<wchar_t*>(file.c_str()), SE_FILE_OBJECT, what, nullptr, nullptr, list, nullptr) == ERROR_SUCCESS;
            }
        };

        // A local drive that keeps rights, and a path that fits: ssh handles paths in 260 bytes of UTF-8.
        bool UsablePlace(fs::path const& place)
        {
            std::wstring const& p = place.native();
            if (p.size() < 3 || p[1] != L':' || !place.is_absolute()) return false;
            if (Utf8(p).size() + 1 + wcslen(kFolderPrefix) + kFolderDigits + 1 + wcslen(kKnownHosts) > 240) return false;
            wchar_t volume[MAX_PATH + 1] = {};
            DWORD flags = 0;
            return GetVolumePathNameW(p.c_str(), volume, MAX_PATH) && GetDriveTypeW(volume) != DRIVE_REMOTE &&
                   GetVolumeInformationW(volume, nullptr, 0, nullptr, nullptr, &flags, nullptr, 0) && (flags & FILE_PERSISTENT_ACLS);
        }

        std::vector<fs::path> Places(fs::path const& root, SshTest const& test)
        {
            std::vector<fs::path> places;
            if (!test.local.empty())
                places.push_back(test.local);
            else if (std::wstring const local = KnownFolder(FOLDERID_LocalAppData); !local.empty())
                places.push_back(fs::path(local) / L"SRUpscale" / L"ssh");
            if (!root.empty()) places.push_back(root);
            if (test.local.empty())
            {
                wchar_t temp[MAX_PATH + 1] = {};
                DWORD const n = GetTempPathW(MAX_PATH + 1, temp);
                if (n && n <= MAX_PATH) places.push_back(temp);
            }
            return places;
        }

        // The files ssh and ssh-keygen may have made in our folder, then the folder if nothing else is in it.
        bool RemoveFolder(fs::path const& folder)
        {
            for (wchar_t const* name : {kKey, kPublic, kKnownHosts, kLock}) DeleteFileW((folder / name).c_str());
            return RemoveDirectoryW(folder.c_str()) || GetLastError() == ERROR_FILE_NOT_FOUND || GetLastError() == ERROR_PATH_NOT_FOUND;
        }

        bool IsOurFolderName(std::wstring const& name)
        {
            size_t const prefix = wcslen(kFolderPrefix);
            return name.size() == prefix + kFolderDigits && name.starts_with(kFolderPrefix) &&
                   name.find_first_not_of(L"0123456789abcdef", prefix) == std::wstring::npos;
        }

        bool HasContent(fs::path const& file)
        {
            WIN32_FILE_ATTRIBUTE_DATA a{};
            return GetFileAttributesExW(file.c_str(), GetFileExInfoStandard, &a) && !(a.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) &&
                   (a.nFileSizeLow || a.nFileSizeHigh);
        }

        std::string ReadPublicKey(fs::path const& file)
        {
            Handle const h(CreateFileW(file.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr));
            char buffer[1024];
            DWORD n = 0;
            if (!h || !ReadFile(h.Get(), buffer, sizeof(buffer), &n, nullptr)) return {};
            std::string s(buffer, n);
            while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
            bool const plain = std::all_of(s.begin(), s.end(), [](char c) { return c >= ' ' && c <= '~'; });
            return plain && s.starts_with("ssh-ed25519 ") ? s : std::string();
        }
    }

    // ---- the key pair --------------------------------------------------------------------------------------------

    std::shared_ptr<SshKeys> SshKeys::Make(fs::path const& root, std::string& problem, SshTest const& test)
    {
        problem.clear();
        std::wstring const keygen = test.keygen.empty() ? FindProgram(L"ssh-keygen.exe") : test.keygen;
        if (keygen.empty())
        {
            problem = kMissing;
            return nullptr;
        }
        UserSid const user = CurrentUser();
        PrivateRights const rights(user);
        if (!rights.descriptor.p)
        {
            problem = "Windows does not say who the current user is.";
            return nullptr;
        }
        problem = "No folder is suitable for the SSH key.";
        for (fs::path const& place : Places(root, test))
        {
            if (!UsablePlace(place)) continue;
            std::error_code ec;
            fs::create_directories(place, ec);
            std::shared_ptr<SshKeys> const keys(new SshKeys);
            SECURITY_ATTRIBUTES security{sizeof(security), rights.descriptor.p, FALSE};
            DWORD error = 0;
            // Again when CleanSshLeftovers of another copy takes the new folder for a leftover, before the lock is there.
            for (int tries = 0; tries < 3 && !keys->m_lock; ++tries)
            {
                fs::path const folder = place / (kFolderPrefix + RandomHex(kFolderDigits));
                if (!CreateDirectoryW(folder.c_str(), &security))
                {
                    error = GetLastError();
                    continue;
                }
                keys->m_folder = folder;
                // Goes away by itself when the application ends in any way.
                keys->m_lock = Handle(CreateFileW((folder / kLock).c_str(), GENERIC_WRITE | DELETE, 0, nullptr, CREATE_NEW,
                                                  FILE_ATTRIBUTE_NORMAL | FILE_FLAG_DELETE_ON_CLOSE, nullptr))
                                   .Release();
                error = GetLastError();
                if (!keys->m_lock) RemoveFolder(folder);
            }
            if (!keys->m_lock)
            {
                problem = "The folder for the SSH key cannot be made: " + ErrorText(error);
                continue;
            }
            if (!IsPrivate(keys->m_folder, user))
            {
                problem = "The folder for the SSH key cannot be protected from other users.";
                continue;
            }
            std::string output;
            DWORD exitCode = 0;
            // -C: without a comment ssh-keygen puts the names of the user and the PC into the public key.
            if (DWORD const e = Run(keygen, {"-q", "-t", "ed25519", "-N", "", "-C", "sr-upscale", "-f", "key"}, keys->m_folder, output, exitCode))
            {
                problem = "ssh-keygen.exe cannot be run: " + ErrorText(e);
                return nullptr;
            }
            fs::path const key = keys->m_folder / kKey;
            keys->m_public = ReadPublicKey(keys->m_folder / kPublic);
            if (exitCode != 0 || keys->m_public.empty() || !HasContent(key))
            {
                problem = "ssh-keygen.exe made no key (code " + std::to_string(exitCode) + ")";
                if (std::string const text = CleanSshLine(output.substr(0, kLineBytes)); !text.empty()) problem += ": " + text;
                continue;
            }
            // ssh-keygen sets rights of its own.
            if (!rights.SetOnFile(key) || !IsPrivate(key, user))
            {
                problem = "The SSH key cannot be protected from other users.";
                continue;
            }
            problem.clear();
            return keys;
        }
        return nullptr;
    }

    SshKeys::~SshKeys()
    {
        if (m_lock) CloseHandle(m_lock);
        if (m_folder.empty()) return;
        // An ssh that has just ended, or a virus scanner, can hold something for a moment.
        for (int i = 0; !RemoveFolder(m_folder) && i < 10; ++i) Sleep(50);
    }

    void CleanSshLeftovers(fs::path const& root, SshTest const& test)
    {
        for (fs::path const& place : Places(root, test))
        {
            WIN32_FIND_DATAW found{};
            HANDLE const search = FindFirstFileW((place / (std::wstring(kFolderPrefix) + L"*")).c_str(), &found);
            if (search == INVALID_HANDLE_VALUE) continue;
            std::vector<fs::path> folders;
            do
            {
                bool const folder = (found.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) && !(found.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT);
                if (folder && IsOurFolderName(found.cFileName)) folders.push_back(place / found.cFileName);
            } while (FindNextFileW(search, &found));
            FindClose(search);
            for (fs::path const& folder : folders)
                if (DeleteFileW((folder / kLock).c_str()) || GetLastError() == ERROR_FILE_NOT_FOUND) RemoveFolder(folder); // else it is in use
        }
    }

    std::string SshVersion()
    {
        std::wstring const ssh = FindProgram(L"ssh.exe");
        std::string output;
        DWORD exitCode = 0;
        if (ssh.empty() || Run(ssh, {"-V"}, {}, output, exitCode) != 0 || exitCode != 0) return {};
        return CleanSshLine(output.substr(0, output.find_first_of("\r\n")));
    }

    // ---- ssh's arguments and errors -----------------------------------------------------------------------------

    std::wstring QuoteArgument(std::wstring const& argument)
    {
        if (!argument.empty() && argument.find_first_of(L" \t\n\v\"") == std::wstring::npos) return argument;
        std::wstring s = L"\"";
        size_t slashes = 0;
        for (wchar_t const c : argument)
        {
            // Backslashes count double only in front of a quotation mark.
            if (c == L'"') s.append(slashes + 1, L'\\');
            slashes = c == L'\\' ? slashes + 1 : 0;
            s += c;
        }
        return s.append(slashes, L'\\') + L"\"";
    }

    bool UsableSshAddress(VastSsh const& address)
    {
        auto const word = [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); };
        std::string const& h = address.host;
        return address.port >= 1 && address.port <= 65535 && !h.empty() && h.size() <= 253 && (word(h.front()) || h.front() == ':') &&
               std::all_of(h.begin(), h.end(), [&](char c) { return word(c) || c == '.' || c == '-' || c == ':'; });
    }

    // Nothing newer than OpenSSH 8.1, the oldest one in a supported Windows.
    std::vector<std::string> SshArguments(VastSsh const& address, bool pinned, SshTest const& test)
    {
        std::vector<std::string> a = test.before;
        // No configuration files of the user or the system.
        a.insert(a.end(), {"-F", "none", "-T", "-i", "key", "-p", std::to_string(address.port), "-l", test.user.empty() ? "root" : test.user});
        for (char const* option : {
                 "BatchMode=yes", "IdentitiesOnly=yes", "IdentityAgent=none", "PreferredAuthentications=publickey", "PasswordAuthentication=no",
                 "KbdInteractiveAuthentication=no",
                 // 8.1 takes "none" for a file name: it means one in our folder, which is not there.
                 "UserKnownHostsFile=known_hosts", "GlobalKnownHostsFile=none",
                 // One name for the machine, so that its key is the same one at every address. The machine must not add keys.
                 "HostKeyAlias=srup-machine", "CheckHostIP=no", "UpdateHostKeys=no",
                 "ConnectTimeout=15", "ConnectionAttempts=1", "ServerAliveInterval=15", "ServerAliveCountMax=4",
                 "ForwardAgent=no", "ForwardX11=no", "ClearAllForwardings=yes",
                 "Compression=no", "EscapeChar=none", // the bytes are packed pictures, and may be any
                 "LogLevel=INFO"})                    // less would hide why a connection was lost
            a.insert(a.end(), {"-o", option});
        a.insert(a.end(), {"-o", pinned ? "StrictHostKeyChecking=yes" : "StrictHostKeyChecking=accept-new"});
        a.push_back(address.host);
        a.push_back(test.command.empty() ? "/opt/srup/bin/srup-worker connect --socket /run/srup/worker.sock" : test.command);
        return a;
    }

    Failure SshFailure(uint32_t exitCode, std::vector<std::string> const& lines)
    {
        // A program that cannot be loaded: a missing or wrong DLL, a damaged file.
        if (exitCode == 0xC0000135 || exitCode == 0xC0000139 || exitCode == 0xC000007B || exitCode == 0xC0000142) return Failure::NoProgram;
        if (exitCode != 255) return Failure::NotReady; // the machine's own: `connect` found no worker yet
        auto const any = [&](std::initializer_list<char const*> texts) {
            return std::any_of(lines.begin(), lines.end(), [&](std::string const& line) {
                return std::any_of(texts.begin(), texts.end(), [&](char const* t) { return line.find(t) != std::string::npos; });
            });
        };
        if (any({"Host key verification failed", "REMOTE HOST IDENTIFICATION HAS CHANGED"})) return Failure::HostKey;
        // Options this ssh does not know, or our key cannot be used: it stays that way.
        if (any({"Bad configuration option", "command-line line", "command-line: line", "unknown option", "illegal option", "UNPROTECTED PRIVATE KEY FILE",
                 "Identity file key not accessible", "Load key \"key\""}))
            return Failure::NoProgram;
        if (any({"Permission denied (", "Too many authentication failures", "No supported authentication methods"})) return Failure::Rejected;
        return Failure::NotReady;
    }

    std::string CleanSshLine(std::string const& bytes)
    {
        std::wstring kept;
        for (wchar_t const c : Wide(bytes))
        {
            bool const control = c < 0x20 || (c >= 0x7F && c < 0xA0);
            bool const direction = c == 0x200E || c == 0x200F || (c >= 0x2028 && c <= 0x202E) || (c >= 0x2066 && c <= 0x2069);
            if (!control && !direction)
                kept += c;
            else if (!kept.empty() && kept.back() != L' ')
                kept += L' ';
        }
        while (!kept.empty() && kept.back() == L' ') kept.pop_back();
        return Utf8(kept);
    }

    // ---- the link -----------------------------------------------------------------------------------------------

    struct SshLink::State
    {
        std::shared_ptr<SshKeys const> keys;
        SshTest test;
        std::wstring ssh;

        std::mutex lock; // for all below
        std::vector<VastSsh> addresses;
        size_t next = 0;           // the address to try
        bool pinned = false;       // known_hosts has the machine's key
        VastSsh pinnedBy;          // the address that showed it
        uint64_t latest = 0;       // connection
        Failure failure = Failure::None;
        std::string problem;

        static bool Same(VastSsh const& a, VastSsh const& b) { return a.port == b.port && a.host == b.host; }

        // The machine let us in at this address.
        void GotThrough(VastSsh const& address)
        {
            if (!pinned) pinnedBy = address;
            pinned = true;
        }

        void Ended(uint64_t connection, VastSsh const& address, Failure why, bool authenticated, std::string const& text)
        {
            std::lock_guard const hold(lock);
            if (authenticated) GotThrough(address);
            if (connection != latest) return;
            problem = text;
            failure = why;
            if (why == Failure::None || authenticated) return;
            auto const at = std::find_if(addresses.begin(), addresses.end(), [&](VastSsh const& a) { return Same(a, address); });
            if (at == addresses.end()) return;
            next = size_t(at - addresses.begin()) + 1;
            // Something else answers at the second address: not a reason to give up the machine, but never to be used.
            if (why == Failure::HostKey && pinned && !Same(address, pinnedBy))
            {
                addresses.erase(at);
                --next;
                failure = Failure::NotReady;
            }
            if (next >= addresses.size()) next = 0;
        }
    };

    namespace
    {
        // One ssh.exe. Each wait also ends with m_closing or with the program's end, so nothing can hang on it.
        class SshPipe : public RemotePipe
        {
        public:
            SshPipe(std::shared_ptr<SshLink::State> state, VastSsh address, uint64_t connection)
                : m_state(std::move(state)), m_address(std::move(address)), m_connection(connection)
            {
            }
            ~SshPipe() override { Close(); }

            DWORD Begin(bool pinned)
            {
                for (Handle* e : {&m_closing, &m_readEvent, &m_writeEvent, &m_errorEvent, &m_errorStop, &m_errorDone})
                    if (*e = Handle(CreateEventW(nullptr, TRUE, FALSE, nullptr)); !*e) return GetLastError();
                Handle in, out, err;
                if (DWORD const e = MakePipe(false, m_in, in)) return e;
                if (DWORD const e = MakePipe(true, m_out, out)) return e;
                if (DWORD const e = MakePipe(true, m_err, err)) return e;
                std::vector<std::string> const arguments = SshArguments(m_address, pinned, m_state->test);
                if (DWORD const e = Start(m_state->ssh, arguments, m_state->keys->Folder(), in.Get(), out.Get(), err.Get(), m_child))
                {
                    m_child.process.Close();
                    return e;
                }
                m_errors = std::thread([this] { ReadErrors(); });
                return 0;
            }

            size_t Read(std::span<uint8_t> into) override
            {
                DWORD const size = DWORD(std::min<size_t>(into.size(), 1u << 30));
                while (size && !Closing())
                {
                    OVERLAPPED o{};
                    o.hEvent = m_readEvent.Get();
                    DWORD n = 0;
                    BOOL const started = ReadFile(m_out.Get(), into.data(), size, nullptr, &o);
                    if (!Finished(m_out.Get(), started, o, m_closing.Get(), m_child.process.Get(), n)) break;
                    if (n == 0) continue; // an empty write
                    if (!m_arrived && !FirstByte()) break;
                    return n;
                }
                if (size) Finish();
                return 0;
            }

            bool Write(std::span<uint8_t const> bytes) override
            {
                while (!bytes.empty())
                {
                    if (Closing()) return false;
                    OVERLAPPED o{};
                    o.hEvent = m_writeEvent.Get();
                    DWORD n = 0;
                    BOOL const started = WriteFile(m_in.Get(), bytes.data(), DWORD(std::min<size_t>(bytes.size(), 1u << 20)), nullptr, &o);
                    if (!Finished(m_in.Get(), started, o, m_closing.Get(), m_child.process.Get(), n))
                    {
                        // There may be more to read, so ssh is not ended here; but usually it ends now, and then it is known why.
                        HANDLE const wait[] = {m_child.process.Get(), m_closing.Get()};
                        if (WaitForMultipleObjects(2, wait, FALSE, 2000) == WAIT_OBJECT_0) Finish();
                        return false;
                    }
                    bytes = bytes.subspan(n);
                }
                return !Closing();
            }

            void Close() override
            {
                if (!m_child.process) return; // was never started
                SetEvent(m_closing.Get());
                Kill();
                Finish();
            }

            std::string Problem() override
            {
                std::lock_guard const hold(m_finish);
                return m_problem;
            }

        private:
            bool Closing() const { return WaitForSingleObject(m_closing.Get(), 0) == WAIT_OBJECT_0; }

            void Kill()
            {
                if (!TerminateJobObject(m_child.job.Get(), kKilled)) TerminateProcess(m_child.process.Get(), kKilled);
            }

            // The connection works. Without a note of the machine's key the next one could not be checked against it.
            bool FirstByte()
            {
                std::lock_guard const hold(m_state->lock);
                m_unpinned = !HasContent(m_state->keys->Folder() / kKnownHosts);
                if (m_unpinned) return false;
                m_state->GotThrough(m_address);
                m_arrived = true;
                return true;
            }

            void ReadErrors()
            {
                std::string line;
                char buffer[4096];
                auto const add = [&] {
                    if (line = CleanSshLine(line); !line.empty()) m_lines.push_back(line);
                    if (m_lines.size() > kLines) m_lines.pop_front();
                    line.clear();
                };
                for (;;)
                {
                    OVERLAPPED o{};
                    o.hEvent = m_errorEvent.Get();
                    DWORD n = 0;
                    BOOL const started = ReadFile(m_err.Get(), buffer, sizeof(buffer), nullptr, &o);
                    if (!Finished(m_err.Get(), started, o, m_errorStop.Get(), nullptr, n)) break;
                    for (char const c : std::span(buffer, n))
                    {
                        if (c == '\n' || c == '\r')
                            add();
                        else if (line.size() < kLineBytes)
                            line += c;
                    }
                }
                add();
                SetEvent(m_errorDone.Get());
            }

            // Once: waits until ssh has ended, and finds out why.
            void Finish()
            {
                std::lock_guard const hold(m_finish);
                if (m_finished) return;
                m_finished = true;
                HANDLE const wait[] = {m_child.process.Get(), m_closing.Get()};
                if (m_unpinned || WaitForMultipleObjects(2, wait, FALSE, kExitMs) != WAIT_OBJECT_0) Kill();
                WaitForSingleObject(m_child.process.Get(), kExitMs);
                DWORD exitCode = kKilled;
                GetExitCodeProcess(m_child.process.Get(), &exitCode);
                if (m_errors.joinable())
                {
                    if (WaitForSingleObject(m_errorDone.Get(), 1000) != WAIT_OBJECT_0) SetEvent(m_errorStop.Get());
                    m_errors.join();
                }

                std::vector<std::string> const lines(m_lines.begin(), m_lines.end());
                bool const killed = exitCode == kKilled || exitCode == STILL_ACTIVE;
                Failure const why = m_arrived ? Failure::None : killed ? Failure::NotReady : SshFailure(exitCode, lines);
                if (m_unpinned)
                    m_problem = "The machine's SSH key could not be noted down, so the connection was given up.";
                else if (m_arrived && killed) // the caller's own decision
                    m_problem.clear();
                else if (why == Failure::HostKey) // instead of ssh's advice how to accept the other key
                    m_problem = "Another SSH host key than at the first connection: this may not be the same machine.";
                else if (std::string const text = LastLines(lines); !text.empty())
                    m_problem = text;
                else if (!killed)
                    m_problem = "ssh.exe ended with code " + std::to_string(exitCode) + ".";
                // Any code but ssh's own 255 is the one of the program on the machine.
                bool const authenticated = m_arrived || (why == Failure::NotReady && !killed && exitCode != 255 && exitCode < 256 &&
                                                         HasContent(m_state->keys->Folder() / kKnownHosts));
                m_state->Ended(m_connection, m_address, why, authenticated, m_problem);
            }

            static constexpr char const* kNoise[] = {"Warning: Permanently added", "** ", "@@@", "Welcome to vast.ai", "Have fun!"};

            // The last three that say something.
            static std::string LastLines(std::vector<std::string> const& lines)
            {
                std::string text;
                int count = 0;
                for (auto line = lines.rbegin(); line != lines.rend() && count < 3; ++line)
                {
                    // Not about the end: notes of ssh, and the greeting of vast.ai's machines.
                    if (std::any_of(std::begin(kNoise), std::end(kNoise), [&](char const* n) { return line->starts_with(n); })) continue;
                    text = count++ ? *line + "\n" + text : *line;
                }
                return text;
            }

            std::shared_ptr<SshLink::State> const m_state;
            VastSsh const m_address;
            uint64_t const m_connection;
            Handle m_closing, m_readEvent, m_writeEvent, m_errorEvent, m_errorStop, m_errorDone;
            Handle m_in, m_out, m_err;
            Child m_child;
            std::atomic<bool> m_arrived{false}, m_unpinned{false};
            std::thread m_errors;
            std::deque<std::string> m_lines; // of m_errors until it has ended
            std::mutex m_finish;             // for the two below
            bool m_finished = false;
            std::string m_problem;
        };
    }

    SshLink::SshLink(std::shared_ptr<SshKeys const> keys, std::vector<VastSsh> addresses, SshTest test) : m_state(std::make_shared<State>())
    {
        std::erase_if(addresses, [](VastSsh const& a) { return !UsableSshAddress(a); });
        m_state->keys = std::move(keys);
        m_state->addresses = std::move(addresses);
        m_state->ssh = test.ssh.empty() ? FindProgram(L"ssh.exe") : test.ssh;
        m_state->test = std::move(test);
    }

    SshLink::~SshLink() = default;

    std::unique_ptr<RemotePipe> SshLink::Connect(VastStop const& stop)
    {
        State& s = *m_state;
        VastSsh address;
        uint64_t connection = 0;
        bool pinned = false;
        {
            std::lock_guard const hold(s.lock);
            auto const refuse = [&](Failure why, char const* text) {
                s.failure = why;
                s.problem = text;
                return nullptr;
            };
            connection = ++s.latest;
            if (stop) return refuse(Failure::Cancelled, "");
            if (s.ssh.empty()) return refuse(Failure::NoProgram, kMissing);
            if (!s.keys || s.addresses.empty()) return refuse(Failure::NotReady, "The machine has no usable address.");
            s.failure = Failure::None;
            s.problem.clear();
            address = s.addresses[s.next];
            pinned = s.pinned;
            // A key seen by a connection that never got through: nothing was sent to it, and it need not be the machine's.
            if (!pinned) DeleteFileW((s.keys->Folder() / kKnownHosts).c_str());
        }
        auto pipe = std::make_unique<SshPipe>(m_state, address, connection);
        DWORD const error = pipe->Begin(pinned);
        if (!error) return pipe;
        std::lock_guard const hold(s.lock);
        s.failure = Failure::NoProgram;
        s.problem = "ssh.exe does not start: " + ErrorText(error);
        return nullptr;
    }

    Failure SshLink::LastFailure()
    {
        std::lock_guard const hold(m_state->lock);
        return m_state->failure;
    }

    std::string SshLink::LastProblem()
    {
        std::lock_guard const hold(m_state->lock);
        return m_state->problem;
    }
}
