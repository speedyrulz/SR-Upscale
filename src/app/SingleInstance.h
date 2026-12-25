// One window per copy of SR Upscale (one folder): a start while a window of the same copy is open hands its files to
// that window, where they join the queue, and ends; a start without files brings that window to the front. Explorer's
// Send to and a second click on the program both go through it. Shared by the launcher and the application: plain
// Win32, header only.
//
// The open window owns a message-only window of class kForwardClass titled with the copy's InstanceKey; a start finds it,
// lets it take the foreground, and sends it the paths with WM_COPYDATA. Two starts at the same moment are decided by a
// mutex named after the copy.
#pragma once

#include <windows.h>
#include <shellapi.h>

#include <cstdint>
#include <cwchar>
#include <string>
#include <vector>

namespace srup_single
{
    inline constexpr wchar_t kForwardClass[] = L"SRUpscale.Forward";
    inline constexpr ULONG_PTR kCopyDataPaths = 0x53525550; // "SRUP": the paths of a start

    // The copy's identity: its home folder, full, in lower case, without a trailing backslash.
    inline std::wstring HomeKey(std::wstring const& home)
    {
        std::wstring key = home;
        if (DWORD const n = GetFullPathNameW(home.c_str(), 0, nullptr, nullptr); n > 0)
        {
            std::wstring full(n, L'\0');
            DWORD const m = GetFullPathNameW(home.c_str(), n, full.data(), nullptr);
            if (m > 0 && m < n)
            {
                full.resize(m);
                key = full;
            }
        }
        while (key.size() > 3 && (key.back() == L'\\' || key.back() == L'/')) key.pop_back();
        if (!key.empty()) CharLowerBuffW(key.data(), DWORD(key.size()));
        return key;
    }

    // The key of the window that a start reaches. With SRUP_REMOTE_BACKEND set (RemoteHost.h) it is another one: a test start
    // must not end up in an open window that rents for real, nor a normal start in a test window.
    inline std::wstring InstanceKey(std::wstring const& home)
    {
        std::wstring key = HomeKey(home);
        if (GetEnvironmentVariableW(L"SRUP_REMOTE_BACKEND", nullptr, 0) > 1) key += L"|remote-test"; // 1: set, but empty
        return key;
    }

    // Local\SRUpscale.<FNV-1a of the key, hex>: per user session and per copy.
    inline std::wstring MutexName(std::wstring const& homeKey)
    {
        uint64_t h = 0xcbf29ce484222325ull;
        for (wchar_t c : homeKey)
        {
            h ^= uint16_t(c);
            h *= 0x100000001b3ull;
        }
        wchar_t name[64];
        swprintf(name, 64, L"Local\\SRUpscale.%016llx", static_cast<unsigned long long>(h));
        return name;
    }

    // The paths as one block, each followed by a NUL.
    inline std::wstring EncodePaths(std::vector<std::wstring> const& paths)
    {
        std::wstring block;
        for (auto const& p : paths)
            if (!p.empty() && p.find(L'\0') == std::wstring::npos) block += p + L'\0';
        return block;
    }

    // Back from a block; a last path without its NUL still counts.
    inline std::vector<std::wstring> DecodePaths(wchar_t const* data, size_t chars)
    {
        std::vector<std::wstring> paths;
        if (!data) return paths;
        size_t start = 0;
        for (size_t i = 0; i <= chars; ++i)
            if (i == chars || data[i] == L'\0')
            {
                if (i > start) paths.emplace_back(data + start, i - start);
                start = i + 1;
            }
        return paths;
    }

    // The full paths of the command line's arguments (after the program's name), from the current folder.
    inline std::vector<std::wstring> CommandLinePaths()
    {
        std::vector<std::wstring> paths;
        int count = 0;
        LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &count);
        if (!argv) return paths;
        for (int i = 1; i < count; ++i)
        {
            wchar_t full[32768];
            DWORD const n = GetFullPathNameW(argv[i], 32768, full, nullptr);
            paths.emplace_back(n > 0 && n < 32768 ? std::wstring(full, n) : std::wstring(argv[i]));
        }
        LocalFree(argv);
        return paths;
    }

    // The open window of this copy, or nullptr.
    inline HWND FindForwardWindow(std::wstring const& homeKey)
    {
        return FindWindowExW(HWND_MESSAGE, nullptr, kForwardClass, homeKey.c_str());
    }

    // Hands the paths to the open window of this copy (none: it comes to the front). False when there is none, or it
    // did not answer within timeoutMs (a window that hangs: the caller starts another).
    inline bool ForwardToRunning(std::wstring const& homeKey, std::vector<std::wstring> const& paths, UINT timeoutMs)
    {
        HWND const w = FindForwardWindow(homeKey);
        if (!w) return false;
        DWORD pid = 0;
        GetWindowThreadProcessId(w, &pid);
        if (pid) AllowSetForegroundWindow(pid);
        std::wstring block = EncodePaths(paths);
        COPYDATASTRUCT cd{};
        cd.dwData = kCopyDataPaths;
        cd.cbData = DWORD(block.size() * sizeof(wchar_t));
        cd.lpData = block.empty() ? nullptr : block.data();
        DWORD_PTR result = 0;
        if (!SendMessageTimeoutW(w, WM_COPYDATA, 0, reinterpret_cast<LPARAM>(&cd), SMTO_ABORTIFHUNG | SMTO_BLOCK, timeoutMs, &result)) return false;
        return result == TRUE;
    }
}
