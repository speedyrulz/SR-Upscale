// SRUpscale.exe, the launcher: starts res\SRUpscale.App.exe with the same command line and working directory, lets
// it take the foreground, and exits; when a window of this copy is open already, hands it the files instead
// (SingleInstance.h). Plain Win32: it loads nothing of the Windows App SDK.
#include <windows.h>

#include <string>

#include "../app/Layout.h"
#include "../app/SingleInstance.h"

namespace
{
    // The command line after the program's own name, exactly as given (the rules for the first argument: quoted up to
    // the next quote, otherwise up to the first space or tab; no escapes).
    wchar_t const* ArgumentsOf(wchar_t const* line)
    {
        if (*line == L'"')
        {
            ++line;
            while (*line && *line != L'"') ++line;
            if (*line == L'"') ++line;
        }
        else
        {
            while (*line && *line != L' ' && *line != L'\t') ++line;
        }
        while (*line == L' ' || *line == L'\t') ++line;
        return line;
    }

    std::wstring SystemMessage(DWORD error)
    {
        wchar_t* text = nullptr;
        DWORD const n = FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr,
                                       error, 0, reinterpret_cast<wchar_t*>(&text), 0, nullptr);
        std::wstring s = n ? std::wstring(text, n) : L"Error " + std::to_wstring(error);
        if (text) LocalFree(text);
        while (!s.empty() && (s.back() == L'\n' || s.back() == L'\r' || s.back() == L' ')) s.pop_back();
        return s;
    }

    int Fail(std::wstring const& text)
    {
        MessageBoxW(nullptr, text.c_str(), L"SR Upscale", MB_OK | MB_ICONERROR);
        return 1;
    }
}

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int)
{
    std::wstring self(32768, L'\0');
    DWORD const n = GetModuleFileNameW(nullptr, self.data(), static_cast<DWORD>(self.size()));
    if (n == 0 || n >= self.size()) return Fail(L"SR Upscale could not find its own folder.");
    self.resize(n);
    std::wstring const home = self.substr(0, self.find_last_of(L'\\') + 1);
    std::wstring const app = home + srup_layout::kAppFolder + L"\\" + srup_layout::kAppExeName;

    // A window of this copy is open: the files join its queue (none: it comes to the front). One that does not answer
    // within a few seconds hangs, and a new window starts.
    if (srup_single::ForwardToRunning(srup_single::InstanceKey(home), srup_single::CommandLinePaths(), 5000)) return 0;

    DWORD const attributes = GetFileAttributesW(app.c_str());
    if (attributes == INVALID_FILE_ATTRIBUTES || (attributes & FILE_ATTRIBUTE_DIRECTORY))
        return Fail(L"The application file is missing:\n\n" + app + L"\n\nUnpack the whole SR Upscale folder again, with its res folder.");

    std::wstring command = L"\"" + app + L"\"";
    if (wchar_t const* arguments = ArgumentsOf(GetCommandLineW()); *arguments) command += std::wstring(L" ") + arguments;

    // The launcher's own start-up information (show state, monitor, a shortcut's name) passes on; the C runtime's
    // inherited-handle block does not.
    STARTUPINFOW si{};
    GetStartupInfoW(&si);
    si.cb = sizeof(si);
    si.lpReserved = nullptr;
    si.cbReserved2 = 0;
    si.lpReserved2 = nullptr;
    PROCESS_INFORMATION pi{};
    // Suspended until it may take the foreground, so its window cannot appear before that. The working directory is
    // the launcher's (nullptr: inherited).
    if (!CreateProcessW(app.c_str(), command.data(), nullptr, nullptr, FALSE, CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT, nullptr, nullptr, &si, &pi))
        return Fail(L"SR Upscale could not be started:\n\n" + app + L"\n\n" + SystemMessage(GetLastError()));
    AllowSetForegroundWindow(pi.dwProcessId);
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return 0;
}
