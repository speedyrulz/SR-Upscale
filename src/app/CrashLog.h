// The crash log, SRUpscale.log: what is known when the application ends unexpectedly. It stays on this PC; nothing is
// sent anywhere. Plain Win32 (no WinRT), so the unit tests compile it.
//
// Off unless Settings > Advanced > Crash log is on (otherwise the program keeps no logs but the short records of the runs on
// a rented GPU, RunRecord.h), and only ever beside the program (SRUpscale.exe, where SRUpscale.ini is): no other folder. When that folder cannot be written, there is no log.
//
// A crash that reaches the process is written at once: an exception no code caught (with the module and offset), and
// std::terminate on the thread that started the log (with the exception's message; the C++ runtime keeps a terminate
// handler per thread). One that ends the process without running any of its code (a C++/WinRT fail-fast, std::terminate
// on another thread, a kill) is found at the next start: each running window keeps a mark file open, and a mark that
// is left over with no window holding it belongs to a start that did not close. Its crash, if Windows recorded one
// (Application Error, event 1000), is then copied from the Windows event log.
#pragma once

#include <cstdint>
#include <string>

namespace srup_app
{
    // Starts the log in `folder` (the program's, with a trailing backslash) and from then on records crashes. Quick: call
    // it first thing, on the UI thread (std::terminate's handler is per thread). Returns 0, or the Windows error that kept
    // it from writing there: its mark file cannot be made, or an existing log cannot be added to. Nothing is recorded then.
    unsigned long StartCrashLog(std::wstring const& folder, char const* appVersion);
    // Stops recording (the setting turned off), on the UI thread: this window's mark goes, the handlers stop writing.
    // SRUpscale.log itself stays.
    void StopCrashLog();
    // With the log off: the marks earlier starts left in `folder` are removed unread (a running window's is kept).
    void RemoveEarlierMarks(std::wstring const& folder);
    // Adds the engine's version to what a crash line says (once srupengine.dll has loaded).
    void SetCrashLogEngine(char const* engineVersion);
    // A line in the log, such as the message of an exception the window did not handle.
    void LogCrashNote(std::string const& text);
    // The earlier starts that did not close: written to the log, their marks removed. Reads the Windows event log, so
    // call it off the UI thread. Returns how many of them are known to have crashed.
    int ReviewEarlierEnds();
    // A clean exit: this window's mark goes.
    void EndCrashLog();
    // A folder as messages show it: without its trailing backslash.
    inline std::wstring CrashLogFolderText(std::wstring folder)
    {
        while (folder.size() > 3 && (folder.back() == L'\\' || folder.back() == L'/')) folder.pop_back();
        return folder;
    }
    // The log file; empty while the log is off.
    std::wstring CrashLogPath();

    // ---- parts, for the tests ----

    // A window's mark file: SRUpscale-<process id>-<process creation time, hex FILETIME>.running
    struct RunMark
    {
        uint32_t pid = 0;
        uint64_t created = 0;
    };
    std::wstring RunMarkName(RunMark const& m);
    bool ParseRunMarkName(std::wstring const& name, RunMark& m);

    // A Windows Application Error event (ID 1000), from its XML as the event log renders it.
    struct AppErrorEvent
    {
        std::string time, appName, appVersion, moduleName, moduleVersion, exceptionCode, faultingOffset;
        uint32_t pid = 0;
        uint64_t created = 0;
    };
    bool ParseAppErrorEvent(std::string const& xml, AppErrorEvent& e);
    // The event is about the process of the mark (the same id, started within a second).
    bool SameProcess(AppErrorEvent const& e, RunMark const& m);

    // "2026-12-20 23:04:10  text\r\n" in out[cap]; a long text is cut so that the line still ends with \r\n. Returns the
    // length.
    size_t FormatLogLine(char* out, size_t cap, uint16_t year, uint16_t month, uint16_t day, uint16_t hour, uint16_t minute, uint16_t second,
                         char const* text);
    // The end of a log that grew past maxBytes, from the start of a line.
    std::string TrimLogText(std::string const& text, size_t maxBytes);
    // An error message with the paths in it replaced by <path> (they may name the user's folders and pictures).
    std::string RedactPaths(std::string const& text);
}
