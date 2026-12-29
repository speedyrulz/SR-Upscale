#include "pch.h"
#include "App.xaml.h"
#include "MainWindow.xaml.h"
#include "AppContext.h"
#include "SingleInstance.h"
#include "CrashLog.h"
#include "FrameTimes.h"
#include "Looks.h"

#include <cstdio>

using namespace winrt;
using namespace Microsoft::UI::Xaml;

namespace winrt::SRUpscale::implementation
{
    App::App()
    {
        auto& ctx = srup_app::Ctx();
        ctx.Load();
        // SRUpscale.log beside the program, only when Settings > Advanced > Crash log is on (CrashLog.h). When the folder
        // cannot be written the switch goes off for this run and the window says why (MainWindow, at start).
        if (ctx.settings.crashLog)
        {
            if (unsigned long const error = srup_app::StartCrashLog(ctx.homeDir, srup_app::kAppVersion); error != 0)
            {
                ctx.settings.crashLog = false;
                ctx.crashLogRefused = srup_app::SystemErrorText(error);
            }
        }
        else
            srup_app::RemoveEarlierMarks(ctx.homeDir); // turned off after a crash: its mark is not kept
        // An exception no handler took: noted in the log when it is on, then the application ends as before (not marked
        // handled).
        UnhandledException([](IInspectable const&, UnhandledExceptionEventArgs const& e) {
            char code[16];
            std::snprintf(code, sizeof code, "0x%08X", static_cast<uint32_t>(e.Exception().value));
            srup_app::LogCrashNote("crash: unhandled exception in the window: " + srup_app::ToUtf8(e.Message()) + " (" + code + ")");
#if defined(_DEBUG)
            if (IsDebuggerPresent()) __debugbreak();
#endif
        });
    }

    void App::OnLaunched([[maybe_unused]] LaunchActivatedEventArgs const& e)
    {
        // One window per copy (SingleInstance.h); the launcher hands files over before it starts this exe, this covers a
        // direct start and two starts at the same moment. The first start owns the mutex for its lifetime (it is never
        // released); a later one waits up to 5 s for the first one's window, hands it the files and ends.
        std::wstring const key = srup_single::InstanceKey(srup_app::Ctx().homeDir);
        HANDLE const instance = CreateMutexW(nullptr, TRUE, srup_single::MutexName(key).c_str());
        bool const another = instance && GetLastError() == ERROR_ALREADY_EXISTS;
        if (another)
        {
            std::vector<std::wstring> const paths = srup_single::CommandLinePaths();
            for (int i = 0; i < 50; ++i)
            {
                if (srup_single::ForwardToRunning(key, paths, 5000))
                {
                    srup_app::EndCrashLog(); // a clean end: not to be read as a crash at the next start
                    Exit();
                    return;
                }
                if (srup_single::FindForwardWindow(key)) break; // there, but not answering: this start opens its own
                if (WaitForSingleObject(instance, 100) != WAIT_TIMEOUT) break; // the first one has ended: this start owns it now
            }
        }
        // This thread draws, with many others at work beside it while a change is composed: one step up, and it has its turn at once.
        srup_app::Frames().Open(srup_app::Ctx().homeDir + L"frame-times.txt");
        if (!srup_app::Frames().Compares()) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        srup_app::PutLook(srup_app::Ctx().settings.look, srup_app::Ctx().settings.accent);
        window = make<MainWindow>();
        window.Activate();
    }
}
