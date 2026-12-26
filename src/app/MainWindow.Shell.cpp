// The window's place in the Windows shell: its icon; its taskbar identity, so that pinning the running window pins the
// launcher at the top of the release folder and not the exe in res\ (Layout.h); and the files given on the command line
// (files dropped on the launcher or on the exe, "Open with", Send to), also when another start hands them over.
#include "pch.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"
#include "IconIds.h"
#include "Layout.h"
#include "RemoteHost.h"
#include "SingleInstance.h"

#include <propkey.h>
#include <propvarutil.h>
#include <shellapi.h>
#include <shobjidl.h>

using namespace winrt;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    namespace
    {
        // Of a test window (RemoteHost.h): the taskbar does not group it with real ones.
        constexpr wchar_t kTestAppUserModelId[] = L"SRUpscale.Desktop.Test";

        void SetString(IPropertyStore* store, PROPERTYKEY const& key, std::wstring const& value)
        {
            PROPVARIANT v;
            if (value.empty()) PropVariantInit(&v);
            else if (FAILED(InitPropVariantFromString(value.c_str(), &v))) return;
            store->SetValue(key, v);
            PropVariantClear(&v);
        }
    }

    // The relaunch command only counts together with an explicit AppUserModel ID on the same window; all four are set
    // together, and taken away again before the window goes (set = false). A test window cannot be pinned: what is pinned starts
    // without the environment variable, and so a window that rents for real.
    void MainWindow::SetTaskbarIdentity(bool set)
    {
        if (!m_hwnd) return;
        com_ptr<IPropertyStore> store;
        if (FAILED(SHGetPropertyStoreForWindow(m_hwnd, IID_PPV_ARGS(store.put())))) return;
        if (RemoteBackend() == RemoteMode::Test)
        {
            PROPVARIANT prevent;
            PropVariantInit(&prevent);
            if (set) InitPropVariantFromBoolean(TRUE, &prevent);
            store->SetValue(PKEY_AppUserModel_PreventPinning, prevent); // it counts only when it is set before the ID
            PropVariantClear(&prevent);
            SetString(store.get(), PKEY_AppUserModel_ID, set ? kTestAppUserModelId : L"");
            store->Commit();
            return;
        }
        std::wstring const launcher = Ctx().launcherPath;
        SetString(store.get(), PKEY_AppUserModel_ID, set ? srup_layout::kAppUserModelId : L"");
        SetString(store.get(), PKEY_AppUserModel_RelaunchCommand, set ? L"\"" + launcher + L"\"" : L"");
        SetString(store.get(), PKEY_AppUserModel_RelaunchDisplayNameResource, set ? std::wstring(kAppName) : L"");
        // "<file>,-<id>" names an icon by resource ID; the launcher's icon is the one this window shows.
        std::wstring const icon = launcher + L",-" + std::to_wstring(IDI_SRUP_APP);
        SetString(store.get(), PKEY_AppUserModel_RelaunchIconResource, set ? icon : L"");
        store->Commit();
    }

    // The title bar and the taskbar show the exe's own icon (IconIds.h), loaded at the sizes for the window's DPI: the
    // .ico has a drawing for each common size, so Windows need not scale one. Called again when the DPI changes. (Not
    // LoadIconWithScaleDown: it is only in Common Controls 6, which this exe does not load.)
    void MainWindow::SetWindowIcon(UINT dpi)
    {
        if (!m_hwnd) return;
        if (dpi == 0) dpi = GetDpiForWindow(m_hwnd);
        auto load = [dpi](int metricX, int metricY) {
            return static_cast<HICON>(LoadImageW(GetModuleHandleW(nullptr), MAKEINTRESOURCEW(IDI_SRUP_APP), IMAGE_ICON,
                                                 GetSystemMetricsForDpi(metricX, dpi),
                                                 GetSystemMetricsForDpi(metricY, dpi), LR_DEFAULTCOLOR));
        };
        HICON smallIcon = load(SM_CXSMICON, SM_CYSMICON);
        HICON bigIcon = load(SM_CXICON, SM_CYICON);
        if (smallIcon) SendMessageW(m_hwnd, WM_SETICON, ICON_SMALL, reinterpret_cast<LPARAM>(smallIcon));
        if (bigIcon) SendMessageW(m_hwnd, WM_SETICON, ICON_BIG, reinterpret_cast<LPARAM>(bigIcon));
        if (smallIcon && m_iconSmall) DestroyIcon(m_iconSmall);
        if (bigIcon && m_iconBig) DestroyIcon(m_iconBig);
        if (smallIcon) m_iconSmall = smallIcon;
        if (bigIcon) m_iconBig = bigIcon;
    }

    // Every argument after the program's name that names an existing file or folder is opened as if dropped on the
    // window; anything else is ignored.
    void MainWindow::OpenCommandLineFiles()
    {
        SetupVideo(); // the video jobs left unfinished come first, as paused items
        int count = 0;
        LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &count);
        std::vector<std::wstring> paths;
        for (int i = 1; argv && i < count; ++i)
            if (GetFileAttributesW(argv[i]) != INVALID_FILE_ATTRIBUTES) paths.emplace_back(argv[i]);
        if (argv) LocalFree(argv);
        m_commandLineOpened = true;
        auto const early = std::exchange(m_forwardedEarly, {});
        if (paths.empty() && early.empty()) OpenPlayerTest(); // a test video for the player, when asked for (MainWindow.Player.cpp)
        if (!paths.empty()) AddPaths(std::move(paths));
        for (auto const& handOver : early) AddPaths(handOver, true); // each on its own, as later ones
    }

    void MainWindow::StartForwarding()
    {
        static ATOM const registered = [] {
            WNDCLASSEXW wc{};
            wc.cbSize = sizeof wc;
            wc.lpfnWndProc = &MainWindow::ForwardProc;
            wc.hInstance = GetModuleHandleW(nullptr);
            wc.lpszClassName = srup_single::kForwardClass;
            return RegisterClassExW(&wc);
        }();
        if (!registered) return;
        std::wstring const key = srup_single::InstanceKey(Ctx().homeDir);
        m_forward = CreateWindowExW(0, srup_single::kForwardClass, key.c_str(), 0, 0, 0, 0, 0, HWND_MESSAGE, nullptr, GetModuleHandleW(nullptr), nullptr);
        if (!m_forward) return;
        SetWindowLongPtrW(m_forward, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(this));
        Closed([this](auto const&, auto const&) {
            if (!m_forward) return;
            SetWindowLongPtrW(m_forward, GWLP_USERDATA, 0);
            DestroyWindow(m_forward);
            m_forward = nullptr;
        });
    }

    // Another start's files (none: just to the front). The window comes to the front at once, while the sender, which
    // allowed it, waits; the files join the queue from the dispatcher (during a run they wait for the next one).
    LRESULT CALLBACK MainWindow::ForwardProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp)
    {
        if (msg != WM_COPYDATA) return DefWindowProcW(hwnd, msg, wp, lp);
        auto* self = reinterpret_cast<MainWindow*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        auto const* cd = reinterpret_cast<COPYDATASTRUCT const*>(lp);
        if (!self || self->m_closing || !cd || cd->dwData != srup_single::kCopyDataPaths) return FALSE;
        std::vector<std::wstring> paths;
        for (auto& p : srup_single::DecodePaths(static_cast<wchar_t const*>(cd->lpData), cd->cbData / sizeof(wchar_t)))
            if (GetFileAttributesW(p.c_str()) != INVALID_FILE_ATTRIBUTES) paths.push_back(std::move(p));
        if (IsIconic(self->m_hwnd)) ShowWindow(self->m_hwnd, SW_RESTORE);
        SetForegroundWindow(self->m_hwnd);
        if (!paths.empty())
            self->DispatcherQueue().TryEnqueue([weak = self->get_weak(), paths = std::move(paths)]() mutable {
                auto me = weak.get();
                if (!me || me->m_closing) return;
                if (!me->m_commandLineOpened)
                {
                    // The engine is still loading: after the command line's files, once it is there.
                    me->m_forwardedEarly.push_back(std::move(paths));
                    return;
                }
                me->AddPaths(std::move(paths), true);
            });
        return TRUE;
    }
}
