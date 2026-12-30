// Mouse input that WinUI does not handle the way native Windows controls do.
//
// - Mouse utilities (drag-to-scroll, gesture and wheel tools) post WM_MOUSEWHEEL, WM_MOUSEHWHEEL or right-button
//   messages straight to the window under the cursor. Classic Win32 controls act on those; WinUI takes mouse input as
//   pointer input and ignores them. The window's message stream is watched here so that such a wheel message scrolls
//   the scrollable area under the cursor and such a right-click opens the queue's menu or switches the viewer's sides.
// - A menu is shown in a pop-up window of its own. When that window appears under a still mouse it can keep a resize
//   cursor (up-down arrows) until the mouse moves; the arrow is put back.
#include "pch.h"
#include "MainWindow.xaml.h"
#include "TouchPane.xaml.h"

#include <commctrl.h>
#include <windowsx.h>

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;

namespace
{
    constexpr UINT_PTR kSubclassId = 0x5352u;      // "SR"
    constexpr UINT_PTR kPopupSubclassId = 0x5350u; // "SP"

    bool IsResizeCursor(HCURSOR c)
    {
        for (LPCWSTR id : {IDC_SIZENS, IDC_SIZEWE, IDC_SIZENWSE, IDC_SIZENESW, IDC_SIZEALL})
            if (c == LoadCursorW(nullptr, id)) return true;
        return false;
    }

    LRESULT CALLBACK PopupProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp, UINT_PTR, DWORD_PTR)
    {
        if (msg == WM_SETCURSOR && LOWORD(lp) == HTCLIENT)
        {
            LRESULT r = DefSubclassProc(hwnd, msg, wp, lp);
            if (IsResizeCursor(GetCursor()))
            {
                SetCursor(LoadCursorW(nullptr, IDC_ARROW));
                return TRUE;
            }
            return r;
        }
        if (msg == WM_NCDESTROY) RemoveWindowSubclass(hwnd, &PopupProc, kPopupSubclassId);
        return DefSubclassProc(hwnd, msg, wp, lp);
    }
}

namespace winrt::SRUpscale::implementation
{
    // Watches the top-level window and every child window WinUI created for its content.
    void MainWindow::InstallLegacyMouseHook()
    {
        if (!m_hwnd || m_mouseHookInstalled) return;
        m_mouseHookInstalled = true;
        SetWindowSubclass(m_hwnd, &MainWindow::LegacyMouseProc, kSubclassId, reinterpret_cast<DWORD_PTR>(this));
        EnumChildWindows(
            m_hwnd,
            [](HWND child, LPARAM self) -> BOOL {
                SetWindowSubclass(child, &MainWindow::LegacyMouseProc, kSubclassId, static_cast<DWORD_PTR>(self));
                return TRUE;
            },
            reinterpret_cast<LPARAM>(this));
    }

    LRESULT CALLBACK MainWindow::LegacyMouseProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp, UINT_PTR, DWORD_PTR data)
    {
        auto* self = reinterpret_cast<MainWindow*>(data);
        switch (msg)
        {
        case WM_SETCURSOR:
            if (LOWORD(lp) == HTCLIENT && self->m_viewCursor)
            {
                SetCursor(self->m_viewCursor);
                return TRUE;
            }
            break;
        case WM_MOUSEWHEEL:
        case WM_MOUSEHWHEEL:
        {
            POINT screen{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)}; // wheel messages carry screen coordinates
            if (self->LegacyWheel(screen, GET_WHEEL_DELTA_WPARAM(wp), msg == WM_MOUSEHWHEEL)) return 0;
            break;
        }
        case WM_LBUTTONDOWN:
        case WM_MOUSEMOVE:
        case WM_LBUTTONUP:
        {
            POINT screen{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
            ClientToScreen(hwnd, &screen);
            if (self->TestPointer(msg, wp, screen)) return 0;
            break;
        }
        case WM_RBUTTONUP:
        {
            POINT screen{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
            ClientToScreen(hwnd, &screen);
            if (self->LegacyContextMenu(screen)) return 0;
            break;
        }
        case WM_CONTEXTMENU:
            if (lp != -1) // -1: from the keyboard, which WinUI handles itself
            {
                POINT screen{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
                if (self->LegacyContextMenu(screen)) return 0;
            }
            break;
        case WM_DPICHANGED:
            if (hwnd == self->m_hwnd) self->SetWindowIcon(HIWORD(wp));
            break;
        case WM_NCDESTROY:
            RemoveWindowSubclass(hwnd, &MainWindow::LegacyMouseProc, kSubclassId);
            break;
        }
        return DefSubclassProc(hwnd, msg, wp, lp);
    }

    // Called when a menu opens: its pop-up windows put the arrow back in place of a resize cursor.
    void MainWindow::FixPopupCursor()
    {
        EnumThreadWindows(
            GetCurrentThreadId(),
            [](HWND w, LPARAM) -> BOOL {
                wchar_t cls[128]{};
                GetClassNameW(w, cls, 128);
                if (wcscmp(cls, L"Microsoft.UI.Content.PopupWindowSiteBridge") != 0 || !IsWindowVisible(w)) return TRUE;
                SetWindowSubclass(w, &PopupProc, kPopupSubclassId, 0);
                POINT p{};
                RECT r{};
                GetCursorPos(&p);
                GetWindowRect(w, &r);
                if (PtInRect(&r, p) && IsResizeCursor(GetCursor())) SetCursor(LoadCursorW(nullptr, IDC_ARROW));
                return TRUE;
            },
            0);
    }

    // Screen pixels to the content's coordinates (effective pixels from the content's top-left corner).
    Windows::Foundation::Point MainWindow::XamlPointFromScreen(POINT screen)
    {
        auto root = Content().as<FrameworkElement>();
        double const scale = root.XamlRoot() ? root.XamlRoot().RasterizationScale() : 1.0;
        HWND bridge = FindWindowExW(m_hwnd, nullptr, L"Microsoft.UI.Content.DesktopChildSiteBridge", nullptr);
        ScreenToClient(bridge ? bridge : m_hwnd, &screen);
        return {static_cast<float>(screen.x / scale), static_cast<float>(screen.y / scale)};
    }

    // A right-click delivered as a window message: the queue's menu, if it landed on the list; over the viewer, its sides; a menu of the Touch-up panel.
    bool MainWindow::LegacyContextMenu(POINT screen)
    {
        if (GetTickCount64() - m_menuShownAt < 500) return true; // the input system already opened it
        auto at = XamlPointFromScreen(screen);
        for (auto const& element : Media::VisualTreeHelper::FindElementsInHostCoordinates(at, ViewerHost()))
        {
            if (element == ViewerBottomBar()) break;
            if (element != ViewerPanel()) continue;
            ToggleAfterOnly();
            return true;
        }
        if (m_touchPanelOpen && get_self<implementation::TouchPane>(TouchPanelView())->RightClickAt(at)) return true;
        auto list = QueueList();
        if (list.Visibility() != Visibility::Visible) return false;
        auto bounds = list.TransformToVisual(nullptr).TransformBounds({0, 0, static_cast<float>(list.ActualWidth()),
                                                                       static_cast<float>(list.ActualHeight())});
        if (at.X < bounds.X || at.Y < bounds.Y || at.X >= bounds.X + bounds.Width || at.Y >= bounds.Y + bounds.Height) return false;
        Windows::Foundation::Point local{at.X - bounds.X, at.Y - bounds.Y};
        ShowQueueMenu(QueueRowAt(at), &local);
        return true;
    }

    // Scrolls the innermost scrollable area under the cursor that can move in the wheel's direction. One wheel notch
    // (120) moves by the system's "lines per notch" setting, 16 effective pixels a line; finer deltas move less.
    bool MainWindow::LegacyWheel(POINT screen, int delta, bool horizontal)
    {
        if (QueueMenu().IsOpen()) QueueMenu().Hide(); // a wheel turn closes the queue menu and scrolls
        auto at = XamlPointFromScreen(screen);
        if (!horizontal && ViewerWheelAt(at, delta)) return true; // over the viewer the wheel zooms
        ScrollViewer viewer{nullptr};
        for (auto const& element : Media::VisualTreeHelper::FindElementsInHostCoordinates(at, Content()))
        {
            for (DependencyObject d = element; d && !viewer; d = Media::VisualTreeHelper::GetParent(d))
                if (auto sv = d.try_as<ScrollViewer>())
                    if ((horizontal ? sv.ScrollableWidth() : sv.ScrollableHeight()) > 0) viewer = sv;
            if (viewer) break;
        }
        if (!viewer) return false;

        UINT lines = 3;
        SystemParametersInfoW(horizontal ? SPI_GETWHEELSCROLLCHARS : SPI_GETWHEELSCROLLLINES, 0, &lines, 0);
        double const viewport = horizontal ? viewer.ViewportWidth() : viewer.ViewportHeight();
        double const perNotch = lines == WHEEL_PAGESCROLL ? viewport : lines * 16.0;
        double const step = perNotch * delta / WHEEL_DELTA;

        // Steps that come quickly one after another add up, even before the viewer has moved.
        uint64_t const now = GetTickCount64();
        bool const continuing = m_wheelViewer == viewer && now - m_wheelAt < 250;
        double const current = horizontal ? viewer.HorizontalOffset() : viewer.VerticalOffset();
        double target = (continuing ? m_wheelTarget : current) + (horizontal ? step : -step);
        target = std::clamp(target, 0.0, horizontal ? viewer.ScrollableWidth() : viewer.ScrollableHeight());
        m_wheelViewer = viewer;
        m_wheelTarget = target;
        m_wheelAt = now;
        if (horizontal) viewer.ChangeView(target, nullptr, nullptr, true);
        else viewer.ChangeView(nullptr, target, nullptr, true);
        return true;
    }
}
