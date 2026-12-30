// The look and the color of the window (Settings > Theme): our own colors put over WinUI's. "Standard" with "Windows" puts none: the window then
// has WinUI's colors and the accent color chosen in Windows. Windows' contrast themes keep their own colors with every choice.
#pragma once

#include "Settings.h"

#include <winrt/Microsoft.UI.Xaml.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.UI.h>

#include <optional>

namespace srup_app
{
    // Puts them into the application's resources, in place of the ones before. With a window open (`live`) WinUI's own accent brushes get their color
    // too; the window then takes over the rest with Refresh. False: WinUI refused, and nothing was changed.
    bool PutLook(Look look, Accent accent, bool live = false);

    // The element and all in it look their colors up again.
    void Refresh(winrt::Microsoft::UI::Xaml::FrameworkElement const& element);

    // The title bar is drawn by Windows. Empty: its own color.
    winrt::Windows::Foundation::IReference<winrt::Windows::UI::Color> TitleBarColor(Look look, bool dark);

    // For the list of colors, as the window has them with that look. Accent::Windows: the one chosen in Windows.
    winrt::Windows::UI::Color SampleOf(Look look, Accent accent);
}
