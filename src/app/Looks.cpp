#include "pch.h"
#include "Looks.h"
#include "CrashLog.h"

#include <winrt/Windows.UI.ViewManagement.h>

#include <array>

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using Windows::UI::Color;

namespace srup_app
{
    namespace
    {
        // The seven shades that Windows makes of an accent color, and WinUI takes: in the dark theme it fills with light2 under black text and
        // writes links in light3, in the light one with dark1 under white text and dark2. Each text has 5:1 or more on its color.
        struct Shades
        {
            uint32_t light3, light2, light1, base, dark1, dark2, dark3;
        };
        constexpr Shades kShades[] = {
            {},                                                                   // Windows: none of ours
            {0xFFB3AE, 0xFF7A74, 0xF24A47, 0xDC1F26, 0xB5121B, 0x7F0A11, 0x450307}, // Red
            {0x99EBFF, 0x4CC2FF, 0x0091F8, 0x0078D4, 0x0067C0, 0x003E92, 0x001A68}, // Blue: Windows' own shades
            {0x9BE8E8, 0x45CDCF, 0x12A5A9, 0x038387, 0x00696D, 0x004A4D, 0x002628}, // Teal
            {0xE0E0E0, 0xBDBDBD, 0x919191, 0x737373, 0x5C5C5C, 0x3B3B3B, 0x1C1C1C}, // Gray: no color at all beside a photo
        };

        // Ink fills with one color, `fill`, under white text in both themes (4.5:1 or more). Its links are `link` in the dark theme and dark2
        // and dark3 in the light one, where a button turns `hover` and `pressed` under the pointer. No fill: Ink takes the shades above.
        struct Filled
        {
            uint32_t link, fill, dark2, dark3, hover, pressed;
        };
        constexpr Filled kFilled[] = {
            {},                                                             // Windows
            {0xFF6B72, 0xED000D, 0xD0000B, 0xB4000A, 0xC8000B, 0xA60009}, // Red: that of the RulZ AI Tools design guide
            {0x4CC2FF, 0x0070C9, 0x0067C0, 0x003E92, 0x0067C0, 0x003E92}, // Blue
            {0x45CDCF, 0x007A7F, 0x00696D, 0x004A4D, 0x00696D, 0x004A4D}, // Teal
            {},                                                             // Gray
        };
        constexpr uint32_t kInkDark = 0x050505, kInkLight = 0xFFFFFF; // the window itself

        Color ColorOf(uint32_t rgb)
        {
            return {255, static_cast<uint8_t>(rgb >> 16), static_cast<uint8_t>(rgb >> 8), static_cast<uint8_t>(rgb)};
        }

        Filled const* FilledOf(bool ink, Accent accent)
        {
            Filled const& f = kFilled[static_cast<size_t>(accent)];
            return ink && f.fill ? &f : nullptr;
        }

        void Brushes(ResourceDictionary const& to, uint32_t rgb, std::initializer_list<wchar_t const*> keys)
        {
            for (wchar_t const* key : keys) to.Insert(box_value(key), Media::SolidColorBrush(ColorOf(rgb)));
        }

        // A text field that is off would look as if it were on: its state is lost when the theme changes twice at once.
        void DisabledAgain(DependencyObject const& in)
        {
            if (auto const box = in.try_as<Controls::TextBox>(); box && !box.IsEnabled())
            {
                VisualStateManager::GoToState(box, L"Normal", false);
                VisualStateManager::GoToState(box, L"Disabled", false);
                return;
            }
            for (int32_t i = 0, n = Media::VisualTreeHelper::GetChildrenCount(in); i < n; ++i) DisabledAgain(Media::VisualTreeHelper::GetChild(in, i));
        }

        // The seven shades in force, light3 first, the accent color itself in the middle.
        using Seven = std::array<Color, 7>;
        Seven SevenOf(bool ink, Accent accent)
        {
            if (accent == Accent::Windows)
            {
                using Windows::UI::ViewManagement::UIColorType;
                Windows::UI::ViewManagement::UISettings const now;
                return {now.GetColorValue(UIColorType::AccentLight3), now.GetColorValue(UIColorType::AccentLight2), now.GetColorValue(UIColorType::AccentLight1),
                        now.GetColorValue(UIColorType::Accent), now.GetColorValue(UIColorType::AccentDark1), now.GetColorValue(UIColorType::AccentDark2),
                        now.GetColorValue(UIColorType::AccentDark3)};
            }
            if (Filled const* const f = FilledOf(ink, accent))
                return {ColorOf(f->link), ColorOf(f->fill), ColorOf(f->fill), ColorOf(f->fill), ColorOf(f->fill), ColorOf(f->dark2), ColorOf(f->dark3)};
            Shades const& s = kShades[static_cast<size_t>(accent)];
            return {ColorOf(s.light3), ColorOf(s.light2), ColorOf(s.light1), ColorOf(s.base), ColorOf(s.dark1), ColorOf(s.dark2), ColorOf(s.dark3)};
        }

        // With a window open. WinUI's accent brushes keep the color that they were first used with, so they get the new one here; all that is painted
        // with them follows at once. (To exchange WinUI's whole dictionary instead fails now and then, E_POINTER, and leaves the window half changed.)
        // The shade of each in the dark and in the light theme is as in WinUI's generic.xaml.
        void Recolor(Seven const& shades)
        {
            struct Use
            {
                wchar_t const* key;
                uint8_t dark, light;
            };
            enum : uint8_t { Light3, Light2, Light1, Base, Dark1, Dark2, Dark3 };
            constexpr Use kUses[] = {{L"AccentFillColorDefaultBrush", Light2, Dark1},       {L"AccentFillColorSecondaryBrush", Light2, Dark1},
                                     {L"AccentFillColorTertiaryBrush", Light2, Dark1},      {L"AccentFillColorSelectedTextBackgroundBrush", Base, Base},
                                     {L"AccentTextFillColorPrimaryBrush", Light3, Dark2},   {L"AccentTextFillColorSecondaryBrush", Light3, Dark3},
                                     {L"AccentTextFillColorTertiaryBrush", Light2, Dark1},  {L"AccentAAFillColorDefaultBrush", Light2, Dark1},
                                     {L"AccentAAFillColorSecondaryBrush", Light3, Dark2},   {L"AccentAAFillColorTertiaryBrush", Light1, Base},
                                     {L"SystemFillColorAttentionBrush", Light2, Base},      {L"TextControlElevationBorderFocusedBrush", Light2, Dark1}};
            for (auto const& d : Application::Current().Resources().MergedDictionaries())
            {
                if (!d.try_as<Controls::XamlControlsResources>()) continue;
                for (bool const dark : {true, false})
                {
                    auto const theme = d.ThemeDictionaries().Lookup(box_value(dark ? L"Default" : L"Light")).as<ResourceDictionary>();
                    for (Use const& use : kUses)
                    {
                        Color const color = shades[dark ? use.dark : use.light];
                        auto const brush = theme.Lookup(box_value(use.key));
                        if (auto const one = brush.try_as<Media::SolidColorBrush>()) one.Color(color);
                        else if (auto const line = brush.try_as<Media::LinearGradientBrush>()) line.GradientStops().GetAt(0).Color(color); // under a text field
                    }
                }
            }
        }

        constexpr wchar_t kMark[] = L"SrupLook"; // finds the dictionary again

        ResourceDictionary Colors(bool ink, Accent accent)
        {
            ResourceDictionary all, dark, light;
            all.Insert(box_value(kMark), box_value(true));
            if (accent != Accent::Windows)
            {
                constexpr wchar_t const* kKeys[] = {L"SystemAccentColorLight3", L"SystemAccentColorLight2", L"SystemAccentColorLight1", L"SystemAccentColor",
                                                    L"SystemAccentColorDark1", L"SystemAccentColorDark2", L"SystemAccentColorDark3"};
                Seven const seven = SevenOf(ink, accent);
                for (size_t i = 0; i < seven.size(); ++i) all.Insert(box_value(kKeys[i]), box_value(seven[i]));
                if (Filled const* const f = FilledOf(ink, accent))
                {
                    Brushes(dark, 0xFFFFFF,
                            {L"AccentButtonForeground", L"AccentButtonForegroundPointerOver", L"AccentButtonForegroundPressed", L"CheckBoxCheckGlyphForegroundChecked",
                             L"CheckBoxCheckGlyphForegroundCheckedPointerOver", L"CheckBoxCheckGlyphForegroundCheckedPressed", L"ToggleSwitchKnobFillOn",
                             L"ToggleSwitchKnobFillOnPointerOver", L"ToggleSwitchKnobFillOnPressed", L"RadioButtonCheckGlyphFill",
                             L"RadioButtonCheckGlyphFillPointerOver", L"RadioButtonCheckGlyphFillPressed"});
                    // Darker under the pointer: WinUI lets the white window through, and white text would fade.
                    Brushes(light, f->hover, {L"AccentButtonBackgroundPointerOver"});
                    Brushes(light, f->pressed, {L"AccentButtonBackgroundPressed"});
                    Brushes(light, 0xFFFFFF, {L"AccentButtonForegroundPressed"});
                }
                if (accent == Accent::Red) // a run and a note in red would look like a failure
                {
                    Brushes(dark, 0xC8C8C8, {L"ProgressBarForeground"});
                    Brushes(light, 0x5C5C5C, {L"ProgressBarForeground"});
                    Brushes(dark, ink ? 0xA3A3AB : 0xC8C8C8, {L"InfoBarInformationalSeverityIconBackground"});
                    Brushes(light, ink ? 0x5F6068 : 0x5C5C5C, {L"InfoBarInformationalSeverityIconBackground"});
                    if (ink) // the design guide's focus ring
                    {
                        Brushes(dark, 0xED000D, {L"SystemControlFocusVisualPrimaryBrush"});
                        Brushes(light, 0xED000D, {L"SystemControlFocusVisualPrimaryBrush"});
                    }
                }
            }
            if (ink)
            {
                // What is chosen is inverted, whatever the color.
                Brushes(dark, 0xF2F2F3, {L"ToggleButtonBackgroundChecked"});
                Brushes(dark, 0xD4D4D8, {L"ToggleButtonBackgroundCheckedPointerOver"});
                Brushes(dark, 0xA3A3AB, {L"ToggleButtonBackgroundCheckedPressed"});
                Brushes(dark, 0x050505, {L"ToggleButtonForegroundChecked", L"ToggleButtonForegroundCheckedPointerOver", L"ToggleButtonForegroundCheckedPressed"});
                Brushes(light, 0x111114, {L"ToggleButtonBackgroundChecked"});
                Brushes(light, 0x2A2A30, {L"ToggleButtonBackgroundCheckedPointerOver"});
                Brushes(light, 0x5F6068, {L"ToggleButtonBackgroundCheckedPressed"});
                Brushes(light, 0xFFFFFF, {L"ToggleButtonForegroundChecked", L"ToggleButtonForegroundCheckedPointerOver", L"ToggleButtonForegroundCheckedPressed"});
                // The surfaces, in the design guide's near-neutral grays: the window, the panes, the empty viewer, the line under it with its labels,
                // the dialogs.
                Brushes(dark, kInkDark, {L"ApplicationPageBackgroundThemeBrush"});
                Brushes(dark, 0x0C0C0E, {L"LayerFillColorDefaultBrush", L"ContentDialogBackground", L"ContentDialogTopOverlay"});
                Brushes(dark, 0x0C0C0C, {L"SolidBackgroundFillColorTertiaryBrush"});
                Brushes(dark, 0x1C1C1C, {L"AcrylicBackgroundFillColorDefaultBrush"});
                Brushes(dark, 0x232328, {L"ContentDialogBorderBrush"});
                Brushes(light, kInkLight, {L"ApplicationPageBackgroundThemeBrush"});
                Brushes(light, 0xF5F5F7, {L"LayerFillColorDefaultBrush", L"ContentDialogBackground", L"ContentDialogTopOverlay"});
                Brushes(light, 0xD9D9DE, {L"ContentDialogBorderBrush"});
            }
            // "HighContrast" is empty but needed: without it a contrast theme would take the colors of one of the others.
            all.ThemeDictionaries().Insert(box_value(L"HighContrast"), ResourceDictionary());
            all.ThemeDictionaries().Insert(box_value(L"Dark"), dark);
            all.ThemeDictionaries().Insert(box_value(L"Light"), light);
            return all;
        }
    }

    bool PutLook(Look look, Accent accent, bool live)
    {
        auto const merged = Application::Current().Resources().MergedDictionaries();
        uint32_t const before = merged.Size();
        bool const ink = look == Look::Ink, ours = ink || accent != Accent::Windows;
        bool const had = before && merged.GetAt(before - 1).HasKey(box_value(kMark));
        try
        {
            if (ours) merged.Append(Colors(ink, accent));
            if (had) merged.RemoveAt(before - 1);
            if (live) Recolor(SevenOf(ink, accent));
            return true;
        }
        catch (hresult_error const& e)
        {
            while (merged.Size() > before) merged.RemoveAtEnd();
            LogCrashNote("the colors stay as they are until the next start: " + ToUtf8(e.message()));
            return false;
        }
    }

    void Refresh(FrameworkElement const& element)
    {
        ElementTheme const chosen = element.RequestedTheme();
        element.RequestedTheme(element.ActualTheme() == ElementTheme::Dark ? ElementTheme::Light : ElementTheme::Dark);
        element.RequestedTheme(chosen);
        // Later: until then the change is still under way in them.
        element.DispatcherQueue().TryEnqueue(Microsoft::UI::Dispatching::DispatcherQueuePriority::Low, [weak = make_weak(element)] {
            if (auto const now = weak.get()) DisabledAgain(now);
        });
    }

    Windows::Foundation::IReference<Color> TitleBarColor(Look look, bool dark)
    {
        if (look != Look::Ink || Windows::UI::ViewManagement::AccessibilitySettings().HighContrast()) return nullptr;
        return ColorOf(dark ? kInkDark : kInkLight);
    }

    Color SampleOf(Look look, Accent accent)
    {
        if (accent == Accent::Windows)
            return Windows::UI::ViewManagement::UISettings().GetColorValue(Windows::UI::ViewManagement::UIColorType::Accent);
        if (look == Look::Ink && accent == Accent::Red) return ColorOf(FilledOf(true, accent)->fill); // the design guide's red, not a shade of ours
        return ColorOf(kShades[static_cast<size_t>(accent)].base);
    }
}
