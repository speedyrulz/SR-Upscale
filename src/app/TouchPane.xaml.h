#pragma once
#include "TouchPane.g.h"

#include "ContextMenu.h"
#include "TouchPaneHost.h"

#include <array>
#include <optional>
#include <string>

namespace winrt::SRUpscale::implementation
{
    // The Touch-up panel (TouchPane.xaml), the right pane of the main window. It shows the values that the settings remember and the sliders of the
    // photo shown, changes them, and tells the window (TouchPaneHost.h). The window reaches it with get_self.
    struct TouchPane : TouchPaneT<TouchPane>
    {
        TouchPane() {}
        void InitializeComponent();

        void SetHost(srup_app::TouchPaneHost* host); // once, before anything else; it outlives the panel
        void ShowValues();                           // everything from host->TouchValues(), after the window has changed them
        void ShowState(srup_app::TouchPaneState const& state); // may be called as often as one likes

        srup_app::ViewTool Tool() const { return m_tool; } // Pick while the eyedropper is chosen
        void ChooseTool(srup_app::ViewTool tool) { ChooseTool(tool, false); }
        // The eyedropper's answer: this color is chosen; nullopt: it was left. The tool before it comes back, and the picker when it asked for this.
        void PickedColor(std::optional<srup_app::Rgb8> color);
        void StepBrush(int32_t by, bool feather); // the keys [ and ], for the chosen tool
        // A number that is being typed counts from now on (a stroke begins, and its box still has the focus). false: none was.
        static bool TakeTyped(Microsoft::UI::Xaml::Controls::NumberBox const& box); // any number box
        bool TakeTypedValue();
        // A right-click that came as a message of the window, in its coordinates. false: nothing here answers it.
        bool RightClickAt(Windows::Foundation::Point at);

        // Above the tools
        void OnUndoClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnRedoClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnResetClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnOriginalToggled(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);

        // The tools and their controls; Strength of the hint color too
        void OnToolClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnMethodClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnAreaClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnFillDownloadClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnToolSlider(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::Primitives::RangeBaseValueChangedEventArgs const&);
        void OnToolBox(Microsoft::UI::Xaml::Controls::NumberBox const&, Microsoft::UI::Xaml::Controls::NumberBoxValueChangedEventArgs const&);

        // Hint color
        void OnShadeSlider(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::Primitives::RangeBaseValueChangedEventArgs const&);
        void OnShadeBox(Microsoft::UI::Xaml::Controls::NumberBox const&, Microsoft::UI::Xaml::Controls::NumberBoxValueChangedEventArgs const&);
        void OnShadeLabelDoubleTapped(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Input::DoubleTappedRoutedEventArgs const&);
        void OnHoldClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnPresetClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnOwnClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnOwnKeyDown(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Input::KeyRoutedEventArgs const&);
        void OnRemoveOwnClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnRemoveOwnsClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnColorBarClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnAddColorClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);

        // Whole photo
        void OnAutoLevelsClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnToneSlider(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::Primitives::RangeBaseValueChangedEventArgs const&);
        void OnToneSliderSized(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::SizeChangedEventArgs const&);
        void OnToneBox(Microsoft::UI::Xaml::Controls::NumberBox const&, Microsoft::UI::Xaml::Controls::NumberBoxValueChangedEventArgs const&);
        void OnToneLabelDoubleTapped(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Input::DoubleTappedRoutedEventArgs const&);

        void OnGroupExpanding(Microsoft::UI::Xaml::Controls::Expander const&, Microsoft::UI::Xaml::Controls::ExpanderExpandingEventArgs const&);
        void OnGroupCollapsed(Microsoft::UI::Xaml::Controls::Expander const&, Microsoft::UI::Xaml::Controls::ExpanderCollapsedEventArgs const&);

    private:
        // A slider of the whole photo with what belongs to it.
        struct ToneRow
        {
            Microsoft::UI::Xaml::Controls::TextBlock label{nullptr};
            Microsoft::UI::Xaml::Controls::Slider slider{nullptr};
            Microsoft::UI::Xaml::Shapes::Rectangle fill{nullptr};
            Microsoft::UI::Xaml::Controls::NumberBox box{nullptr};
            int32_t srup_app::ToneSliders::*value = nullptr;
            srup_app::StepName name{};
        };
        Microsoft::UI::Xaml::Controls::Slider const& TouchSizeSlider() const { return m_sizeSlider; }
        std::array<ToneRow, 8> ToneRows();
        std::array<Microsoft::UI::Xaml::Controls::Primitives::ToggleButton, 7> Tools();
        std::array<Microsoft::UI::Xaml::Controls::Primitives::ToggleButton, 12> Presets();
        std::array<Microsoft::UI::Xaml::Controls::Primitives::ToggleButton, srup_app::kOwnColors> Owns();
        std::array<Microsoft::UI::Xaml::Controls::NumberBox, 14> Boxes();

        // The tool whose controls are shown: the eyedropper has none, those of the tool that comes back after it stay.
        srup_app::ViewTool Shown() const { return m_tool == srup_app::ViewTool::Pick ? m_before : m_tool; }
        void ChooseTool(srup_app::ViewTool tool, bool byPointer);
        int32_t& NumberOf(Windows::Foundation::IInspectable const& control); // the remembered number that a slider or a box stands for
        void TakeNumber(Windows::Foundation::IInspectable const& control, int32_t n);
        void TakeColor(srup_app::PanelColor const& color, bool byPointer);
        void TakeTone(ToneRow const& row, int32_t n, bool atOnce);
        void RemoveOwn(int32_t index);
        // Where the preset Gray does nothing it is dimmed, and a click on it says why: a button that is disabled hears of none. (For now that is nowhere.)
        bool GrayOffered() const { return true; }
        void OpenPicker(srup_app::PanelColor const& from);
        winrt::fire_and_forget ShowPicker();
        void LeaveEyedropper(); // of a picker that waits: it does not come back

        void ShowTool();
        void ShowNumbers();
        void ShowPalette();
        void ShowColors();
        void ShowGray();
        void ShowShade();
        void TakeShade(bool brightness, int32_t n, bool moving);
        void ShowTones();
        void ShowFill(ToneRow const& row);
        void TellHeld(Microsoft::UI::Xaml::Controls::Slider const& slider); // TouchPaneHost::TouchSliderHeld
        void ShowGroups();
        void DimTexts();
        void Later(void (TouchPane::*what)()); // after the event that is being handled

        Microsoft::UI::Xaml::Controls::Slider m_sizeSlider{nullptr};
        std::shared_ptr<ContextMenu> m_ownMenu; // of "Your colors"
        srup_app::TouchPaneHost* m_host = nullptr; // null while the XAML loads: events come then too
        srup_app::ViewTool m_tool = srup_app::ViewTool::Move;
        srup_app::ViewTool m_before = srup_app::ViewTool::Move; // the one that comes back after the eyedropper
        std::optional<srup_app::TouchPaneState> m_state; // as shown last
        srup_app::ToneSliders m_tones;                   // in the controls; ahead of m_state while a slider moves
        winrt::hstring m_softTip;                       // of the button Soft: with why it is off
        srup_app::LookPalette m_swatches;                // what the preset swatches show now, Gray first; those left over are hidden
        std::optional<srup_app::PanelColor> m_beforeGray; // the color that was chosen before Gray
        bool m_grayAsked = false;                         // Gray was clicked where it is not offered, and no color since
        bool m_fillWaits = false; // the tool of the settings is Fill, and its model is not there: Move until it is, or until another tool is chosen
        SRUpscale::ColorDialog m_picker{nullptr}; // while it is open, and while it waits for the eyedropper
        bool m_pickerWaits = false;
        int32_t m_menuOwn = -1;  // the color that the menu is open for
        int32_t m_shadeSlider = -1; // of the two sliders for the color the one that moved last: 1 brightness, 0 saturation
        int32_t m_ownClicked = -1; // the one that was clicked last, for a double-click, and when, in GetTickCount64
        uint64_t m_ownClickedAt = 0;
        bool m_setting = false;  // the panel itself sets sliders and boxes
        bool m_contents = true;  // as TouchPaneState has it
        bool m_colorFits = true; // the chosen tool uses the hint color
    };
}

namespace winrt::SRUpscale::factory_implementation
{
    struct TouchPane : TouchPaneT<TouchPane, implementation::TouchPane>
    {
    };
}
