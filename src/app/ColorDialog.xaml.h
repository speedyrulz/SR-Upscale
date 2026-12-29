#pragma once
#include "ColorDialog.g.h"

#include "ColorMix.h"

#include <array>
#include <optional>

namespace winrt::SRUpscale::implementation
{
    // The picker for the hint color. The Touch-up panel shows it, and shows it again after a click with the eyedropper: the dialog makes room for that.
    struct ColorDialog : ColorDialogT<ColorDialog>
    {
        ColorDialog() {}
        void InitializeComponent();

        void Start(srup_app::PanelColor const& from, bool hsl); // hsl: the three numbers are hue, saturation and lightness
        bool Hsl() { return ColorModeCombo().SelectedIndex() == 1; }
        void Take(srup_app::Rgb8 color); // from the eyedropper
        srup_app::PanelColor Color() const { return m_mix.Color(); }

        // Why it has closed.
        enum class Asked
        {
            Nothing, // left without a change
            Use,
            Add, // to use it, and to have it among "Your colors"
            Pick // to make room for the eyedropper
        };
        Asked Answer() { return std::exchange(m_asked, Asked::Nothing); } // once ShowAsync is over

        void OnUseClick(Microsoft::UI::Xaml::Controls::ContentDialog const&, Microsoft::UI::Xaml::Controls::ContentDialogButtonClickEventArgs const&);
        void OnAddClick(Microsoft::UI::Xaml::Controls::ContentDialog const&, Microsoft::UI::Xaml::Controls::ContentDialogButtonClickEventArgs const&);
        void OnPickClick(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::RoutedEventArgs const&);
        void OnDialogKeyDown(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Input::KeyRoutedEventArgs const&);
        void OnBrightnessChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::Primitives::RangeBaseValueChangedEventArgs const&);
        void OnHexChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::TextChangedEventArgs const&);
        void OnModeChanged(Windows::Foundation::IInspectable const&, Microsoft::UI::Xaml::Controls::SelectionChangedEventArgs const&);
        void OnPartChanged(Microsoft::UI::Xaml::Controls::NumberBox const&, Microsoft::UI::Xaml::Controls::NumberBoxValueChangedEventArgs const&);

    private:
        enum class Part { None, Field, Brightness, Hex }; // the one that is being used: it is right already
        std::array<Microsoft::UI::Xaml::Controls::NumberBox, 3> Boxes();
        void OnFieldChanged();
        void ShowColor(Part used);
        void ShowParts();
        void ShowMode();
        void TakeTyped(Microsoft::UI::Xaml::Controls::TextBox const& focused);

        srup_app::ColorMix m_mix;
        srup_app::ColorMix m_hexFrom; // the color before the user began to type in the text box: "#808" on the way to "#808080" is a color, too
        Asked m_asked = Asked::Nothing;
        bool m_setting = true;                 // the dialog itself sets its controls; also while its XAML loads
        std::optional<winrt::hstring> m_hexShown; // what it has put into the text box, until the user changes it: the event may come later
    };
}

namespace winrt::SRUpscale::factory_implementation
{
    struct ColorDialog : ColorDialogT<ColorDialog, implementation::ColorDialog>
    {
    };
}
