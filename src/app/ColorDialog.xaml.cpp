#include "pch.h"
#include "ColorDialog.xaml.h"
#if __has_include("ColorDialog.g.cpp")
#include "ColorDialog.g.cpp"
#endif

#include "AppContext.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;
using Microsoft::UI::Xaml::Automation::AutomationProperties;
using Windows::System::VirtualKey;

namespace winrt::SRUpscale::implementation
{
    namespace
    {
        Windows::UI::Color ScreenColor(std::array<double, 3> const& c)
        {
            auto const byte = [](double v) { return uint8_t(std::lround(255 * std::clamp(v, 0.0, 1.0))); };
            return {255, byte(c[0]), byte(c[1]), byte(c[2])};
        }

        // The text box in a number box.
        TextBox InputOf(DependencyObject const& root)
        {
            int32_t const n = Media::VisualTreeHelper::GetChildrenCount(root);
            for (int32_t i = 0; i < n; ++i)
            {
                auto const child = Media::VisualTreeHelper::GetChild(root, i);
                if (auto const text = child.try_as<TextBox>()) return text;
                if (auto const found = InputOf(child)) return found;
            }
            return nullptr;
        }
    }

    void ColorDialog::InitializeComponent()
    {
        ColorDialogT::InitializeComponent();
        Title(box_value(Str(L"ColorDialogTitle")));
        PrimaryButtonText(Str(L"ColorDialogUse"));
        SecondaryButtonText(Str(L"ColorDialogAdd"));
        CloseButtonText(Str(L"ColorDialogCancel"));
        for (NumberBox const& box : Boxes()) box.NumberFormatter(MakeValueFormatter(0));
        // Not ColorChanged: in a dark color many places of the field are the same one, and that says nothing for them.
        ColorField().RegisterPropertyChangedCallback(Primitives::ColorSpectrum::HsvColorProperty(),
                                                     [weak = get_weak()](DependencyObject const&, DependencyProperty const&) {
                                                         if (auto const self = weak.get()) self->OnFieldChanged();
                                                     });
        ShowMode();
        m_setting = false;
    }

    std::array<NumberBox, 3> ColorDialog::Boxes() { return {ColorPart1Box(), ColorPart2Box(), ColorPart3Box()}; }

    void ColorDialog::Start(PanelColor const& from, bool hsl)
    {
        m_mix = ColorMix(from);
        ColorModeCombo().SelectedIndex(hsl ? 1 : 0);
        ShowColor(Part::None);
    }

    void ColorDialog::Take(Rgb8 color)
    {
        m_mix.SetRgb(color);
        ShowColor(Part::None);
    }

    // ---- what the controls show --------------------------------------------------------------------------------

    void ColorDialog::ShowColor(Part used)
    {
        Hsv const& c = m_mix.Now();
        m_setting = true;
        if (used != Part::Field) ColorField().HsvColor({float(std::min(c.hue, 359.0)), float(c.saturation), float(c.value), 1.0f});
        if (used != Part::Brightness) ColorBrightnessSlider().Value(100 * c.value);
        m_setting = false;
        ColorFill().Background(Media::SolidColorBrush(ScreenColor(RgbOf(c))));
        ColorBarTop().Color(ScreenColor(RgbOf(Hsv{c.hue, c.saturation, 1})));
        if (used != Part::Hex)
        {
            m_hexShown = hstring(HexOf(m_mix.Rgb()));
            ColorHexBox().Text(*m_hexShown);
        }
        IsPrimaryButtonEnabled(true);
        IsSecondaryButtonEnabled(true);
        ShowParts();
    }

    void ColorDialog::ShowParts()
    {
        std::array<int32_t, 3> const n = Hsl() ? m_mix.HslShown() : m_mix.RgbShown();
        auto const boxes = Boxes();
        m_setting = true;
        for (size_t i = 0; i < 3; ++i) boxes[i].Value(n[i]);
        m_setting = false;
    }

    void ColorDialog::ShowMode()
    {
        bool const hsl = Hsl();
        std::array<hstring, 3> const names = hsl ? std::array<hstring, 3>{Str(L"ColorHue"), Str(L"ColorSaturation"), Str(L"ColorLightness")}
                                                 : std::array<hstring, 3>{Str(L"ColorRed"), Str(L"ColorGreen"), Str(L"ColorBlue")};
        std::array<TextBlock, 3> const labels = {ColorPart1Label(), ColorPart2Label(), ColorPart3Label()};
        auto const boxes = Boxes();
        bool const before = std::exchange(m_setting, true); // a value may be over the new end
        for (size_t i = 0; i < 3; ++i)
        {
            labels[i].Text(names[i]);
            AutomationProperties::SetName(boxes[i], names[i]);
            boxes[i].Maximum(!hsl ? 255 : i == 0 ? 359 : 100);
        }
        m_setting = before;
    }

    // ---- what the user does ------------------------------------------------------------------------------------

    void ColorDialog::OnFieldChanged()
    {
        if (m_setting) return;
        auto const c = ColorField().HsvColor();
        m_mix.SetHueSaturation(c.x, c.y);
        ShowColor(Part::Field);
    }

    void ColorDialog::OnBrightnessChanged(IInspectable const&, Primitives::RangeBaseValueChangedEventArgs const& e)
    {
        if (m_setting) return;
        m_mix.SetValue(e.NewValue() / 100);
        ShowColor(Part::Brightness);
    }

    void ColorDialog::OnHexChanged(IInspectable const&, TextChangedEventArgs const&)
    {
        hstring const text = ColorHexBox().Text();
        if (m_hexShown && *m_hexShown == text) return;
        if (m_hexShown) m_hexFrom = m_mix;
        m_hexShown.reset();
        auto const color = ParseHex(text);
        IsPrimaryButtonEnabled(color.has_value());
        IsSecondaryButtonEnabled(color.has_value());
        if (!color) return;
        m_mix = m_hexFrom; // a gray keeps the hue of that one
        m_mix.SetRgb(*color);
        ShowColor(Part::Hex);
    }

    void ColorDialog::OnModeChanged(IInspectable const&, SelectionChangedEventArgs const&)
    {
        if (m_setting) return;
        ShowMode();
        ShowParts();
    }

    void ColorDialog::OnPartChanged(NumberBox const& box, NumberBoxValueChangedEventArgs const& e)
    {
        if (m_setting) return;
        auto const boxes = Boxes();
        size_t const which = size_t(std::find(boxes.begin(), boxes.end(), box) - boxes.begin());
        if (std::isfinite(e.NewValue()) && which < boxes.size())
        {
            int32_t const n = int32_t(std::lround(std::clamp(e.NewValue(), box.Minimum(), box.Maximum())));
            if (Hsl()) m_mix.SetHslPart(which, n);
            else m_mix.SetRgbPart(which, n);
            IsPrimaryButtonEnabled(true); // a color again, also after a hex value that was none: Enter asks at once
            IsSecondaryButtonEnabled(true);
        }
        // The box finishes its own update first. Not a number, or nothing: the one before comes back.
        DispatcherQueue().TryEnqueue([weak = get_weak()] {
            if (auto const self = weak.get()) self->ShowColor(Part::None);
        });
    }

    void ColorDialog::OnUseClick(ContentDialog const&, ContentDialogButtonClickEventArgs const&) { m_asked = Asked::Use; }

    void ColorDialog::OnAddClick(ContentDialog const&, ContentDialogButtonClickEventArgs const&) { m_asked = Asked::Add; }

    void ColorDialog::OnPickClick(IInspectable const&, RoutedEventArgs const&)
    {
        m_asked = Asked::Pick;
        Hide();
    }

    // A number that is still being typed counts, as it does when a button is clicked.
    void ColorDialog::TakeTyped(TextBox const& focused)
    {
        for (NumberBox const& box : Boxes())
            if (InputOf(box) == focused && focused.Text() != box.Text()) box.Text(focused.Text()); // reads it as Enter does, and ValueChanged comes at once
    }

    // Enter and Esc in a text box: a number box keeps them for itself, and the dialog would not hear of them.
    void ColorDialog::OnDialogKeyDown(IInspectable const&, Input::KeyRoutedEventArgs const& e)
    {
        if (e.Key() != VirtualKey::Enter && e.Key() != VirtualKey::Escape) return;
        auto const focused = Input::FocusManager::GetFocusedElement(XamlRoot()).try_as<TextBox>();
        if (!focused) return;
        e.Handled(true);
        if (e.Key() == VirtualKey::Enter)
        {
            TakeTyped(focused);
            if (!IsPrimaryButtonEnabled()) return; // no color yet
            m_asked = Asked::Use;
        }
        Hide();
    }
}
