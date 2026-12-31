#include "pch.h"
#include "TouchPane.xaml.h"
#if __has_include("TouchPane.g.cpp")
#include "TouchPane.g.cpp"
#endif

#include "AppContext.h"
#include "ColorDialog.xaml.h"
#include "SizeSlider.h"
#include "TouchPaneMath.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;
using namespace Windows::Globalization::NumberFormatting;
using Microsoft::UI::Xaml::Automation::AutomationProperties;
using Microsoft::UI::Xaml::Controls::Primitives::ToggleButton;

namespace winrt::SRUpscale::implementation
{
    namespace
    {
        constexpr double kDimmed = 0.4; // of what does not get dim by itself

        // The number formatter of the whole-photo sliders: "+16". A box wants one object that writes and reads.
        struct SignedNumber : implements<SignedNumber, INumberFormatter2, INumberParser>
        {
            hstring FormatInt(int64_t v) const { return hstring(SignedText(double(v))); }
            hstring FormatUInt(uint64_t v) const { return hstring(SignedText(double(v))); }
            hstring FormatDouble(double v) const { return hstring(SignedText(v)); }
            Windows::Foundation::IReference<int64_t> ParseInt(hstring const& text) const
            {
                auto const v = ReadSigned(text);
                return v ? Windows::Foundation::IReference<int64_t>(std::llround(*v)) : nullptr;
            }
            Windows::Foundation::IReference<uint64_t> ParseUInt(hstring const& text) const
            {
                auto const v = ReadSigned(text);
                return v && *v >= 0 ? Windows::Foundation::IReference<uint64_t>(uint64_t(std::llround(*v))) : nullptr;
            }
            Windows::Foundation::IReference<double> ParseDouble(hstring const& text) const
            {
                auto const v = ReadSigned(text);
                return v ? Windows::Foundation::IReference<double>(*v) : nullptr;
            }
        };

        bool IsTone(ViewTool t) { return t == ViewTool::Dodge || t == ViewTool::Burn; }

        int32_t TagOf(IInspectable const& element) { return _wtoi(unbox_value<hstring>(element.as<FrameworkElement>().Tag()).c_str()); }

        void Show(UIElement const& element, bool shown) { element.Visibility(shown ? Visibility::Visible : Visibility::Collapsed); }

        void SetName(DependencyObject const& element, hstring const& name)
        {
            if (AutomationProperties::GetName(element) != name) AutomationProperties::SetName(element, name);
        }

        Windows::UI::Color ColorOf(Rgb8 c) { return {255, c.r, c.g, c.b}; }

        Media::Brush SwatchBrush(PanelColor const& color) { return Media::SolidColorBrush(ColorOf(RgbOf(color))); }

        // A part of a control's template, by its name.
        FrameworkElement PartOf(DependencyObject const& root, std::wstring_view name)
        {
            int32_t const n = Media::VisualTreeHelper::GetChildrenCount(root);
            for (int32_t i = 0; i < n; ++i)
            {
                auto const child = Media::VisualTreeHelper::GetChild(root, i);
                if (auto const e = child.try_as<FrameworkElement>(); e && e.Name() == name) return e;
                if (auto const found = PartOf(child, name)) return found;
            }
            return nullptr;
        }

        // The text box in a number box is at least 64 wide, and shows a button of 40 to clear it: both too much for boxes of 54.
        void NarrowBox(IInspectable const& box, SizeChangedEventArgs const&)
        {
            auto const input = PartOf(box.as<DependencyObject>(), L"InputBox");
            if (!input) return;
            input.MinWidth(0);
            if (auto const clear = PartOf(input, L"DeleteButton"))
            {
                clear.MinWidth(0);
                clear.Width(0);
            }
        }
    }

    void TouchPane::InitializeComponent()
    {
        TouchPaneT::InitializeComponent();
        m_sizeSlider = MakeSizeSlider();
        AutomationProperties::SetAutomationId(m_sizeSlider, L"TouchSizeSlider");
        AutomationProperties::SetName(m_sizeSlider, Str(L"TouchSizeSliderName"));
        AutomationProperties::SetHelpText(m_sizeSlider, Str(L"TouchSizeSliderHelp"));
        m_sizeSlider.ValueChanged({this, &TouchPane::OnToolSlider});
        Grid::SetColumn(m_sizeSlider, 1);
        TouchSizeRow().Children().InsertAt(1, m_sizeSlider); // before its box, also for the Tab key
        for (NumberBox const& box : Boxes())
        {
            box.NumberFormatter(MakeValueFormatter(0));
            box.SizeChanged(NarrowBox); // its template is there by then
        }
        auto const withSign = make<SignedNumber>();
        for (ToneRow const& row : ToneRows())
        {
            row.box.NumberFormatter(withSign);
            TellHeld(row.slider);
        }
        for (Slider const& s : {TouchStrengthSlider(), TouchHintBrightnessSlider(), TouchHintSaturationSlider()}) TellHeld(s);
        RegisterPropertyChangedCallback(UIElement::VisibilityProperty(), [](DependencyObject const& pane, DependencyProperty const&) {
            get_self<TouchPane>(pane.as<SRUpscale::TouchPane>())->LeaveEyedropper();
        });
        ShowPalette();
        auto const menuOpened = [weak = get_weak()] {
            if (auto const self = weak.get(); self && self->m_host) self->m_host->TouchMenuOpened();
        };
        auto const menu = TouchOwnRow().Resources().Lookup(box_value(L"OwnColorMenu")).as<MenuFlyout>();
        m_ownMenu = ContextMenu::Make(menu, TouchOwnRow(), menuOpened);
        auto const entry = [one = menu.Items().GetAt(0), all = menu.Items().GetAt(1)](bool forAll) {
            Show(one, !forAll);
            Show(all, forAll);
            return forAll ? all : one;
        };
        for (ToggleButton const& own : Owns())
            m_ownMenu->Add(own, [this, entry, index = TagOf(own)] {
                m_menuOwn = index;
                entry(false);
            });
        m_ownMenu->Add(TouchAddColorButton(), [this, entry] { entry(true).IsEnabled(m_host && !m_host->TouchValues().own.empty()); });
    }

    std::array<TouchPane::ToneRow, 8> TouchPane::ToneRows()
    {
        using T = ToneSliders;
        using N = StepName;
        return {{{TouchBrightnessLabel(), TouchBrightnessSlider(), TouchBrightnessFill(), TouchBrightnessValueBox(), &T::brightness, N::Brightness},
                 {TouchContrastLabel(), TouchContrastSlider(), TouchContrastFill(), TouchContrastValueBox(), &T::contrast, N::Contrast},
                 {TouchHighlightsLabel(), TouchHighlightsSlider(), TouchHighlightsFill(), TouchHighlightsValueBox(), &T::highlights, N::Highlights},
                 {TouchShadowsLabel(), TouchShadowsSlider(), TouchShadowsFill(), TouchShadowsValueBox(), &T::shadows, N::Shadows},
                 {TouchSaturationLabel(), TouchSaturationSlider(), TouchSaturationFill(), TouchSaturationValueBox(), &T::saturation, N::Saturation},
                 {TouchVibranceLabel(), TouchVibranceSlider(), TouchVibranceFill(), TouchVibranceValueBox(), &T::vibrance, N::Vibrance},
                 {TouchWarmthLabel(), TouchWarmthSlider(), TouchWarmthFill(), TouchWarmthValueBox(), &T::warmth, N::Warmth},
                 {TouchTintLabel(), TouchTintSlider(), TouchTintFill(), TouchTintValueBox(), &T::tint, N::Tint}}};
    }

    std::array<ToggleButton, 7> TouchPane::Tools()
    {
        return {TouchMoveButton(), TouchFillButton(), TouchBrushButton(), TouchEraserButton(), TouchDodgeButton(), TouchBurnButton(), TouchRedrawButton()};
    }

    // In the order of m_swatches.
    std::array<ToggleButton, 12> TouchPane::Presets()
    {
        return {TouchGraySwatch(), TouchSkinSwatch(), TouchBrownSwatch(),  TouchOliveSwatch(),  TouchGreenSwatch(), TouchNavySwatch(),
                TouchRedSwatch(),  TouchPinkSwatch(), TouchOrangeSwatch(), TouchYellowSwatch(), TouchBlueSwatch(),  TouchPurpleSwatch()};
    }

    std::array<ToggleButton, kOwnColors> TouchPane::Owns()
    {
        return {TouchOwn1Swatch(), TouchOwn2Swatch(), TouchOwn3Swatch(), TouchOwn4Swatch(), TouchOwn5Swatch()};
    }

    std::array<NumberBox, 14> TouchPane::Boxes()
    {
        return {TouchSizeValueBox(),           TouchFeatherValueBox(),        TouchToneStrengthValueBox(),
                TouchHintBrightnessValueBox(), TouchHintSaturationValueBox(), TouchStrengthValueBox(),
                TouchBrightnessValueBox(),     TouchContrastValueBox(),       TouchHighlightsValueBox(),
                TouchShadowsValueBox(),        TouchSaturationValueBox(),     TouchVibranceValueBox(),
                TouchWarmthValueBox(),         TouchTintValueBox()};
    }

    // ---- what the window does ----------------------------------------------------------------------------------

    void TouchPane::SetHost(TouchPaneHost* host)
    {
        m_host = host;
        Show(TouchRedrawButton(), Offered(ViewTool::Redraw));
        // Before anything is shown: ShowGroups writes down what it finds.
        TouchPanel const& v = m_host->TouchValues();
        TouchColorGroup().IsExpanded(v.colorsOpen);
        TouchWholeGroup().IsExpanded(v.wholeOpen);
        TouchHoldButton().IsChecked(v.hold);
        m_fillWaits = v.tool == ViewTool::Fill; // (ShowState knows whether it can be used)
        if (!m_fillWaits) ChooseTool(v.tool, false);
        ShowTool();
        ShowValues();
        ShowTones();
        ShowGroups();
    }

    void TouchPane::ShowValues()
    {
        if (!m_host) return;
        ShowNumbers();
        ShowColors();
    }

    void TouchPane::ShowState(TouchPaneState const& state)
    {
        bool const tones = !(state.tones == m_tones);
        if (!tones && m_state && *m_state == state) return;
        if (!m_state || m_state->contents != state.contents)
        {
            IsEnabled(state.contents);
            if (!state.contents) LeaveEyedropper(); // there is no photo to click on
            m_contents = state.contents;
            DimTexts();
        }
        // The last step back disables its button, and the focus would go on to Redo: another press of the space bar took the step again.
        auto const enable = [&](Button const& button, bool enabled) {
            if (!enabled && button.FocusState() != FocusState::Unfocused) Tools()[size_t(Shown())].Focus(button.FocusState());
            if (button.IsEnabled() != enabled) button.IsEnabled(enabled);
        };
        enable(TouchUndoButton(), state.undo);
        enable(TouchRedoButton(), state.redo);
        enable(TouchResetButton(), state.reset);
        SetName(TouchUndoButton(), state.undoName.empty() ? Str(L"UndoPlain") : hstring(state.undoName));
        SetName(TouchRedoButton(), state.redoName.empty() ? Str(L"RedoPlain") : hstring(state.redoName));
        bool const fill = !m_state || m_state->fill != state.fill, flat = !m_state || m_state->flat != state.flat || m_state->redrawOff != state.redrawOff || m_state->softOff != state.softOff;
        bool const palette = m_state ? m_state->palette != state.palette : state.palette != nullptr;
        bool const strength = m_state ? m_state->strength != state.strength : !state.strength;
        m_state = state;
        if (strength)
        {
            // (What disappears must not have the focus: it would leave the panel.)
            for (Control const& gone : std::initializer_list<Control>{TouchStrengthSlider(), TouchStrengthValueBox()})
                if (!state.strength && gone.FocusState() != FocusState::Unfocused) Tools()[size_t(Shown())].Focus(gone.FocusState());
            Show(TouchStrengthRow(), state.strength);
        }
        if (palette) ShowPalette();
        if (strength)
        {
            m_grayAsked = false;
            if (m_host) m_host->TouchValues().OfferGray(GrayOffered(), m_beforeGray.value_or(m_swatches.size() > 1 ? m_swatches[1].color : HintPresets()[1].color));
        }
        if (palette || strength) ShowColors();
        if (state.fill && std::exchange(m_fillWaits, false)) ChooseTool(ViewTool::Fill, false);
        if (fill || flat)
        {
            // What disappears or is dimmed now (the button for the download, the areas, the methods) must not have the focus: it would leave the panel.
            for (Control const& gone : std::initializer_list<Control>{TouchFillDownload(), TouchAreaSmallButton(), TouchAreaMediumButton(), TouchAreaLargeButton(),
                                                                      TouchMethodClearButton(), TouchMethodSoftButton()})
                if (gone.FocusState() != FocusState::Unfocused) Tools()[size_t(Shown())].Focus(gone.FocusState());
            ShowTool();
        }
        if (!tones) return;
        m_tones = state.tones;
        ShowTones();
    }

    // What does not get dim by itself where the panel, or the hint color in it, does nothing.
    void TouchPane::DimTexts()
    {
        double const all = m_contents ? 1 : kDimmed, color = m_contents && m_colorFits ? 1 : kDimmed;
        for (UIElement const& e : std::initializer_list<UIElement>{TouchOriginalLabel(), TouchAreaLabel(), TouchSizeLabel(), TouchFeatherLabel(), TouchToneStrengthLabel(),
                                                                   TouchColorGroupLabel(), TouchColorSummary(), TouchWholeGroupLabel(), TouchWholeSummary(),
                                                                   TouchAreaHelp(), TouchFillNote(), TouchFlatNote(), TouchMethodLabel(),
                                                                   TouchRedrawNote()})
            e.Opacity(all);
        for (UIElement const& e : std::initializer_list<UIElement>{TouchColorFill(), TouchColorName(), TouchOwnLabel(), TouchHintBrightnessLabel(),
                                                                   TouchHintBrightnessTrack(), TouchHintSaturationLabel(), TouchHintSaturationTrack(),
                                                                   TouchStrengthLabel()})
            e.Opacity(color);
        for (ToneRow const& row : ToneRows())
        {
            row.label.Opacity(all);
            row.fill.Opacity(all);
        }
        ShowGray();
    }

    void TouchPane::PickedColor(std::optional<Rgb8> color)
    {
        if (m_pickerWaits)
        {
            m_pickerWaits = false; // first: ChooseTool takes it for left otherwise
            ChooseTool(m_before, false);
            if (color) get_self<ColorDialog>(m_picker)->Take(*color);
            // Once the click is over: the viewer takes the focus with it, and the dialog is to have it then.
            DispatcherQueue().TryEnqueue([strong = get_strong()] { strong->ShowPicker(); });
        }
        else if (color) TakeColor(PanelColorOf(*color), true);
        else if (m_tool == ViewTool::Pick) ChooseTool(m_before, false);
    }

    void TouchPane::StepBrush(int32_t by, bool feather)
    {
        ViewTool const tool = Shown();
        if (!m_host || !Draws(tool)) return;
        TouchPanel& v = m_host->TouchValues();
        int32_t& value = !feather ? v.size : v.FeatherOf(tool);
        int32_t const next = feather ? StepFeather(value, by) : StepSize(value, by);
        if (next == value) return;
        value = next;
        ShowNumbers();
        m_host->TouchBrushChanged();
        m_host->SaveTouchValues();
    }

    bool TouchPane::TakeTypedValue()
    {
        // Not only the box with the focus: with a click on another photo in the list the focus is gone already, and the box hears of it later.
        bool taken = false;
        for (NumberBox const& box : Boxes()) taken |= TakeTyped(box);
        return taken;
    }

    bool TouchPane::TakeTyped(NumberBox const& box)
    {
        auto const input = PartOf(box, L"InputBox").try_as<TextBox>(); // none in a group that was never open
        if (!input) return false;
        hstring const typed = input.Text();
        if (typed == box.Text()) return false;
        box.Text(typed); // reads it as Enter does, and ValueChanged comes at once
        return true;
    }

    bool TouchPane::RightClickAt(Windows::Foundation::Point at) { return IsEnabled() && m_ownMenu->Answer(at); }

    // ---- the tools and their numbers ---------------------------------------------------------------------------

    void TouchPane::ChooseTool(ViewTool tool, bool byPointer)
    {
        if (tool == ViewTool::Pick && m_tool != ViewTool::Pick) m_before = m_tool;
        if (tool != ViewTool::Pick && std::exchange(m_pickerWaits, false)) m_picker = nullptr; // the user goes on without it
        bool const another = std::exchange(m_tool, tool) != tool;
        ShowTool(); // also for the same one: the click has taken the mark off its button
        if (another && m_host) m_host->TouchToolChanged(tool, byPointer);
    }

    void TouchPane::ShowTool()
    {
        ViewTool const tool = Shown();
        for (ToggleButton const& button : Tools()) button.IsChecked(TagOf(button) == int32_t(tool));
        TouchPickButton().IsChecked(m_tool == ViewTool::Pick);

        bool const tone = IsTone(tool);
        bool const canFill = !m_state || m_state->fill;
        Show(TouchFillMissing(), tool == ViewTool::Fill && !canFill);
        if (m_state && !m_state->flat.empty()) TouchFlatNote().Text(m_state->flat);
        Show(TouchFlatNote(), m_state && !m_state->flat.empty() && (tool == ViewTool::Brush || (tool == ViewTool::Fill && canFill)));
        Show(TouchAreaRow(), tool == ViewTool::Fill && canFill);
        Show(TouchAreaHelp(), tool == ViewTool::Fill && canFill);
        Show(TouchSizeRow(), Draws(tool));
        Show(TouchFeatherRow(), Draws(tool));
        Show(TouchToneStrengthRow(), tone);
        std::wstring const off = m_state ? m_state->redrawOff : std::wstring(), softOff = m_state ? m_state->softOff : std::wstring();
        bool const redraws = tool == ViewTool::Redraw && off.empty();
        Show(TouchMethodRow(), redraws);
        if (!off.empty()) TouchRedrawNote().Text(off);
        Show(TouchRedrawNote(), tool == ViewTool::Redraw && !off.empty());
        hstring const what = Str(L"TouchMethodSoftTip"), tip = softOff.empty() ? what : hstring(softOff + L" " + std::wstring(what));
        if (tip != m_softTip)
        {
            m_softTip = tip;
            Controls::ToolTipService::SetToolTip(TouchMethodSoftPlace(), box_value(tip));
            Automation::AutomationProperties::SetHelpText(TouchMethodSoftButton(), tip);
        }
        TouchMethodSoftButton().IsEnabled(softOff.empty());
        // "Strength" needs a wider column, and the three sliders stay in line.
        for (ColumnDefinition const& column : {TouchSizeLabelColumn(), TouchFeatherLabelColumn()})
            column.Width(GridLengthHelper::FromPixels(tone ? 76 : 56));

        // The group stays open or closed as the user has it: nothing jumps when the tool changes.
        if (bool const fits = TakesColor(tool); fits != m_colorFits)
        {
            m_colorFits = fits;
            TouchColorContents().IsEnabled(fits);
            DimTexts();
            ShowGroups();
        }
        ShowNumbers(); // Dodge and Burn have a Feather of their own
    }

    void TouchPane::ShowNumbers()
    {
        if (!m_host) return;
        TouchPanel const& v = m_host->TouchValues();
        m_setting = true;
        // The slider of the size has steps of its own: put to the exact place of its number, an arrow key would never get it away from a small one.
        if (SliderToSize(TouchSizeSlider().Value()) != v.size) TouchSizeSlider().Value(SizeToSlider(v.size));
        TouchSizeValueBox().Value(v.size);
        int32_t const feather = v.FeatherOf(Shown());
        TouchFeatherSlider().Value(feather);
        TouchFeatherValueBox().Value(feather);
        TouchToneStrengthSlider().Value(v.toneStrength);
        TouchToneStrengthValueBox().Value(v.toneStrength);
        TouchStrengthSlider().Value(v.strength);
        TouchStrengthValueBox().Value(v.strength);
        m_setting = false;
        for (ToggleButton const& button : {TouchAreaSmallButton(), TouchAreaMediumButton(), TouchAreaLargeButton()})
            button.IsChecked(TagOf(button) == v.area);
        // Soft stays remembered where it cannot be used; Clear stands in for it (MainWindow::RedrawMethodNow).
        int32_t const method = v.method == 1 && m_state && !m_state->softOff.empty() ? 0 : v.method;
        for (ToggleButton const& button : {TouchMethodClearButton(), TouchMethodSoftButton()})
            button.IsChecked(TagOf(button) == method);
    }

    int32_t& TouchPane::NumberOf(IInspectable const& control)
    {
        TouchPanel& v = m_host->TouchValues();
        if (control == TouchSizeSlider() || control == TouchSizeValueBox()) return v.size;
        if (control == TouchFeatherSlider() || control == TouchFeatherValueBox()) return v.FeatherOf(Shown());
        if (control == TouchStrengthSlider() || control == TouchStrengthValueBox()) return v.strength;
        return v.toneStrength;
    }

    void TouchPane::TakeNumber(IInspectable const& control, int32_t n)
    {
        TouchPanel& v = m_host->TouchValues();
        int32_t& value = NumberOf(control);
        if (value == n) return;
        value = n;
        if (&value == &v.strength) m_host->TouchStrengthChanged();
        else if (&value != &v.toneStrength) m_host->TouchBrushChanged(); // (that of Dodge and Burn is for the next stroke alone)
        m_host->SaveTouchValues();
    }

    void TouchPane::OnToolClick(IInspectable const& sender, RoutedEventArgs const&)
    {
        auto const button = sender.as<ToggleButton>();
        auto const tool = static_cast<ViewTool>(TagOf(button));
        bool const again = tool == ViewTool::Pick && m_tool == tool; // a second click on the eyedropper leaves it
        ChooseTool(again ? m_before : tool, button.FocusState() == FocusState::Pointer);
        if (!m_host || tool == ViewTool::Pick) return;
        m_fillWaits = false;
        if (std::exchange(m_host->TouchValues().tool, tool) != tool) m_host->SaveTouchValues();
    }

    void TouchPane::OnToolSlider(IInspectable const& sender, Primitives::RangeBaseValueChangedEventArgs const& e)
    {
        if (m_setting || !m_host) return;
        TakeNumber(sender, sender == TouchSizeSlider() ? SliderToSize(e.NewValue()) : int32_t(std::lround(e.NewValue())));
        ShowNumbers();
    }

    void TouchPane::OnToolBox(NumberBox const& box, NumberBoxValueChangedEventArgs const& e)
    {
        if (m_setting || !m_host) return;
        // Not a number, or nothing: the one before comes back.
        if (std::isfinite(e.NewValue())) TakeNumber(box, int32_t(std::lround(std::clamp(e.NewValue(), box.Minimum(), box.Maximum()))));
        Later(&TouchPane::ShowNumbers); // the box finishes its own update first
    }

    void TouchPane::OnAreaClick(IInspectable const& sender, RoutedEventArgs const&)
    {
        if (!m_host) return;
        int32_t& area = m_host->TouchValues().area;
        bool const another = std::exchange(area, TagOf(sender)) != TagOf(sender);
        ShowNumbers(); // also for the same one: the click has taken the mark off
        if (!another) return;
        m_host->TouchAreaChanged();
        m_host->SaveTouchValues();
    }

    void TouchPane::OnMethodClick(IInspectable const& sender, RoutedEventArgs const&)
    {
        if (!m_host) return;
        bool const another = std::exchange(m_host->TouchValues().method, TagOf(sender)) != TagOf(sender);
        ShowNumbers(); // also for the same one: the click has taken the mark off
        if (another) m_host->SaveTouchValues(); // for the next stroke
    }

    void TouchPane::OnFillDownloadClick(IInspectable const&, RoutedEventArgs const&)
    {
        // The dialog gives the focus back to where it was, and this button may be gone by then.
        if (auto const how = TouchFillDownload().FocusState(); how != FocusState::Unfocused) TouchFillButton().Focus(how);
        if (m_host) m_host->TouchFillDownload();
    }

    void TouchPane::OnUndoClick(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_host) m_host->TouchUndo();
    }

    void TouchPane::OnRedoClick(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_host) m_host->TouchRedo();
    }

    void TouchPane::OnResetClick(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_host) m_host->TouchReset();
    }

    void TouchPane::OnOriginalToggled(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_host) m_host->TouchOriginalShown(TouchOriginalSwitch().IsOn());
    }

    // ---- hint color --------------------------------------------------------------------------------------------

    // The presets, or Gray and the colors of the look. The chosen color stays as it is, whether one of them is it or not.
    void TouchPane::ShowPalette()
    {
        m_swatches.clear();
        for (HintPreset const& preset : HintPresets()) m_swatches.push_back({std::wstring(Str(preset.key)), preset.color});
        auto const presets = Presets();
        if (m_state && m_state->palette)
        {
            m_swatches.resize(1);
            for (LookColor const& c : *m_state->palette)
                if (m_swatches.size() < presets.size()) m_swatches.push_back(c);
        }
        for (size_t i = 0; i < presets.size(); ++i)
        {
            bool const shown = i < m_swatches.size();
            if (!shown && presets[i].FocusState() != FocusState::Unfocused) presets[0].Focus(presets[i].FocusState()); // or it would leave the panel
            Show(presets[i], shown);
            if (!shown) continue;
            presets[i].Background(SwatchBrush(m_swatches[i].color));
            ToolTipService::SetToolTip(presets[i], box_value(m_swatches[i].name));
        }
    }

    void TouchPane::ShowColors()
    {
        if (!m_host) return;
        TouchPanel const& v = m_host->TouchValues();
        auto const show = [&](ToggleButton const& swatch, PanelColor const& color, hstring const& name) {
            bool const chosen = color == v.color;
            swatch.IsChecked(chosen);
            SetName(swatch, chosen ? StrF(L"TouchChosen", {name}) : name);
        };
        hstring current(HexOf(RgbOf(v.color)));
        auto const presets = Presets();
        for (size_t i = 0; i < m_swatches.size(); ++i)
        {
            if (i > 0 || GrayOffered()) show(presets[i], m_swatches[i].color, hstring(m_swatches[i].name));
            else presets[i].IsChecked(false), SetName(presets[i], hstring(m_swatches[i].name));
            if (m_swatches[i].color == v.color) current = m_swatches[i].name;
        }
        auto const owns = Owns();
        for (size_t i = 0; i < owns.size(); ++i)
        {
            Show(owns[i], i < v.own.size());
            if (i >= v.own.size()) continue;
            std::wstring const hex = HexOf(RgbOf(v.own[i]));
            owns[i].Background(SwatchBrush(v.own[i]));
            ToolTipService::SetToolTip(owns[i], box_value(hex));
            show(owns[i], v.own[i], StrF(L"TouchOwnNamed", {std::to_wstring(i + 1), hex}));
        }
        TouchColorFill().Background(SwatchBrush(v.color));
        TouchColorName().Text(current);
        SetName(TouchColorBar(), StrF(L"TouchColorNamed", {current}));
        ShowGray();
        ShowShade();
    }

    // The swatch of Gray, and the note on it: after a click on it where it is not offered, and with any other color that is as good as gray.
    void TouchPane::ShowGray()
    {
        if (!m_host || m_swatches.empty()) return;
        bool const offered = GrayOffered(), noted = !offered && m_colorFits && (m_grayAsked || IsGray(m_host->TouchValues().color.hint));
        ToggleButton const swatch = TouchGraySwatch();
        hstring const why = TouchGrayNote().Text();
        // (Disabled with all the others, it is dim by itself.)
        swatch.Opacity(offered || !m_contents || !m_colorFits ? 1 : kDimmed);
        ToolTipService::SetToolTip(swatch, box_value(offered ? hstring(m_swatches[0].name) : why));
        AutomationProperties::SetHelpText(swatch, offered ? hstring() : why);
        TouchGrayNote().Opacity(m_contents ? 1 : kDimmed);
        bool const before = TouchGrayNote().Visibility() == Visibility::Visible;
        Show(TouchGrayNote(), noted);
        if (noted && !before)
            if (auto const peer = Automation::Peers::FrameworkElementAutomationPeer::CreatePeerForElement(TouchGrayNote()))
                peer.RaiseAutomationEvent(Automation::Peers::AutomationEvents::LiveRegionChanged);
    }

    // The sliders for brightness and saturation, with the colors that they give.
    void TouchPane::ShowShade()
    {
        if (!m_host) return;
        PanelColor const& color = m_host->TouchValues().color;
        int32_t const brightness = TouchPanel::Percent(color.value), saturation = TouchPanel::Percent(color.saturation);
        m_setting = true;
        TouchHintBrightnessSlider().Value(brightness);
        TouchHintBrightnessValueBox().Value(brightness);
        TouchHintSaturationSlider().Value(saturation);
        TouchHintSaturationValueBox().Value(saturation);
        m_setting = false;
        auto const with = [&](int32_t s, int32_t v) { return ColorOf(RgbOf(PanelColor{{}, color.hue, s, v})); };
        TouchHintBrightnessLow().Color(with(color.saturation, 0));
        TouchHintBrightnessHigh().Color(with(color.saturation, 10000));
        TouchHintSaturationLow().Color(with(0, color.value));
        TouchHintSaturationHigh().Color(with(10000, color.value));
    }

    void TouchPane::TakeShade(bool brightness, int32_t n, bool moving)
    {
        TouchPanel& v = m_host->TouchValues();
        if (!(brightness ? v.SetBrightness(n) : v.SetSaturation(n))) return;
        m_grayAsked = false;
        ShowColors();
        bool const other = std::exchange(m_shadeSlider, int32_t(brightness)) != int32_t(brightness);
        m_host->TouchColorChosen(moving, other);
        m_host->SaveTouchValues();
    }

    void TouchPane::OnShadeSlider(IInspectable const& sender, Primitives::RangeBaseValueChangedEventArgs const& e)
    {
        if (m_setting || !m_host) return;
        TakeShade(sender == TouchHintBrightnessSlider(), int32_t(std::lround(e.NewValue())), true);
    }

    void TouchPane::OnShadeBox(NumberBox const& box, NumberBoxValueChangedEventArgs const& e)
    {
        if (m_setting || !m_host) return;
        if (std::isfinite(e.NewValue()))
            TakeShade(box == TouchHintBrightnessValueBox(), int32_t(std::lround(std::clamp(e.NewValue(), box.Minimum(), box.Maximum()))), true);
        Later(&TouchPane::ShowShade);
    }

    // The value of the color as it was chosen comes back.
    void TouchPane::OnShadeLabelDoubleTapped(IInspectable const& sender, Input::DoubleTappedRoutedEventArgs const& e)
    {
        e.Handled(true);
        if (!m_host || !m_colorFits || (m_state && !m_state->contents)) return; // a text block is never disabled itself
        bool const brightness = sender == TouchHintBrightnessLabel();
        PanelColor const& chosen = m_host->TouchValues().Base();
        TakeShade(brightness, TouchPanel::Percent(brightness ? chosen.value : chosen.saturation), false);
    }

    void TouchPane::TakeColor(PanelColor const& color, bool byPointer)
    {
        if (!m_host) return;
        TouchPanel& v = m_host->TouchValues();
        bool const another = !(v.color == color) || v.base || v.forGray;
        if (!IsGray(v.color.hint)) m_beforeGray = v.color;
        m_grayAsked = false;
        v.Choose(color);
        ShowColors();                                                 // also for the same one: the click has taken the mark off
        if (m_tool == ViewTool::Pick) ChooseTool(m_before, byPointer); // there is a color now, wherever it came from
        m_host->TouchColorChosen(false, false);
        if (another) m_host->SaveTouchValues();
    }

    void TouchPane::OnHoldClick(IInspectable const&, RoutedEventArgs const&)
    {
        if (!m_host) return;
        m_host->TouchValues().hold = TouchHoldButton().IsChecked().GetBoolean();
        m_host->SaveTouchValues();
    }

    void TouchPane::OnPresetClick(IInspectable const& sender, RoutedEventArgs const&)
    {
        size_t const i = size_t(TagOf(sender));
        if (i >= m_swatches.size()) return;
        if (i == 0 && !GrayOffered())
        {
            m_grayAsked = true;
            ShowColors(); // the click has marked it
            TouchGrayNote().UpdateLayout(); // it has no place yet
            TouchGrayNote().StartBringIntoView();
            return;
        }
        PanelColor const color = m_swatches[i].color;
        TakeColor(color, sender.as<Control>().FocusState() == FocusState::Pointer);
    }

    void TouchPane::OnOwnClick(IInspectable const& sender, RoutedEventArgs const&)
    {
        int32_t const i = TagOf(sender);
        if (!m_host || size_t(i) >= m_host->TouchValues().own.size()) return;
        PanelColor const color = m_host->TouchValues().own[size_t(i)];
        uint64_t const now = GetTickCount64(), before = std::exchange(m_ownClickedAt, now);
        bool const twice = std::exchange(m_ownClicked, i) == i && now - before < GetDoubleClickTime();
        TakeColor(color, sender.as<Control>().FocusState() == FocusState::Pointer);
        if (!twice) return;
        m_ownClicked = -1; // a third one is a first one again
        OpenPicker(color);
    }

    void TouchPane::OnRemoveOwnClick(IInspectable const&, RoutedEventArgs const&) { RemoveOwn(m_menuOwn); }

    // All of "Your colors". The color that is chosen stays.
    void TouchPane::OnRemoveOwnsClick(IInspectable const&, RoutedEventArgs const&)
    {
        if (!m_host) return;
        m_host->TouchValues().own.clear();
        TouchAddColorButton().Focus(FocusState::Programmatic); // as in RemoveOwn
        ShowColors();
        m_host->SaveTouchValues();
    }

    void TouchPane::OnOwnKeyDown(IInspectable const& sender, Input::KeyRoutedEventArgs const& e)
    {
        if (e.Key() != Windows::System::VirtualKey::Delete) return;
        e.Handled(true);
        RemoveOwn(TagOf(sender));
    }

    // The color that is chosen stays, also when it was this one.
    void TouchPane::RemoveOwn(int32_t index)
    {
        if (!m_host || index < 0) return;
        TouchPanel& v = m_host->TouchValues();
        v.RemoveOwn(size_t(index));
        // The colors behind it move up. The focus goes there first: out of a button that disappears it would leave the panel.
        size_t const left = v.own.size();
        Control const next = left == 0 ? TouchAddColorButton().as<Control>() : Owns()[std::min(size_t(index), left - 1)].as<Control>();
        next.Focus(FocusState::Programmatic);
        ShowColors();
        m_host->SaveTouchValues();
    }

    // ---- the picker --------------------------------------------------------------------------------------------

    void TouchPane::OnColorBarClick(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_host) OpenPicker(m_host->TouchValues().color);
    }

    void TouchPane::OnAddColorClick(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_host) OpenPicker(m_host->TouchValues().color);
    }

    void TouchPane::OpenPicker(PanelColor const& from)
    {
        if (m_pickerWaits) return PickedColor({}); // it comes back with the color that was mixed in it, as with Esc
        if (m_picker) return;                      // it is open
        m_picker = SRUpscale::ColorDialog();
        get_self<ColorDialog>(m_picker)->Start(PanelColor(from), m_host->TouchValues().pickerHsl);
        ShowPicker();
    }

    // Until it closes: with a color, without one, or for a click with the eyedropper, after which PickedColor shows it again.
    fire_and_forget TouchPane::ShowPicker()
    {
        auto const strong = get_strong();
        SRUpscale::ColorDialog const picker = m_picker;
        auto const dialog = get_self<ColorDialog>(picker);
        picker.XamlRoot(XamlRoot());
        picker.RequestedTheme(ActualTheme());
        try
        {
            co_await picker.ShowAsync();
        }
        catch (hresult_error const&) // another dialog is open
        {
        }
        if (bool const hsl = dialog->Hsl(); std::exchange(m_host->TouchValues().pickerHsl, hsl) != hsl) m_host->SaveTouchValues();
        using Asked = ColorDialog::Asked;
        Asked const asked = dialog->Answer();
        if (asked == Asked::Pick && IsEnabled())
        {
            m_pickerWaits = true;
            ChooseTool(ViewTool::Pick, true);
            co_return;
        }
        m_picker = nullptr;
        if (asked != Asked::Use && asked != Asked::Add) co_return;
        PanelColor const color = dialog->Color();
        if (asked == Asked::Add) m_host->TouchValues().AddOwn(color);
        TakeColor(color, false);
        m_host->SaveTouchValues();
    }

    void TouchPane::LeaveEyedropper()
    {
        if (m_pickerWaits) ChooseTool(m_before, false);
    }

    // ---- whole photo -------------------------------------------------------------------------------------------

    void TouchPane::ShowTones()
    {
        m_setting = true;
        for (ToneRow const& row : ToneRows())
        {
            int32_t const n = m_tones.*row.value;
            row.slider.Value(n);
            row.box.Value(n);
            ShowFill(row);
        }
        m_setting = false;
        TouchAutoLevelsButton().IsChecked(m_tones.autoLevels);
        TouchWholeSummary().Text(TouchWholeGroup().IsExpanded() ? hstring() : Str(m_tones == ToneSliders{} ? L"TouchNotChanged" : L"TouchChanged"));
    }

    void TouchPane::ShowFill(ToneRow const& row)
    {
        SliderFill const f = MiddleFill(m_tones.*row.value, row.slider.Minimum(), row.slider.Maximum(), row.slider.ActualWidth());
        row.fill.Margin({f.left, 0, 0, 0});
        row.fill.Width(f.width);
    }

    // The window may refuse a change: it then says so with ShowState, and ShowTones after this puts the controls back.
    void TouchPane::TakeTone(ToneRow const& row, int32_t n, bool atOnce)
    {
        if (!m_host || m_tones.*row.value == n) return;
        m_tones.*row.value = n;
        m_host->TouchTonesChanged(m_tones, row.name, atOnce);
    }

    void TouchPane::OnToneSlider(IInspectable const& sender, Primitives::RangeBaseValueChangedEventArgs const& e)
    {
        if (m_setting || !m_host) return;
        for (ToneRow const& row : ToneRows())
            if (row.slider == sender) TakeTone(row, int32_t(std::lround(e.NewValue())), false);
        ShowTones();
    }

    // A slider handles the pointer itself: its events come here only as handled ones.
    void TouchPane::TellHeld(Slider const& slider)
    {
        auto const on = [&](RoutedEvent const& event, bool held) {
            slider.AddHandler(event, box_value(Input::PointerEventHandler([this, held](IInspectable const& sender, Input::PointerRoutedEventArgs const& e) {
                                  if (!m_host) return;
                                  if (held && !e.GetCurrentPoint(sender.as<UIElement>()).Properties().IsLeftButtonPressed()) return; // (a finger and a pen count as it)
                                  m_host->TouchSliderHeld(held, e.Pointer().PointerDeviceType() == Microsoft::UI::Input::PointerDeviceType::Mouse, e.Pointer().PointerId());
                              })),
                              true);
        };
        on(UIElement::PointerPressedEvent(), true);
        on(UIElement::PointerReleasedEvent(), false);
        on(UIElement::PointerCanceledEvent(), false);
        on(UIElement::PointerCaptureLostEvent(), false);
    }

    void TouchPane::OnToneSliderSized(IInspectable const& sender, SizeChangedEventArgs const&)
    {
        for (ToneRow const& row : ToneRows())
            if (row.slider == sender) ShowFill(row);
    }

    void TouchPane::OnToneBox(NumberBox const& box, NumberBoxValueChangedEventArgs const& e)
    {
        if (m_setting || !m_host) return;
        if (std::isfinite(e.NewValue()))
            for (ToneRow const& row : ToneRows())
                if (row.box == box) TakeTone(row, int32_t(std::lround(std::clamp(e.NewValue(), box.Minimum(), box.Maximum()))), false);
        Later(&TouchPane::ShowTones);
    }

    void TouchPane::OnToneLabelDoubleTapped(IInspectable const& sender, Input::DoubleTappedRoutedEventArgs const& e)
    {
        e.Handled(true);
        if (m_state && !m_state->contents) return; // a text block is never disabled itself
        for (ToneRow const& row : ToneRows())
            if (row.label == sender) TakeTone(row, 0, true);
        ShowTones();
    }

    void TouchPane::OnAutoLevelsClick(IInspectable const&, RoutedEventArgs const&)
    {
        if (!m_host) return;
        m_tones.autoLevels = !m_tones.autoLevels;
        m_host->TouchTonesChanged(m_tones, StepName::AutoLevels, true);
        ShowTones();
    }

    // ---- the groups --------------------------------------------------------------------------------------------

    // Notes which groups are open, and gives the header of a closed one its summary.
    void TouchPane::ShowGroups()
    {
        if (!m_host) return;
        TouchPanel& v = m_host->TouchValues();
        bool const colors = TouchColorGroup().IsExpanded(), whole = TouchWholeGroup().IsExpanded();
        TouchColorSummary().Text(m_colorFits ? hstring() : Str(L"TouchNotForTool"));
        Show(TouchAutoLevelsButton(), whole); // the summary has its place in the header of the closed group
        ShowTones();
        if (colors == v.colorsOpen && whole == v.wholeOpen) return;
        v.colorsOpen = colors;
        v.wholeOpen = whole;
        m_host->SaveTouchValues();
    }

    void TouchPane::OnGroupExpanding(Expander const&, ExpanderExpandingEventArgs const&)
    {
        if (m_host) Later(&TouchPane::ShowGroups); // Expanding comes before IsExpanded says so
    }

    void TouchPane::OnGroupCollapsed(Expander const&, ExpanderCollapsedEventArgs const&)
    {
        if (m_host) Later(&TouchPane::ShowGroups);
    }

    void TouchPane::Later(void (TouchPane::*what)())
    {
        DispatcherQueue().TryEnqueue([weak = get_weak(), what] {
            if (auto const self = weak.get()) (self.get()->*what)();
        });
    }
}
