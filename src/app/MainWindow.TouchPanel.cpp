// The Touch-up panel's place in the main window: its button, its column with the divider, and the least width of the window while it is open.
#include "pch.h"
#include "MainWindow.xaml.h"
#include "TouchPane.xaml.h"

#include "AppContext.h"
#include "StepText.h"
#include "TouchRules.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    // What the panel asks for. It lives as long as the window.
    struct MainWindow::TouchHost final : TouchPaneHost
    {
        explicit TouchHost(MainWindow& window) : w(window) {}
        MainWindow& w;

        TouchPanel& TouchValues() override { return Ctx().settings.touch; }
        void SaveTouchValues() override
        {
            if (!w.m_touchSave)
            {
                w.m_touchSave = w.DispatcherQueue().CreateTimer();
                w.m_touchSave.IsRepeating(false);
                w.m_touchSave.Interval(std::chrono::milliseconds(500));
                w.m_touchSave.Tick([](auto const&, auto const&) { Ctx().Save(); });
            }
            w.m_touchSave.Start(); // anew: once the slider rests
        }

        void TouchUndo() override { w.TakeStep(-1); }
        void TouchRedo() override { w.TakeStep(1); }
        void TouchReset() override
        {
            w.LeaveStroke();
            w.DropFills();
            w.SettleMoving();
            w.EditTouch({});
        }
        void TouchOriginalShown(bool on) override { w.RepaintTouch(w.m_touchShow.Original(on)), w.RepaintTouch(w.m_veil.Original(on)); }

        void TouchToolChanged(ViewTool tool, bool byPointer) override { w.ToolChosen(tool, byPointer); }
        void TouchBrushChanged() override { w.UpdateToolPointer(); }
        void TouchColorChosen(bool moving, bool other) override
        {
            if (moving && other && TouchValues().hold) // both sliders give the step the same name, and each drag is to be one of its own
            {
                w.SettleSteps();
                w.m_heldSlider = StepName::None;
            }
            HeldChange change;
            change.color = {TouchValues().color.hint.a, TouchValues().color.hint.b};
            w.HoldTouch(std::move(change), moving ? StepName::HeldColor : StepName::None);
        }
        void TouchStrengthChanged() override
        {
            HeldChange change;
            change.strength = uint8_t(TouchValues().strength);
            w.HoldTouch(std::move(change), StepName::HeldStrength);
        }
        void TouchAreaChanged() override
        {
            HeldChange change;
            change.area = uint8_t(TouchValues().area);
            w.HoldTouch(std::move(change));
        }
        void TouchFillDownload() override { w.OpenSettings(true, false, PageGroup::Selection); }
        void TouchMenuOpened() override { w.FixPopupCursor(); }
        void TouchTonesChanged(ToneSliders tones, StepName slider, bool atOnce) override
        {
            // (A copy: SettleMoving shows the panel what there is, and with that its own values are others.)
            if (atOnce) w.SettleMoving();
            TouchUp next = w.TouchSeen();
            next.tones = tones;
            w.TimeMove(MoveTime::Moved);
            if (!atOnce) return w.MoveTouch(std::move(next), slider);
            if (w.EditTouch(std::move(next), {}, TouchChange::Release)) w.PreviewAfterFrame();
        }
        void TouchSliderHeld(bool held, bool mouse, uint32_t pointer) override { w.SliderHeld(held, mouse, pointer); }
    };

    void MainWindow::SetupTouchPanel()
    {
        if (kOldColor) // the comparison with the earlier color methods has no Touch-up
        {
            TouchUpHost().Visibility(Visibility::Collapsed);
            TouchUpSeparator().Visibility(Visibility::Collapsed);
        }
        else
        {
            m_touchHost = std::make_shared<TouchHost>(*this);
            get_self<implementation::TouchPane>(TouchPanelView())->SetHost(m_touchHost.get());

            // A window that comes back from being maximized, or that goes to another screen, may be narrower than the panel wants.
            m_appWindow.Changed([weak = get_weak()](auto const&, Microsoft::UI::Windowing::AppWindowChangedEventArgs const& e) {
                auto const self = weak.get();
                if (!self || !self->m_touchPanelOpen || !(e.DidSizeChange() || e.DidPresenterChange())) return;
                self->DispatcherQueue().TryEnqueue([weak] {
                    if (auto const s = weak.get()) s->KeepWindowWide();
                });
            });
            UpdateTouchUi();
        }
    }

    void MainWindow::OnTouchUpClick(IInspectable const&, RoutedEventArgs const&)
    {
        // Only the click says what the user wants: a video, which closes the panel too, does not.
        Ctx().settings.touch.open = !m_touchPanelOpen;
        UpdateTouchUi();
        TouchUpButton().IsChecked(m_touchPanelOpen); // the click has already changed the button
        Ctx().Save();
    }

    void MainWindow::ShowTouchLook(TouchLook const& look, TouchBlock why)
    {
        auto const shown = look.button ? Visibility::Visible : Visibility::Collapsed;
        TouchUpHost().Visibility(shown);
        TouchUpSeparator().Visibility(shown);
        if (!look.button) return;
        if (!look.enabled && TouchUpButton().FocusState() != FocusState::Unfocused) ViewerPanel().Focus(FocusState::Programmatic);
        TouchUpButton().IsEnabled(look.enabled);
        hstring const tip = Str(TouchTipKey(why));
        ToolTipService::SetToolTip(TouchUpHost(), box_value(tip));
        Automation::AutomationProperties::SetHelpText(TouchUpButton(), tip);
        ShowTouchPanel(look.panel);
    }

    void MainWindow::ShowTouchState(TouchPaneState state, StepName back, StepName again)
    {
        if (!state.contents && TouchPanelView().IsEnabled()) LeaveTouchPanel();
        if (state.undo && back != StepName::None) state.undoName = StrF(L"UndoNamed", {StepText(back)});
        if (state.redo && again != StepName::None) state.redoName = StrF(L"RedoNamed", {StepText(again)});
        get_self<implementation::TouchPane>(TouchPanelView())->ShowState(state);
    }

    void MainWindow::StepBrush(int32_t by, bool feather) { get_self<implementation::TouchPane>(TouchPanelView())->StepBrush(by, feather); }
    void MainWindow::TakeTypedValue() { get_self<implementation::TouchPane>(TouchPanelView())->TakeTypedValue(); }
    void MainWindow::GivePickedColor(Rgb8 color) { get_self<implementation::TouchPane>(TouchPanelView())->PickedColor(color); }
    void MainWindow::LeavePicker()
    {
        if (m_tool == ViewTool::Pick) get_self<implementation::TouchPane>(TouchPanelView())->PickedColor({});
    }

    // The focus out of what disappears or is dimmed: to the photo, or it would go to the first button of the window.
    void MainWindow::LeaveTouchPanel()
    {
        auto const root = Content().XamlRoot();
        auto element = root ? Input::FocusManager::GetFocusedElement(root).try_as<DependencyObject>() : nullptr;
        for (; element; element = Media::VisualTreeHelper::GetParent(element))
            if (element == TouchPanelView() || element == TouchDivider())
            {
                ViewerPanel().Focus(FocusState::Programmatic);
                return;
            }
    }

    void MainWindow::ShowTouchPanel(bool open)
    {
        TouchUpButton().IsChecked(open); // also when nothing changes: the click has already changed the button
        if (open == m_touchPanelOpen) return;
        if (!open) LeaveTouchPanel();
        m_touchPanelOpen = open;
        if (open) KeepWindowWide(); // first: else the photo is laid out in what little room is left
        Visibility const shown = open ? Visibility::Visible : Visibility::Collapsed;
        TouchDivider().Visibility(shown);
        TouchPanelView().Visibility(shown);
        ApplyPaneWidth(PaneOf(TouchSplitter()));
        if (!open) KeepWindowWide();
    }

    // The window's least width, with the panel or without; a window that is narrower than the panel wants gets wider. It stays so when the panel closes.
    void MainWindow::KeepWindowWide()
    {
        using namespace Microsoft::UI::Windowing;
        if (!IsWindow(m_hwnd)) return;
        auto const presenter = m_appWindow.Presenter().try_as<OverlappedPresenter>();
        if (!presenter) return;
        auto const area = DisplayArea::GetFromWindowId(m_appWindow.Id(), DisplayAreaFallback::Nearest).WorkArea();
        UINT const dpi = GetDpiForWindow(m_hwnd);
        int32_t const least = LeastWindow(m_touchPanelOpen, area.Width, dpi);
        presenter.PreferredMinimumWidth(least); // effective pixels; it only holds back what is changed later
        if (!m_touchPanelOpen || presenter.State() != OverlappedPresenterState::Restored) return;
        auto const at = m_appWindow.Position();
        auto const size = m_appWindow.Size();
        Across const now{at.X, size.Width}, wide = Widened(now, MulDiv(least, int(dpi), 96), {area.X, area.Width});
        if (!(wide == now)) m_appWindow.MoveAndResize({wide.x, at.Y, wide.w, size.Height});
    }
}
