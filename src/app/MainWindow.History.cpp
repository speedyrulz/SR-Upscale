// Undo and redo (Ctrl+Z, Ctrl+Y, the buttons of Touch-up): one list of steps for each photo (EditSteps.h), with the strokes and sliders of its
// touch-up, and with the settings of the left pane among them as long as it is shown. All changes of a touch-up by the user come through here.
#include "pch.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    namespace
    {
        bool LeftButtonDown() { return GetAsyncKeyState(GetSystemMetrics(SM_SWAPBUTTON) ? VK_RBUTTON : VK_LBUTTON) < 0; }
    }

    SettingsStep MainWindow::CurrentStep() const
    {
        SettingsStep now = OwnStep(m_current);
        if (Ctx().settings.advanced) return now;
        UpscaleOptions const own = std::exchange(now.options, {});
        TakeSimpleOptions(now.options, own);
        return now;
    }

    SettingsStep MainWindow::OwnStep(uint64_t photo) const
    {
        auto const& s = Ctx().settings;
        SettingsStep now{s.options, s.overlap, s.tiling, s.model, s.vaePrecision, s.fastVae, s.flashAttention, s.int8Attention, s.int8Fused};
        now.options.resize.keep = KeepOf(photo);
        return now;
    }

    bool MainWindow::StepsHere()
    {
        QueueItem const* item = m_queue.Find(m_current);
        return item && item->kind == ItemKind::Picture && !item->viewOnly;
    }

    // Another file is shown, or the same one again.
    void MainWindow::OpenHistory(uint64_t id)
    {
        if (!Steps().Show(id, StepsHere(), CurrentStep())) return;
        if (m_stepTimer) m_stepTimer.Stop();
        DropVersions();
        UpdateTouchUi();
    }

    // The settings changed: a step of their own once they have been left alone for a moment, so that a drag of a slider is one.
    void MainWindow::NoteStep()
    {
        if (m_closing) return;
        if (Steps().Note(CurrentStep())) StartStepTimer();
        UpdateTouchUi(); // Undo is there at once, not half a second later
    }

    void MainWindow::StartStepTimer()
    {
        if (!m_stepTimer)
        {
            m_stepTimer = DispatcherQueue().CreateTimer();
            m_stepTimer.Interval(std::chrono::milliseconds(500));
            m_stepTimer.IsRepeating(false);
            m_stepTimer.Tick([weak = get_weak()](auto const&, auto const&) {
                auto self = weak.get();
                if (!self) return;
                if (LeftButtonDown() || self->m_slider.held) self->StartStepTimer(); // a slider held still is still on its way
                else self->SettleSteps();
            });
        }
        m_stepTimer.Stop();
        m_stepTimer.Start();
    }

    void MainWindow::SettleSteps()
    {
        SettleMoving();
        if (m_stepTimer) m_stepTimer.Stop();
        if (m_closing) return;
        Steps().Settle(CurrentStep());
        UpdateTouchUi();
    }

    // One step back (-1) or forward (1).
    void MainWindow::TakeStep(int32_t by)
    {
        m_fillPress.reset(); // the same click again is wanted now
        if (m_gesture.Strokes()) // what was done last is the stroke under the pointer
        {
            if (by < 0) DropStroke();
            return;
        }
        if (m_gesture.Taps()) DropStroke();            // a finger that rests on the photo fills nothing after this
        if (EditsOff() || m_settingsOpen) return;
        SettleMoving();
        if (by > 0 && m_fills.Any()) return; // a click that waits is a new step already
        if (m_fills.Any() && !Steps().OtherSince(m_fills.LastStep(), CurrentStep())) // it, or a stroke and the like since
        {
            m_fills.TakeBack();
            if (!m_fills.Any()) RequestPreview(); // the click has stopped it
            UpdateToolPointer();
            TouchUp before = TouchWithFills();
            if (before == TouchSeen()) return UpdateTouchUi();
            EditSteps::Step const* const last = Steps().Look(-1, CurrentStep());
            if (!last || last->settings || !(last->touchFrom == before)) // a fill has come before it since, or the like
            {
                EditTouch(std::move(before));
                return UpdateTouchUi();
            }
        }
        EditSteps::Step const* const next = Steps().Look(by, CurrentStep());
        if (!next || (next->settings && (m_scanPending || OtherRun()))) return UpdateTouchUi(); // a model cannot be found during a scan
        if (!next->settings && TouchHeld(m_current))
        {
            ShowMessage(Str(L"MsgTouchRented"), InfoBarSeverity::Informational);
            return UpdateTouchUi();
        }
        EditSteps::Step const step = *next;                                     // the list may change under it
        if (step.settings) ApplyStep(by < 0 ? step.from : step.to);
        else
        {
            PausePreview(TouchChange::Stroke);
            if (!SetTouch(m_current, StateNow(by < 0 ? step.touchFrom : step.touchTo))) return;
        }
        Steps().Took(by, CurrentStep()); // as they could be set: a model may be gone by now
        UpdateTouchUi();
    }

    void MainWindow::ApplyStep(SettingsStep const step)
    {
        auto& s = Ctx().settings;
        if (s.advanced)
        {
            s.options = step.options;
            SetKeep(m_current, std::exchange(s.options.resize.keep, 0.0));
        }
        else TakeSimpleOptions(s.options, step.options);
        if (!s.showFidelity) s.options.fidelity = 0; // hidden since
        s.overlap = step.overlap;
        s.tiling = step.tiling;
        s.vaePrecision = step.vaePrecision;
        s.fastVae = step.fastVae;
        s.flashAttention = step.flashAttention;
        s.int8Attention = step.int8Attention;
        s.int8Fused = step.int8Fused;
        LoadOptionsToUi();
        for (size_t i = 0; i < m_catalog.transformers.size(); ++i)
            if (SamePath(m_catalog.transformers[i].path, step.model) && int32_t(i) != ModelCombo().SelectedIndex()) ModelCombo().SelectedIndex(int32_t(i));
        CheckScaleForModel();
        UpdateScaleButtons();
        // Another VAE or precision: loaded again (nothing happens when the model is loaded as it is wanted).
        if (!m_ejected && (m_modelState == ModelState::Loaded || m_modelState == ModelState::Loading)) LoadSelectedModel();
        Ctx().Save();
        ReleaseColorizer();
        UpdateViewerGeometry();
        UpdateSizesText();
        DropStaleJobs();
        OnColorStepsChanged();
        OnJobOptionsChanged();
    }

    // ---- changes of the touch-up -------------------------------------------------------------------------------

    // Of the photo shown, as the user sees it: with a slider that is on its way.
    TouchUp MainWindow::TouchSeen() const
    {
        if (m_touchMoving && m_touchMoving->item == m_current) return m_touchMoving->state ? m_touchMoving->state->touch : TouchUp{};
        TouchStatePtr const now = TouchOf(m_current);
        return now ? now->touch : TouchUp{};
    }

    // The one door for a change. `slider`: one that is still on its way, whose moves are one step; else a step at once. `how`: how long its tiles wait.
    // false: nothing has changed, or it may not.
    bool MainWindow::EditTouch(TouchUp next, std::optional<StepName> slider, TouchChange how)
    {
        if (EditsOff() || !Ctx().settings.advanced || TouchHeld(m_current) || !StepsHere() || !FitsRecord(next.actions)) return false;
        TouchStatePtr const before = TouchOf(m_current);
        TouchUp const from = before ? before->touch : TouchUp{};
        if (from == next) return false;
        PausePreview(how);
        if (!SetTouch(m_current, StateNow(next))) return false;
        if (slider)
        {
            Steps().Moves(*slider, from, std::move(next), CurrentStep());
            StartStepTimer();
        }
        else Steps().Did(from, std::move(next), CurrentStep());
        UpdateTouchUi();
        return true;
    }

    // A slider moves: what it does is shown with the next frame (ShowTouch). The upscale hears of it when it is let go; without a pointer that holds it
    // (keys, the wheel, the number box) a moment after the last move.
    void MainWindow::MoveTouch(TouchUp next, StepName slider)
    {
        if (EditsOff() || !Ctx().settings.advanced || TouchHeld(m_current) || !StepsHere()) return;
        bool const down = LeftButtonDown();
        if (m_touchMoving && (m_touchMoving->slider != slider || m_touchMoving->item != m_current)) SettleMoving();
        else if (m_touchMoving && down && !m_touchMoving->down) SettleSteps(); // by the keys or the wheel until now: a step of its own
        m_touchMoving = MovingTouch{m_current, StateNow(std::move(next)), slider, down};
        if (!m_moveWaits) m_moveWaits = std::chrono::steady_clock::now();
        if (m_slider.held) SliderMoves();
        ShowTouch();
        if (!m_movingTimer)
        {
            m_movingTimer = DispatcherQueue().CreateTimer();
            m_movingTimer.Interval(std::chrono::milliseconds(250));
            m_movingTimer.IsRepeating(false);
            m_movingTimer.Tick([weak = get_weak()](auto const&, auto const&) {
                auto self = weak.get();
                if (!self) return;
                if (!self->m_slider.held) return self->SettleMoving();
                if (self->m_slider.mouse && !LeftButtonDown()) return self->SliderLetGo(); // nobody has told of its end
                self->m_movingTimer.Start();
            });
        }
        m_movingTimer.Stop();
        m_movingTimer.Start();
    }

    void MainWindow::SettleMoving(TouchChange how)
    {
        if (!m_touchMoving) return;
        if (m_movingTimer && !m_slider.held) m_movingTimer.Stop(); // (held, it looks for the end)
        MovingTouch const moved = *std::exchange(m_touchMoving, std::nullopt);
        RequestRender(); // as fine as it can be again (PhotoMoves)
        if (moved.item == m_current && EditTouch(moved.state ? moved.state->touch : TouchUp{}, moved.slider, how)) return;
        ShowTouch(); // moved back to where it was
    }

    // A color, a strength or an area was chosen in the panel: one of the three. With Hold it goes to what is held, too, a click that waits for its
    // object among it. Not during a stroke, which has begun with the values from before. A slider on its way has the name of its step: all its moves
    // are one.
    void MainWindow::HoldTouch(HeldChange change, StepName slider)
    {
        if (!Ctx().settings.touch.hold || !Ctx().settings.advanced || m_gesture.Strokes() || EditsOff() || TouchHeld(m_current)) return;
        bool const moving = slider != StepName::None;
        if (!moving || (m_touchMoving && m_touchMoving->slider != slider)) SettleMoving();
        TouchUp const now = TouchSeen();
        std::optional<TouchUp> next;
        StepName const before = std::exchange(m_heldSlider, slider);
        if (m_fills.Any())
        {
            bool const drag = moving && ((m_touchMoving && m_touchMoving->slider == slider) || Steps().IsMoving(slider) ||
                                         (before == slider && GetTickCount64() - m_heldMoved < 750)); // (as long as its step would be open)
            if (!drag) SettleSteps();
            if (moving) m_heldMoved = GetTickCount64();
            m_fills.Held(std::move(change), Steps().Last(), drag);
            next = TouchWithFills();
        }
        else if (!change.area || m_fillsFound.Complete(change, m_current, now)) next = ChangeHeld(now, change);
        if (next && !(*next == now))
        {
            if (moving) MoveTouch(std::move(*next), slider);
            else EditTouch(std::move(*next));
        }
        UpdateTouchUi(); // the name of Undo
    }

    // A number that is still being typed and a slider on its way count: for a run, for what is saved or copied.
    void MainWindow::TakeMoving()
    {
        if (m_touchHost) TakeTypedValue();
        TakeTypedKeep();
        SettleMoving();
    }

    // Before a run, a dialog or the end: what the user has in hand is finished.
    void MainWindow::EndEdits()
    {
        LeaveStroke();
        TakeMoving(); // also Ctrl+Enter in a number box
        // (Later: a run closes the message there is.)
        if (DropFills())
            DispatcherQueue().TryEnqueue([weak = get_weak()] {
                if (auto self = weak.get(); self && !self->m_closing && !self->MessageBar().IsOpen()) self->ShowMessage(Str(L"MsgFillLeftOut"), InfoBarSeverity::Informational);
            });
        SettleSteps();
    }

    // The photo is removed, or another picture is to have its number.
    void MainWindow::ForgetTouch(uint64_t id)
    {
        if (m_stroke && m_stroke->item == id) DropStroke();
        if (m_touchMoving && m_touchMoving->item == id) m_touchMoving.reset();
        m_touchUps.erase(id);
        m_touchResults.erase(id);
        m_fillsFound.Forget(id);
        m_steps.Forget(id);
        m_simpleSteps.Forget(id);
    }

    void MainWindow::ForgetTouches()
    {
        DropStroke();
        m_touchMoving.reset();
        m_touchUps.clear();
        m_touchResults.clear();
        m_fillsFound.Clear();
        m_steps.ForgetAll();
        m_simpleSteps.ForgetAll();
    }

    // ---- the keys ----------------------------------------------------------------------------------------------

    // Text being edited keeps its own undo and redo.
    void MainWindow::OnAcceleratorUndo(Input::KeyboardAccelerator const&, Input::KeyboardAcceleratorInvokedEventArgs const& e)
    {
        if (Input::FocusManager::GetFocusedElement(Content().XamlRoot()).try_as<TextBox>()) return;
        e.Handled(true);
        TakeStep(-1);
    }

    void MainWindow::OnAcceleratorRedo(Input::KeyboardAccelerator const&, Input::KeyboardAcceleratorInvokedEventArgs const& e)
    {
        if (Input::FocusManager::GetFocusedElement(Content().XamlRoot()).try_as<TextBox>()) return;
        e.Handled(true);
        TakeStep(1);
    }
}
