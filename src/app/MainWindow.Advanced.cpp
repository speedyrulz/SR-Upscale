// The Advanced button: with it off only the model, the scale, the sizes and Creativity are on screen, and an upscale has nothing but these. The user's own
// options (settings.options), touch-ups and steps of undo stay as they are, and come back with it.
#include "pch.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    // As the button says; but a file that is being upscaled or saved is finished as it was begun, whatever is pressed meanwhile.
    bool MainWindow::Simple(uint64_t id) const
    {
        if (WithOptions::Active()) return false;
        if (RemoteSetup const* const shared = SplitSetup(id)) return shared->simple;
        bool const now = !Ctx().settings.advanced;
        auto const work = m_work.find(id);
        if (work == m_work.end() || work->second.begunSimple.value_or(now) == now) return now;
        QueueItem const* const item = const_cast<Queue&>(m_queue).Find(id);
        return item && (item->state == ItemState::Running || item->state == ItemState::Saving) ? !now : now;
    }

    UpscaleOptions MainWindow::InEffect(uint64_t id) const
    {
        if (RemoteSetup const* const shared = SplitSetup(id)) return SplitOptions(id, *shared); // as on the rented GPU
        UpscaleOptions o = Resolved(id, Asked(Simple(id)), Simple(id));
        o.ultra = !WithOptions::Active() && UltraOn(id, o); // (a paid result is written with the options it was bought with, and is none)
        o.evenBlur = o.evenBlur && o.twice && m_dropped.count(id) > 0; // of the opened picture alone
        return o;
    }

    UpscaleOptions MainWindow::InEffect() const { return Resolved(0, Asked(!Ctx().settings.advanced), !Ctx().settings.advanced); }

    // The button, and the rows it hides. The Touch-up button has its own look (TouchBlock::Simple).
    void MainWindow::ShowAdvanced()
    {
        bool const on = Ctx().settings.advanced;
        AdvancedButton().IsChecked(on);
        hstring const tip = Str(on ? L"AdvancedTipOn" : L"AdvancedTipOff");
        ToolTipService::SetToolTip(AdvancedButton(), box_value(tip));
        Automation::AutomationProperties::SetHelpText(AdvancedButton(), tip);
        AdvancedRows().Visibility(on ? Visibility::Visible : Visibility::Collapsed);
    }

    void MainWindow::ShowAsNow(uint64_t id)
    {
        auto const work = m_work.find(id);
        if (id != m_current || work == m_work.end() || work->second.begunSimple.value_or(!Ctx().settings.advanced) == !Ctx().settings.advanced) return;
        UpdateSizesText(); // and the viewer's shape
        if (!PictureRun()) RequestPreview();
    }

    void MainWindow::OnAdvancedClick(IInspectable const&, RoutedEventArgs const&)
    {
        // A number box takes its text over when it loses the focus, which its access key does not take from it: first that, then the switch.
        AdvancedButton().Focus(FocusState::Programmatic);
        DispatcherQueue().TryEnqueue(Microsoft::UI::Dispatching::DispatcherQueuePriority::Low, [weak = get_weak()] {
            if (auto self = weak.get(); self && !self->m_closing) self->SetAdvanced(unbox_value_or<bool>(self->AdvancedButton().IsChecked(), false));
        });
    }

    // No upscale of a file begins here and no picture is written. The viewer shows what fits the options now, as after any other change of them.
    void MainWindow::SetAdvanced(bool on)
    {
        auto& s = Ctx().settings;
        if (s.advanced == on) return;
        bool const fills = m_fills.Any();
        EndEdits(); // still in the list of steps, and of the touch-up, that it belongs to
        if (m_afterTimer) m_afterTimer.Stop();
        m_tonesMoved = false; // (all is looked at anew below)
        m_previewHeld.clear();
        if (m_restoreShown) MessageBar().IsOpen(false); // its Undo would put back what is hidden now, or was
        m_restoreUndo.reset();
        m_restoreTouch.reset();
        if (fills) ShowMessage(Str(L"MsgFillLeftOut"), InfoBarSeverity::Informational); // whatever message there was

        s.advanced = on;
        if (!on) m_simpleSteps = {};
        // Another scale or Creativity chosen meanwhile is one more step for the photo that is still shown.
        if (!Steps().Show(m_current, StepsHere(), CurrentStep())) Steps().Settle(CurrentStep());
        LoadOptionsToUi(); // and Touch-up, which opens and closes with it (settings.touch.open stays what the user wants)
        UpdateTouchUi();
        Ctx().Save();

        ReleaseColorizer();
        ReleaseSkinFinder();
        UpdateViewerGeometry();
        UpdateSizesText();
        DropStaleJobs(true);
        OnColorStepsChanged();
        UpdateSeedUsed();
        UpdateRunEstimate();
        UpdateUpscaleUi();
        RequestPreview();
        if (on) OfferTheRest();
    }

    EditSteps& MainWindow::Steps() { return Ctx().settings.advanced ? m_steps : m_simpleSteps; }

    void MainWindow::SettleHidden()
    {
        if (!Ctx().settings.advanced) m_steps.Settle(OwnStep(m_steps.Photo())); // another photo can be shown since
    }

    void MainWindow::RenewSteps()
    {
        Steps().Renew(CurrentStep());
        if (!Ctx().settings.advanced) m_steps.Renew(OwnStep(m_steps.Photo()));
    }
}
