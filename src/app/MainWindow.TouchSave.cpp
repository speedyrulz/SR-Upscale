// The touch-up and the files: which photos have one that is in no saved picture, the question before such a one is lost (closing, Remove, Clear
// list, files that replace the list, another picture as the source), and the touch-up that a saved picture brings back (TouchRecord.h).
#include "pch.h"
#include "MainWindow.xaml.h"

#include <chrono>

#include "AppContext.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    // Its touch-up is in no file that is known of it: the last one written, the one that the row points to, the one opened last. One that was
    // reset has nothing to save.
    bool MainWindow::TouchUnsaved(QueueItem const& item) const
    {
        if (item.kind != ItemKind::Picture || item.viewOnly) return false;
        TouchStatePtr const now = TouchKept(item.id);
        if (!now) return false;
        auto const known = m_touchResults.find(item.id);
        if (known == m_touchResults.end()) return true;
        TouchResult const& files = known->second;
        return !SameTouch(files.written, now) && !SameTouch(files.saved, now) && !SameTouch(files.opened, now);
    }

    // The names for the question, "" when nothing would be lost. Files in progress leave the list only with the program or for others.
    std::wstring MainWindow::TouchesAtRisk(TouchLoss const& loss)
    {
        TakeMoving(); // a slider on its way counts
        constexpr size_t kMost = 5;
        std::wstring names;
        size_t count = 0;
        for (QueueItem const& item : m_queue.Items())
        {
            bool const busy = item.state == ItemState::Decoding || item.state == ItemState::Running || item.state == ItemState::Saving;
            if ((loss.only && item.id != *loss.only) || (busy && !loss.closing && !loss.replaces) || !TouchUnsaved(item)) continue;
            if (++count > kMost) continue;
            size_t const cut = item.path.find_last_of(L"\\/");
            names += (names.empty() ? L"" : L", ") + (cut == std::wstring::npos ? item.path : item.path.substr(cut + 1));
        }
        return count > kMost ? names + L", ..." : names;
    }

    // `then` at once when no touch-up is lost by it, else after "Close anyway". Until then all stays as it is.
    fire_and_forget MainWindow::BeforeTouchLoss(TouchLoss loss, std::function<void()> then)
    {
        auto strong = get_strong();
        LeaveStroke(); // one that is being drawn counts
        std::wstring const names = TouchesAtRisk(loss);
        if (names.empty() || Ctx().settings.Silenced(kTouchLossQuestion))
        {
            then();
            co_return;
        }
        if (m_touchAsked) // a question is on screen
        {
            if (loss.replaces) m_openAfter = std::move(then);
            co_return;
        }
        m_touchAsked = true;
        ContentDialog dialog;
        dialog.XamlRoot(Content().XamlRoot());
        dialog.RequestedTheme(RootGrid().RequestedTheme());
        if (auto style = Application::Current().Resources().TryLookup(box_value(L"DefaultContentDialogStyle")))
            dialog.Style(style.as<Microsoft::UI::Xaml::Style>());
        dialog.Title(box_value(Str(L"TouchLossTitle")));
        TextBlock text;
        text.Text(StrF(L"TouchLossText", {names}));
        text.TextWrapping(TextWrapping::Wrap);
        CheckBox never;
        never.Content(box_value(Str(L"NeverAskAgain")));
        Automation::AutomationProperties::SetAutomationId(never, L"NeverAskAgain");
        ToolTipService::SetToolTip(never, box_value(Str(L"NeverAskAgainTip")));
        StackPanel content;
        content.Spacing(12);
        content.Children().Append(text);
        content.Children().Append(never);
        dialog.Content(content);
        dialog.PrimaryButtonText(Str(L"TouchLossYes"));
        dialog.CloseButtonText(Str(L"TouchLossNo"));
        dialog.DefaultButton(ContentDialogButton::Close);
        // Only one dialog can be open: the settings or another question make room for this one, for the window could not be closed otherwise.
        ContentDialogResult result = ContentDialogResult::None;
        for (int tries = 0; tries < 20; ++tries)
        {
            bool shown = true;
            try
            {
                result = co_await dialog.ShowAsync();
            }
            catch (hresult_error const&)
            {
                shown = false;
            }
            if (shown || m_closing) break;
            for (auto const& popup : Media::VisualTreeHelper::GetOpenPopupsForXamlRoot(Content().XamlRoot()))
                if (auto const other = popup.Child().try_as<ContentDialog>()) other.Hide();
            apartment_context window;
            co_await resume_after(std::chrono::milliseconds(50)); // (it goes in its own time)
            co_await window;
        }
        m_touchAsked = false;
        if (m_closing) co_return;
        bool const yes = result == ContentDialogResult::Primary;
        if (yes && never.IsChecked().GetBoolean())
        {
            Ctx().settings.Silence(kTouchLossQuestion);
            Ctx().Save();
        }
        if (yes) then();
        if (m_closing || m_closeAnyway || m_closeAsking || m_remoteClose.Closing()) co_return; // (when it stays open: AskOnClose)
        if (m_openAfter) BeforeTouchLoss({.replaces = true}, std::exchange(m_openAfter, nullptr));
        else if (!yes && loss.replaces) NextAdd(); // those that were to join the list after these
    }

    // The window is to close. false: not now, the question is asked.
    bool MainWindow::MayClose()
    {
        if (m_closeDecided || m_closeAnyway || GetSystemMetrics(SM_SHUTTINGDOWN)) return true;
        TouchLoss const loss{.closing = true};
        if (TouchesAtRisk(loss).empty() || Ctx().settings.Silenced(kTouchLossQuestion)) return true;
        // Closed from the taskbar it may be minimized or behind others, and the question is inside the window.
        if (IsIconic(m_hwnd)) ShowWindow(m_hwnd, SW_RESTORE);
        SetForegroundWindow(m_hwnd);
        BeforeTouchLoss(loss, [this] {
            m_closeAnyway = true;
            if (RequestClose()) TakeCloseStep(CloseStep::Close); // not while a rented GPU may cost money
        });
        return false;
    }

    // ---- from a saved picture ----------------------------------------------------------------------------------

    // The touch-up of the picture `d`, to the photo in row `id`, which is its original or stands for it (`viewOnly`). With the settings of the
    // record in force. Returns what the message says of it.
    std::wstring MainWindow::RestoreTouch(uint64_t id, DroppedResult const& d)
    {
        m_restoreTouch.reset();
        TouchRecord const& r = d.settings.touch;
        if (r.unread) return std::wstring(Str(L"MsgTouchUnread"));
        QueueItem const* item = m_queue.Find(id);
        if (!item || item->kind != ItemKind::Picture || kOldColor) return {};
        TouchStatePtr const before = TouchOf(id), next = r.touch.Empty() ? nullptr : StateNow(r.touch);
        if (item->viewOnly || d.original.empty()) return next ? std::wstring(Str(L"MsgTouchNoOriginal")) : std::wstring();
        if (!SameTouch(before, next))
        {
            if (id == m_current) DropFills(); // the clicks were for what was there
            // (Of the photo shown: a step, as if it had been drawn.) Not while a video is being upscaled.
            if (id == m_current ? !EditTouch(r.touch) : !SetTouch(id, next)) return std::wstring(Str(TouchHeld(id) ? L"MsgTouchNotRented" : L"MsgTouchNotNow"));
            m_restoreTouch = {id, before};
        }
        if (next) m_touchResults[id].opened = next, m_touchResults[id].openedPath = d.path;
        if (item->state == ItemState::Saved && SamePath(item->outputPath, d.path))
        {
            TouchResult& result = m_touchResults[id];
            result.known = true;
            result.last = result.saved = result.written = next;
            result.writtenPath = d.path;
            result.inside = !r.signal.empty() && r.signal == d.settings.options.colorModel; // by the look itself, in its one coloring
        }
        // Colored by another version of the signal than there is here, or here by none.
        if (!next || !next->wishes) return {};
        Adapters::Entry const* const signal = StrokesBy(d.settings);
        if (!r.signal.empty() && StrokesAs(d.settings)) return {};
        if (r.signal.empty()) return signal ? std::wstring(Str(L"MsgTouchByAi")) : std::wstring();
        if (!signal) return std::wstring(Str(L"MsgTouchLaidOn"));
        return std::wstring(StrF(L"MsgTouchOther", {to_hstring(r.signal), to_hstring(signal->info.id)}));
    }

    void MainWindow::UndoRestoredTouch()
    {
        if (!m_restoreTouch) return;
        auto const [id, before] = *std::exchange(m_restoreTouch, std::nullopt);
        if (!m_queue.Find(id)) return;
        if (id != m_current) ShowItem(id); // so that it is a step
        DropFills();
        EditTouch(before ? before->touch : TouchUp{});
    }
}
