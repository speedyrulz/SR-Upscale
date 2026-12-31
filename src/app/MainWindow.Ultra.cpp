// "Ultra upscale": the button beside Save as, its question, and the run of the photo shown (Ultra.h says what is computed). It is an upscale like any
// other, with the options in effect and `ultra`: a version of its own beside the one of the preview (MainWindow.Versions.cpp), whose passes it begins
// with. Its row in the list and its saved file are those of the upscale without it.
#include "pch.h"
#include "MainWindow.xaml.h"

#include <algorithm>
#include <chrono>

#include "AppContext.h"
#include "Progress.h"
#include "Ultra.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    std::wstring MainWindow::FirstBase(Version const& v)
    {
        size_t const last = IsUltra(v) ? v.base.rfind(L"|ultra") : std::wstring::npos; // (JobKeyBase)
        if (last == std::wstring::npos) return v.base;
        std::wstring base = v.base.substr(0, last);
        size_t const scale = base.find(L'|'), next = scale == std::wstring::npos ? scale : base.find(L'|', scale + 1);
        if (next != std::wstring::npos) base.replace(scale, next - scale, L"|4");
        return base;
    }

    // Finished, it is shown until something asks for other tiles; back with the settings and strokes it was made with, as long as it is among the earlier
    // versions. The preview never computes any of it.
    bool MainWindow::UltraOn(uint64_t id, UpscaleOptions const& o) const
    {
        if (id == 0 || TouchHeld(id)) return false; // a rented GPU's result is of the upscale without it
        if (m_ultraRun == id) return true;
        auto const done = m_ultraDone.find(id);
        auto const work = m_work.find(id);
        if (done == m_ultraDone.end() || work == m_work.end()) return false;
        UpscaleOptions with = o;
        with.ultra = true;
        std::wstring const key = JobKey(id, with);
        if (!done->second.count(key)) return false;
        auto const there = [&](Version const& v) { return v.key == key && IsUltra(v) && Whole(*v.job); };
        return there(work->second) || std::any_of(work->second.kept.begin(), work->second.kept.end(), there);
    }

    hstring MainWindow::UltraOff() const
    {
        QueueItem const* const item = const_cast<Queue&>(m_queue).Find(m_current);
        if (item && item->kind == ItemKind::Video) return Str(L"TrueSizeOffVideo");
        if (!item || item->viewOnly || !m_image) return Str(L"UltraOffPhoto");
        if (m_running || m_videoRunning || item->state == ItemState::Saving) return Str(L"UltraOffRunning");
        // A machine makes no such picture; beside a run there, or for a photo whose paid result is only in memory, it would take the card or that result's place.
        if (OtherRun() || m_remoteAsking || TouchHeld(m_current)) return Str(L"UltraOffRunning");
        if (Ctx().settings.remote.upscaleOn != UpscaleOn::ThisPc) return Str(L"UltraOffRented");
        return UltraBarred(m_current);
    }

    hstring MainWindow::UltraBarred(uint64_t id, bool byModel) const
    {
        ModelFile const* const model = SelectedModel();
        if (!m_engine || !model || m_catalog.vae.path.empty()) return Str(L"UltraOffModel");
        if (model->info.variant == SRUP_VARIANT_FLASH || !SupportsScale(model->info, 4) || !SupportsScale(model->info, 2)) return Str(L"TrueSizeOffFlash");
        if (byModel) return {};
        UpscaleOptions const o = InEffect(id);
        if (o.resize.mode == ResizeMode::Auto) return Str(L"UltraOffAuto");
        if (o.twice) return Str(L"TrueSizeOff16x");
        if (EarlierPasses(o) > 0) return Str(L"TrueSizeOffPasses");
        return {};
    }

    // Never another upscale under its name. What is computed already has the settings it was begun with, and goes on whatever they are now.
    bool MainWindow::UltraBroken(bool byModel)
    {
        if (!m_running || !m_ultraRun || m_ultraMade || UltraBarred(m_ultraRun, byModel).empty()) return false;
        CancelRun();
        return true;
    }

    void MainWindow::UpdateUltraUi()
    {
        hstring const off = UltraOff(), what = Str(L"UltraTip");
        if (!off.empty() && UltraButton().FocusState() != FocusState::Unfocused) ViewerPanel().Focus(FocusState::Programmatic);
        UltraButton().IsEnabled(off.empty());
        hstring const tip = off.empty() ? what : off + L". " + what;
        if (tip == m_ultraTip) return;
        m_ultraTip = tip;
        ToolTipService::SetToolTip(UltraHost(), box_value(tip)); // a disabled button shows none
        Automation::AutomationProperties::SetHelpText(UltraButton(), tip);
    }

    void MainWindow::OnUltraClick(IInspectable const&, RoutedEventArgs const&)
    {
        EndEdits(); // the time goes by what is to be computed
        if (UltraOff().empty()) AskForUltra();
    }

    // ---- the time ----------------------------------------------------------------------------------------------

    double MainWindow::UltraSeconds(srup_grid const& g, int32_t tiles) const
    {
        if (tiles <= 0) return 0;
        double s = SecondsPerTile(g.scale);
        for (int32_t const scale : {4, 2, 1}) // a tile of the same size takes about as long whatever the scale
            if (s <= 0) s = SecondsPerTile(scale);
        return s * TileCost(g) * tiles;
    }

    double MainWindow::SecondsToCome(Version const& v) const
    {
        double s = 0;
        for (std::shared_ptr<EngineJob> const& job : {v.first, v.middle, v.job})
            if (job) s += UltraSeconds(job->Grid(), job->TilesToCome());
        return s;
    }

    double MainWindow::UltraEstimate()
    {
        UpscaleOptions const now = StillOptions(m_current);
        UpscaleOptions plain = now, with = now;
        plain.ultra = false;
        with.ultra = true;
        std::wstring const key = JobKey(m_current, with), base = JobKeyBase(m_current, with);
        std::optional<double> least;
        if (auto const work = m_work.find(m_current); work != m_work.end())
        {
            std::wstring const begins = JobKey(m_current, BeforeUltra(plain));
            auto const look = [&](Version const& v) {
                if (!v.job) return;
                double s = 0;
                if (v.key == key) s = SecondsToCome(v);
                else
                {
                    Version made = v;
                    if (v.key != begins || !Convert(made, with, key, base)) return;
                    s = SecondsToCome(made);
                }
                least = std::min(least.value_or(s), s);
            };
            look(work->second);
            for (Version const& v : work->second.kept) look(v);
        }
        auto const known = m_sizeById.find(m_current);
        if (!least && known != m_sizeById.end())
        {
            InputPlan const plan = PlanFor(m_current, known->second, with);
            auto const add = [&](PixelSize input, int32_t scale) {
                srup_grid g{};
                g.size = sizeof(g);
                if (Ctx().engine.srup_grid_compute_ex(int32_t(input.w), int32_t(input.h), scale, Ctx().settings.overlap, TilingFor(input, scale, false), &g) == SRUP_OK)
                    least = least.value_or(0) + UltraSeconds(g, g.tile_count);
            };
            add(plan.input, plan.scale);
            if (plan.second) add(Upscaled(plan.input, 4), plan.second);
            srup_grid g{};
            g.size = sizeof(g);
            if (Ctx().engine.srup_grid_compute_finer(int32_t(plan.modelOutput.w), int32_t(plan.modelOutput.h), plan.shrink, Ctx().settings.overlap, &g) == SRUP_OK)
                least = least.value_or(0) + UltraSeconds(g, g.tile_count);
        }
        return least ? *least + SecondsPerWrite() : 0;
    }

    // ---- the question ------------------------------------------------------------------------------------------

    fire_and_forget MainWindow::AskForUltra()
    {
        auto strong = get_strong();
        if (Ctx().settings.Silenced(kUltraQuestion))
        {
            StartUltra();
            co_return;
        }
        if (m_ultraAsked) co_return;
        m_ultraAsked = true;
        uint64_t const id = m_current;
        double const seconds = UltraEstimate();
        ContentDialog dialog;
        dialog.XamlRoot(Content().XamlRoot());
        dialog.RequestedTheme(RootGrid().RequestedTheme());
        if (auto style = Application::Current().Resources().TryLookup(box_value(L"DefaultContentDialogStyle"))) dialog.Style(style.as<Microsoft::UI::Xaml::Style>());
        dialog.Title(box_value(Str(L"UltraTitle")));
        TextBlock text;
        text.Text(seconds > 0 ? StrF(L"UltraText", {DurationText(seconds)}) : Str(L"UltraTextNoTime")); // (no tile was timed yet)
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
        dialog.PrimaryButtonText(Str(L"UltraStart"));
        dialog.CloseButtonText(Str(L"CancelButtonText"));
        dialog.DefaultButton(ContentDialogButton::Primary);
        ContentDialogResult result = ContentDialogResult::None;
        try
        {
            result = co_await dialog.ShowAsync();
        }
        catch (hresult_error const&) // another one is open: that comes first
        {
        }
        m_ultraAsked = false;
        if (m_closing || result != ContentDialogResult::Primary) co_return;
        if (never.IsChecked().GetBoolean())
        {
            Ctx().settings.Silence(kUltraQuestion);
            Ctx().Save();
        }
        if (id == m_current) StartUltra();
    }

    // ---- the run -----------------------------------------------------------------------------------------------

    void MainWindow::StartUltra()
    {
        QueueItem* const item = m_queue.Find(m_current);
        if (!item || !UltraOff().empty()) return;
        if (Ctx().settings.outputLocation == OutputLocation::TreeCopy && Ctx().settings.saveAutomatically && !item->pasted && TreeCopyRefused({m_current})) return;
        m_engine->Chooser()->Forget();
        if (auto const w = m_work.find(m_current); w != m_work.end() && w->second.soft) SoftRetry(*w->second.soft); // as with Upscale
        m_ultraRow = {item->state == ItemState::Decoding || item->state == ItemState::Decoded ? ItemState::Waiting : item->state, item->error, item->doneEarlier};
        m_ultraMade = false;
        m_ultraRun = m_current;
        BeginRun({m_current}, {});
        UpdateSizesText(); // and the viewer's shape
        SyncAfter();
    }

    void MainWindow::EndUltra()
    {
        uint64_t const id = std::exchange(m_ultraRun, 0);
        m_ultraMade = false;
        QueueItem* const item = m_queue.Find(id);
        if (!item) return;
        item->state = m_ultraRow.state;
        item->error = m_ultraRow.error;
        item->doneEarlier = m_ultraRow.doneEarlier;
        if (id != m_current) return;
        SwitchVersion(id); // stopped: the upscale without it is there again, and its own tiles wait among the earlier versions
        UpdateSizesText();
        SyncAfter();
    }

    void MainWindow::UltraWritten(uint64_t id, std::wstring const& path, std::wstring const& key, EngineError const& e)
    {
        bool const ofRun = m_runWrites.erase(id) > 0;
        if (ofRun) m_pipeline.Written(id);
        if (auto const started = m_writeStarted.extract(id); !started.empty() && e.Ok())
        {
            m_writeSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started.mapped()).count();
            ++m_writesMeasured;
        }
        if (QueueItem* const item = m_queue.Find(id); item && m_ultraRun == id) item->state = e.Ok() ? ItemState::Saved : ItemState::Failed; // until the run ends (EndUltra)
        if (e.Ok())
        {
            m_ultraUnsaved.erase(id);
            auto const work = m_work.find(id);
            std::wstring text(StrF(L"MsgSavedAs", {path}));
            bool const faces = work != m_work.end() && work->second.faces.failed && WantsSmallFaces(id);
            if (faces) text += L". " + std::wstring(Str(L"SmallFacesFailed"));
            else if (SoftFailed(id)) text += L". " + std::wstring(Str(L"SoftFacesFailed"));
            ShowMessage(hstring(text), faces || SoftFailed(id) ? InfoBarSeverity::Warning : InfoBarSeverity::Success);
            if (id != m_current && !ColoringOf(id) && !PassOf(id) && !RedrawWaited(id)) m_work.erase(id); // as after an upscale
        }
        else if (!e.Cancelled())
        {
            m_ultraUnsaved[id] = key;
            size_t const cut = path.find_last_of(L"\\/");
            ShowMessage(StrF(L"MsgSaveFailed", {cut == std::wstring::npos ? path : path.substr(cut + 1), std::wstring(to_hstring(e.message))}), InfoBarSeverity::Error);
        }
        if (id == m_current) SyncAfter();
        UpdateUpscaleUi();
        if (ofRun) PumpRun();
    }

    std::string MainWindow::UltraRecord(Version const& v) const
    {
        srup_job_settings first{};
        EngineApi const& api = Ctx().engine;
        api.srup_job_settings_init(&first);
        api.srup_job_get_settings(FirstJob(v)->Get(), &first);
        srup_grid const& g = FirstJob(v)->Grid();
        return UltraJson(PlanUltra({uint32_t(g.width), uint32_t(g.height)}, v.options.scale, v.sized), v.options.scale, v.sized,
                         {first.timestep, first.creativity, g.tiling, first.upscale_adapter});
    }
}
