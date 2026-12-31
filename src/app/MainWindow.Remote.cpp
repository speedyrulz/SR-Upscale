// Upscaling pictures on a GPU rented from vast.ai: from the click on Upscale over the question what it may cost to the
// results, which are imported into the engine's jobs and saved like those made here. The run itself, the machine and the
// money are RemoteRun's; the decisions that need no window are in RemotePlan.h. Here is what the window does with them:
// nothing is rented without the dialog, every result that arrives is answered with Saved or SaveFailed, machines that may
// still cost money are shown for as long as they may, and the window closes only when they are settled or the user says so.
#include "pch.h"
#include "MainWindow.xaml.h"

#include "Announce.h"
#include "AppContext.h"
#include "CrashLog.h"
#include "FacesAt.h"
#include "ImageInfo.h"
#include "RemoteHost.h"
#include "RemoteImport.h"
#include "RemotePlan.h"
#include "VastWin.h"

#include <atomic>
#include <filesystem>
#include <fstream>
#include <utility>

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    // The confirmation while it is open (StartRemoteRun): what it knows so far, and its controls.
    struct MainWindow::RemoteDialog
    {
        std::shared_ptr<RemoteSetup const> setup;
        std::shared_ptr<std::atomic<bool>> stop = std::make_shared<std::atomic<bool>>(false); // the dialog is closed: no more planning
        size_t count = 0, read = 0; // pictures
        bool planned = false;
        std::vector<PlannedItem> plans;
        std::optional<RemoteModel> model; // the one selected on this PC, or chosen here
        bool chooseModel = false;
        uint64_t search = 0; // the number of the search under way; 0: none
        bool refused = false; // the controller did not take it
        RunProblem problem;
        std::vector<VastOffer> offers; // only those that may be chosen
        size_t chosen = 0, ignored = 0;
        bool filling = false; // the lists change by code
        bool overCost = false, overTime = false; // GPUs are free, but all of them over the limit of a run
        hstring announced; // to screen readers

        ContentDialog dialog{nullptr};
        TextBlock status{nullptr}, leftOut{nullptr}, touched{nullptr}, modelNote{nullptr}, estimate{nullptr}, share{nullptr}, limit{nullptr}, other{nullptr}, ignoredNote{nullptr};
        ComboBox modelList{nullptr}, machineList{nullptr};
        HyperlinkButton again{nullptr}, billing{nullptr};

        size_t Refused() const
        {
            return static_cast<size_t>(std::count_if(plans.begin(), plans.end(), [](PlannedItem const& p) { return p.picture.refusal != PictureRefusal::None; }));
        }
        size_t Waiting() const // of those: with touch-ups
        {
            return static_cast<size_t>(std::count_if(plans.begin(), plans.end(), [](PlannedItem const& p) { return Waits(p.picture.refusal); }));
        }
        bool NoneLeft() const { return planned && Refused() == plans.size(); }
        VastOffer const* Offer() const { return planned && !search && chosen < offers.size() ? &offers[chosen] : nullptr; }
    };

    namespace
    {
        constexpr wchar_t kInstancesPage[] = L"https://cloud.vast.ai/instances/";
        constexpr wchar_t kBillingPage[] = L"https://cloud.vast.ai/billing/";

        std::wstring Duration(double seconds)
        {
            long const s = std::max(1L, std::lround(seconds));
            if (s < 60) return std::to_wstring(s) + L" s";
            if (s < 3600) return std::to_wstring(s / 60) + L" min " + std::to_wstring(s % 60) + L" s";
            return std::to_wstring(s / 3600) + L" h " + std::to_wstring((s % 3600) / 60) + L" min";
        }

        std::wstring Wide(std::string const& text) { return std::wstring(to_hstring(text)); }

        void Show(UIElement const& element, bool visible) { element.Visibility(visible ? Visibility::Visible : Visibility::Collapsed); }

        TextBlock Text(hstring const& text, bool caption)
        {
            TextBlock block;
            block.Text(text);
            block.TextWrapping(TextWrapping::Wrap);
            if (caption)
                if (auto style = Application::Current().Resources().TryLookup(box_value(L"CaptionTextBlockStyle"))) block.Style(style.as<Microsoft::UI::Xaml::Style>());
            return block;
        }

        HyperlinkButton PageLink(hstring const& label, wchar_t const* page) // opened by the user's click only
        {
            HyperlinkButton link;
            link.Content(box_value(label));
            link.NavigateUri(Windows::Foundation::Uri(page));
            link.Padding(ThicknessHelper::FromLengths(0, 2, 0, 2));
            return link;
        }

        std::wstring OfferText(VastOffer const& o)
        {
            std::wstring place = Wide(o.location);
            if (place.find_first_not_of(L" ,") == std::wstring::npos) place.clear(); // without a location
            else place.insert(0, L", ");
            return std::wstring(StrF(L"RemoteAskOffer", {Wide(o.gpuName), std::to_wstring((o.gpuRamMiB + 512) / 1024), Money(o.perHour), Money(o.estimate.cost),
                                                         place, std::to_wstring(o.machine)}));
        }

        std::wstring RefusalText(PictureRefusal refusal)
        {
            switch (refusal)
            {
            case PictureRefusal::TooLarge: return std::wstring(Str(L"RemoteTooLarge"));
            case PictureRefusal::ResultTooLarge: return std::wstring(Str(L"RemoteResultTooLarge"));
            case PictureRefusal::TooManyTiles: return std::wstring(Str(L"RemoteTooManyTiles"));
            case PictureRefusal::None:
            case PictureRefusal::Unreadable:
            case PictureRefusal::TouchedUp: // no row says it (RefusePictures)
            case PictureRefusal::TooSmall: break; // TooSmall has its own, with the tier
            }
            return std::wstring(Str(L"ErrorUnreadable"));
        }

        // A machine that is shown already as one that SR Upscale is trying to destroy.
        bool Unsettled(RunState const& state, std::string const& label)
        {
            return std::any_of(state.unsettled.begin(), state.unsettled.end(), [&](RunMachine const& m) { return m.label == label; });
        }

        // Date and time here, as Windows is set to write them. Empty: not known.
        std::wstring LocalTime(int64_t unixSeconds)
        {
            if (unixSeconds <= 0) return {};
            ULARGE_INTEGER ticks; // of 100 ns, since the year 1601
            ticks.QuadPart = (static_cast<uint64_t>(unixSeconds) + 11644473600ull) * 10000000ull;
            FILETIME const time{ticks.LowPart, ticks.HighPart};
            SYSTEMTIME utc{}, local{};
            wchar_t day[80] = {}, clock[80] = {};
            if (!FileTimeToSystemTime(&time, &utc) || !SystemTimeToTzSpecificLocalTime(nullptr, &utc, &local) ||
                !GetDateFormatEx(LOCALE_NAME_USER_DEFAULT, DATE_SHORTDATE, &local, nullptr, day, static_cast<int>(std::size(day)), nullptr) ||
                !GetTimeFormatEx(LOCALE_NAME_USER_DEFAULT, TIME_NOSECONDS, &local, nullptr, clock, static_cast<int>(std::size(clock))))
                return {};
            return std::wstring(day) + L" " + clock;
        }

        // `id`: a text with the GPU, vast.ai's number of the machine, and why the first one was given up.
        std::wstring FirstGpuText(wchar_t const* id, RunState const& state)
        {
            return std::wstring(StrF(id, {Wide(state.firstOffer.gpuName), std::to_wstring(state.firstOffer.machine),
                                          std::wstring(Str(ErrorTextId(state.firstFault.kind)))}));
        }

        void AddTo(std::wstring& text, std::wstring const& more, wchar_t const* between)
        {
            if (more.empty()) return;
            if (!text.empty()) text += between;
            text += more;
        }

        // What is shown, mostly: when there is no memory for it, what comes after it matters more.
        template <typename F>
        void Try(F const& f) noexcept
        {
            try
            {
                f();
            }
            catch (...)
            {
            }
        }
    }

    // ---- the controller ----------------------------------------------------------------------------------------

    void MainWindow::OnUpscaleOnChanged(IInspectable const&, SelectionChangedEventArgs const&)
    {
        if (m_loading) return;
        int32_t const chosen = UpscaleOnCombo().SelectedIndex();
        UpscaleOn const on = chosen == 1 ? UpscaleOn::RentedGpu : chosen == 2 ? UpscaleOn::Both : UpscaleOn::ThisPc;
        bool const here = on != UpscaleOn::RentedGpu; // alone, or with a rented one
        Ctx().settings.remote.upscaleOn = on;
        Ctx().Save();
        SizeStatusLine();
        // Back on this PC: the model that was not needed (LoadsByItself) loads now, or when the scan of the models is through. The
        // other way round nothing is unloaded, nor stopped on its way to the card: that is what Eject is for.
        if (m_scanPending) m_loadAfterScan = here;
        else if (here && !m_ejected && LoadsByItself()) LoadSelectedModel();
        UpdateModelUi();
        UpdateRunEstimate();
    }

    // The file format of Settings > Output, here too: with a rented GPU it decides how much there is to fetch (LowBitsFor). A run
    // that is going on there keeps the one it was started with, for what it fetches and for its files (RemoteSetup::file).
    void MainWindow::OnFileFormatChanged(IInspectable const&, SelectionChangedEventArgs const&)
    {
        int32_t const i = FileFormatCombo().SelectedIndex();
        if (m_loading || i < 0 || i == static_cast<int32_t>(Ctx().settings.outputFormat)) return;
        Ctx().settings.outputFormat = static_cast<OutputFormat>(i);
        Ctx().Save();
    }

    // At the start: a machine of an earlier one may still cost money. Without a key and without a rental on the disk nothing
    // here talks to vast.ai.
    void MainWindow::SetupRemote()
    {
        if (RemoteBackend() != RemoteMode::Real) // this window looks for no real one: the bar says when one is noted
        {
            LookForRealRental();
            UpdateRemoteUi();
            // Another window may have rented or destroyed it meanwhile. At a change to this window or away from it.
            Activated([weak = get_weak()](auto const&, auto const&) {
                auto self = weak.get();
                if (!self || self->m_closing) return;
                self->LookForRealRental();
                self->UpdateRemoteUi();
            });
        }
        if (RemoteBackend() == RemoteMode::Refused) return;
        if (RemoteKey() != VastKeyState::Found && !RemoteJournalHasRentals()) return;
        EnsureRemote();
        LookForLeftovers();
        []() -> fire_and_forget {
            co_await resume_background();
            try
            {
                CleanRemoteLeftovers();
            }
            catch (...) // at the next start then
            {
            }
        }();
    }

    // Reads only the disk, and in a window that rents for real not even that.
    void MainWindow::LookForRealRental()
    {
        m_remoteRealNoted = RemoteRealRentalNoted();
        m_remoteRealLookedAt = std::chrono::steady_clock::now();
    }

    void MainWindow::EnsureRemote()
    {
        if (m_remote || m_closing) return;
        auto posted = std::make_shared<std::atomic<bool>>(false);
        // Called on the controller's threads, also while it is destroyed: it holds no window and does not wait.
        auto notify = [weak = get_weak(), dispatcher = DispatcherQueue(), posted] {
            if (posted->exchange(true)) return;
            dispatcher.TryEnqueue([weak, posted] {
                posted->store(false);
                if (auto self = weak.get()) self->OnRemoteEvents();
            });
        };
        try
        {
            m_remote = std::make_shared<RemoteRun>(MakeRemoteHost(std::move(notify)));
        }
        catch (std::exception const&) // no memory, or no thread
        {
        }
    }

    void MainWindow::LookForLeftovers()
    {
        if (!m_remote) return;
        uint64_t const number = m_remote->FindLeftovers();
        if (!number) return; // a run is under way
        m_remoteLook = number;
        m_remoteLookedAt = std::chrono::steady_clock::now();
    }

    // Every second in a run and while the window waits to close, every five while a machine is left; else there is no timer.
    void MainWindow::PaceRemoteTimer(RunState const& state)
    {
        bool const often = m_remoteRunning || m_remoteClose.Closing() || m_remoteImport;
        bool const seldom = !state.unsettled.empty() || state.phase == RunPhase::Destroying || LookAgain(m_remoteLeftProblem.kind, m_remoteLeft);
        if (!often && !seldom)
        {
            if (m_remoteTimer) m_remoteTimer.Stop();
            return;
        }
        StartRemoteTimer(often);
    }

    void MainWindow::StartRemoteTimer(bool often)
    {
        if (!m_remoteTimer)
        {
            auto const timer = DispatcherQueue().CreateTimer();
            timer.IsRepeating(true);
            timer.Tick([weak = get_weak()](auto const&, auto const&) {
                if (auto self = weak.get()) self->OnRemoteTick();
            });
            m_remoteTimer = timer;
        }
        Windows::Foundation::TimeSpan const pace = std::chrono::seconds(often ? 1 : 5);
        if (m_remoteTimer.IsRunning() && m_remoteTimer.Interval() == pace) return;
        m_remoteTimer.Stop();
        m_remoteTimer.Interval(pace);
        m_remoteTimer.Start();
    }

    void MainWindow::OnRemoteTick()
    {
        if (m_closing || !m_remote) return;
        OnRemoteImported(); // its thread could not tell, perhaps
        for (auto it = m_remoteItems.begin(); it != m_remoteItems.end();)
        {
            auto const next = std::next(it); // AnswerRemote takes this one out
            if (auto const owed = std::exchange(it->second.owed, std::nullopt)) AnswerRemote(it->first, owed->ticket, owed->saved, owed->onDisk);
            it = next;
        }
        if (std::chrono::steady_clock::now() - m_remoteRealLookedAt >= std::chrono::seconds(10)) LookForRealRental();
        OnRemoteEvents(); // first what has happened: else the window could ask about a machine that is just gone
        if (m_closing || !m_remote) return;
        // The controller tries again only what it was told to destroy. A rental that was never confirmed settles through
        // several searches, over about an hour. Not while it destroys or tries again: a search would interrupt that.
        if (m_remoteRunning || m_remoteAsking || !LookAgain(m_remoteLeftProblem.kind, m_remoteLeft)) return;
        if (std::chrono::steady_clock::now() - m_remoteLookedAt < std::chrono::seconds(60)) return;
        RunState const state = m_remote->State();
        if (!state.running && state.unsettled.empty() && state.phase == RunPhase::Idle) LookForLeftovers();
    }

    void MainWindow::OnRemoteEvents()
    {
        if (m_closing || !m_remote) return;
        RunEvent e;
        while (!m_closing && m_remote && m_remote->Next(e)) OnRemoteEvent(std::move(e));
        SplitPump();
        UpdateRemoteUi();
        RemoteCloseChanged();
    }

    void MainWindow::OnRemoteEvent(RunEvent&& e)
    {
        auto const progress = [&](RemoteItem::Stage stage) {
            auto const it = m_remoteItems.find(e.picture);
            if (it == m_remoteItems.end()) return; // taken out of the run meanwhile
            it->second.stage = stage;
            it->second.done = e.done;
            it->second.total = e.total;
            if (m_split) SplitProgress(e.picture, it->second);
            if (QueueItem* item = m_queue.Find(e.picture))
            {
                item->state = ItemState::Running;
                if (stage == RemoteItem::Stage::Running) item->tileDone = static_cast<int32_t>(e.done);
            }
            RefreshRow(e.picture);
        };
        switch (e.kind)
        {
        case RunEvent::Kind::None:
        case RunEvent::Kind::Changed:
        case RunEvent::Kind::KeyTested: // Settings has a test of its own
        case RunEvent::Kind::Watchdog:  // in the bar as long as it holds (UpdateRentBar)
            break;
        case RunEvent::Kind::Interrupted: // once, at the first look at the notes of rentals
        {
            std::wstring const since = LocalTime(e.interrupted.since);
            std::wstring text(since.empty() ? Str(L"RemoteInterrupted") : StrF(L"RemoteInterruptedSince", {since}));
            bool const counted = !since.empty() && e.interrupted.saved;
            AddTo(text, std::wstring(counted ? StrF(L"RemoteInterruptedSaved", {std::to_wstring(*e.interrupted.saved)}) : Str(L"RemoteInterruptedGoOn")), L" ");
            ShowStartNote(text, false);
            break;
        }
        case RunEvent::Kind::Leftovers:
            if (e.request != m_remoteLook) break; // replaced by a later search
            m_remoteLookedAt = std::chrono::steady_clock::now();
            m_remoteLeftProblem = std::move(e.problem);
            if (m_remoteLeftProblem.kind != RunError::Cancelled) m_remoteLeft = std::move(e.leftovers); // a run came first: it is looked again later
            m_remoteNoted = RemoteJournalHasRentals();
            break;
        case RunEvent::Kind::Destroyed:
        case RunEvent::Kind::Forgotten:
            if (!e.problem) // confirmed gone, or given up by the user; else a Destroyed one is in State().unsettled
            {
                auto const same = [&](VastRental const& r) { return r.Label() == e.machine.label; };
                std::erase_if(m_remoteLeft.running, same);
                std::erase_if(m_remoteLeft.possible, same);
            }
            m_remoteNoted = RemoteJournalHasRentals();
            if (!e.problem || e.kind == RunEvent::Kind::Destroyed) break;
            // Not forgotten. OpenRental: its own key is back, and that one can tell.
            if (e.problem.kind != RunError::OpenRental)
                ShowProblem(std::wstring(Str(e.problem.kind == RunError::Journal ? std::wstring_view(L"RentForgetFailed") : ErrorTextId(e.problem.kind))),
                            InfoBarSeverity::Warning, e.problem);
            else if (Unsettled(m_remote->State(), e.machine.label)) m_remote->DestroyAgain();
            else LookForLeftovers();
            break;
        case RunEvent::Kind::Quote: OnRemoteQuote(std::move(e)); break;
        case RunEvent::Kind::Uploading: progress(RemoteItem::Stage::Uploading); break;
        case RunEvent::Kind::Queued: progress(RemoteItem::Stage::Queued); break;
        case RunEvent::Kind::Running: progress(RemoteItem::Stage::Running); break;
        case RunEvent::Kind::Downloading: progress(RemoteItem::Stage::Downloading); break;
        case RunEvent::Kind::Done:
        {
            auto const it = m_remoteItems.find(e.picture);
            if (it == m_remoteItems.end())
            {
                m_remote->SaveFailed(e.ticket);
                break;
            }
            RemoteItem& r = it->second;
            r.stage = RemoteItem::Stage::Importing;
            if (m_split) SplitProgress(e.picture, r);
            RemoteDone done;
            done.id = e.picture;
            done.ticket = e.ticket;
            try
            {
                done.held = std::make_shared<HeldRaw>();
                HeldRaw& held = *done.held; // taken from the item, not copied: with it the result is safe, whatever fails after it
                held.stash = std::move(r.stash);
                held.key = std::move(r.key);
                held.options = std::move(r.options);
                held.without = r.without;
                held.colorLeftOut = std::move(r.colorLeftOut);
                held.file = r.file;
                held.simple = r.simple;
                held.result = std::move(e.result);
                done.options = held.options;
                done.without = held.without;
                done.colorLeftOut = held.colorLeftOut;
                done.file = held.file;
                m_remoteDone.push_back(done);
            }
            catch (...) // no memory even for this
            {
                EngineError none;
                none.status = SRUP_E_HOST_OUT_OF_MEMORY;
                RemoteNotImported(std::move(done), none);
                break;
            }
            try
            {
                RefreshRow(e.picture);
            }
            catch (...)
            {
            }
            NextRemoteResult();
            break;
        }
        case RunEvent::Kind::Failed:
        {
            auto const it = m_remoteItems.find(e.picture);
            if (it == m_remoteItems.end()) break;
            if (SplitRetakes(e.picture) && !m_remoteStopping && SplitRetries(e.problem.kind))
            {
                m_split->failedThere.insert(e.picture);
                ForgetRemoteItem(e.picture, true);
                SplitAppend(e.picture); // this PC may do better, or says why not
                break;
            }
            if (QueueItem* item = m_queue.Find(e.picture))
            {
                item->state = ItemState::Failed;
                item->error = Str(ErrorTextId(e.problem.kind));
                WithOptions const its(Ctx().settings, it->second.options, it->second.file, RemoteBackend() == RemoteMode::Test);
                AppendReport(e.picture, "failed", item->error);
            }
            ForgetRemoteItem(e.picture, false);
            if (e.problem.kind == RunError::NoMemoryHere) Try([&] { RemoteNotSaved(); }); // computed, paid for and lost here
            RefreshRow(e.picture);
            break;
        }
        case RunEvent::Kind::NotDone:
            if (m_split && e.problem.kind == RunError::Cancelled)
                if (auto const gone = m_split->letGo.find(e.picture); gone != m_split->letGo.end()) // this PC took it. By now the rented GPU may have it again
                {
                    if (--gone->second == 0) m_split->letGo.erase(gone);
                    break;
                }
            if (SplitRetakes(e.picture) && m_remoteItems.count(e.picture))
            {
                ForgetRemoteItem(e.picture, true);
                SplitAppend(e.picture); // the run goes on here
                break;
            }
            if (!m_remoteItems.erase(e.picture)) break;
            if (QueueItem* item = m_queue.Find(e.picture))
            {
                m_remoteGivenBack.insert(e.picture);
                item->state = ItemState::Waiting;
                item->tileDone = 0;
            }
            RefreshRow(e.picture);
            break;
        case RunEvent::Kind::Ended:
            if (!m_remoteRunning) break;
            m_remoteEnded = true;
            m_remoteEndProblem = std::move(e.problem);
            m_remoteEndConfirmed = e.confirmed;
            if (m_remoteDone.empty() && !m_remoteNow) FinishRemoteRun();
            break;
        }
    }

    // ---- before the run ----------------------------------------------------------------------------------------

    std::string MainWindow::ColorSetting(UpscaleOptions const& o) { return std::string(ColorRestoreKey(o.colorRestore)) + "|" + o.colorModel; }

    std::wstring MainWindow::GpuStepsText(GpuSteps steps)
    {
        return std::wstring(Str(steps.tone && steps.color ? L"RemoteStepsBoth" : steps.tone ? L"RemoteStepsTone" : L"RemoteStepsColor"));
    }

    // Small faces only where this PC could make them: else their switch shows off (UpdateSmallFacesUi), and nothing is left out.
    GpuSteps MainWindow::GpuStepsNow()
    {
        UpscaleOptions const o = InEffect();
        GpuSteps steps = GpuStepsOf(o, static_cast<RemoteColor>(SelectedColorKind()));
        steps.faces = steps.faces && RedrawWorks() && (o.resize.mode == ResizeMode::Auto || o.scaleAuto || FacesAt(o.scale)); // (either Auto finds the scale for each photo)
        return steps;
    }

    // 16x is made of a finished 4x result, several passes of one another's, and True size of a second look at the photo, on this PC only. Whether
    // the settings ask for one of them; then it is said. True size that is chosen but off (TrueSizeOff) is no reason: a run here does without it too.
    bool MainWindow::SixteenHere()
    {
        LocalOnly const only = LocalOnlyOf(InEffect());
        if (only == LocalOnly::None) return false;
        ShowMessage(Str(only == LocalOnly::Passes ? L"RemotePassesHere" : only == LocalOnly::TrueSize ? L"RemoteTrueSizeHere" : L"Remote16xHere"), InfoBarSeverity::Informational);
        return true;
    }

    // Whether the published worker cannot make the tiles of the settings (kWorkerTakesArea); then it is said. Asked before any
    // machine is looked for: it would refuse every picture, and cost money for it. The stand-in knows all of them.
    bool MainWindow::TilesHere(RemoteSetup const& setup)
    {
        if (RemoteBackend() != RemoteMode::Real || WorkerTakes(setup.js.tiling)) return false;
        ShowMessage(Str(L"RemoteTilesHere"), InfoBarSeverity::Warning);
        return true;
    }

    std::wstring MainWindow::ModelText() const
    {
        auto const& s = Ctx().settings;
        bool const taef1 = s.fastVae && !m_catalog.tinyVae.path.empty();
        return s.model + L"|" + (taef1 ? L"taef1" : L"vae") + L"|" + std::to_wstring(static_cast<int>(s.vaePrecision)) + (s.int8Fused ? L"|f" : L"|d");
    }

    // Everything the pictures of a click, or of an add, are made with, read at once: the pane stays usable during the run.
    std::shared_ptr<MainWindow::RemoteSetup const> MainWindow::ReadRemoteSetup(std::vector<uint64_t> const& ids)
    {
        static_assert(static_cast<int>(RemoteColor::None) == static_cast<int>(ColorKind::None) &&
                      static_cast<int>(RemoteColor::Model) == static_cast<int>(ColorKind::Model) &&
                      static_cast<int>(RemoteColor::Colorizer) == static_cast<int>(ColorKind::Colorizer) &&
                      static_cast<int>(RemoteColor::Adapter) == static_cast<int>(ColorKind::Adapter) &&
                      static_cast<int>(RemoteColor::Restorer) == static_cast<int>(ColorKind::Restorer) &&
                      static_cast<int>(RemoteColor::Painter) == static_cast<int>(ColorKind::Painter) &&
                      static_cast<int>(RemoteColor::Missing) == static_cast<int>(ColorKind::Missing));
        auto const& s = Ctx().settings;
        auto setup = std::make_shared<RemoteSetup>();
        setup->options = InEffect(); // with Advanced off: only the model, the scale and Creativity
        setup->simple = !s.advanced;
        setup->split = s.remote.upscaleOn == UpscaleOn::Both;
        setup->options.trueSize = false; // chosen but off (SixteenHere): it is to stay so, whatever model is chosen when a result is saved
        setup->options.twice = false; // of Auto, which does not use it (SixteenHere)
        setup->options.passes = 1;    // nor this
        setup->scales = ScalesHere();
        setup->skinLeftOut = WithoutSkin(setup->options, ColorizeDevice());
        setup->steps = GpuStepsNow();
        setup->js = JobSettingsNow(setup->options);
        setup->choices = PictureChoices{s.overlap, setup->js.attention, setup->js.tiling, s.tilePipeline, setup->js.seed, s.outputFormat};
        setup->file = FileChoiceOf(s);
        setup->taef1 = s.fastVae && !m_catalog.tinyVae.path.empty();
        setup->int8Fused = s.int8Fused;
        setup->vaePrecision = s.vaePrecision;
        setup->model = ModelText();
        if (ModelFile const* const model = SelectedModel())
        {
            setup->anyModel = true;
            setup->remoteModel = RemoteModelOf(model->info.variant, model->info.precision, model->info.file_bytes);
        }
        setup->limits = LimitsOf(s.remote);
        setup->saveAutomatically = s.saveAutomatically;
        if (s.saveAutomatically) setup->choices.jpegQuality = s.jpegQuality; // else it waits for Save as, where any format can be chosen
        if (setup->options.colorRestore != ColorRestoreMode::Never) setup->colorModels = m_colorModels;
        setup->colorThreads = s.threadCount;
        for (uint64_t id : ids)
            if (QueueItem const* item = m_queue.Find(id))
            {
                RemoteSetup::Picture& picture = setup->pictures[id] = {item->path, {}, TouchWanted(id)};
                UpscaleOptions o = InEffect(id);
                o.ultra = false; // of the upscale without it, whichever is shown
                if (!setup->options.scaleAuto) picture.keys[0] = JobKeyBase(id, o);
                else // which scale it is, is known when its size is (PlanRemotePicture)
                    for (int32_t const scale : {1, 2, 4})
                    {
                        o.scale = scale;
                        picture.keys[scale] = JobKeyBase(id, o);
                    }
            }
        return setup;
    }

    MainWindow::PlannedItem MainWindow::PlanRemotePicture(RemoteSetup const& setup, uint64_t id, std::wstring const& path)
    {
        PlannedItem made;
        PlannedPicture& p = made.picture;
        p.id = id;
        if (setup.pictures.at(id).touched)
        {
            p.refusal = PictureRefusal::TouchedUp;
            return made;
        }
        p.refusal = PictureRefusal::Unreadable;
        UpscaleOptions options = WithoutGpuSteps(setup.options, setup.steps);
        InputPlan plan;
        if (options.resize.mode == ResizeMode::Auto)
        {
            // The recipe depends on the pixels: made as for the run, and only the plan is kept.
            options.colorRestore = ColorRestoreMode::Never;
            PrepareRequest request;
            request.withJob = false;
            request.path = path;
            request.js = setup.js;
            request.options = options;
            Prepared const prepared = PreparePicture(std::move(request));
            if (!prepared.automatic) return made;
            if (prepared.automatic->skipped)
            {
                p.refusal = PictureRefusal::TooSmall;
                made.automatic = prepared.automatic;
                return made;
            }
            if (!prepared.input) return made;
            plan = prepared.automatic->plan;
        }
        else
        {
            PixelSize size = ReadImageSize(path);
            if (std::ifstream file(std::filesystem::path(path), std::ios::binary); file && HasExifChunk(file))
            {
                EngineError error; // as the engine will see it when the picture is sent
                EngineImage const image = LoadEngineImage(Ctx().engine, path, error);
                if (!image) return made;
                size = {static_cast<uint32_t>(Ctx().engine.srup_image_width(image.get())), static_cast<uint32_t>(Ctx().engine.srup_image_height(image.get()))};
            }
            if (size.w == 0 || size.h == 0) return made;
            options = setup.OptionsAt(setup.ScaleOf(size));
            made.size = size;
            plan = PlanInput(size, WithoutGpuSteps(options, setup.steps));
        }
        p.width = static_cast<int>(plan.input.w);
        p.height = static_cast<int>(plan.input.h);
        p.scale = plan.scale;
        p.refusal = CheckSize(p.width, p.height, p.scale);
        if (p.refusal != PictureRefusal::None) return made;
        srup_grid grid{};
        grid.size = sizeof(grid);
        EngineApi const& api = Ctx().engine;
        if (!WireTiling(setup.js.tiling) || !api.srup_grid_compute_ex ||
            api.srup_grid_compute_ex(p.width, p.height, p.scale, setup.js.overlap, setup.js.tiling, &grid) != SRUP_OK)
        {
            p.refusal = PictureRefusal::Unreadable;
            return made;
        }
        p.refusal = CheckTiles(static_cast<int64_t>(grid.tile_pixels));
        if (p.refusal != PictureRefusal::None) return made;
        p.tiles = grid.tile_count;
        if (grid.tile_count > 0 && grid.tile_pixels > 0) p.tileArea = double(grid.tile_pixels) / grid.tile_count / (1024.0 * 1024.0); // on average
        return made;
    }

    void MainWindow::PlanRemotePictures(std::shared_ptr<RemoteSetup const> setup, std::vector<uint64_t> const& ids, std::shared_ptr<std::atomic<bool>> stop,
                                        std::function<void(size_t)> progress, std::function<void(std::vector<PlannedItem> const&)> planned)
    {
        [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher, std::shared_ptr<RemoteSetup const> setup, std::vector<uint64_t> ids,
           std::shared_ptr<std::atomic<bool>> stop, std::function<void(size_t)> progress,
           std::function<void(std::vector<PlannedItem> const&)> planned) -> fire_and_forget {
            co_await resume_background();
            std::vector<PlannedItem> plans;
            auto told = std::chrono::steady_clock::now();
            for (uint64_t id : ids)
            {
                if (stop->load()) co_return;
                auto const picture = setup->pictures.find(id);
                if (picture == setup->pictures.end()) continue;
                PlannedItem made;
                try
                {
                    made = PlanRemotePicture(*setup, id, picture->second.path);
                }
                catch (...) // no memory for it: it fails, as in a run here
                {
                    made = {};
                    made.picture.id = id;
                    made.picture.refusal = PictureRefusal::Unreadable;
                }
                plans.push_back(std::move(made));
                auto const now = std::chrono::steady_clock::now();
                if (!progress || now - told < std::chrono::milliseconds(100)) continue;
                told = now;
                dispatcher.TryEnqueue([weak, stop, progress, n = plans.size()] {
                    if (auto self = weak.get(); self && !self->m_closing && self->m_remote && !stop->load()) progress(n);
                });
            }
            dispatcher.TryEnqueue([weak, stop, planned, plans = std::move(plans)] {
                if (auto self = weak.get(); self && !self->m_closing && self->m_remote && !stop->load())
                {
                    for (PlannedItem const& p : plans) // by it each has its scale in what is asked of the settings from now on (Resolved)
                        if (p.size.w && self->m_queue.Find(p.picture.id)) self->m_sizeById.insert_or_assign(p.picture.id, p.size); // (over one read without the rotation in a WebP)
                    planned(plans);
                }
            });
        }(get_weak(), DispatcherQueue(), std::move(setup), ids, std::move(stop), std::move(progress), std::move(planned));
    }

    ContentDialog MainWindow::MakeRemoteDialog(hstring const& title, hstring const& text)
    {
        ContentDialog dialog;
        dialog.XamlRoot(Content().XamlRoot());
        dialog.RequestedTheme(RootGrid().RequestedTheme());
        if (auto style = Application::Current().Resources().TryLookup(box_value(L"DefaultContentDialogStyle")))
            dialog.Style(style.as<Microsoft::UI::Xaml::Style>());
        dialog.Title(box_value(title));
        dialog.Content(box_value(text));
        dialog.CloseButtonText(Str(L"RemoteCancel"));
        dialog.DefaultButton(ContentDialogButton::Close);
        return dialog;
    }

    // From the click to the run. Until the user has said yes in the last dialog nothing has happened that costs anything.
    fire_and_forget MainWindow::StartRemoteRun(std::vector<uint64_t> ids, std::wstring notice, PaidKeys replace)
    {
        auto strong = get_strong();
        try
        {
            struct Asking
            {
                MainWindow& window;
                explicit Asking(MainWindow& w) : window(w) { w.m_remoteAsking = true; }
                ~Asking()
                {
                    window.m_remoteAsking = false;
                    if (!window.m_closing) Try([&] { window.UpdateUpscaleUi(); });
                }
            } const asking(*this);
            UpdateUpscaleUi();
            if (!notice.empty()) // the plan of the tree copy has marked files that are done
            {
                RefreshQueueRows();
                UpdateQueueSummary();
            }
            if (RemoteBackend() == RemoteMode::Refused)
            {
                ShowMessage(Str(L"RemoteBackendUnknown"), InfoBarSeverity::Error);
                co_return;
            }
            if (SixteenHere()) co_return;
            std::shared_ptr<RemoteSetup const> const setup = ReadRemoteSetup(ids);
            if (TilesHere(*setup)) co_return;
            // The pictures of a shared run are to look the same wherever they were made: nothing is left out, and no other model is offered.
            if (GpuSteps const steps = setup->steps.Asked(); steps && setup->split)
            {
                ShowMessage(StrF(L"SplitStepsHere", {GpuStepsText(steps)}), InfoBarSeverity::Informational);
                co_return;
            }
            if (setup->split && !setup->remoteModel)
            {
                ShowMessage(Str(L"SplitModelHere"), InfoBarSeverity::Informational);
                co_return;
            }
            VastKeyState const key = RemoteKey();
            if (key == VastKeyState::Failed)
            {
                ShowMessageActions(Str(L"RemoteKeyUnreadable"), InfoBarSeverity::Error, {{Str(L"RemoteNoKeyOpen"), [this] { OpenRemoteSettings(); }}});
                co_return;
            }
            if (key == VastKeyState::None)
            {
                ContentDialogResult answer = ContentDialogResult::None;
                try
                {
                    ContentDialog const dialog = MakeRemoteDialog(Str(L"RemoteNoKeyTitle"), Str(L"RemoteNoKeyText"));
                    dialog.PrimaryButtonText(Str(L"RemoteNoKeyOpen"));
                    answer = co_await dialog.ShowAsync();
                }
                catch (hresult_error const&)
                {
                    co_return; // another dialog is open
                }
                if (!m_closing && answer == ContentDialogResult::Primary) OpenRemoteSettings();
                co_return;
            }
            EnsureRemote();
            if (!m_remote)
            {
                ShowMessage(Str(ErrorTextId(RunError::Internal)), InfoBarSeverity::Error);
                co_return;
            }
            if (!m_remote->State().unsettled.empty() || RemoteJournalHasRentals())
            {
                ShowMessage(Str(m_remoteLeftProblem.kind == RunError::JournalInUse ? ErrorTextId(RunError::JournalInUse) : std::wstring_view(L"RemoteUnsettledFirst")),
                            InfoBarSeverity::Warning);
                LookForLeftovers();
                co_return;
            }
            if (GpuSteps const steps = setup->steps.Asked())
            {
                ContentDialogResult answer = ContentDialogResult::None;
                try
                {
                    ContentDialog const dialog = MakeRemoteDialog(Str(L"RemoteStepsTitle"), StrF(L"RemoteStepsText", {GpuStepsText(steps)}));
                    dialog.PrimaryButtonText(Str(L"RemoteStepsGo"));
                    answer = co_await dialog.ShowAsync();
                }
                catch (hresult_error const&)
                {
                    co_return;
                }
                if (m_closing || !m_remote || answer != ContentDialogResult::Primary) co_return;
            }
            std::shared_ptr<RemoteDialog> const asked = OpenRemoteDialog(setup, ids);
            ContentDialogResult answer = ContentDialogResult::None;
            try
            {
                answer = co_await asked->dialog.ShowAsync();
            }
            catch (hresult_error const&)
            {
            }
            asked->stop->store(true);
            m_remoteDialog = nullptr;
            if (m_closing || !m_remote || m_remoteClose.Closing()) co_return;
            if (answer == ContentDialogResult::Secondary)
            {
                OpenRemoteSettings();
                co_return;
            }
            if (answer == ContentDialogResult::Primary && asked->Offer() && asked->model) BeginRemoteRun(*asked, *setup, notice, replace);
            else if (asked->NoneLeft() && !setup->split) RefusePictures(asked->plans, *setup);
        }
        catch (...) // nothing is rented: once a run has begun, BeginRemoteRun does not throw
        {
            if (auto const open = std::exchange(m_remoteDialog, nullptr)) open->stop->store(true); // it was not shown
            if (!m_closing) Try([&] { ShowMessage(Str(ErrorTextId(RunError::Internal)), InfoBarSeverity::Error); });
        }
    }

    // The confirmation, open from the first moment: it reads the pictures, then looks for a GPU.
    std::shared_ptr<MainWindow::RemoteDialog> MainWindow::OpenRemoteDialog(std::shared_ptr<RemoteSetup const> setup, std::vector<uint64_t> const& ids)
    {
        auto d = std::make_shared<RemoteDialog>();
        d->setup = setup;
        d->count = setup->pictures.size();
        d->model = setup->remoteModel;
        if (!d->model)
        {
            d->model = RemoteModel::Int8;
            d->chooseModel = true;
        }

        StackPanel panel;
        panel.Spacing(8);
        auto const add = [&panel](UIElement const& element) { panel.Children().Append(element); };
        bool const test = RemoteBackend() == RemoteMode::Test;
        add(Text(Str(test ? L"RemoteTestMark" : L"RemoteAskReal"), false));
        d->status = Text({}, false);
        add(d->status);
        d->again = HyperlinkButton();
        d->again.Content(box_value(Str(L"RemoteAskAgain")));
        d->again.Padding(ThicknessHelper::FromLengths(0, 2, 0, 2));
        d->again.Click([this](auto const&, auto const&) { SearchForDialog(); });
        add(d->again);
        d->billing = PageLink(Str(L"RemoteBillingOpen"), kBillingPage);
        add(d->billing);
        d->machineList = ComboBox();
        d->machineList.Header(box_value(Str(L"RemoteAskMachine")));
        d->machineList.HorizontalAlignment(HorizontalAlignment::Stretch);
        d->machineList.SelectionChanged([this](auto const&, auto const&) {
            auto const open = m_remoteDialog;
            if (!open || open->filling || open->machineList.SelectedIndex() < 0) return;
            open->chosen = static_cast<size_t>(open->machineList.SelectedIndex());
            UpdateRemoteDialog();
        });
        add(d->machineList);
        d->estimate = Text({}, false);
        add(d->estimate);
        d->share = Text({}, true);
        add(d->share);
        d->modelNote = Text(setup->remoteModel ? hstring() : Str(setup->anyModel ? L"RemoteAskModelOther" : L"RemoteAskModelNone"), true);
        add(d->modelNote);
        d->modelList = ComboBox();
        d->modelList.Header(box_value(Str(L"RemoteAskModel")));
        d->modelList.HorizontalAlignment(HorizontalAlignment::Stretch);
        for (wchar_t const* name : {L"DownloadNameInt8", L"DownloadNameFlash", L"DownloadNameBf16"}) // as RemoteModel
            d->modelList.Items().Append(box_value(Str(name)));
        d->modelList.SelectedIndex(static_cast<int32_t>(*d->model));
        d->modelList.SelectionChanged([this](auto const&, auto const&) {
            auto const open = m_remoteDialog;
            if (!open || open->filling || open->modelList.SelectedIndex() < 0) return;
            open->model = static_cast<RemoteModel>(open->modelList.SelectedIndex());
            SearchForDialog();
        });
        add(d->modelList);
        d->limit = Text({}, true);
        add(d->limit);
        d->other = Text({}, true);
        add(d->other);
        d->leftOut = Text({}, true);
        add(d->leftOut);
        d->touched = Text({}, true);
        add(d->touched);
        if (!setup->saveAutomatically) add(Text(Str(L"RemoteAskNotSaved"), true));
        add(Text(Str(L"RemoteAskEnd"), true));
        add(Text(Str(L"RemoteAskPrivacy"), true));
        d->ignoredNote = Text({}, true);
        add(d->ignoredNote);
        ScrollViewer scroll; // a low window
        scroll.VerticalScrollBarVisibility(ScrollBarVisibility::Auto);
        scroll.Content(panel);

        d->dialog = MakeRemoteDialog(Str(test ? L"RemoteAskTestTitle" : L"RemoteAskTitle"), {});
        d->dialog.Content(scroll);
        d->dialog.PrimaryButtonText(Str(test ? L"RemoteAskTestGo" : L"RemoteAskGo"));
        d->dialog.IsPrimaryButtonEnabled(false);
        m_remoteDialog = d;
        UpdateRemoteDialog();
        PlanRemotePictures(
            setup, ids, d->stop,
            [this](size_t read) {
                if (!m_remoteDialog) return;
                m_remoteDialog->read = read;
                UpdateRemoteDialog();
            },
            [this](std::vector<PlannedItem> const& plans) {
                if (!m_remoteDialog) return;
                m_remoteDialog->plans = plans;
                m_remoteDialog->planned = true;
                if (m_remoteDialog->NoneLeft()) UpdateRemoteDialog();
                else SearchForDialog();
            });
        return d;
    }

    void MainWindow::SearchForDialog()
    {
        auto const d = m_remoteDialog;
        if (!d || !m_remote || !d->planned || !d->model || d->NoneLeft()) return;
        d->offers.clear();
        d->chosen = 0;
        d->problem = {};
        d->overCost = d->overTime = false;
        std::vector<PlannedPicture> pictures;
        for (PlannedItem const& p : d->plans) pictures.push_back(p.picture);
        RemoteLoad const load = LoadFor(*d->model, d->setup->taef1, d->setup->vaePrecision, d->setup->int8Fused);
        d->search = m_remote->Search(NeedsFor(*d->model, load, pictures, LowBitsFor(WithoutGpuSteps(d->setup->options, d->setup->steps), d->setup->choices.format)), d->setup->limits);
        d->refused = d->search == 0;
        UpdateRemoteDialog();
    }

    void MainWindow::OnRemoteQuote(RunEvent&& e)
    {
        auto const d = m_remoteDialog;
        if (!d || !d->search || e.request != d->search) return; // of a dialog that is closed, or of an earlier search
        d->search = 0;
        d->problem = std::move(e.problem);
        d->ignored = e.ignored;
        d->offers = std::move(e.offers);
        bool const over = !d->problem && !d->offers.empty() && std::none_of(d->offers.begin(), d->offers.end(), Selectable);
        d->overTime = over && std::all_of(d->offers.begin(), d->offers.end(), [](VastOffer const& o) { return o.overTimeLimit; });
        d->overCost = over && !d->overTime;
        std::erase_if(d->offers, [](VastOffer const& o) { return !Selectable(o); }); // over a limit: neither shown nor handed on
        if (!d->problem && d->offers.empty()) d->problem.kind = RunError::NoOffer;
        if (d->problem) d->offers.clear();
        if (d->problem.kind == RunError::NoOffer) d->chooseModel = true; // another may fit a cheaper one
        d->chosen = 0;
        d->filling = true;
        d->machineList.Items().Clear();
        for (VastOffer const& o : d->offers) d->machineList.Items().Append(box_value(hstring(OfferText(o))));
        d->machineList.SelectedIndex(d->offers.empty() ? -1 : 0);
        d->filling = false;
        UpdateRemoteDialog();
    }

    void MainWindow::UpdateRemoteDialog()
    {
        auto const d = m_remoteDialog;
        if (!d) return;
        bool const split = d->setup->split;
        size_t const refused = d->Refused(), touched = split ? 0 : d->Waiting(); // in a shared run they are this PC's, as all that cannot be sent
        bool const none = d->NoneLeft(), allTouched = none && touched == refused;
        hstring const touchedText = touched ? StrF(L"RemoteAskTouched", {std::to_wstring(touched)}) : hstring();
        VastOffer const* const offer = d->Offer();
        std::wstring status, detail;
        if (!d->planned) status = StrF(L"RemoteAskReading", {std::to_wstring(d->read), std::to_wstring(d->count)});
        else if (none) status = split ? Str(L"SplitAskNoneLeft") : allTouched ? touchedText : Str(L"RemoteAskNoneLeft");
        else if (d->search) status = Str(L"RemoteAskSearching");
        else if (d->refused) status = Str(L"RemoteStillDestroying");
        else if (d->problem)
        {
            // Over a limit of the run, waiting does not help: fewer pictures do.
            status = d->overTime   ? StrF(L"RemoteAskOverTime", {Duration(kRunMinutes * 60)})
                     : d->overCost ? StrF(L"RemoteAskOverCost", {Money(d->setup->limits.maxPerRun)})
                                   : Str(ErrorTextId(d->problem.kind));
            if (!d->problem.text.empty()) detail = status + L"\n" + Wide(d->problem.text);
        }
        d->status.Text(status);
        ToolTipService::SetToolTip(d->status, detail.empty() ? IInspectable{nullptr} : box_value(detail));
        Show(d->status, !status.empty());
        Show(d->again, d->planned && !none && !d->search && !offer);
        Show(d->machineList, offer != nullptr);
        Show(d->modelNote, !d->setup->remoteModel);
        Show(d->modelList, d->chooseModel && !none && !split);
        d->leftOut.Text(StrF(split ? L"SplitAskHere" : L"RemoteAskLeftOut", {std::to_wstring(refused - touched)}));
        Show(d->leftOut, d->planned && refused > touched && !none);
        d->touched.Text(touchedText);
        Show(d->touched, d->planned && touched > 0 && !allTouched);
        bool stand = false;
        if (offer)
        {
            Agreed const agreed = AgreedFor(*offer, d->setup->limits);
            stand = ChosenFirst(d->offers, d->chosen, agreed).size() > 1;
            size_t const count = d->plans.size() - refused;
            std::wstring const time = Duration(offer->estimate.seconds), cost = Money(offer->estimate.cost);
            d->estimate.Text(count == 1 ? StrF(L"RemoteAskEstimateOne", {time, cost}) : StrF(L"RemoteAskEstimate", {std::to_wstring(count), time, cost}));
            if (split)
            {
                double alone = 0; // the time of this PC for all of them
                for (PlannedItem const& p : d->plans)
                {
                    double const one = p.picture.tiles > 0 ? SecondsPerTile(p.picture.scale) * static_cast<double>(p.picture.tiles) * p.picture.tileArea : 0;
                    alone = one > 0 && alone >= 0 ? alone + one : -1;
                }
                d->share.Text(alone > 0 ? StrF(L"SplitAskShareTime", {Duration(alone)}) : Str(L"SplitAskShare"));
            }
            d->limit.Text(StrF(L"RemoteAskLimit", {Money(agreed.total), Duration(kRunMinutes * 60)}));
            d->other.Text(StrF(L"RemoteAskOther", {Money(agreed.perHour), Money(agreed.estimate)}));
        }
        Show(d->estimate, offer != nullptr);
        Show(d->share, split && offer);
        Show(d->limit, offer != nullptr);
        Show(d->other, stand);
        d->ignoredNote.Text(StrF(L"RemoteAskIgnored", {std::to_wstring(d->ignored)}));
        Show(d->ignoredNote, offer && !d->setup->limits.ignoredFile.empty());
        d->dialog.IsPrimaryButtonEnabled(offer != nullptr);
        // The way to what the text names, as in the window's own message (ShowProblem).
        RunError const kind = d->problem.kind;
        bool const settled = d->planned && !none && !d->search && !d->refused;
        bool const settings = settled && (OnlyAnotherKeyHelps(kind) || kind == RunError::BadRequest || kind == RunError::IgnoredList ||
                                          (kind == RunError::NoOffer && !d->overTime));
        d->dialog.SecondaryButtonText(settings ? Str(L"RemoteNoKeyOpen") : hstring());
        Show(d->billing, settled && CreditMayHelp(kind));
        // The focus is on Cancel while the search goes on: its end is spoken.
        if (hstring const now = !d->planned ? hstring() : offer ? d->estimate.Text() : d->status.Text(); now != d->announced)
        {
            d->announced = now;
            Announce(offer ? d->estimate : d->status, now);
        }
    }

    // ---- the run -----------------------------------------------------------------------------------------------

    // After the yes: the request, with what was shown and nothing else. `replace`: the paid results that may go.
    void MainWindow::BeginRemoteRun(RemoteDialog const& asked, RemoteSetup const& setup, std::wstring const& notice, PaidKeys const& replace)
    {
        RemoteLoad const load = LoadFor(*asked.model, setup.taef1, setup.vaePrecision, setup.int8Fused);
        Agreed const agreed = AgreedFor(asked.offers[asked.chosen], setup.limits);
        RunRequest request;
        request.offers = ChosenFirst(asked.offers, asked.chosen, agreed);
        request.confirmedPerHour = agreed.perHour;
        request.confirmedTotal = agreed.total;
        request.limits = setup.limits;
        request.image = kWorkerImage;
        request.load = load;
        request.modelBytes = ModelBytes(load);
        request.maxMinutes = kRunMinutes;
        std::map<uint64_t, RemoteItem> items;
        size_t keep = 0;
        for (PlannedItem const& p : asked.plans)
        {
            uint64_t const id = p.picture.id;
            QueueItem const* const item = m_queue.Find(id);
            // Refused, or removed meanwhile, or touched up.
            if (p.picture.refusal != PictureRefusal::None || !item || item->path != setup.pictures.at(id).path || TouchWanted(id)) continue;
            if (std::wstring const* const paid = PaidKey(id); paid && !AgreedToLose(replace, id, *paid)) // come since the question
            {
                ++keep;
                continue;
            }
            request.pictures.push_back(MakeRunPicture(p.picture, setup, items[id]));
        }
        std::wstring const kept = keep ? std::wstring(StrF(L"RemotePaidStays", {std::to_wstring(keep)})) : std::wstring();
        if (request.pictures.empty())
        {
            if (!kept.empty()) ShowMessage(hstring(kept), InfoBarSeverity::Informational);
            return;
        }
        // What the run needs here is made before it begins: from then on it costs money, and nothing may be thrown.
        std::wstring said = notice;
        AddTo(said, kept, L" ");
        if (setup.skinLeftOut) AddTo(said, std::wstring(Str(L"RemoteSkinHere")), L" ");
        if (setup.steps.faces) AddTo(said, std::wstring(Str(setup.split ? L"SplitFacesHere" : L"RemoteFacesHere")), L" ");
        std::wstring model = setup.model;
        std::vector<uint64_t> here;
        std::unique_ptr<Split> split = setup.split ? MakeSplit(setup, asked.plans, asked.offers[asked.chosen].estimate, replace, here) : nullptr;
        StartRemoteTimer(true); // it sees to the run's events too. Without a run it stops at its next tick
        RunStart started = RunStart::Closing;
        try
        {
            started = m_remote->Start(std::move(request));
        }
        catch (...) // it has not begun; to be sure of that
        {
            m_remote->Stop(true);
            throw;
        }
        switch (started)
        {
        case RunStart::Ok: break;
        case RunStart::Busy: ShowMessage(Str(L"RemoteStillDestroying"), InfoBarSeverity::Warning); return;
        case RunStart::Unsettled: ShowMessage(Str(L"RemoteUnsettledFirst"), InfoBarSeverity::Warning); return;
        case RunStart::BadRequest: ShowMessage(Str(ErrorTextId(RunError::BadRequest)), InfoBarSeverity::Error); return;
        case RunStart::Closing: return;
        }

        // As StartRun begins a run here.
        Try([&] { StopPreview(); });
        Try([&] { StopColoring(); });
        Try([&] { DropStaleJobs(); });
        Try([&] {
            if (items.size() > 1 || !items.count(m_current)) DropVersions();
        });
        Try([&] {
            MessageBar().IsOpen(false);
            if (!said.empty()) ShowMessage(hstring(said), InfoBarSeverity::Informational);
        });
        // The run as events, Stop and closing know it: nothing here throws.
        m_remoteSkinTold = setup.skinLeftOut;
        m_remoteFacesTold = setup.steps.faces;
        m_runNote.clear();
        m_reportsFailed.clear();
        m_scanNote.clear();
        m_reportSkipped.clear();
        if (m_writesPending.empty()) m_reserved.clear();
        SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);
        m_remoteAwake = true;
        m_remoteRunning = true;
        m_remoteEnded = m_remoteEndConfirmed = m_remoteNotWritten = m_remoteStopping = false;
        m_remoteEndProblem = {};
        m_remoteBad = 0;
        m_remoteItems.swap(items);
        m_remoteAll = m_remoteItems.size();
        m_remoteGood = m_remoteSkipped = 0;
        m_remoteGivenBack.clear();
        m_remoteFirstTold = m_remoteHeldTold = false;
        m_remoteTiles = m_remoteTilesDone = 0;
        m_remoteWithout = setup.steps;
        m_remoteModel.swap(model);
        m_remotePlanStop = nullptr;
        m_remoteBatches.clear();
        m_remotePlanning = false;
        for (auto const& [id, r] : m_remoteItems)
        {
            m_remoteTiles += r.plan.tiles;
            Try([&] { m_ultraDone.erase(id); }); // as in StartRun
            if (auto const w = m_work.find(id); w != m_work.end()) w->second.begunSimple.reset(); // of a run here: the options go with the picture
            DropPaid(id); // an earlier result of a rented GPU: saved, or for other settings. It is made anew
            if (QueueItem* item = m_queue.Find(id))
            {
                item->state = ItemState::Waiting;
                item->error.clear();
                item->doneEarlier = false;
                item->tileCount = static_cast<int32_t>(r.plan.tiles);
                item->tileDone = 0;
            }
        }
        m_split = std::move(split);
        if (m_split)
        {
            try
            {
                BeginSplit(std::move(here));
            }
            catch (...) // then the rented GPU does it all
            {
                Try([&] { FinishRun(false, true); });
            }
        }
        else Try([&] { RefusePictures(asked.plans, setup); });
        Try([&] { RefreshQueueRows(); });
        Try([&] { UpdateQueueSummary(); });
        Try([&] { UpdateModelUi(); });
        Try([&] { UpdateUpscaleUi(); });
        Try([&] { UpdateRemoteUi(); });
    }

    // Reads no settings but those of `setup`.
    RunPicture MainWindow::MakeRunPicture(PlannedPicture const& plan, RemoteSetup const& setup, RemoteItem& item)
    {
        RemoteSetup::Picture const& picture = setup.pictures.at(plan.id);
        item.key = picture.Key(plan.scale);
        item.options = WithoutGpuSteps(setup.OptionsAt(plan.scale), setup.steps);
        item.without = setup.steps;
        item.colorLeftOut = setup.steps.color ? ColorSetting(setup.options) : std::string();
        item.file = setup.file;
        item.simple = setup.simple;
        item.plan = plan;
        item.stash = std::make_shared<RemoteStash>();

        PrepareRequest request;
        request.withJob = false; // it is made for the import: a job holds a copy of the picture as floats
        request.path = picture.path;
        request.js = setup.js;
        request.js.scale = item.options.scale; // (training buckets have another, which PreparePicture finds)
        request.js.upscale_adapter[0] = '\0'; // no colours before the upscale there: `paintId` and the rest stay empty too
        // Each tile of a rented GPU keeps its own tones: the published worker does not know the newer ways. The job that takes the result is to
        // say so of it, in the record.
        request.js.gentle = 0;
        request.js.own_tones = 1;
        request.options = item.options;
        if (item.options.colorRestore != ColorRestoreMode::Never) request.colorModels = setup.colorModels;
        request.colorThreads = setup.colorThreads;

        RunPicture made;
        made.id = plan.id;
        made.tiles = plan.tiles;
        made.picture = PictureFor(plan, setup.choices, item.options);
        // On a thread of the session, and again if the machine lost the picture. It holds no window.
        made.picture.pixels = [request, plan, stash = item.stash]() -> RemotePixels {
            Prepared p = PreparePicture(request);
            EngineApi const& api = Ctx().engine;
            if (!p.input || api.srup_image_width(p.input.get()) != plan.width || api.srup_image_height(p.input.get()) != plan.height || p.js.scale != plan.scale ||
                p.js.upscale_adapter[0])
                return {}; // not the picture that was planned: the file was changed meanwhile, or cannot be read any more; or its tiles
                           // would need an adapter that the machine does not have, and the engine takes no result for such a job
            RemotePixels pixels(p.input, api.srup_image_rgb8(p.input.get())); // shares the image, copies nothing
            std::lock_guard lock(stash->mutex);
            stash->made = std::move(p);
            return pixels;
        };
        return made;
    }

    // The pictures that cannot be sent, as a run here treats those it cannot upscale.
    void MainWindow::RefusePictures(std::vector<PlannedItem> const& plans, RemoteSetup const& setup)
    {
        std::vector<uint64_t> refused;
        {
            WithOptions const its(Ctx().settings, WithoutGpuSteps(setup.options, setup.steps), setup.file, RemoteBackend() == RemoteMode::Test);
            for (PlannedItem const& p : plans)
            {
                uint64_t const id = p.picture.id;
                QueueItem* const item = m_queue.Find(id);
                if (p.picture.refusal == PictureRefusal::None || Waits(p.picture.refusal) || !item || item->path != setup.pictures.at(id).path) continue;
                bool const tooSmall = p.picture.refusal == PictureRefusal::TooSmall && p.automatic;
                bool const held = HeldPaid(id); // it keeps a paid result, made with other settings, that is not saved
                if (!held) DropPaid(id);        // saved: else, with the state Failed, it would count as one that is not
                item->error = tooSmall ? std::wstring(StrF(L"SkippedTooSmall", {std::to_wstring(p.automatic->plan.placement.tier)})) : RefusalText(p.picture.refusal);
                if (held && !UnsavedRented(id)) // the way to it stays said
                    AddTo(item->error, std::wstring(Str(L"RemoteHeldOther")), item->error.ends_with(L'.') ? L" " : L". ");
                item->state = ItemState::Failed;
                if (tooSmall && !held)
                {
                    Prepared made;
                    made.js = setup.js;
                    made.automatic = p.automatic;
                    TakePrepared(m_work[id], id, setup.pictures.at(id).Key(0), setup.options, made); // (of training buckets)
                    item->state = ItemState::Skipped;
                }
                if (tooSmall) ++m_remoteSkipped;
                item->tileCount = item->tileDone = 0;
                AppendReport(id, tooSmall ? "skipped" : "failed", item->error);
                refused.push_back(id);
            }
        }
        for (uint64_t id : refused) RefreshRow(id); // with the user's settings again
    }

    // ---- pictures added during the run -------------------------------------------------------------------------

    void MainWindow::JoinRemote(std::vector<uint64_t> const& added)
    {
        std::vector<uint64_t> ids;
        for (uint64_t id : added)
            if (QueueItem const* item = m_queue.Find(id); item && item->kind == ItemKind::Picture && !item->viewOnly && item->state == ItemState::Waiting)
                ids.push_back(id);
        if (ids.empty()) return;
        if (m_remoteStopping || m_remoteEnded || !m_remote || !m_remote->State().taking)
        {
            ShowMessage(Str(L"RemoteLate"), InfoBarSeverity::Informational);
            return;
        }
        if (Ctx().settings.outputLocation == OutputLocation::TreeCopy && Ctx().settings.saveAutomatically)
        {
            std::wstring notice;
            std::set<uint64_t> done;
            if (!PlanTreeCopyRun(ids, notice, done)) return;
            RefreshQueueRows();
            UpdateQueueSummary();
            if (!notice.empty()) ShowMessage(hstring(notice), InfoBarSeverity::Informational);
            if (ids.empty()) return;
        }
        if (SixteenHere()) return; // they wait for the next run
        std::shared_ptr<RemoteSetup const> setup = ReadRemoteSetup(ids);
        // A step the user has not agreed to leave out, or another model than the machine has: they wait for the next run.
        if (GpuSteps const late = setup->steps.Asked().Without(m_remoteWithout))
        {
            ShowMessage(StrF(L"RemoteStepsLate", {GpuStepsText(late)}), InfoBarSeverity::Informational);
            return;
        }
        if (setup->model != m_remoteModel)
        {
            ShowMessage(Str(L"RemoteModelLate"), InfoBarSeverity::Informational);
            return;
        }
        if (TilesHere(*setup)) return;
        if (setup->skinLeftOut && !m_remoteSkinTold)
        {
            m_remoteSkinTold = true;
            ShowMessage(Str(L"RemoteSkinHere"), InfoBarSeverity::Informational);
        }
        if (setup->steps.faces && !m_remoteFacesTold)
        {
            m_remoteFacesTold = true;
            ShowMessage(Str(setup->split ? L"SplitFacesHere" : L"RemoteFacesHere"), InfoBarSeverity::Informational);
        }
        m_remoteBatches.push_back({std::move(setup), std::move(ids)});
        PlanNextBatch();
    }

    // One batch after the other, each with the settings of the moment it was added.
    void MainWindow::PlanNextBatch()
    {
        if (m_remotePlanning || m_remoteBatches.empty()) return;
        RemoteBatch const& batch = m_remoteBatches.front(); // it stays there while it is planned (FinishRemoteRun)
        m_remotePlanning = true;
        m_remotePlanStop = std::make_shared<std::atomic<bool>>(false);
        PlanRemotePictures(batch.setup, batch.ids, m_remotePlanStop, nullptr, [this, setup = batch.setup](std::vector<PlannedItem> const& plans) {
            m_remotePlanning = false;
            m_remoteBatches.pop_front(); // who empties the list sets the stop flag, and this is not called
            OnBatchPlanned(*setup, plans);
            PlanNextBatch();
        });
    }

    void MainWindow::OnBatchPlanned(RemoteSetup const& setup, std::vector<PlannedItem> const& plans)
    {
        bool late = false;
        size_t touched = 0;
        std::vector<PlannedItem> refused;
        for (PlannedItem const& p : plans)
        {
            uint64_t const id = p.picture.id;
            QueueItem* const item = m_queue.Find(id);
            if (!item || item->state != ItemState::Waiting || item->path != setup.pictures.at(id).path || m_remoteItems.count(id)) continue; // removed meanwhile
            if (HeldPaid(id)) continue; // nobody was asked
            if (SplitHere())
            {
                if (m_split->here.count(id)) continue;
                m_split->pictures[id] = {setup.shared_from_this(), p.picture, ++m_split->lastOrder};
                if (p.picture.refusal != PictureRefusal::None || TouchWanted(id))
                {
                    SplitAppend(id);
                    continue;
                }
            }
            if (Waits(p.picture.refusal) || TouchWanted(id))
            {
                ++touched;
                continue;
            }
            if (p.picture.refusal != PictureRefusal::None)
            {
                refused.push_back(p);
                continue;
            }
            if (!AddToRemote(p.picture, setup) && !SplitAppend(id)) late = true; // it stays Waiting
        }
        RefusePictures(refused, setup);
        SplitPump();
        if (late) ShowMessage(Str(L"RemoteLate"), InfoBarSeverity::Informational);
        else if (touched) ShowMessage(StrF(L"RemoteAskTouched", {std::to_wstring(touched)}), InfoBarSeverity::Informational);
        UpdateRemoteUi();
    }

    bool MainWindow::AddToRemote(PlannedPicture const& plan, RemoteSetup const& setup)
    {
        uint64_t const id = plan.id;
        bool taken = false;
        try
        {
            RemoteItem& r = m_remoteItems[id]; // there before the run has the picture: without it the result would be lost
            taken = m_remoteRunning && m_remote->Add(MakeRunPicture(plan, setup, r)) == RunAdd::Taken;
        }
        catch (...)
        {
            m_remoteItems.erase(id);
            throw;
        }
        if (!taken)
        {
            m_remoteItems.erase(id);
            return false;
        }
        ++m_remoteAll;
        m_remoteTiles += plan.tiles;
        if (auto const w = m_work.find(id); w != m_work.end()) w->second.begunSimple.reset();
        if (QueueItem* const item = m_queue.Find(id))
        {
            item->error.clear();
            item->tileCount = static_cast<int32_t>(plan.tiles);
            item->tileDone = 0;
        }
        RefreshRow(id);
        return true;
    }

    // ---- results -----------------------------------------------------------------------------------------------

    void MainWindow::ForgetRemoteItem(uint64_t id, bool cancelled)
    {
        auto const it = m_remoteItems.find(id);
        if (it == m_remoteItems.end()) return;
        if (cancelled)
        {
            m_remoteTiles -= it->second.plan.tiles;
            --m_remoteAll;
        }
        else m_remoteTilesDone += it->second.plan.tiles;
        m_remoteItems.erase(it);
    }

    bool MainWindow::UnsavedRented(uint64_t id) const
    {
        auto const unsaved = [this](uint64_t one, ItemWork const& w) {
            if (!w.rented || !w.job) return false;
            QueueItem const* const item = const_cast<Queue&>(m_queue).Find(one);
            return item && (item->state == ItemState::Finished || item->state == ItemState::Failed);
        };
        if (id == 0) return std::any_of(m_work.begin(), m_work.end(), [&](auto const& w) { return unsaved(w.first, w.second); });
        auto const it = m_work.find(id);
        return it != m_work.end() && unsaved(id, it->second);
    }

    bool MainWindow::HoldsRented(uint64_t id) const { return (id != 0 && id == m_remoteWriting) || (id != 0 && UnsavedRented(id)); }

    bool MainWindow::TouchHeld(uint64_t id) const { return id != 0 && (m_remoteItems.count(id) || RemoteQueued(id) || HoldsRented(id) || HeldPaid(id)); }

    // One that is being written has the state Saving, and is only in memory as long as that has not worked.
    bool MainWindow::AnyRentedKept() const { return m_remoteNow.has_value() || !m_remoteDone.empty() || HeldPaid(); }

    bool MainWindow::HeldPaid(uint64_t id) const
    {
        if (UnsavedRented(id)) return true;
        if (id == 0) return std::any_of(m_work.begin(), m_work.end(), [](auto const& w) { return w.second.held != nullptr; });
        auto const it = m_work.find(id);
        return it != m_work.end() && it->second.held;
    }

    std::wstring const* MainWindow::PaidKey(uint64_t id) const
    {
        if (id == 0 || !HeldPaid(id)) return nullptr;
        ItemWork const& w = m_work.at(id);
        return w.held ? &w.held->key : &w.key;
    }

    bool MainWindow::SameSettings(uint64_t id, std::wstring const& key) const
    {
        UpscaleOptions o = InEffect(id);
        o.colorRestore = ColorRestoreMode::Never; // what SameButColors asks for
        return SameButColors(key, JobKey(id, o));
    }

    bool MainWindow::PaidStands(uint64_t id) const
    {
        std::wstring const* const key = PaidKey(id);
        if (!key || !SameSettings(id, *key)) return false;
        ItemWork const& w = m_work.at(id);
        return w.held || w.job->TilesDone() == w.job->Grid().tile_count;
    }

    // Advanced has been switched since this result was bought. One press takes away all that Advanced has, or brings it all: that is no choice
    // for a result that is paid for, as a slider moved is.
    bool MainWindow::Switched(uint64_t id) const
    {
        auto const it = m_work.find(id);
        return it != m_work.end() && HeldPaid(id) && (it->second.held ? it->second.held->simple : it->second.boughtSimple) == Ctx().settings.advanced;
    }

    bool MainWindow::RemoteQueued(uint64_t id) const
    {
        return (m_remoteNow && m_remoteNow->id == id) || std::any_of(m_remoteDone.begin(), m_remoteDone.end(), [&](RemoteDone const& d) { return d.id == id; });
    }

    // Once a new run has begun for the picture.
    void MainWindow::DropPaid(uint64_t id)
    {
        auto const it = m_work.find(id);
        if (it == m_work.end()) return;
        it->second.held.reset();
        if (it->second.rented) DropJob(it->second);
    }

    // Before an unsaved result is saved with the settings as they are: from then on it is the job of their choice of colours, which
    // JobKey overlooks only until it is saved.
    void MainWindow::TakeColorChoice(uint64_t id)
    {
        auto const it = m_work.find(id);
        if (it == m_work.end() || id == m_remoteWriting || !UnsavedRented(id) || it->second.base != JobKeyBase(id)) return;
        it->second.rented = false; // as if made here, for the key alone
        std::wstring key, base;
        try
        {
            key = base = JobKeyBase(id);
        }
        catch (...) // it stays the paid one
        {
            it->second.rented = true;
            throw;
        }
        it->second.rented = true;
        it->second.key = std::move(key); // it has no touch-up (TouchHeld)
        it->second.base = std::move(base);
    }

    // At a click on Upscale: results of a rented GPU that could not be written are written from memory, and those that could not be
    // imported are imported again, with either choice of "Upscale on". They leave `ids`: nothing is upscaled again, or rented, for
    // them.
    void MainWindow::SaveKept(std::vector<uint64_t>& ids)
    {
        bool stays = false;
        std::erase_if(ids, [&](uint64_t id) {
            if (RemoteQueued(id)) return true; // its turn comes, or has come
            auto const& s = Ctx().settings;
            QueueItem* const item = m_queue.Find(id);
            PaidKind const kind = !HeldPaid(id) ? PaidKind::None : m_work[id].held ? PaidKind::Raw : PaidKind::Job;
            PaidStep const step = PaidStepOf(kind, PaidStands(id), s.saveAutomatically);
            if (!item || step == PaidStep::None || step == PaidStep::Ask) return false; // for other settings: it is upscaled anew
            std::wstring savedAs;
            bool const asBought = Switched(id); // as SavePaidFirst does, under its own key
            if (!asBought && step == PaidStep::Import) savedAs = JobKeyBase(id); // no job holds it to its own key: this is with the colours
            else if (!asBought) TakeColorChoice(id);
            if (step == PaidStep::Stays)
            {
                item->state = ItemState::Finished;
                item->error.clear();
                RefreshRow(id);
                stays = true;
                return true;
            }
            if (asBought)
            {
                ItemWork const& w = m_work[id];
                RemoteDone d{id, {}, w.held, w.held ? w.held->options : w.options, w.held ? w.held->without : w.leftOut, w.held ? w.held->colorLeftOut : w.colorLeftOut,
                             w.held ? w.held->file : w.fileOfRun};
                WithoutSkin(d.options, ColorizeDevice());
                m_remoteDone.push_back(std::move(d));
                return true;
            }
            GpuSteps const steps = GpuStepsNow();
            UpscaleOptions const now = InEffect(id);
            UpscaleOptions options = WithoutGpuSteps(now, steps);
            WithoutSkin(options, ColorizeDevice());
            m_remoteDone.push_back({id, {}, m_work[id].held, std::move(options), steps, steps.color ? ColorSetting(now) : std::string(), FileChoiceOf(s),
                                    std::move(savedAs)});
            return true;
        });
        NextRemoteResult();
        if (m_remoteImport) UpdateRemoteUi(); // the timer
        if (ids.empty() && stays) ShowMessage(Str(L"RemoteKept"), InfoBarSeverity::Informational);
    }

    void MainWindow::HeldRaw::TakeMade()
    {
        if (!stash) return;
        {
            std::lock_guard lock(stash->mutex);
            made = std::exchange(stash->made, Prepared{});
        }
        stash.reset();
    }

    // One import and save at a time: a result is six bytes a pixel. Every one that came with a ticket is answered, in
    // RemoteNotImported or OnRemoteWritten.
    void MainWindow::NextRemoteResult()
    {
        static_assert(std::is_nothrow_move_constructible_v<RemoteDone>);
        if (m_closing || m_remoteNow) return;
        while (!m_remoteNow && !m_remoteDone.empty()) // PostSaveFirst can have started another
        {
            m_remoteNow = std::move(m_remoteDone.front());
            m_remoteDone.pop_front();
            uint64_t const id = m_remoteNow->id;
            bool const before = !m_remoteItems.count(id); // it is there since before
            if (before)
            {
                QueueItem* const item = m_queue.Find(id);
                auto const w = m_work.find(id);
                if (!item || (m_remoteNow->held ? w == m_work.end() || w->second.held != m_remoteNow->held : !UnsavedRented(id))) // removed, or saved meanwhile
                {
                    m_remoteNow.reset();
                    m_saveFirst.Gone(id);
                    PostSaveFirst();
                    continue;
                }
            }
            if (!m_remoteNow->held)
            {
                WriteRemoteResult();
                return;
            }
            // What is needed after a failure is there before the import, which may take the last of the memory.
            bool under = false;
            try
            {
                if (before)
                {
                    m_queue.Find(id)->state = ItemState::Saving; // its row stays
                    RefreshRow(id);
                }
                auto box = std::make_shared<ImportBox>();
                box->held = m_remoteNow->held;
                m_work.try_emplace(id);
                m_remoteImport = box;
                ImportInBackground(DispatcherQueue(), box, [weak = get_weak()] {
                    if (auto self = weak.get()) self->OnRemoteImported();
                });
                under = !box->noThread;
            }
            catch (...)
            {
            }
            if (under) return;
            m_remoteImport = nullptr;
            EngineError none;
            none.status = SRUP_E_HOST_OUT_OF_MEMORY;
            RemoteNotImported(*std::exchange(m_remoteNow, std::nullopt), none);
            return;
        }
        if (!m_remoteNow && m_remoteRunning && m_remoteEnded) Try([&] { FinishRemoteRun(); });
    }

    // `over`: OnRemoteImported, made while there was memory for it.
    fire_and_forget MainWindow::ImportInBackground(Microsoft::UI::Dispatching::DispatcherQueue dispatcher, std::shared_ptr<ImportBox> box,
                                                   Microsoft::UI::Dispatching::DispatcherQueueHandler over)
    {
        try
        {
            co_await resume_background();
        }
        catch (...) // still in NextRemoteResult, which looks at this next
        {
            box->noThread = true;
            co_return;
        }
        try
        {
            std::shared_ptr<HeldRaw> const held = std::move(box->held); // given up at the end of this: the job has the pixels
            held->TakeMade();
            if (RemoteImportFails()) box->error.status = SRUP_E_HOST_OUT_OF_MEMORY;
            else box->job = ImportRemote(Ctx().engine, held->made.input, held->made.js, held->result, box->error);
        }
        catch (...) // no memory for it
        {
            box->job.reset();
            box->error.status = SRUP_E_HOST_OUT_OF_MEMORY;
        }
        box->ready = true; // OnRemoteTick may see it first
        TellWindow(dispatcher, over);
    }

    // The import is over: its thread says so, or OnRemoteTick has seen it.
    void MainWindow::OnRemoteImported()
    {
        if (m_closing || !m_remote || !m_remoteNow || !m_remoteImport || !m_remoteImport->ready) return;
        std::shared_ptr<ImportBox> const box = std::exchange(m_remoteImport, nullptr);
        uint64_t const id = m_remoteNow->id;
        QueueItem* const item = m_queue.Find(id);
        if (!item || !box->job)
        {
            // Not for want of memory: the result is lost, and why is to be found later.
            if (item && box->error.status != SRUP_E_HOST_OUT_OF_MEMORY)
                Try([&] { LogCrashNote("a result of a rented GPU was not taken: status " + std::to_string(static_cast<int>(box->error.status)) + ", " + box->error.message); });
            RemoteNotImported(*std::exchange(m_remoteNow, std::nullopt), box->error);
            return;
        }
        Prepared& made = m_remoteNow->held->made;
        try
        {
            if (id == m_previewItem) StopPreview();
            StopColoringOf(id);
            ItemWork& into = m_work[id];
            made.job = box->job;
            TakePrepared(into, id, m_remoteNow->savedAs.empty() ? m_remoteNow->held->key : m_remoteNow->savedAs, m_remoteNow->held->options, made, true);
            into.colorLeftOut = m_remoteNow->colorLeftOut;
            into.leftOut = m_remoteNow->without;
            into.fileOfRun = m_remoteNow->file;
            into.boughtSimple = m_remoteNow->held->simple;
        }
        catch (...) // half of it: as if it had not been imported
        {
            if (auto const half = m_work.find(id); half != m_work.end())
            {
                half->second.job.reset();
                half->second.input.reset();
            }
            EngineError none;
            none.status = SRUP_E_HOST_OUT_OF_MEMORY;
            RemoteNotImported(*std::exchange(m_remoteNow, std::nullopt), none);
            return;
        }
        ItemWork& w = m_work[id]; // TakePrepared has filled it
        if (made.source) w.source = made.source, w.file = made.file;
        w.preparing = false; // a preview's, for the job this one replaces
        w.waiters.clear();
        w.error.clear();
        w.rented = true;
        w.begunSimple.reset(); // WithOptions says what it was made with
        w.held.reset();
        m_remoteNow->held.reset(); // before the result is composed for saving
        item->error.clear(); // of one that was kept
        item->tileCount = item->tileDone = w.job->Grid().tile_count;
        try
        {
            if (id == m_current)
            {
                TrimVersions();
                SyncAfter(); // at once, not only when it is written
                UpdateSeedUsed();
                if (w.automatic) UpdateSizesText();
            }
        }
        catch (...) // it is written all the same
        {
        }
        WriteRemoteResult();
        Try([&] { RemoteHeldChanged(); });
        Try([&] { UpdateRemoteUi(); });
        Try([&] { RemoteCloseChanged(); });
    }

    // The number of results kept because there was no memory to import them.
    size_t MainWindow::HeldResults() const
    {
        return static_cast<size_t>(std::count_if(m_work.begin(), m_work.end(), [](auto const& w) { return w.second.held != nullptr; }));
    }

    // A kept result has been imported, or has gone with its picture: what the window still says about it is taken away.
    void MainWindow::RemoteHeldChanged()
    {
        size_t const held = HeldResults();
        Try([&] { // each on its own: the memory may be short, and the one is not to keep the other
            if (held || !MessageBar().IsOpen()) return;
            hstring const shown = MessageBar().Message();
            if (shown == Str(L"RemoteHeldFirst") || shown == Str(L"RemoteHeldAgain")) MessageBar().IsOpen(false);
        });
        if (!m_heldNoted || held == m_heldNoted) return;
        if (m_runNote == m_heldNote) m_runNote.clear();
        UpdateRunEstimate();
        m_heldNoted = 0; // last: until the line has been written anew, the next change tries again
        m_heldNote.clear();
    }

    // The result of `failed`, which has left m_remoteDone and m_remoteNow, is not in a job. When only the memory for it was missing
    // it is kept as it came, for the next click on Upscale; for any other reason it would fail again. In this order: the machine is
    // let go, the result is safe, and then what may need memory.
    void MainWindow::RemoteNotImported(RemoteDone failed, EngineError const& error)
    {
        uint64_t const id = failed.id;
        bool const ofRun = m_remoteItems.count(id) != 0;
        AnswerRemote(id, failed.ticket, false, false);
        HeldRaw* const raw = failed.held.get(); // null: there was no memory even for that (OnRemoteEvent)
        if (raw)
        {
            Try([&] { raw->TakeMade(); }); // when it did not come to its thread
            raw->made.job.reset();
        }
        QueueItem* const item = m_queue.Find(id);
        ImportFate fate = item && raw ? FateOf(error.status, raw->result.pixels != nullptr, raw->made.input != nullptr) : ImportFate::GiveUp;
        if (fate == ImportFate::Keep)
        {
            try
            {
                m_work[id].held = failed.held; // the entry is there, unless not even that could be made (NextRemoteResult)
            }
            catch (...)
            {
                fate = ImportFate::GiveUp;
            }
        }
        else if (auto const w = m_work.find(id); w != m_work.end()) w->second.held.reset();
        bool const first = m_saveFirst.Now() == SaveFirst::Step::Wait; // it has its own words (OnSaveFirst)
        m_saveFirst.Written(id, false);
        if (item) item->state = ItemState::Failed;
        try
        {
            if (item)
            {
                bool const kept = fate == ImportFate::Keep;
                std::wstring const why = error.message.empty() && error.status == SRUP_E_HOST_OUT_OF_MEMORY ? std::wstring(Str(L"ErrorNoHostMemory")) : Wide(error.message);
                item->error = kept ? Str(L"RemoteHeld") : StrF(L"RemoteImportFailed", {why});
                {
                    WithOptions const its(Ctx().settings, failed.options, failed.file, RemoteBackend() == RemoteMode::Test);
                    AppendReport(id, "failed", item->error);
                }
                if (ofRun)
                {
                    if (kept && !m_remoteHeldTold) ShowMessage(Str(L"RemoteHeldFirst"), InfoBarSeverity::Warning);
                    m_remoteHeldTold = m_remoteHeldTold || kept;
                }
                else if (!first)
                    ShowMessage(kept ? Str(L"RemoteHeldAgain") : StrF(L"RemoteHeldLost", {why}), kept ? InfoBarSeverity::Warning : InfoBarSeverity::Error);
            }
            RefreshRow(id);
        }
        catch (...) // no memory for the words
        {
        }
        Try([&] { RemoteHeldChanged(); });
        if (ofRun) Try([&] { RemoteNotSaved(); }); // one from before says nothing about this run
        NextRemoteResult();
        Try([&] { UpdateRemoteUi(); });
        Try([&] { RemoteCloseChanged(); });
        PostSaveFirst();
    }

    // Answers the ticket of a picture of the run, which is over with that. Without the memory for the answer OnRemoteTick gives it:
    // the machine waits for it.
    void MainWindow::AnswerRemote(uint64_t id, RunTicket ticket, bool saved, bool onDisk)
    {
        auto const it = m_remoteItems.find(id);
        if (it == m_remoteItems.end() || !m_remote) return; // it was there before the run, and has none
        try
        {
            if (saved) m_remote->Saved(ticket, onDisk);
            else m_remote->SaveFailed(ticket);
        }
        catch (...)
        {
            it->second.owed = RemoteItem::Owed{ticket, saved, onDisk};
            return;
        }
        ForgetRemoteItem(id, false);
    }

    // Saves the result of m_remoteNow, whose job is in m_work, on the way every result takes. OnRemoteWritten ends it in any case:
    // from here, or when it is written.
    void MainWindow::WriteRemoteResult()
    {
        uint64_t const id = m_remoteNow->id;
        m_remoteWriting = id;
        bool writing = false;
        EngineError failed;
        try
        {
            ItemWork& w = m_work[id];
            w.colorLeftOut = m_remoteNow->colorLeftOut;
            w.leftOut = m_remoteNow->without;
            w.fileOfRun = m_remoteNow->file;
            WithOptions const its(Ctx().settings, m_remoteNow->options, m_remoteNow->file, RemoteBackend() == RemoteMode::Test);
            writing = SaveResult(id);
        }
        catch (...)
        {
            failed = CaughtError();
        }
        if (!failed.Ok()) return OnResultWritten(id, 0, {}, {}, failed, false, true, {}); // as any write that has failed
        Try([&] { UpdateUpscaleUi(); }); // whether the result shown can be saved: with the user's options again
        if (!writing) OnRemoteWritten(id, {}, false); // it waits for Save as, as a result made here
    }

    // The result of m_remoteNow is on the disk, or is not (`e`), or stays in memory because it is not to be saved by itself.
    void MainWindow::OnRemoteWritten(uint64_t id, EngineError const& e, bool onDisk)
    {
        m_remoteWriting = 0;
        if (m_closing || !m_remoteNow || m_remoteNow->id != id) return;
        RunTicket const ticket = m_remoteNow->ticket;
        m_remoteNow.reset();
        bool const ofRun = m_remoteItems.count(id) != 0;
        AnswerRemote(id, ticket, e.Ok(), onDisk); // not saved: the machine need not keep it, the job stays in m_work
        m_saveFirst.Written(id, e.Ok() && onDisk);
        if (e.Ok())
        {
            m_remoteBad = 0;
            if (ofRun) ++m_remoteGood;
        }
        else Try([&] { RemoteNotSaved(); });
        Try([&] { RefreshRow(id); });
        NextRemoteResult();
        Try([&] { UpdateRemoteUi(); });
        Try([&] { RemoteCloseChanged(); });
        PostSaveFirst();
    }

    // Two results in a row that could not be received, imported or written: a full disk, say. The rest would be paid for in vain.
    void MainWindow::RemoteNotSaved()
    {
        if (!m_remoteRunning) return;
        if (++m_remoteBad < 2 || m_remoteNotWritten || m_remoteEnded) return;
        m_remoteNotWritten = true;
        if (!m_remoteStopping) StopRemoteRun(); // what is on its way still comes, and is kept
    }

    // ---- before a paid result is lost --------------------------------------------------------------------------

    // Those a run of `ids` would replace.
    PaidKeys MainWindow::PaidOfOtherSettings(std::vector<uint64_t> const& ids) const
    {
        PaidKeys paid;
        for (uint64_t id : ids)
            if (std::wstring const* const key = PaidKey(id); key && !RemoteQueued(id) && !PaidStands(id)) paid.emplace(id, *key);
        return paid;
    }

    // The run starts from the top after the answer: by then the queue may be another. Nothing is given up here. `notice` of the plan of
    // the tree copy is said here only when no run follows: that one plans, and says it, anew.
    fire_and_forget MainWindow::AskToReplace(PaidKeys paid, RunAnswer answer, std::wstring notice)
    {
        auto strong = get_strong();
        m_remoteAsking = true;
        ContentDialogResult chosen = ContentDialogResult::None;
        try
        {
            UpdateUpscaleUi();
            if (!notice.empty()) // the plan of the tree copy has marked files that are done
            {
                RefreshQueueRows();
                UpdateQueueSummary();
            }
            auto const& s = Ctx().settings;
            bool const offered = SaveFirstOffered(s.saveAutomatically, s.outputLocation == OutputLocation::TreeCopy);
            std::wstring text(StrF(L"RemoteReplaceText", {std::to_wstring(paid.size())}));
            if (!offered) AddTo(text, std::wstring(Str(L"RemoteReplaceKeep")), L" ");
            ContentDialog const dialog = MakeRemoteDialog(Str(L"RemoteReplaceTitle"), hstring(text));
            if (offered) dialog.PrimaryButtonText(Str(L"RemoteReplaceSave"));
            dialog.SecondaryButtonText(Str(L"RemoteReplaceYes"));
            chosen = co_await dialog.ShowAsync();
        }
        catch (...) // another dialog is open, or there is no memory for one: as Cancel
        {
            chosen = ContentDialogResult::None;
        }
        m_remoteAsking = false;
        if (m_closing) co_return;
        try
        {
            UpdateUpscaleUi();
            if (chosen == ContentDialogResult::None && !notice.empty()) ShowMessage(hstring(notice), InfoBarSeverity::Informational);
            if (chosen == ContentDialogResult::None || PictureRun() || m_videoRunning || m_remoteClose.Closing()) co_return;
            answer.given = true;
            if (chosen == ContentDialogResult::Primary)
            {
                SavePaidFirst(paid, std::move(answer));
                co_return;
            }
            for (auto const& p : paid)
                if (HeldPaid(p.first)) answer.again.push_back(p.first);
            answer.replace = std::move(paid);
            StartRun(answer);
        }
        catch (...)
        {
        }
    }

    // Each with the settings it was made with, as when it comes from the machine. The run starts when all are on the disk (OnSaveFirst).
    void MainWindow::SavePaidFirst(PaidKeys const& paid, RunAnswer answer)
    {
        PaidKeys waits;
        std::vector<RemoteDone> results;
        for (auto const& [id, key] : paid)
        {
            std::wstring const* const now = PaidKey(id);
            if (!now || *now != key || RemoteQueued(id)) continue; // removed, or saved meanwhile
            ItemWork const& w = m_work[id];
            RemoteDone d{id, {}, w.held, w.held ? w.held->options : w.options, w.held ? w.held->without : w.leftOut, w.held ? w.held->colorLeftOut : w.colorLeftOut,
                         w.held ? w.held->file : w.fileOfRun};
            WithoutSkin(d.options, ColorizeDevice());
            results.push_back(std::move(d));
            waits.emplace(id, key);
        }
        static_assert(std::is_nothrow_move_assignable_v<RunAnswer>);
        m_saveFirst.Begin(std::move(waits)); // from here on nothing is thrown: OnSaveFirst has to come, and end this
        m_saveFirstRun = std::move(answer);
        m_remoteAsking = true; // no other run meanwhile
        try
        {
            for (RemoteDone& d : results) m_remoteDone.push_back(std::move(d));
        }
        catch (...) // what is not on its way is not saved: nothing starts
        {
            for (auto const& p : paid)
                if (!RemoteQueued(p.first)) m_saveFirst.Written(p.first, false);
        }
        NextRemoteResult(); // also when not all are on their way: those that are must come through
        Try([&] { UpdateUpscaleUi(); });
        Try([&] { UpdateRemoteUi(); });
        PostSaveFirst();
    }

    // Not at once: this may be called while a result is still being taken care of.
    void MainWindow::PostSaveFirst()
    {
        SaveFirst::Step const step = m_saveFirst.Now();
        if (step != SaveFirst::Step::Go && step != SaveFirst::Step::Stop) return;
        bool posted = false;
        try
        {
            posted = DispatcherQueue().TryEnqueue([weak = get_weak()] {
                if (auto self = weak.get()) self->OnSaveFirst();
            });
        }
        catch (...)
        {
        }
        if (!posted) OnSaveFirst();
    }

    void MainWindow::OnSaveFirst()
    {
        SaveFirst::Step const step = m_saveFirst.Now();
        if (m_closing || (step != SaveFirst::Step::Go && step != SaveFirst::Step::Stop)) return;
        m_remoteAsking = false;
        try
        {
            PaidKeys const saved = m_saveFirst.End(); // over, even if this throws
            RunAnswer answer = std::exchange(m_saveFirstRun, {});
            UpdateUpscaleUi();
            if (step == SaveFirst::Step::Stop)
            {
                ShowMessage(Str(L"RemoteReplaceNotSaved"), InfoBarSeverity::Error);
                return;
            }
            if (PictureRun() || m_videoRunning || m_remoteClose.Closing()) return;
            for (auto const& [id, key] : saved)
                if (QueueItem const* const item = m_queue.Find(id); item && SaveFirst::Again(item->resultKey, key, SameSettings(id, key))) answer.again.push_back(id);
            StartRun(answer);
        }
        catch (...) // what is saved is saved; the next click starts the run
        {
            Try([&] { UpdateUpscaleUi(); });
            Try([&] { ShowMessage(Str(ErrorTextId(RunError::Internal)), InfoBarSeverity::Error); });
        }
    }

    // Of `ids`, the pictures that can be removed and would take a paid result with them.
    std::vector<uint64_t> MainWindow::PaidToRemove(std::vector<uint64_t> const& ids) const
    {
        std::vector<uint64_t> paid;
        for (uint64_t id : ids)
            if (QueueItem const* const item = const_cast<Queue&>(m_queue).Find(id);
                item && item->state != ItemState::Saving && item->state != ItemState::Running && !m_remoteItems.count(id) && HeldPaid(id))
                paid.push_back(id);
        return paid;
    }

    fire_and_forget MainWindow::AskToRemove(std::vector<uint64_t> ids, std::vector<uint64_t> paid, bool clear, bool asked)
    {
        auto strong = get_strong();
        try
        {
            ContentDialog const dialog = MakeRemoteDialog(Str(L"RemoteRemoveTitle"), StrF(L"RemoteRemoveText", {std::to_wstring(paid.size())}));
            dialog.PrimaryButtonText(Str(L"RemoteRemoveYes"));
            ContentDialogResult const chosen = co_await dialog.ShowAsync();
            if (m_closing || chosen != ContentDialogResult::Primary) co_return;
            RemoveAfterTouch(std::move(ids), std::move(paid), clear, asked);
        }
        catch (...) // another dialog is open: as Cancel
        {
        }
    }

    // ---- cancelling, stopping, the end -------------------------------------------------------------------------

    bool MainWindow::RemoteLetsGo(uint64_t id)
    {
        if (!m_remoteItems.count(id)) return true; // also one that is only being planned: OnBatchPlanned finds it gone
        if (!m_remote || !m_remote->Cancel(id)) return false; // its result is here, or comes
        ForgetRemoteItem(id, true);
        if (QueueItem* item = m_queue.Find(id))
        {
            item->state = ItemState::Waiting;
            item->tileDone = 0;
        }
        return true;
    }

    // The first click: results on their way are still fetched. The second: at once.
    void MainWindow::StopRemoteRun()
    {
        if (!m_remote || !m_remoteRunning) return;
        bool const atOnce = m_remoteStopping;
        m_remoteStopping = true;
        if (!atOnce) m_remoteStopAt = std::chrono::steady_clock::now();
        if (m_remotePlanStop) m_remotePlanStop->store(true);
        m_remoteBatches.clear();
        m_remote->Stop(atOnce);
        UpdateUpscaleUi();
        UpdateRemoteUi();
    }

    // Ended has come, and the last result is saved.
    void MainWindow::FinishRemoteRun()
    {
        if (!m_remoteRunning || !m_remote) return;
        // Pictures that were added and not planned in time: they stay Waiting, and that is said. Not after the user's Stop.
        bool late = false;
        if (!m_remoteStopping)
            for (RemoteBatch const& batch : m_remoteBatches)
                late = late || std::any_of(batch.ids.begin(), batch.ids.end(), [this](uint64_t id) {
                           QueueItem const* const added = m_queue.Find(id); // it may have been removed
                           return added && added->state == ItemState::Waiting;
                       });
        m_remoteRunning = m_remoteEnded = m_remoteStopping = false;
        m_pipeline.HoldOpen(false); // of a shared run: no more pictures come to this PC, whatever goes wrong below
        if (m_remotePlanStop) m_remotePlanStop->store(true);
        m_remotePlanStop = nullptr;
        m_remoteBatches.clear();
        m_remotePlanning = false;
        for (auto const& entry : m_remoteItems) // none: each has had its last event
            if (QueueItem* item = m_queue.Find(entry.first); item && item->state == ItemState::Running) item->state = ItemState::Waiting;
        m_remoteItems.clear();
        m_remoteNoted = RemoteJournalHasRentals();
        RunState const state = m_remote->State();
        RunError const why = m_remoteEndProblem.kind;

        EndMachines const machines = EndMachinesOf(state, why);
        // A shared run: this PC took all that was left. Nothing went wrong, and nothing waits.
        bool const taken = m_split && why == RunError::Cancelled;
        std::wstring reason; // with the machine, when it lies with that
        if (taken) reason = m_remoteGood ? std::wstring() : std::wstring(Str(L"SplitNotNeeded"));
        else if (why != RunError::None) reason = Str(ErrorTextId(why));
        if (machines.last) AddTo(reason, std::wstring(StrF(L"RemoteEndMachine", {Wide(state.offer.gpuName), std::to_wstring(state.offer.machine)})), L" ");
        std::wstring const first = machines.first ? FirstGpuText(L"RemoteEndFirst", state) : std::wstring();
        // Said only when it is so: a picture given back is still in the list, and a click would not be refused for a machine left.
        bool const again = !m_remoteNotWritten && !m_remoteNoted && state.unsettled.empty() &&
                           std::any_of(m_remoteGivenBack.begin(), m_remoteGivenBack.end(), [this](uint64_t id) {
                               QueueItem const* const item = m_queue.Find(id);
                               return item && item->state == ItemState::Waiting;
                           });
        std::wstring const waiting = again ? std::wstring(Str(L"RemoteEndWaiting")) : std::wstring();

        std::wstring text;
        auto const say = [&text](std::wstring const& sentence) { AddTo(text, sentence, L" "); };
        if (state.machines == 0)
        {
            say(reason);
            say(std::wstring(Str(L"RemoteEndNothing")));
        }
        else
        {
            std::wstring const good = std::to_wstring(m_remoteGood), time = Duration(state.seconds), cost = Money(state.cost);
            std::wstring done(m_remoteGood == m_remoteAll ? (m_remoteAll == 1 ? StrF(L"RemoteEndDoneOne", {time, cost}) : StrF(L"RemoteEndDone", {good, time, cost}))
                                                          : StrF(L"RemoteEndSome", {good, std::to_wstring(m_remoteAll), time, cost}));
            if (m_split) done = StrF(L"SplitEndThere", {good, time, cost}); // the others are this PC's by now
            if (m_remoteSkipped)
            {
                if (!done.empty() && done.back() == L'.') done.pop_back();
                done = std::wstring(StrF(L"RunStatusSkipped", {done, std::to_wstring(m_remoteSkipped)})) + L".";
            }
            say(done);
            say(m_remoteNotWritten ? std::wstring(Str(L"RemoteEndNotWritten")) : reason);
            say(std::wstring(Str(m_remoteEndConfirmed ? L"RemoteEndGone" : L"RemoteEndNotGone")));
        }
        size_t const held = m_remoteNotWritten ? 0 : HeldResults();
        if (held) say(std::wstring(StrF(L"RemoteEndHeld", {std::to_wstring(held)})));
        say(waiting);
        say(first);
        bool const goesOn = SplitHere(); // this PC has pictures left, or is about to say how it was: then with this (FinishRun)
        if (goesOn) m_split->there = text;
        else if (m_split)
        {
            m_split->there = text;
            text = SplitEndText(*m_split);
            m_split.reset();
        }

        Ctx().Save();
        RefreshQueueRows();
        UpdateQueueSummary();
        UpdateModelUi();
        UpdateUpscaleUi();
        UpdateRemoteUi(); // gives the status line, the progress bar and the taskbar back
        if (!m_remoteClose.Closing() && !goesOn)
        {
            RunStatusText().Text(text);
            Announce(RunStatusText(), hstring(text));
            m_runNote = text;
            m_runNoteKey = std::to_wstring(m_current) + L"|" + JobKey(); // else the estimate takes its place at once
            m_heldNoted = 0; // first: the text may not fit in memory
            m_heldNote = text;
            m_heldNoted = held;
        }
        // The message: only what went wrong. After a success or a Stop that is the first machine alone.
        bool const failed = why != RunError::None && why != RunError::Stopped && why != RunError::Cancelled;
        std::wstring message;
        RunProblem details;
        if (m_remoteNotWritten) message = Str(L"RemoteEndNotWritten");
        else if (failed) message = reason, details = m_remoteEndProblem;
        if (goesOn && failed && SplitBusyHere()) AddTo(message, std::wstring(Str(L"SplitGoesOnHere")), L" ");
        if (!message.empty() && !waiting.empty()) AddTo(message, waiting, L" ");
        else if (late) AddTo(message, std::wstring(Str(L"RemoteLate")), L" ");
        AddTo(message, first, L" ");
        if (machines.first && !state.firstFault.text.empty()) details.text += (details.text.empty() ? "" : "\n") + state.firstFault.text;
        if (!message.empty())
            ShowProblem(message, m_remoteNotWritten ? InfoBarSeverity::Error : failed ? InfoBarSeverity::Warning : InfoBarSeverity::Informational, details);
        if (GetForegroundWindow() != m_hwnd && !goesOn)
        {
            FLASHWINFO flash{sizeof(flash), m_hwnd, FLASHW_TRAY | FLASHW_TIMERNOFG, 0, 0};
            FlashWindowEx(&flash);
        }
        if (why == RunError::OpenRental) LookForLeftovers();
        if (goesOn) SplitPump();
        else RequestPreview();
    }

    // ---- what is shown -----------------------------------------------------------------------------------------

    // A message with the technical words in its tooltip; with a way to the settings where only another key helps, and to vast.ai's
    // billing page where credit may be what is missing.
    void MainWindow::ShowProblem(std::wstring const& text, InfoBarSeverity severity, RunProblem const& problem)
    {
        if (OnlyAnotherKeyHelps(problem.kind))
            ShowMessageActions(hstring(text), severity, {{Str(L"RemoteNoKeyOpen"), [this] { OpenRemoteSettings(); }}});
        else ShowMessage(hstring(text), severity);
        if (CreditMayHelp(problem.kind))
        {
            HyperlinkButton const link = PageLink(Str(L"RemoteBillingOpen"), kBillingPage);
            link.Margin(ThicknessHelper::FromLengths(0, 0, 0, 8));
            MessageBar().Content(link);
        }
        if (!problem.text.empty()) ToolTipService::SetToolTip(MessageBar(), box_value(text + L"\n" + Wide(problem.text)));
    }

    void MainWindow::UpdateRemoteUi()
    {
        if (m_closing) return;
        if (!m_remote) // Refused, or nothing was asked for yet: the bar may still have a line
        {
            UpdateRentBar({});
            return;
        }
        if (m_touchHost && TouchBlocked() != m_touchWhy) Try([&] { UpdateTouchUi(); }); // the photo shown has come to the run, or its result is saved
        RunState const state = m_remote->State();
        UpdateRentBar(state);
        UpdateRemoteStatus(state);
        PaceRemoteTimer(state);
        if (m_remoteRunning && state.running && state.firstFault && !m_remoteFirstTold && !m_remoteClose.Closing())
        {
            m_remoteFirstTold = true;
            RunProblem details; // of no kind: the run goes on, so there is nothing to do about it
            details.text = state.firstFault.text;
            ShowProblem(FirstGpuText(L"RemoteFirstGpu", state), InfoBarSeverity::Informational, details);
        }
        // The PC stays awake in the run, and while a machine is being destroyed or tried again. At each tick: the end of a run
        // here lets it sleep again.
        if (m_remoteRunning || KeepAwake(state))
        {
            SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);
            m_remoteAwake = true;
        }
        else if (m_remoteAwake)
        {
            m_remoteAwake = false;
            if (!m_running && !m_videoRunning) SetThreadExecutionState(ES_CONTINUOUS);
        }
    }

    // Tiles of the run that are made, whether their pictures are here yet or not.
    int64_t MainWindow::RemoteTilesMade() const
    {
        int64_t done = m_remoteTilesDone;
        for (auto const& entry : m_remoteItems)
        {
            RemoteItem const& r = entry.second;
            if (r.stage == RemoteItem::Stage::Downloading || r.stage == RemoteItem::Stage::Importing) done += r.plan.tiles;
            else if (r.stage == RemoteItem::Stage::Running) done += std::min(r.done, r.plan.tiles);
        }
        return done;
    }

    std::wstring MainWindow::RemoteLineText(RunState const& state, std::wstring& tip) const
    {
        std::wstring const gpu = Wide(state.offer.gpuName);
        std::wstring line;
        switch (LineOf(state))
        {
        case RemoteLine::Preparing: line = Str(L"RemoteLinePreparing"); break;
        case RemoteLine::Renting: line = StrF(L"RemoteLineRenting", {gpu}); break;
        case RemoteLine::Starting: line = StrF(L"RemoteLineStarting", {gpu}); break;
        case RemoteLine::Connecting: line = StrF(L"RemoteLineConnecting", {gpu}); break;
        case RemoteLine::Downloading:
        {
            double const loaded = state.total > 0 ? std::clamp(100.0 * static_cast<double>(state.done) / static_cast<double>(state.total), 0.0, 100.0) : 0.0;
            line = StrF(L"RemoteLineDownloading", {gpu, std::to_wstring(static_cast<int>(loaded))});
            break;
        }
        case RemoteLine::Loading: line = StrF(L"RemoteLineLoading", {gpu}); break;
        case RemoteLine::Working: line = StrF(L"RemoteLineWorking", {gpu, std::to_wstring(m_remoteGood), std::to_wstring(m_remoteAll)}); break;
        case RemoteLine::Fetching: line = Str(L"RemoteLineFetching"); break;
        case RemoteLine::Destroying: line = Str(L"RemoteLineDestroying"); break;
        }
        RemoteTrouble const trouble = TroubleOf(state);
        if (trouble == RemoteTrouble::NotYet) line = StrF(L"RemoteLineNotYet", {gpu});
        else if (trouble == RemoteTrouble::Lost) line = Str(L"RemoteLineLost");
        // The run is over and its machine too: only the last results are still saved.
        if (!state.running && state.phase != RunPhase::Destroying) line = Str(L"QueueStateSaving");
        tip = Wide(state.detail);
        if (state.running && state.firstFault)
        {
            AddTo(tip, FirstGpuText(L"RemoteFirstGpu", state), L"\n");
            AddTo(tip, Wide(state.firstFault.text), L"\n");
        }
        // These lines are long, and the status line may cut them.
        if (!tip.empty() && (trouble != RemoteTrouble::None || (state.running && state.firstFault))) tip = line + L"\n" + tip;
        return line;
    }

    std::wstring MainWindow::RemoteCostText(RunState const& state) const
    {
        std::wstring text = RemoteBackend() == RemoteMode::Test ? std::wstring(Str(L"RemoteTestMark")) : std::wstring();
        if (m_remoteRunning && state.machines > 0) AddTo(text, std::wstring(StrF(L"RemoteLineCost", {Duration(state.seconds), Money(state.cost), Money(state.limit)})), L" ");
        return text;
    }

    // The status line, the progress bar and the taskbar button: of the run, and while the window waits to close.
    void MainWindow::UpdateRemoteStatus(RunState const& state)
    {
        bool const closing = m_remoteClose.Closing();
        if (SplitHere() && !closing) return UpdateSplitStatus();
        if (!m_remoteRunning && (!closing || m_running || m_videoRunning))
        {
            ClearRemoteStatus();
            return;
        }
        std::wstring line, tip;
        double part = -1;
        if (closing)
        {
            bool const gone = !state.running && !state.rented && state.unsettled.empty() && state.phase != RunPhase::Destroying;
            line = Str(!gone ? L"RemoteLineClosing" : L"RemoteLineClosingSaving");
            if (gone && m_closeAsking) line = m_closeTitle; // nothing is under way: it waits for the answer
        }
        else
        {
            part = ProgressOf(state, RemoteTilesMade(), m_remoteTiles);
            line = RemoteLineText(state, tip);
        }
        std::wstring const second = RemoteCostText(state);
        SetRemoteStatus(second.empty() ? line : line + L"\n" + second, tip);
        RunProgress().IsIndeterminate(part < 0);
        if (part >= 0) RunProgress().Value(part);
        if (auto tb = Taskbar())
        {
            if (part < 0) tb->SetProgressState(m_hwnd, TBPF_INDETERMINATE);
            else
            {
                tb->SetProgressState(m_hwnd, TBPF_NORMAL);
                tb->SetProgressValue(m_hwnd, static_cast<ULONGLONG>(part * 1000), 1000);
            }
        }
        m_remoteStatusShown = true;
    }

    // The words of vast.ai and of the connection are only in the tooltip (`tip`), which otherwise is the line itself
    // (MainWindow.xaml).
    void MainWindow::SetRemoteStatus(std::wstring const& text, std::wstring const& tip)
    {
        RunStatusText().Text(text);
        if (tip == m_remoteTip) return;
        m_remoteTip = tip;
        if (!tip.empty())
        {
            ToolTipService::SetToolTip(RunStatusText(), box_value(tip));
            return;
        }
        Data::RelativeSource self;
        self.Mode(Data::RelativeSourceMode::Self);
        Data::Binding own;
        own.RelativeSource(self);
        own.Path(PropertyPath(L"Text"));
        Data::BindingOperations::SetBinding(RunStatusText(), ToolTipService::ToolTipProperty(), own);
    }

    void MainWindow::ClearRemoteStatus()
    {
        if (!m_remoteStatusShown) return;
        m_remoteStatusShown = false;
        SetRemoteStatus({}, {});
        if (m_running || m_videoRunning) return; // the bar is theirs
        RunProgress().IsIndeterminate(false);
        RunProgress().Value(0);
        if (auto tb = Taskbar()) tb->SetProgressState(m_hwnd, TBPF_NOPROGRESS);
        UpdateRunEstimate();
    }

    // Everything that may still cost money, in one bar above the picture, as long as it may. Without a controller `state` is
    // an empty one.
    void MainWindow::UpdateRentBar(RunState const& state)
    {
        struct Line
        {
            std::wstring text, detail;
            hstring label; // of its button; empty: none
            std::function<void()> action;
        };
        std::vector<Line> lines;
        bool machines = false, elsewhere = false;
        bool const watch = CannotDestroyItself(state);
        // While the controller is at it there is nothing to click.
        bool const trying = !state.running && state.phase == RunPhase::Destroying;
        RunError const problem = m_remoteLeftProblem.kind;
        auto const machine = [](int64_t id) { return std::to_wstring(id); };
        // Rented with another key: SR Upscale can neither destroy it nor see whether it is gone. Only the user can say so.
        auto const otherKey = [&](int64_t id, std::string const& label, std::string const& detail) {
            Line line{std::wstring(id ? StrF(L"RentBarOtherKey", {machine(id), Wide(label)}) : StrF(L"RentBarOtherKeyNoId", {Wide(label)})), Wide(detail), {}, {}};
            if (!trying && !state.running)
            {
                line.label = Str(L"RentBarForget");
                line.action = [this, id, label] { AskToForget(id, label); };
            }
            lines.push_back(std::move(line));
        };

        if (m_remoteRealNoted) // of another window, or an earlier start: the stand-in knows nothing of it
        {
            machines = true;
            lines.push_back({std::wstring(Str(L"RemoteRealNoted")), {}, {}, {}});
        }
        if (watch)
            lines.push_back({std::wstring(Str(state.watchdog == RemoteMachine::Watchdog::Unknown ? L"RemoteWatchdogUnknown" : L"RemoteWatchdog")), {}, {}, {}});
        bool again = false; // trying again may help
        for (RunMachine const& m : state.unsettled)
        {
            machines = true;
            if (m.last.kind == RunError::OtherKey)
            {
                otherKey(m.id, m.label, m.last.text);
                continue;
            }
            again = true;
            std::wstring text(m.id ? StrF(L"RentBarUnsettled", {machine(m.id), Wide(m.label)}) : StrF(L"RentBarNoId", {Wide(m.label)}));
            if (OnlyAnotherKeyHelps(m.last.kind)) text += L" " + std::wstring(Str(ErrorTextId(m.last.kind)));
            lines.push_back({std::move(text), Wide(m.last.text), {}, {}});
        }
        if (again)
        {
            if (trying) lines.push_back({std::wstring(Str(L"RemoteLineDestroying")), {}, {}, {}});
            else lines.push_back({{}, {}, Str(L"RentBarTry"), [this] {
                                      if (m_remote) m_remote->DestroyAgain();
                                      UpdateRemoteUi();
                                  }});
        }
        if (problem != RunError::JournalInUse && !m_remoteRunning) // else they are the other copy's, or of before the run
        {
            auto const left = [&](std::vector<VastRental> const& rentals) {
                for (VastRental const& r : rentals)
                {
                    if (Unsettled(state, r.Label())) continue;
                    machines = true;
                    if (r.OtherKey())
                    {
                        otherKey(r.Id(), r.Label(), {});
                        continue;
                    }
                    if (r.Id() == 0)
                    {
                        lines.push_back({std::wstring(StrF(L"RentBarNoId", {Wide(r.Label())})), {}, {}, {}});
                        continue;
                    }
                    Line line{std::wstring(StrF(L"RentBarLeft", {machine(r.Id()), Wide(r.Label()), Money(r.PerHour())})), {}, {}, {}};
                    if (trying) line.text += L" " + std::wstring(Str(L"RemoteLineDestroying"));
                    else if (!OnlyAnotherKeyHelps(problem))
                    {
                        line.label = Str(L"RentBarDestroy");
                        line.action = [this, r] {
                            if (m_remote) m_remote->Destroy({r});
                            UpdateRemoteUi();
                        };
                    }
                    lines.push_back(std::move(line));
                }
            };
            left(m_remoteLeft.running);
            left(m_remoteLeft.possible);
            if (m_remoteNoted && problem != RunError::None && problem != RunError::Cancelled)
            {
                machines = true;
                bool const key = OnlyAnotherKeyHelps(problem);
                Line line{std::wstring(problem == RunError::NoKey ? Str(L"RemoteLeftNoKey")
                                                                  : StrF(L"RentBarNoCheck", {std::wstring(Str(ErrorTextId(problem)))})),
                          Wide(m_remoteLeftProblem.text), key ? Str(L"RemoteNoKeyOpen") : Str(L"RentBarTry"), {}};
                if (key) line.action = [this] { OpenRemoteSettings(); };
                else line.action = [this] {
                    LookForLeftovers();
                    UpdateRemoteUi();
                };
                lines.push_back(std::move(line));
            }
        }
        if (!m_remoteLeft.elsewhere.empty())
        {
            elsewhere = true;
            std::wstring names;
            for (auto const& other : m_remoteLeft.elsewhere)
                names += (names.empty() ? L"" : L", ") + machine(other.id) + L" (" + Wide(other.label) + L")";
            lines.push_back({std::wstring(StrF(L"RentBarElsewhere", {names})), {}, {}, {}});
        }

        std::wstring key;
        for (Line const& line : lines) key += line.text + L"\n" + line.detail + L"\n" + std::wstring(line.label) + L"\n";
        if (key == m_rentBarKey) return; // a button under the pointer stays; a bar the user has closed too
        m_rentBarKey = key;
        InfoBar const bar = RentBar();
        if (lines.empty())
        {
            bar.IsOpen(false);
            bar.Content(nullptr);
            return;
        }
        StackPanel panel;
        panel.Spacing(8);
        panel.Margin(ThicknessHelper::FromLengths(0, 0, 0, 8));
        for (Line& line : lines)
        {
            if (!line.text.empty())
            {
                TextBlock const text = Text(hstring(line.text), false);
                if (!line.detail.empty()) ToolTipService::SetToolTip(text, box_value(line.text + L"\n" + line.detail));
                panel.Children().Append(text);
            }
            if (line.label.empty()) continue;
            Button button;
            button.Content(box_value(line.label));
            if (!line.text.empty()) Automation::AutomationProperties::SetHelpText(button, hstring(line.text)); // which machine
            button.Click([action = std::move(line.action)](auto const&, auto const&) { action(); });
            panel.Children().Append(button);
        }
        if (machines || elsewhere) panel.Children().Append(PageLink(Str(L"RentBarOpen"), kInstancesPage));
        bar.Severity(machines ? InfoBarSeverity::Error : InfoBarSeverity::Warning);
        bar.Title(Str(watch && !machines ? L"RentBarWatchTitle" : L"RentBarTitle"));
        bar.IsClosable(!watch && !machines);
        bar.Content(panel);
        bar.IsOpen(true);
    }

    // "It is gone: forget it", for a machine that was rented with another key. Its note is all that SR Upscale has of it, so it asks
    // once more. The controller looks at the key again when it is its turn, and answers with Forgotten.
    fire_and_forget MainWindow::AskToForget(int64_t id, std::string label)
    {
        auto strong = get_strong();
        ContentDialogResult answer = ContentDialogResult::None;
        try
        {
            std::wstring const name = Wide(label);
            ContentDialog const dialog =
                MakeRemoteDialog(Str(L"RentForgetTitle"), id ? StrF(L"RentForgetText", {std::to_wstring(id), name}) : StrF(L"RentForgetTextNoId", {name}));
            dialog.PrimaryButtonText(Str(L"RentForgetYes"));
            answer = co_await dialog.ShowAsync();
        }
        catch (hresult_error const&)
        {
            co_return; // another dialog is open
        }
        if (m_closing || !m_remote || answer != ContentDialogResult::Primary) co_return;
        m_remote->Forget(std::move(label));
        UpdateRemoteUi();
    }

    // ---- closing the window ------------------------------------------------------------------------------------

    CloseFacts MainWindow::RemoteCloseFacts() const
    {
        RunState const state = m_remote->State();
        bool const writing = !m_remoteDone.empty() || m_remoteNow || (m_remoteRunning && !state.running);
        bool const late = m_closeSince != std::chrono::steady_clock::time_point{} && std::chrono::steady_clock::now() - m_closeSince >= std::chrono::seconds(30);
        // Of those made here only what has come since AgreedToLoseUnsaved asked: no question twice.
        bool const unsaved = HeldPaid() || UnsavedHere() > m_closeLoses;
        return FactsOf(state, writing, unsaved, late, LeftoverShown(state, m_remoteRunning, m_remoteLeftProblem.kind, m_remoteLeft, m_remoteNoted));
    }

    // The X, or Alt+F4. First what is in no file, results and touch-ups; then what costs money.
    bool MainWindow::LetClose()
    {
        if (m_closeDecided) return true;
        if (m_closeAsking || m_closeBox) return false; // the question is open already
        // While it waits to close, both have been answered: this is the X once more, for a machine that cannot be destroyed.
        if (!m_remoteClose.Closing() && (!AgreedToLoseUnsaved() || !MayClose())) return false;
        return RequestClose();
    }

    // True: the window may close. Else TakeCloseStep closes it later, unless the user says no to a question.
    bool MainWindow::RequestClose()
    {
        if (m_closeDecided || !m_remote) return true;
        CloseStep const step = m_remoteClose.Requested(RemoteCloseFacts());
        if (step == CloseStep::Close)
        {
            m_closeDecided = true;
            return true;
        }
        m_closeAnyway = false; // it was for this closing, which has not come to its end
        TakeCloseStep(step);
        return false;
    }

    // After every event, write and tick.
    void MainWindow::RemoteCloseChanged()
    {
        if (m_closing || m_closeDecided || m_closeBox || !m_remote) return;
        CloseStep const step = m_remoteClose.Changed(RemoteCloseFacts());
        if (step != CloseStep::Wait) TakeCloseStep(step);
    }

    void MainWindow::TakeCloseStep(CloseStep step)
    {
        if (!m_remoteClose.Closing()) m_closeSince = {};
        else if (m_closeSince == std::chrono::steady_clock::time_point{}) m_closeSince = std::chrono::steady_clock::now();
        switch (step)
        {
        case CloseStep::Wait: break; // the status line says so
        case CloseStep::AskStop:
        case CloseStep::AskGiveUp:
        case CloseStep::AskLeft:
        case CloseStep::AskUnsaved:
            HideCloseQuestion();
            AskOnClose(step);
            break;
        case CloseStep::Shutdown:
            HideCloseQuestion();
            [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher, std::shared_ptr<RemoteRun> remote) -> fire_and_forget {
                co_await resume_background();
                try
                {
                    remote->Shutdown();
                }
                catch (...) // the window closes all the same; the journal has the machine
                {
                }
                remote.reset();
                dispatcher.TryEnqueue([weak] {
                    auto self = weak.get();
                    if (!self || self->m_closing || !self->m_remote) return;
                    self->m_remoteClose.ShutDown();
                    self->OnRemoteEvents(); // results that arrived are saved; then the window closes
                });
            }(get_weak(), DispatcherQueue(), m_remote);
            break;
        case CloseStep::Close:
            m_closeDecided = true;
            HideCloseQuestion();
            DispatcherQueue().TryEnqueue([weak = get_weak()] {
                if (auto self = weak.get(); self && !self->m_closing) self->Close();
            });
            return;
        }
        UpdateRemoteUi();
    }

    void MainWindow::HideCloseQuestion()
    {
        ++m_closeQuestion; // its answer counts no more
        m_closeAsking = false;
        if (ContentDialog const open = std::exchange(m_closeDialog, nullptr)) open.Hide();
    }

    fire_and_forget MainWindow::AskOnClose(CloseStep question)
    {
        auto strong = get_strong();
        uint64_t const mine = ++m_closeQuestion;
        m_closeAsking = true;
        bool const stop = question == CloseStep::AskStop, left = question == CloseStep::AskLeft, unsaved = question == CloseStep::AskUnsaved;
        hstring const title = Str(stop ? L"RemoteCloseTitle" : left ? L"RemoteCloseLeftTitle" : unsaved ? L"RemoteUnsavedTitle" : L"RemoteGiveUpTitle");
        m_closeTitle = title;
        hstring const text = Str(stop ? L"RemoteCloseText" : left ? L"RemoteCloseLeftText" : unsaved ? L"RemoteUnsavedText" : L"RemoteGiveUpText");
        ContentDialogResult answer = ContentDialogResult::None;
        bool failed = false;
        try
        {
            ContentDialog const dialog = MakeRemoteDialog(title, text);
            dialog.PrimaryButtonText(Str(stop ? L"RemoteCloseYes" : L"RemoteGiveUpYes"));
            dialog.CloseButtonText(Str(stop ? L"RemoteCloseNo" : L"RemoteGiveUpNo"));
            m_closeDialog = dialog;
            answer = co_await dialog.ShowAsync();
        }
        catch (hresult_error const&)
        {
            failed = true; // another dialog is open
        }
        if (m_closing || mine != m_closeQuestion) co_return; // hidden: the window has moved on
        m_closeDialog = nullptr;
        bool yes = answer == ContentDialogResult::Primary;
        if (failed)
        {
            m_closeBox = true; // it cannot be hidden: nothing moves on meanwhile (RemoteCloseChanged)
            std::wstring const asked = std::wstring(text) + L"\n\n" + std::wstring(Str(stop ? L"RemoteCloseAsk" : L"RemoteGiveUpAsk")); // for Yes and No
            yes = MessageBoxW(m_hwnd, asked.c_str(), title.c_str(), MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2) == IDYES;
            m_closeBox = false;
        }
        m_closeAsking = false;
        if (m_closing || !m_remote) co_return;
        CloseStep next = CloseStep::Wait;
        if (!yes)
        {
            m_remoteClose.Stay();
            m_closeAnyway = false; // the next closing asks anew
            m_closeLoses = 0;
            if (m_openAfter) BeforeTouchLoss({.replaces = true}, std::exchange(m_openAfter, nullptr)); // as after the question it waited for
        }
        else if (stop)
        {
            m_remoteClose.Agreed();
            m_remoteStopping = m_remoteRunning;
            if (m_remotePlanStop) m_remotePlanStop->store(true);
            m_remoteBatches.clear();
            m_remote->Stop(true);
            if (m_split) CancelRun(); // this PC does not go on with what the rented GPU gives back
            UpdateUpscaleUi();
        }
        else next = unsaved ? m_remoteClose.LoseUnsaved() : m_remoteClose.GiveUp(RemoteCloseFacts());
        TakeCloseStep(next);
        RemoteCloseChanged();
    }
}
