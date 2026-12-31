// A run that this PC and a rented GPU share. To the rest of the window it is a run here (m_running, MainWindow.Run.cpp) and one on a rented GPU
// (m_remoteRunning, MainWindow.Remote.cpp) at the same time; m_split joins them:
//   - Every picture belongs to one of the two at any moment. The rented GPU gets all that can be sent, this PC the others.
//   - When this PC has room, it takes a picture that the rented GPU has not begun (SplitTakes; which one, and whether: SplitRun.h).
//   - What the rented GPU gives back, because its run has ended or the picture failed there, this PC does. When this PC cannot go on, the
//     rented GPU gets back what is left of its share, as long as it takes pictures.
//   - Both make them with the settings of the click.
// This PC's part stays open until the rented GPU's has ended, so mostly it is the last: FinishRun then tells of both, else FinishRemoteRun.
#include "pch.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"
#include "TextFit.h"

#include <algorithm>
#include <utility>

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    namespace
    {
        // This PC is still to make it, or is at it.
        bool Unfinished(ItemState state)
        {
            return state == ItemState::Waiting || state == ItemState::Decoding || state == ItemState::Decoded || state == ItemState::Running;
        }

        double WorkOf(PlannedPicture const& plan) { return static_cast<double>(plan.tiles) * plan.tileArea; }
    }

    // ---- the beginning -----------------------------------------------------------------------------------------

    std::unique_ptr<MainWindow::Split> MainWindow::MakeSplit(RemoteSetup const& setup, std::vector<PlannedItem> const& plans, VastEstimate const& estimate,
                                                             PaidKeys const& replace, std::vector<uint64_t>& here)
    {
        auto split = std::make_unique<Split>();
        double work = 0;
        for (PlannedItem const& p : plans)
        {
            uint64_t const id = p.picture.id;
            QueueItem const* const item = m_queue.Find(id);
            if (!item || item->path != setup.pictures.at(id).path) continue; // removed meanwhile
            if (std::wstring const* const paid = PaidKey(id); paid && !AgreedToLose(replace, id, *paid)) continue; // come since the question (BeginRemoteRun)
            split->pictures[id] = {setup.shared_from_this(), p.picture, ++split->lastOrder};
            if (p.picture.refusal != PictureRefusal::None || TouchWanted(id)) here.push_back(id);
            else work += WorkOf(p.picture);
        }
        split->here.insert(here.begin(), here.end());
        for (uint64_t const id : here) m_ultraDone.erase(id); // as in StartRun
        split->pace.Begin(estimate.seconds, work, estimate.tileSeconds);
        return split;
    }

    // The rented GPU's run has begun. As StartRun does for a run here.
    void MainWindow::BeginSplit(std::vector<uint64_t> here)
    {
        m_engine->Chooser()->Forget();
        m_previewHeld.clear();
        BeginHere(std::move(here));
    }

    // The settings of a picture that this PC makes are those of the click for as long as it is under way, whatever is chosen meanwhile: the others
    // of the run are made with them too.
    MainWindow::RemoteSetup const* MainWindow::SplitSetup(uint64_t id, bool done) const
    {
        if (!m_split || WithOptions::Active() || !m_split->here.contains(id)) return nullptr;
        auto const picture = m_split->pictures.find(id);
        if (picture == m_split->pictures.end()) return nullptr;
        QueueItem const* const item = done ? nullptr : const_cast<Queue&>(m_queue).Find(id);
        return done || (item && (Unfinished(item->state) || item->state == ItemState::Saving)) ? picture->second.setup.get() : nullptr;
    }

    // The scale that Auto beside Output size picks is the one the rented GPU would use; of a picture that was not planned (touched up) it is found here.
    UpscaleOptions MainWindow::SplitOptions(uint64_t id, RemoteSetup const& shared) const
    {
        if (!shared.options.scaleAuto) return shared.options;
        if (auto const picture = m_split->pictures.find(id); picture != m_split->pictures.end() && picture->second.plan.scale > 0)
            return shared.OptionsAt(picture->second.plan.scale);
        if (auto const known = m_sizeById.find(id); known != m_sizeById.end()) return shared.OptionsAt(shared.ScaleOf(known->second));
        UpscaleOptions o = shared.options;
        o.scale = 0; // not known yet, as in Resolved
        return o;
    }

    // ---- who has which picture ---------------------------------------------------------------------------------

    // How much of its work the rented GPU has done, and how much of that has come.
    double MainWindow::SplitMade(RemoteItem const& r)
    {
        using Stage = RemoteItem::Stage;
        if (r.stage == Stage::Downloading || r.stage == Stage::Importing) return WorkOf(r.plan);
        return r.stage == Stage::Running ? double(std::clamp<int64_t>(r.done, 0, r.plan.tiles)) * r.plan.tileArea : 0;
    }

    double MainWindow::SplitArrived(RemoteItem const& r)
    {
        using Stage = RemoteItem::Stage;
        if (r.stage == Stage::Importing) return WorkOf(r.plan);
        return r.stage == Stage::Downloading && r.total > 0 ? WorkOf(r.plan) * std::clamp(double(r.done) / double(r.total), 0.0, 1.0) : 0;
    }

    // On this PC, for what is not made of it yet. 0: not known.
    double MainWindow::SplitSecondsHere(uint64_t id) const
    {
        auto const picture = m_split->pictures.find(id);
        if (picture == m_split->pictures.end() || picture->second.plan.tiles <= 0) return 0;
        double left = 1;
        if (QueueItem const* const item = const_cast<Queue&>(m_queue).Find(id); item && item->tileCount > 0)
            left = 1 - std::clamp(double(item->tileDone) / item->tileCount, 0.0, 1.0);
        PlannedPicture const& plan = picture->second.plan;
        double const all = m_split->pace.PerWorkHere(SecondsPerTile(plan.scale)) * WorkOf(plan);
        return all > 0 ? std::max(all * left, 0.001) : 0;
    }

    // The next picture of the rented GPU's for this PC, when it has room for one, or all that are left there. True: PumpRun goes on with it.
    bool MainWindow::SplitTakes(size_t slots)
    {
        if (!SplitHere() || !m_remoteRunning || m_remoteStopping || m_remoteEnded || m_remoteClose.Closing() || !m_remote || !m_pipeline.Wants(slots)) return false;
        SplitNow now;
        for (uint64_t const id : m_runIds)
        {
            QueueItem const* const item = m_queue.Find(id);
            if (!item) continue;
            if (!Unfinished(item->state))
            {
                now.hereAhead = now.hereAhead || (m_split->here.contains(id) && item->state != ItemState::Failed && !m_split->pace.Working());
                continue;
            }
            now.hereIdle = false;
            double const seconds = SplitSecondsHere(id);
            now.hereBusy = seconds > 0 && now.hereBusy >= 0 ? now.hereBusy + seconds : -1;
        }
        struct There
        {
            uint64_t order = 0; // its place there
            uint64_t id = 0;
            double work = 0, coming = 0; // to be done, and of its result to come
        };
        std::vector<There> there;
        for (auto const& [id, r] : m_remoteItems)
        {
            if (r.stage == RemoteItem::Stage::Importing) continue; // its result is here
            auto const picture = m_split->pictures.find(id);
            there.push_back({picture == m_split->pictures.end() ? 0 : picture->second.order, id, WorkOf(r.plan) - SplitMade(r), WorkOf(r.plan) - SplitArrived(r)});
            now.thereHas += r.stage == RemoteItem::Stage::Downloading ? 0 : 1;
        }
        std::sort(there.begin(), there.end(), [](There const& a, There const& b) { return a.order < b.order; });
        double const seconds = m_split->Seconds();
        double work = 0, coming = 0;
        std::vector<SplitPicture> waiting;
        for (There const& t : there)
        {
            work += t.work, coming += t.coming;
            // Also one that is there already: it gets a few ahead, which would leave this PC idle at the end.
            auto const stage = m_remoteItems.at(t.id).stage;
            if ((stage != RemoteItem::Stage::Waiting && stage != RemoteItem::Stage::Queued) || !SplitRetakes(t.id)) continue;
            if (waiting.empty() && m_split->pace.Arriving()) now.thereNext = m_split->pace.Left(work, coming, seconds);
            waiting.push_back({t.id, SplitSecondsHere(t.id)});
        }
        now.thereLeft = m_split->pace.Left(work, coming, seconds);
        bool taken = false;
        if (SplitTakesAll(waiting, now))
            for (auto p = waiting.rbegin(); p != waiting.rend(); ++p) taken = SplitTakesIt(p->id) || taken; // the rented GPU's next one last
        else if (uint64_t const id = SplitTake(waiting, now)) taken = SplitTakesIt(id);
        if (!taken && now.hereIdle) m_split->pace.HereIdle();
        return taken;
    }

    bool MainWindow::SplitTakesIt(uint64_t id)
    {
        size_t& letGo = ++m_split->letGo[id]; // before it is let go: then nothing may be thrown
        if (RemoteLetsGo(id)) return SplitAppend(id);
        if (--letGo == 0) m_split->letGo.erase(id); // its result is here already
        return false;
    }

    // Not when another model has been chosen since the click: that is what this PC would use, and the results would look different.
    bool MainWindow::SplitRetakes(uint64_t id) const
    {
        if (!SplitHere()) return false;
        auto const picture = m_split->pictures.find(id);
        return picture != m_split->pictures.end() && picture->second.setup->model == ModelText();
    }

    // This PC makes it, after what it has. False: its part of the run is over.
    bool MainWindow::SplitAppend(uint64_t id)
    {
        QueueItem* const item = m_queue.Find(id);
        if (!SplitHere() || !item || !m_pipeline.Append(id)) return false;
        if (std::find(m_runIds.begin(), m_runIds.end(), id) == m_runIds.end()) m_runIds.push_back(id);
        m_split->here.insert(id);
        item->state = ItemState::Waiting;
        item->error.clear();
        item->tileDone = 0;
        if (auto const picture = m_split->pictures.find(id); picture != m_split->pictures.end()) item->tileCount = static_cast<int32_t>(picture->second.plan.tiles);
        RefreshRow(id);
        return true;
    }

    bool MainWindow::SplitCanGoBack(uint64_t id)
    {
        if (!m_split || !m_remoteRunning || m_remoteStopping || m_remoteEnded || m_remoteClose.Closing() || !m_remote || m_remoteItems.contains(id)) return false;
        auto const picture = m_split->pictures.find(id);
        QueueItem const* const item = m_queue.Find(id);
        if (picture == m_split->pictures.end() || !item || picture->second.plan.refusal != PictureRefusal::None || m_split->failedThere.contains(id)) return false;
        return item->path == picture->second.setup->pictures.at(id).path && !TouchWanted(id) && !HeldPaid(id) && m_remote->State().taking;
    }

    // This PC's part ends before all is done, by a click or because it cannot go on: the rented GPU gets what is left of it, unless that ends too.
    // What it cannot make waits.
    void MainWindow::SplitGoesBack()
    {
        for (uint64_t const id : m_runIds)
        {
            QueueItem* const item = m_queue.Find(id);
            if (!item || (item->state != ItemState::Waiting && item->state != ItemState::Cancelled)) continue;
            Split::Picture picture;
            if (SplitCanGoBack(id)) picture = m_split->pictures.at(id);
            bool taken = false;
            try
            {
                taken = picture.setup && AddToRemote(picture.plan, *picture.setup);
            }
            catch (...) // no memory for it: it waits
            {
            }
            if (taken)
            {
                m_split->pictures.at(id).order = ++m_split->lastOrder;
                m_split->here.erase(id);
                item->state = ItemState::Waiting;
                RefreshRow(id);
            }
            else m_remoteGivenBack.insert(id); // the end says that some wait
        }
        if (!m_remoteRunning || m_remoteStopping || m_remoteEnded || m_remoteClose.Closing()) return;
        if (std::none_of(m_remoteItems.begin(), m_remoteItems.end(), [](auto const& entry) { return SplitMade(entry.second) < WorkOf(entry.second.plan); })) return;
        std::wstring text = MessageBar().IsOpen() ? std::wstring(MessageBar().Message()) : std::wstring(); // why this PC has stopped
        text += (text.empty() ? L"" : L" ") + std::wstring(Str(L"SplitGoesOnThere"));
        ShowMessage(hstring(text), InfoBarSeverity::Warning);
    }

    // After every event of the rented GPU, and every second: it may have given something back, or this PC may take one that it did not a moment ago.
    void MainWindow::SplitPump()
    {
        if (SplitHere() && m_split->loaded) PumpRun();
    }

    void MainWindow::SplitProgressHere(QueueItem const& item)
    {
        auto const picture = m_split->pictures.find(item.id);
        double const work = picture == m_split->pictures.end() || item.tileCount <= 0 ? 0 : WorkOf(picture->second.plan);
        if (work > 0) m_split->pace.Here(item.id, work * std::clamp(double(item.tileDone) / item.tileCount, 0.0, 1.0), m_split->Seconds());
        else m_split->pace.HereIdle(); // one that was not planned for a rented GPU, with a touch-up or too large: its tiles are not known here
    }

    void MainWindow::SplitProgress(uint64_t id, RemoteItem const& r)
    {
        using Stage = RemoteItem::Stage;
        double const now = m_split->Seconds();
        if (r.stage == Stage::Running || r.stage == Stage::Downloading || r.stage == Stage::Importing) m_split->pace.Progress(id, SplitMade(r), now);
        if (r.stage != Stage::Downloading && r.stage != Stage::Importing) return;
        bool const more = std::any_of(m_remoteItems.begin(), m_remoteItems.end(), [](auto const& entry) {
            RemoteItem const& other = entry.second;
            return other.stage != Stage::Importing && SplitMade(other) >= WorkOf(other.plan) && SplitArrived(other) < WorkOf(other.plan);
        });
        m_split->pace.Arrived(id, SplitArrived(r), now, more);
    }

    // ---- what is shown -----------------------------------------------------------------------------------------

    bool MainWindow::SplitBusyHere() const
    {
        return SplitHere() && std::any_of(m_runIds.begin(), m_runIds.end(), [this](uint64_t id) {
                   QueueItem const* const item = const_cast<Queue&>(m_queue).Find(id);
                   return item && Unfinished(item->state);
               });
    }

    // One line for this PC and one or two for the rented GPU; the bar is of all tiles.
    void MainWindow::UpdateSplitStatus()
    {
        if (!SplitHere() || m_closing || m_remoteClose.Closing()) return;
        ProgressCount const p = CountProgress(RunFiles(), m_runSizesPending);
        std::wstring here = m_split->loaded ? RunLine(p, 24, false) : std::wstring(Str(L"SplitLoading")); // the time left would be that of the pictures it has so far
        if (here.empty()) here = Str(SplitBusyHere() ? L"SplitNext" : L"SplitIdle");
        std::wstring text(StrF(L"SplitLineHere", {here})), tip;
        if (m_remoteRunning && m_remote)
        {
            RunState const state = m_remote->State();
            text += L"\n" + RemoteLineText(state, tip);
            if (std::wstring const cost = RemoteCostText(state); !cost.empty()) text += L"\n" + cost;
            if (!tip.empty()) tip = text + L"\n" + tip;
        }
        else text += L"\n" + m_split->there;
        SetRemoteStatus(text, tip);
        int64_t const total = p.total + m_remoteTiles;
        ShowProgress(p.done + RemoteTilesMade(), std::max<int64_t>(total, 1), !m_runSizesPending && total > 0);
    }

    // How this PC's share has ended, as FinishRun counts a run.
    void MainWindow::CountSplitHere()
    {
        m_split->good = m_split->all = 0;
        m_split->skipped = m_runSkipped;
        for (uint64_t const id : m_runIds)
        {
            QueueItem const* const item = m_queue.Find(id);
            if (!item || item->state == ItemState::Skipped || !m_split->here.contains(id)) continue; // the last: it went back
            ++m_split->all;
            m_split->good += !HeldPaid(id) && (item->state == ItemState::Saving || item->state == ItemState::Saved || item->state == ItemState::Finished);
        }
    }

    std::wstring MainWindow::SplitEndText(Split const& split)
    {
        std::wstring text(split.good == split.all ? StrF(L"SplitEndHere", {std::to_wstring(split.good)})
                                                  : StrF(L"SplitEndHereSome", {std::to_wstring(split.good), std::to_wstring(split.all)}));
        if (split.skipped) text = StrF(L"RunStatusSkipped", {text, std::to_wstring(split.skipped)});
        text += L".";
        return split.there.empty() ? text : text + L" " + split.there;
    }

    // The status line is as high as its longest text, so that the buttons do not move in a run: one line more for two at work.
    void MainWindow::SizeStatusLine()
    {
        bool const both = Ctx().settings.remote.upscaleOn == UpscaleOn::Both;
        RunStatusText().MaxLines(both ? 3 : 2);
        RunStatusText().Height(both ? 48 : 32);
    }
}
