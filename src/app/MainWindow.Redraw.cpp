// The Restore brush and "Small face fix" in the main window: which places of a photo are drawn again, when, and how they get into the picture. What is
// redrawn lies on the upscale as a layer (RedrawLayer.h), which goes with the operations after the model: no tile is another for it, and undo needs no
// graphics card. Three things are kept apart: what is wanted (RedrawWishOf), the layer for that (Version::redrawn, with the drawings there are), and the
// passes on the card for those that are missing (RedrawRun.h). SyncRedraw goes from one to the next; everybody asks that.
//
// At 4x the soft parts belong to it (SoftParts.h): of faces that are out of focus, and of strokes with "Soft". SoftRun.h makes them, after the strokes and
// before the small faces, for a face that lies in one is not rebuilt. What is known of them stays with the version (Version::soft).
#include "pch.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"
#include "MemoryCheck.h"
#include "RedrawLayer.h"
#include "RedrawRun.h"
#include "SoftRun.h"

#include <algorithm>

using namespace winrt;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    namespace
    {
        // SRUP_SOFT_TEST=fails: the soft parts cannot be made; lay-fails: they cannot be laid on. For tests of the window, as SRUP_TOUCH_TEST is (TouchTest.h).
        bool SoftTest(wchar_t const* which)
        {
#if SRUP_WINDOW_TESTS
            wchar_t value[16]{};
            return GetEnvironmentVariableW(L"SRUP_SOFT_TEST", value, DWORD(std::size(value))) < std::size(value) && !wcscmp(value, which);
#else
            return (void)which, false;
#endif
        }
    }

    // ---- what is wanted ----------------------------------------------------------------------------------------

    std::wstring MainWindow::StrokeWords(ItemWork const& w)
    {
        int32_t const asked = AskedScale(w); // the methods that are there go by it
        return std::to_wstring(FirstJob(w)->Id()) + L"|" + std::to_wstring(w.touch ? w.touch->key.redraw : 0) + (asked != FirstJob(w)->Grid().scale ? L" at " + std::to_wstring(asked) : std::wstring()) + L"|";
    }

    // "": nothing. Else in words that another layer would have others for: the job, the strokes, the faces, and what is known of the soft parts. `look`:
    // the faces are looked for if they are not known.
    std::wstring MainWindow::RedrawWishOf(uint64_t id, bool look)
    {
        QueueItem const* const item = m_queue.Find(id);
        auto const it = m_work.find(id);
        if (!item || item->kind != ItemKind::Picture || item->viewOnly || it == m_work.end() || !it->second.job || !it->second.input || !RedrawWorks()) return {};
        // A result of a rented GPU came as one picture: its tiles count as done, but there are none that a place could be fitted to (RedrawLayer::Ready).
        if (it->second.rented) return {};
        uint64_t const strokes = it->second.touch ? it->second.touch->key.redraw : 0;
        auto const faces = SmallFacesOf(id, look);
        bool const any = faces && !faces->windows.empty();
        auto const soft = SoftKnownOf(id, look);
        bool const asItWas = SoftLookOf(id, look) != nullptr;
        if (!strokes && !any && !asItWas && !(soft && soft->layer)) return {};
        std::wstring const wish = StrokeWords(it->second) + (asItWas ? L"as it was|" : L"") + std::to_wstring(reinterpret_cast<uintptr_t>(any ? faces.get() : nullptr)); // (the layer keeps them: no others get this address)
        return soft && (strokes || soft->layer) ? wish + L"|" + std::to_wstring(soft->number) : wish;
    }

    // What is to be soft: the heads that the photo was looked through for, and the strokes with Soft, as the layer for the strokes of now has them (before
    // there is one: none).
    SoftWish MainWindow::SoftWishOf(uint64_t id, bool look)
    {
        SoftWish out;
        QueueItem const* const item = m_queue.Find(id);
        auto const it = m_work.find(id);
        if (!item || item->kind != ItemKind::Picture || item->viewOnly || it == m_work.end() || !it->second.job || !it->second.input || it->second.rented) return out;
        ItemWork const& w = it->second;
        srup_grid const& g = FirstJob(w)->Grid();
        if (!SoftAt(AskedScale(w)) || !RedrawWorks()) return out;
        out.input = {uint32_t(g.width), uint32_t(g.height)};
        if (auto const faces = SmallFacesOf(id, look)) out.heads = faces->soft.heads, out.judged = faces->soft.judged;
        if (w.redrawn && w.redrawn->For().wish.starts_with(StrokeWords(w)))
            for (RedrawLayer::SoftOne const& s : w.redrawn->For().softStrokes)
                out.strokes.push_back({{}, {}, s.cells->hash});
        return out;
    }

    SoftStand MainWindow::SoftStandOf(uint64_t id, bool look)
    {
        SoftWish const wish = SoftWishOf(id, look);
        if (wish.heads.empty() && wish.strokes.empty()) return SoftStand::None;
        ItemWork const& w = m_work.at(id);
        return StandOf(w.soft.get(), *FirstJob(w), SoftWishText(*FirstJob(w), wish));
    }

    // (Until there is a layer for the strokes of now, it is not known whether one of them is with Soft: then what there is counts.)
    std::shared_ptr<SoftOutcome const> MainWindow::SoftKnownOf(uint64_t id, bool look)
    {
        auto const it = m_work.find(id);
        if (it == m_work.end() || !it->second.job || !it->second.soft || !it->second.soft->outcome || it->second.soft->job != FirstJob(it->second)->Id()) return nullptr;
        SoftWish const wish = SoftWishOf(id, look);
        ItemWork const& w = it->second;
        bool const open = w.touch && w.touch->key.redraw && !(w.redrawn && w.redrawn->For().wish.starts_with(StrokeWords(w)));
        return open || !wish.heads.empty() || !wish.strokes.empty() ? w.soft->outcome : nullptr;
    }

    std::shared_ptr<SoftLayer const> MainWindow::SoftLookOf(uint64_t id, bool look)
    {
        auto const it = m_work.find(id);
        if (it == m_work.end() || !it->second.softLook || !it->second.job || it->second.first || it->second.softLook->JobId() != it->second.job->Id()) return nullptr;
        SoftStand const stand = SoftStandOf(id, look);
        return stand == SoftStand::Due || stand == SoftStand::Waits ? it->second.softLook : nullptr;
    }

    // As long as tiles in view are to come it can still be more than what is known: that has nothing of a face with a tile missing beside it. But a new stroke
    // is only in that.
    void MainWindow::DropSoftLook(ItemWork& w, uint64_t id)
    {
        if (!w.softLook) return;
        SoftOutcome const* const known = w.soft && w.job && w.soft->job == w.job->Id() ? w.soft->outcome.get() : nullptr;
        bool const stays = known && !known->settled && !known->failed && w.softLook->JobId() == known->job &&
                           std::all_of(known->strokes.begin(), known->strokes.end(), [&](uint64_t h) {
                               auto const& has = w.softLook->Strokes();
                               return std::find(has.begin(), has.end(), h) != has.end();
                           }) &&
                           !SoftTilesFor(*w.soft, *w.job, [&](srup_rect const& r) { return FarFromView(id, *w.job, r) >= 0; }).empty();
        if (!stays) w.softLook = nullptr;
    }

    void MainWindow::LeaveSoftOut(uint64_t id)
    {
        ItemWork& w = m_work[id];
        if (w.soft) GiveBack(std::exchange(w.soft, nullptr));
        w.soft = std::make_shared<SoftKept>();
        w.softLook = nullptr;
        SoftFails(*w.soft, *FirstJob(w), DrawnWith(w), SoftWishOf(id, false));
        TouchNote("no memory for the soft parts");
    }

    std::wstring MainWindow::DrawnWith(ItemWork const& w) { return w.first ? FirstPassSettings(FirstBase(w)) : w.base; }

    // Whether the second pass of 16x was made with other detail than the first one's result has now.
    bool MainWindow::SecondStale(ItemWork& w)
    {
        if (!w.first || (w.middle ? w.middle : w.job)->IsPlanned() || w.secondOf == w.redrawn) return false;
        if (!RedrawLayer::Differ(w.secondOf.get(), w.redrawn.get(), *w.first).empty()) return true;
        w.secondOf = w.redrawn;
        return false;
    }

    // Whether other windows lie in soft parts than when they were looked through: the search goes over those that are drawn, so it is done again. (Else a stroke
    // with Soft that is taken back would leave other faces than before it.)
    bool MainWindow::CoveredElsewhere(ItemWork const& w)
    {
        if (!w.redrawn || !w.redrawn->Whole() || !w.faces.plan || w.redrawn->For().faces != w.faces.plan || !w.faces.plan->searched || !w.faces.covered || !w.faces.found) return false;
        return w.redrawn->Covered() != *w.faces.covered;
    }

    // Whether the finished upscale of a file still lacks something of it.
    bool MainWindow::RedrawLacks(uint64_t id, bool look)
    {
        auto const it = m_work.find(id);
        if (it == m_work.end() || !it->second.job) return false;
        ItemWork& w = it->second;
        if (IsUltra(w) && Whole(*w.job) && m_ultraRun != id) return false; // it is finished: never begun again by itself
        std::wstring const wish = RedrawWishOf(id, look);
        if (wish.empty() ? w.redrawn != nullptr : !w.redrawn || w.redrawn->For().wish != wish || !w.redrawn->Whole()) return true;
        if (SoftStand const soft = SoftStandOf(id, look); soft == SoftStand::Due || soft == SoftStand::Waits) return true;
        return SmallFacesWait(id, look) || CoveredElsewhere(w) || (w.redrawn && w.redrawn->FacesSettled()) || SecondStale(w);
    }

    // ---- the layer ---------------------------------------------------------------------------------------------

    // Takes what is redrawn of a file one step on, as far as that needs no graphics card, and says what comes next. Asked at every refresh.
    MainWindow::RedrawNext MainWindow::SyncRedraw(uint64_t id)
    {
        auto const it = m_work.find(id);
        if (m_closing || it == m_work.end() || !it->second.job) return RedrawNext::Nothing;
        ItemWork& w = it->second;
        if (JobWaits(w)) return RedrawNext::Comes; // of the photo as it is to be: OnJobHealed
        if (IsUltra(w) && Whole(*w.job) && m_ultraRun != id) return RedrawNext::Nothing;
        std::wstring const wish = RedrawWishOf(id);
        if (w.redrawMaking && w.redrawMaking->wish == wish) return RedrawNext::Comes;
        bool const making = std::exchange(w.redrawMaking, nullptr) != nullptr;
        if (wish.empty())
        {
            // (soft parts can be on their way without any layer: that comes when there is something in it)
            bool const drawing = m_redrawRun && m_redrawRun->item == id && !RedrawWaited(id) &&
                                 !(m_redrawRun->kind == RedrawKind::Soft && SoftStandOf(id) == SoftStand::Due);
            bool const had = making || drawing || w.redrawn;
            if (drawing) StopRedrawRun(id);
            if (w.redrawn) LayRedrawn(id, nullptr);
            if (id == m_current && !m_running)
            {
                if (had) RequestPreview();                      // 16x: the second pass waited for it
                if (had || w.faces.search) UpdateRunEstimate(); // the line spoke of it
            }
        }
        else if (!w.redrawn || w.redrawn->For().wish != wish)
        {
            if (w.redrawFailed == wish) return RedrawNext::Nothing;
            MakeLayer(id, w, wish);
            return RedrawNext::Comes;
        }
        if (!StrokesMissing(id).empty()) return RedrawNext::Draw;
        SoftStand const soft = SoftStandOf(id);
        if (soft == SoftStand::Due) return RedrawNext::Soft;
        if (w.redrawn && !w.redrawn->Whole()) return RedrawNext::Draw;
        if (soft == SoftStand::Waits) return RedrawNext::Nothing; // for tiles. What follows goes by the windows that lie in soft parts in the end
        if (auto const faces = w.redrawn ? w.redrawn->For().faces : nullptr; faces && !faces->searched)
        {
            if (!w.faces.search) w.faces.covered = w.redrawn->Covered();
            SmallFacesDrawn(id, faces, w.redrawn->Faces()); // (one that is under way is not begun again)
            return RedrawNext::Comes;
        }
        if (CoveredElsewhere(w))
        {
            w.faces.plan = std::make_shared<SmallFaces const>(FacesOf(*w.faces.found, w.faces.plan->input, w.faces.scale, w.faces.blurred));
            w.faces.covered.reset();
            MakeLayer(id, w, RedrawWishOf(id));
            return RedrawNext::Comes;
        }
        if (SmallFacesWait(id)) return RedrawNext::Comes; // SmallFacesChanged
        if (std::optional<SmallFaces> settled = w.redrawn ? w.redrawn->FacesSettled() : std::nullopt) // the same drawings, and no pass on the card
        {
            w.faces.plan = std::make_shared<SmallFaces const>(std::move(*settled));
            MakeLayer(id, w, RedrawWishOf(id));
            return RedrawNext::Comes;
        }
        if (MayRenewSecond(m_running, id == m_runItem, m_runRequest != 0) && SecondStale(w) && w.redrawFailed != wish) RenewSecond(id);
        return RedrawNext::Nothing;
    }

    // On a worker thread, with the drawings that are known: then OnLayerMade.
    void MainWindow::MakeLayer(uint64_t id, ItemWork& w, std::wstring const& wish)
    {
        auto const making = std::make_shared<ItemWork::RedrawMaking>();
        making->wish = wish;
        w.redrawMaking = making;
        RedrawAsk ask;
        if (w.touch && w.touch->key.redraw) ask.actions = w.touch->touch.actions;
        if (auto faces = SmallFacesOf(id); faces && !faces->windows.empty()) ask.faces = std::move(faces);
        ask.settings = DrawnWith(w);
        ask.wish = wish;
        ask.asked = AskedScale(w);
        ask.soft = SoftKnownOf(id);
        ask.look = SoftLookOf(id);
        ask.card = m_softCard;
        [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher, uint64_t id, std::shared_ptr<ItemWork::RedrawMaking> making,
           std::shared_ptr<EngineJob> job, RedrawAsk ask, std::shared_ptr<RedrawLayer const> before, std::shared_ptr<RedrawStore> store, EngineImage source,
           EngineImage input, UpscaleOptions options, PictureMeasures measures) -> fire_and_forget {
            co_await resume_background();
            EngineApi const& api = Ctx().engine;
            std::shared_ptr<RedrawLayer const> layer;
            std::vector<TouchActionPtr> tooLarge;
            try
            {
                ask.place = PlaceOf(api, SourceOf(api, source, input, options, measures, nullptr));
                layer = LayerFor(*job, ask, before.get(), *store, &tooLarge);
            }
            catch (std::bad_alloc const&)
            {
                layer = nullptr;
            }
            dispatcher.TryEnqueue([weak, id, making, layer, tooLarge = std::move(tooLarge)] {
                if (auto self = weak.get()) self->OnLayerMade(id, making, layer, tooLarge);
            });
        }(get_weak(), DispatcherQueue(), id, making, FirstJob(w), std::move(ask), w.redrawn, m_redrawStore, w.source, w.input, w.options, w.measures);
    }

    void MainWindow::OnLayerMade(uint64_t id, std::shared_ptr<ItemWork::RedrawMaking> const& making, std::shared_ptr<RedrawLayer const> layer,
                                 std::vector<TouchActionPtr> const& tooLarge)
    {
        auto const it = m_work.find(id);
        if (m_closing || it == m_work.end() || it->second.redrawMaking != making) return; // another one is wanted by now
        it->second.redrawMaking = nullptr;
        if (!layer)
        {
            EngineError e;
            e.status = SRUP_E_HOST_OUT_OF_MEMORY;
            return RedrawFails(id, making->wish, e);
        }
        LayRedrawn(id, std::move(layer), true);
        for (TouchActionPtr const& stroke : tooLarge)
            if (id == m_current && m_tooLargeTold.insert(stroke->hash).second) ShowMessage(Str(L"MsgRedrawTooLarge"), InfoBarSeverity::Warning);
        GoOnRedraw(id);
    }

    // `goesOn`: GoOnRedraw comes next, and shows it unless it is settled first.
    void MainWindow::LayRedrawn(uint64_t id, std::shared_ptr<RedrawLayer const> layer, bool goesOn)
    {
        bool const none = !layer;
        m_work[id].redrawn = std::move(layer);
        if (id == m_current && !goesOn) ShowRedrawn();
        if (none) m_redrawStore->Trim(RedrawStore::kMost); // while the layer had them, they did not count
    }

    // The job is another one, and the layer for it a moment away: what is on screen stays until then, or the detail would go and come.
    bool MainWindow::LayerComes(ItemWork const& w)
    {
        return w.redrawMaking && w.redrawn && !w.first && w.job && w.redrawn->JobId() != w.job->Id();
    }

    // 16x: the second pass is to be made again, of the first one's result with the detail it has now.
    void MainWindow::RenewSecond(uint64_t id)
    {
        ItemWork& w = m_work[id];
        EngineError none;
        Version passes = w;
        if (w.middle && !w.middle->IsPlanned()) passes.middleBefore = w.middle;
        if (!PlanPasses(passes, w.first, none, w.job.get())) // no memory, told from outside of here
        {
            w.redrawFailed = RedrawWishOf(id);
            DispatcherQueue().TryEnqueue([weak = get_weak(), id, wish = *w.redrawFailed] {
                EngineError e;
                e.status = SRUP_E_HOST_OUT_OF_MEMORY;
                if (auto self = weak.get(); self && !self->m_closing) self->RedrawFails(id, wish, e);
            });
            return;
        }
        if (m_previewItem == id) StopPreview();
        if (!w.job->IsPlanned())
        {
            w.before = w.job; // its tiles that come out the same are taken over
            if (id == m_current) StepAfter(*w.before, *w.before, *passes.job, {});
        }
        w.job = passes.job;
        w.middle = passes.middle;
        w.middleBefore = passes.middleBefore;
        w.firstView = nullptr;
        w.second = nullptr;
        w.secondFailed = false; // (`secondOf` stays that of `before`: MakeSecond compares it)
        if (QueueItem* const item = m_queue.Find(id))
        {
            item->tileCount = TileCount(w);
            item->tileDone = TilesHeld(w);
        }
        if (id == m_current && !m_running) RequestPreview();
    }

    // ---- the drawings ------------------------------------------------------------------------------------------

    // The layer, or the small faces, are others than before: on with it, for whoever waits, or for the preview.
    void MainWindow::GoOnRedraw(uint64_t id)
    {
        if (m_closing) return;
        if (id == m_current) SyncAfter();
        if (RedrawWaited(id)) StepRedraw(id);
        if (!RedrawWaited(id) && id == m_current && !m_running) // (also when it was told just now: 16x goes on with its second pass)
        {
            UpdatePreview();
            if (!m_previewRequest && !m_previewDue) ResyncComplete(id);
        }
        if (m_running) UpdateRunProgress();
        else UpdateRunEstimate();
        UpdateUpscaleUi();
    }

    // The next step of a file, with the graphics card.
    void MainWindow::StepRedraw(uint64_t id)
    {
        RedrawNext const next = SyncRedraw(id);
        bool const waited = RedrawWaited(id);
        auto const now = m_work.find(id);
        // Another model was chosen during the run: the card would draw with that one, or it cannot redraw at all. (The run's file is made again: OnRunDone.)
        if (waited && next != RedrawNext::Comes && now != m_work.end() && now->second.job &&
            AnswerFor(next == RedrawNext::Draw || next == RedrawNext::Soft, OfThisModel(now->second), RedrawWorks(), RedrawOfOtherModel(id, now->second)) == RedrawAnswer::OtherModel)
        {
            EngineError e;
            e.status = SRUP_E_INTERNAL;
            e.message = "another model was chosen";
            e.touchUp = true;
            StopRedrawRun(id);
            return TellRedraw(id, e);
        }
        if (next == RedrawNext::Nothing)
        {
            StopRedrawRun(id); // what it draws is not wanted any more
            if (!waited) return;
            EngineError e;
            if (auto const it = m_work.find(id); it != m_work.end() && it->second.job && SecondStale(it->second)) // it cannot be made again now (SyncRedraw):
            {                                                                                                    // "all is there" would be asked about for ever
                e.status = SRUP_E_INTERNAL;
                e.message = "the second pass has to be made again";
            }
            else if (SoftStandOf(id) == SoftStand::Waits) // (whoever waits has every tile, so there is nothing to wait for)
            {
                e.status = SRUP_E_INTERNAL;
                e.message = "tiles are missing under a soft part";
            }
            TellRedraw(id, e);
            return;
        }
        if (next == RedrawNext::Soft) return StartSoft(id);
        if (next != RedrawNext::Draw) return;
        ItemWork const& w = m_work[id];
        if (waited || w.redrawFailed != w.redrawn->For().wish) StartRedraw(id, RedrawsAll(id));
    }

    // `then` runs once everything is there (RedrawLacks), or was cancelled or failed. With the model loaded.
    void MainWindow::WithRedraw(uint64_t id, std::function<void(EngineError const&)> then, bool ofRun)
    {
        RedrawWaiter waiter{id, nullptr, {}, ofRun, std::move(then)};
        if (auto const it = m_work.find(id); it != m_work.end() && it->second.job)
        {
            it->second.redrawFailed.reset();
            waiter.job = FirstJob(it->second);
            waiter.settings = it->second.base;
        }
        m_redrawWaiters.Add(std::move(waiter));
        StepRedraw(id);
        UpdateUpscaleUi(); // Cancel
    }

    // The places of the layer that have no drawing yet, those in view or `all`: the strokes in their order; then the faces in view, the nearest to its middle
    // first; then the others.
    std::vector<size_t> MainWindow::RedrawMissing(uint64_t id, bool all) const
    {
        auto const it = m_work.find(id);
        if (it == m_work.end() || !it->second.job || !it->second.redrawn) return {};
        auto const& pieces = it->second.redrawn->Pieces();
        std::vector<std::pair<double, size_t>> found;
        for (size_t i = 0; i < pieces.size(); ++i)
        {
            if (!pieces[i].Missing()) continue;
            // One that is cut from the upscale itself waits until that is there.
            auto const& tiles = it->second.redrawn->TilesOf(i);
            if (pieces[i].place->upscaled && FirstJob(it->second)->Grid().scale == kSourceScale &&
                !std::all_of(tiles.begin(), tiles.end(), [&](int32_t t) { return FirstJob(it->second)->TileDone(t); }))
                continue;
            double const away = FarFromView(id, *FirstJob(it->second), it->second.redrawn->Reach(i));
            if (all || away >= 0) found.push_back({pieces[i].stroke ? -1 : away < 0 ? 1e18 : away, i});
        }
        std::sort(found.begin(), found.end());
        std::vector<size_t> out;
        for (auto const& [away, i] : found) out.push_back(i);
        return out;
    }

    std::vector<size_t> MainWindow::StrokesMissing(uint64_t id) const
    {
        std::vector<size_t> out = RedrawMissing(id, RedrawsAll(id));
        std::erase_if(out, [&](size_t i) { return !m_work.at(id).redrawn->Pieces()[i].stroke; });
        return out;
    }

    bool MainWindow::RedrawsAll(uint64_t id) const
    {
        auto const it = m_work.find(id);
        return RedrawWaited(id) || (it != m_work.end() && it->second.first);
    }

    // Whether the card is this file's now. If it is, what is under way there ends (one that waits, or the same file with something more urgent).
    bool MainWindow::TakesTurn(uint64_t id)
    {
        if (!RedrawWaited(id) && PreviewPaused()) return false;
        uint64_t const drawn = m_redrawRun ? m_redrawRun->item : 0;
        if (!m_redrawWaiters.GivesWay(drawn, id)) // NextRedraw comes back to it
        {
            m_redrawOwed = m_redrawOwed || !RedrawWaited(id);
            return false;
        }
        if (drawn && drawn != id) m_redrawOwed = true; // the photo shown, as nobody waits for it
        m_redrawRun = nullptr;
        if (m_redrawer) m_redrawer->Cancel();
        if (m_softRun) m_softRun->Cancel();
        return true;
    }

    // Has them drawn: the strokes, or when all of them are there the faces. Never two requests at once.
    void MainWindow::StartRedraw(uint64_t id, bool all)
    {
        if (!m_redrawer) return;
        ItemWork& w = m_work[id];
        auto const layer = w.redrawn;
        auto const& pieces = layer->Pieces();
        std::vector<size_t> wanted = RedrawMissing(id, all);
        if (wanted.empty()) return RedrawWaited(id) ? void() : StopRedrawRun(id); // what is drawn is not in view any more
        bool const strokes = pieces[wanted.front()].stroke != 0; // (they come first)
        std::erase_if(wanted, [&](size_t i) { return (pieces[i].stroke != 0) != strokes; });
        RedrawKind const kind = strokes ? RedrawKind::Strokes : RedrawKind::Faces;
        // One under way goes on as long as all it still has to draw is wanted; what is wanted beside that comes after it. But a stroke waits for nothing else.
        if (m_redrawRun && m_redrawRun->item == id && m_redrawRun->kind == kind &&
            std::all_of(m_redrawRun->left.begin(), m_redrawRun->left.end(), [&](RedrawKey const& key) {
                return std::any_of(wanted.begin(), wanted.end(), [&](size_t i) { return pieces[i].key == key; });
            }))
            return;
        if (!TakesTurn(id)) return;

        auto const run = std::make_shared<RedrawRun>();
        run->kind = kind;
        run->item = id;
        run->job = FirstJob(w);
        run->wish = layer->For().wish;
        run->total = !all ? wanted.size() : size_t(std::count_if(pieces.begin(), pieces.end(), [&](RedrawLayer::Piece const& p) {
            return (p.stroke != 0) == strokes && !p.place->covered;
        }));
        Redrawer::Request request;
        request.job = run->job;
        request.settings = DrawnWith(w);
        request.tilePipeline = Ctx().settings.tilePipeline;
        for (size_t const i : wanted)
        {
            RedrawLayer::Piece const& p = pieces[i];
            run->left.push_back(p.key);
            if (std::find(run->keys.begin(), run->keys.end(), p.key) != run->keys.end()) continue;
            run->keys.push_back(p.key);
            request.places.push_back({.cut = p.place->cut, .method = p.place->method, .found = p.place->Found(), .upscaled = p.place->upscaled, .key = p.key});
        }
        Redrawer::Callbacks callbacks; // (its end is told by a posted call, which can come when the window is gone)
        callbacks.cut = [weak = get_weak(), run](size_t place, RedrawnCutPtr const& cut) {
            if (auto self = weak.get()) self->OnRedrawn(run, place, cut);
        };
        callbacks.done = [weak = get_weak(), run](EngineError const& e, std::vector<size_t> const& failed) {
            if (auto self = weak.get()) self->OnRedrawEnded(run, e, failed);
        };
        m_redrawRun = run;
        m_redrawer->Start(std::move(request), std::move(callbacks));
        if (!m_running) UpdateRunEstimate();
    }

    // `cut`: nullptr when that place could not be drawn.
    void MainWindow::OnRedrawn(std::shared_ptr<RedrawRun> const& run, size_t place, RedrawnCutPtr const& cut)
    {
        if (m_closing || run != m_redrawRun) return;
        RedrawKey const& key = run->keys[place];
        std::erase(run->left, key);
        if (auto const it = m_work.find(run->item); it != m_work.end() && it->second.redrawn)
        {
            auto layer = it->second.redrawn; // it can be another one than was asked for: its places are drawn all the same
            for (size_t i = 0; i < layer->Pieces().size(); ++i)
                if (RedrawLayer::Piece const& p = layer->Pieces()[i]; !p.drawn && p.key == key) layer = std::make_shared<RedrawLayer const>(*layer, i, cut);
            if (layer != it->second.redrawn)
            {
                it->second.redrawn = std::move(layer);
                if (run->item == m_current) run->kind == RedrawKind::Strokes || run->left.empty() ? ShowRedrawn() : ShowRedrawnSoon();
            }
            TouchNote((cut ? "a place is redrawn, " : "a place cannot be redrawn, ") + std::to_string(run->left.size()) + " to come");
        }
        if (m_running) UpdateRunProgress();
        else UpdateRunEstimate();
    }

    void MainWindow::OnRedrawEnded(std::shared_ptr<RedrawRun> const& run, EngineError const& ended, std::vector<size_t> const& failed)
    {
        if (m_closing || run != m_redrawRun) return; // replaced or stopped
        for (size_t const place : failed) OnRedrawn(run, place, nullptr); // the file goes on without them, and says so (RedrawNote)
        if (!failed.empty()) TouchNote("a place could not be drawn: " + ended.message);
        m_redrawRun = nullptr;
        NextRedraw();
        EngineError e = failed.empty() ? ended : EngineError{};
        if (e.Ok() && !run->left.empty()) // never the same request over and over
        {
            e.status = SRUP_E_INTERNAL;
            e.message = "a place was not drawn";
        }
        if (!e.Ok()) return RedrawFails(run->item, run->wish, e);
        RefreshModelMemory();
        GoOnRedraw(run->item);
    }

    void MainWindow::RedrawFails(uint64_t id, std::wstring const& wish, EngineError e)
    {
        e.touchUp = true;
        bool const quiet = e.Cancelled() || e.noModel;
        if (auto const it = m_work.find(id); it != m_work.end() && !quiet) it->second.redrawFailed = wish; // not again by itself
        if (!RedrawWaited(id) && !quiet) ShowMessage(ColoringErrorText(e), InfoBarSeverity::Error);
        TellRedraw(id, e);
        if (id == m_current && !quiet)
        {
            SyncAfter();
            if (!m_running) UpdatePreview(); // 16x goes on without it
        }
        UpdateRunEstimate();
        UpdateUpscaleUi();
    }

    // The soft parts of a file, as far as the tiles that are there allow, and without a model as far as nothing has to be made.
    void MainWindow::StartSoft(uint64_t id)
    {
        ItemWork& w = m_work[id];
        if (!m_softRun || !OfThisModel(w)) return; // (whoever waits has been told: StepRedraw)
        auto const job = FirstJob(w);
        SoftRun::Request request;
        request.wish = SoftWishOf(id, true);
        std::wstring const words = SoftWishText(*job, request.wish);
        if (m_redrawRun && m_redrawRun->item == id && m_redrawRun->kind == RedrawKind::Soft && m_redrawRun->wish == words) return; // it goes on
        if (!TakesTurn(id)) return;
        if (HostMemory const m = ReadHostMemory(); !RedrawWaited(id) && m.total && m.free < SoftToCome(id)) // (whoever waits has seen to that: RoomForSecond)
        {
            LeaveSoftOut(id);
            DispatcherQueue().TryEnqueue([weak = get_weak(), id] {
                if (auto self = weak.get()) self->GoOnRedraw(id);
            });
            return;
        }
        if (!w.soft) w.soft = std::make_shared<SoftKept>();
        else if (w.soft->job != job->Id() && w.soft.use_count() > 1) w.soft = SoftOwn(*w.soft); // an earlier version still has the job before
        if (!request.wish.strokes.empty())
            for (RedrawLayer::SoftOne const& s : w.redrawn->For().softStrokes) request.cells.push_back(s.cells);

        auto const run = std::make_shared<RedrawRun>();
        run->kind = RedrawKind::Soft;
        run->item = id;
        run->job = job;
        run->wish = words;
        request.job = job;
        request.settings = DrawnWith(w);
        request.kept = w.soft;
        request.device = SoftTest(L"fails") ? 99 : ColorizeDevice();
        if (Adapters::Entry const* const adapter = job->UpscaleAdapter().empty() || !m_adapters ? nullptr : m_adapters->Find(job->UpscaleAdapter()))
            request.adapterScales = adapter->info.scales, request.upscaleAdapter = adapter->path;
        request.tilePipeline = Ctx().settings.tilePipeline;
        if (SoftTest(L"lay-fails")) m_softCard->failsForTests = true;
        SoftRun::Callbacks callbacks; // (its end is told by a posted call, which can come when the window is gone)
        callbacks.progress = [weak = get_weak(), run](int32_t done, int32_t total) {
            auto const self = weak.get();
            if (!self || self->m_closing || run != self->m_redrawRun) return;
            run->tiles = size_t(std::max(done, 0));
            run->total = size_t(std::max(total, 0));
            if (self->m_running) self->UpdateRunProgress();
            else self->UpdateRunEstimate();
        };
        callbacks.done = [weak = get_weak(), run](SoftEnd end, EngineError const& e) {
            if (auto self = weak.get()) self->OnSoftEnded(run, end, e);
        };
        m_redrawRun = run;
        m_softRun->Start(std::move(request), std::move(callbacks));
        if (m_running) UpdateRunProgress();
        else UpdateRunEstimate();
    }

    void MainWindow::OnSoftEnded(std::shared_ptr<RedrawRun> const& run, SoftEnd end, EngineError const& ended)
    {
        if (m_closing || run != m_redrawRun) return; // replaced or stopped
        m_redrawRun = nullptr;
        NextRedraw();
        TouchNote("soft parts: " + std::to_string(run->tiles) + " tiles made at 2x" + (end == SoftEnd::Done ? "" : ", " + (ended.message.empty() ? std::string("cancelled") : ended.message)));
        if (ended.noModel) m_softNeedsModel = run->wish;
        if (end != SoftEnd::Cancelled) // failed too: the picture goes on without them, and the status line says so (RedrawNote)
        {
            if (auto const it = m_work.find(run->item); it != m_work.end()) DropSoftLook(it->second, run->item);
            RefreshModelMemory();
            return GoOnRedraw(run->item);
        }
        if (ended.status == SRUP_E_DEVICE_LOST) // nothing on the card can be used any more
        {
            auto const gone = [weak = get_weak()] {
                auto self = weak.get();
                if (!self || self->m_closing) return;
                self->m_modelState = ModelState::NotLoaded;
                self->m_loadedModel.clear();
                self->UpdateModelUi();
            };
            if (m_engine && m_softCard->Lost()) m_engine->DeviceLost(gone); // else the engine has noticed it itself, in a run, and has let go of the card
            else gone();
        }
        EngineError e = ended;
        e.touchUp = true;
        if (!RedrawWaited(run->item) && !e.Cancelled() && !e.noModel) ShowMessage(ColoringErrorText(e), InfoBarSeverity::Error);
        TellRedraw(run->item, e);
        UpdateRunEstimate();
        UpdateUpscaleUi();
    }

    // Not even a processor could lay them on: from now on the picture is one without any. The windows that lay in them are drawn then, so whoever composes goes
    // on by RedrawLacks.
    bool MainWindow::SoftBreaks(uint64_t id, uint64_t job)
    {
        auto const it = m_work.find(id);
        if (it == m_work.end() || !it->second.job || FirstJob(it->second)->Id() != job) return false;
        ItemWork& w = it->second;
        if (!w.soft || w.soft->job != job || !w.soft->outcome || w.soft->outcome->failed) return true; // somebody else has told it
        if (m_redrawRun && m_redrawRun->kind == RedrawKind::Soft) StopRedrawRun(id);
        GiveBack(std::make_shared<SoftKept>(SoftBroke(*w.soft)));
        w.softLook = nullptr;
        w.redrawn = nullptr; // (its drawings are in the store) or it would be tried again until there is another
        TouchNote("the soft parts could not be laid on");
        return true;
    }

    void MainWindow::OnSoftNotLaid(uint64_t id, uint64_t job, uint64_t generation)
    {
        if (m_closing || !SoftBreaks(id, job)) return;
        if (id == m_current && generation == m_afterGeneration->load()) m_afterSignature.clear(); // parts of what is on screen are missing: all of it anew
        GoOnRedraw(id);
    }

    bool MainWindow::RedrawWaited(uint64_t id) const { return m_redrawWaiters.Waited(id); }

    void MainWindow::TellRedraw(uint64_t id, EngineError const& e)
    {
        for (RedrawWaiter const& w : m_redrawWaiters.Take([&](RedrawWaiter const& w) { return !id || w.item == id; }))
            if (w.then) w.then(e);
    }

    // The files that are waited for take their turns, in the order they came; then the photo shown. Posted: whoever has freed the card is not done yet.
    void MainWindow::NextRedraw()
    {
        if (std::exchange(m_redrawNextDue, true)) return;
        DispatcherQueue().TryEnqueue([weak = get_weak()] {
            auto const self = weak.get();
            if (!self) return;
            self->m_redrawNextDue = false;
            if (self->m_closing) return;
            for (uint64_t const id : self->m_redrawWaiters.Items())
                if (!self->m_redrawRun && self->RedrawWaited(id)) self->StepRedraw(id);
            if (!self->m_redrawRun && !self->m_running && std::exchange(self->m_redrawOwed, false)) self->RequestPreview(); // (after a run it is asked for)
        });
    }

    // The passes on the card for this file, or whichever are under way (0). What was drawn stays.
    void MainWindow::StopRedrawRun(uint64_t id)
    {
        if (!m_redrawRun || (id && m_redrawRun->item != id)) return;
        m_redrawRun = nullptr;
        if (m_redrawer) m_redrawer->Cancel(); // (only one of the two has anything)
        if (m_softRun) m_softRun->Cancel();
        NextRedraw();
    }

    // The same, and who waits hears that it was cancelled.
    void MainWindow::StopRedraw(uint64_t id)
    {
        StopRedrawRun(id);
        EngineError cancelled;
        cancelled.status = SRUP_CANCELLED;
        TellRedraw(id, cancelled);
    }

    void MainWindow::CancelRedraws(bool ofRun)
    {
        EngineError cancelled;
        cancelled.status = SRUP_CANCELLED;
        for (RedrawWaiter const& w : m_redrawWaiters.Take([&](RedrawWaiter const& w) { return w.ofRun == ofRun; }))
            if (w.then) w.then(cancelled);
    }

    void MainWindow::EndRedrawOfRun()
    {
        CancelRedraws(true);
        if (m_redrawRun && !RedrawWaited(m_redrawRun->item)) StopRedrawRun(0);
        NextRedraw();
    }

    // The settings are others: what is under way for a job that is gone.
    void MainWindow::DropStaleRedraws()
    {
        auto const jobOf = [&](uint64_t id) {
            auto const it = m_work.find(id);
            return it != m_work.end() && it->second.job ? FirstJob(it->second) : nullptr;
        };
        std::vector<uint64_t> stale;
        for (RedrawWaiter const& w : m_redrawWaiters.All())
            if (auto const job = jobOf(w.item); w.Gone(job, job ? m_work.at(w.item).base : std::wstring())) stale.push_back(w.item);
        if (auto const job = m_redrawRun ? jobOf(m_redrawRun->item) : nullptr; m_redrawRun && (!job || job != m_redrawRun->job)) stale.push_back(m_redrawRun->item);
        for (uint64_t const id : stale) StopRedraw(id);
        if (m_redrawer)
            m_redrawer->DropBeside([&](uint64_t job) { return std::any_of(m_work.begin(), m_work.end(), [&](auto const& w) { return w.second.job && FirstJob(w.second)->Id() == job; }); });
    }

    // ---- the picture shown -------------------------------------------------------------------------------------

    // How far a part of a job's result is from the middle of the view, in its pixels; negative: nothing of it is in view.
    double MainWindow::FarFromView(uint64_t id, EngineJob const& job, srup_rect const& r) const
    {
        if (id != m_current || !HasImage(m_view) || m_view.zoom <= 0) return -1;
        srup_grid const& g = job.Grid();
        double const zx = m_view.zoom * m_view.imageW / g.output_width, zy = m_view.zoom * m_view.imageH / g.output_height;
        double const x0 = -m_view.ox / zx, y0 = -m_view.oy / zy, x1 = (m_view.viewW - m_view.ox) / zx, y1 = (m_view.viewH - m_view.oy) / zy;
        if (r.x >= x1 || r.x + r.width <= x0 || r.y >= y1 || r.y + r.height <= y0) return -1;
        return std::hypot(r.x + r.width / 2.0 - (x0 + x1) / 2, r.y + r.height / 2.0 - (y0 + y1) / 2);
    }

    // The tiles that a place in view waits for and that are not in view themselves: it is laid on once all around it is there. Soft parts the same.
    void MainWindow::TilesForRedraw(uint64_t id, std::vector<int32_t>& wanted)
    {
        auto const it = m_work.find(id);
        if (it == m_work.end() || it->second.first) return;
        if (SoftStandOf(id, false) == SoftStand::Waits)
            for (int32_t const t : SoftTilesFor(*it->second.soft, *it->second.job, [&](srup_rect const& r) { return FarFromView(id, *it->second.job, r) >= 0; }))
                if (std::find(wanted.begin(), wanted.end(), t) == wanted.end()) wanted.push_back(t);
        if (!it->second.redrawn || it->second.redrawn->JobId() != it->second.job->Id()) return;
        RedrawLayer const& layer = *it->second.redrawn;
        for (size_t i = 0; i < layer.Pieces().size(); ++i)
        {
            if (layer.Pieces()[i].failed || FarFromView(id, *it->second.job, layer.Reach(i)) < 0) continue;
            for (int32_t const t : layer.TilesOf(i))
                if (!it->second.job->TileDone(t) && std::find(wanted.begin(), wanted.end(), t) == wanted.end()) wanted.push_back(t);
        }
    }

    // The "after" side gets what the layer has become since that was composed last. (16x has it in its tiles.)
    void MainWindow::ShowRedrawn()
    {
        auto const it = m_work.find(m_current);
        if (it == m_work.end() || !it->second.job || it->second.key != JobKey() || JobWaits(it->second) || LayerComes(it->second)) return;
        auto const now = it->second.first ? nullptr : it->second.redrawn;
        if (m_redrawnTimer) m_redrawnTimer.Stop(); // with all there is by now
        if (now == m_redrawnShown) return;
        // One that is looked through or settled next, a moment away: composing it would keep that one waiting, and after a touch-up the faces of the second
        // search would go and come again.
        if (auto const faces = now ? now->For().faces : nullptr;
            faces && now->Whole() && (it->second.redrawMaking || it->second.faces.search) && (!faces->searched || now->FacesSettled()))
            return;
        // First: with other operations by now, the side on screen is put away (KeepSide), and that with what it really has.
        DrawLayers();
        SyncAfterTiles();
        if (now == m_redrawnShown) return;
        std::vector<srup_rect> changed = RedrawLayer::Differ(m_redrawnShown.get(), now.get(), *it->second.job);
        m_redrawnShown = now;
        ComposeAfter(m_current, std::move(changed), true);
    }

    // Small faces come several in a second, for many seconds. Each alone would have its surroundings composed and laid anew, where the next one lies too.
    void MainWindow::ShowRedrawnSoon()
    {
        if (!m_redrawnTimer)
        {
            m_redrawnTimer = DispatcherQueue().CreateTimer();
            m_redrawnTimer.Interval(std::chrono::seconds(1));
            m_redrawnTimer.IsRepeating(false);
            m_redrawnTimer.Tick([weak = get_weak()](auto const&, auto const&) {
                auto const self = weak.get();
                if (!self || self->m_closing) return;
                if (self->m_slider.held || self->PhotoMoves()) self->ShowRedrawnSoon(); // not under a hand
                else self->ShowRedrawn();
            });
        }
        if (!m_redrawnTimer.IsRunning()) m_redrawnTimer.Start();
    }

    // Tells the viewer which strokes have their new detail on the "after" side: they need no mask there.
    void MainWindow::ShowLaid()
    {
        TouchStatePtr const touch = ShownTouch();
        if (m_laid.empty() && !(touch && touch->key.redraw)) return;
        std::vector<uint64_t> now;
        auto const it = m_work.find(m_current);
        if (!m_after) // nothing is there
        {
        }
        else if (it == m_work.end() || !it->second.job) // shown from its file
        {
            TouchStatePtr saved;
            if (QueueItem const* const item = m_queue.Find(m_current); item && SavedShows(*item, &saved) && saved)
                for (TouchActionPtr const& a : saved->touch.actions)
                    if (a->tool == TouchTool::Redraw) now.push_back(a->hash);
        }
        else
        {
            ItemWork const& w = it->second;
            if (JobWaits(w) || w.key != JobKey() || LayerComes(w) || (w.before && w.job->IsPlanned())) return; // what was there stays for now
            auto const layer = !w.first ? w.redrawn : w.job->IsPlanned() ? nullptr : w.secondOf;
            auto const over = [&](srup_rect const& r) { // 16x: whether the second pass has all its tiles where this part of the first one's result lies
                srup_grid const& g = w.job->Grid();
                double const by = double(g.output_width) / std::max(1, w.first->Grid().output_width);
                for (int32_t t = 0; t < g.tile_count; ++t)
                {
                    srup_tile_info info{};
                    info.size = sizeof(info);
                    if (w.job->TileDone(t) || Ctx().engine.srup_grid_tile(&g, t, 0, &info) != SRUP_OK) continue;
                    srup_rect const& v = info.visible;
                    if (v.x < (r.x + r.width) * by && r.x * by < v.x + v.width && v.y < (r.y + r.height) * by && r.y * by < v.y + v.height) return false;
                }
                return true;
            };
            auto const lies = [&](size_t i) { // on the job whose tiles are shown; or it could not be drawn, and nothing is to come there
                bool const failed = layer->Pieces()[i].failed;
                if (!w.first && failed) return std::all_of(layer->TilesOf(i).begin(), layer->TilesOf(i).end(), [&](int32_t t) { return w.job->TileDone(t); });
                if (!w.first) return layer->Ready(*w.job, i);
                return over(layer->Reach(i)) && (failed || layer->Pieces()[i].drawn);
            };
            if (layer)
                for (uint64_t const stroke : layer->For().strokes)
                {
                    bool all = true;
                    for (size_t i = 0; all && i < layer->Pieces().size(); ++i) all = layer->Pieces()[i].stroke != stroke || lies(i);
                    // (while something is being composed, only those that were there before are on screen for sure)
                    if (all && (m_patchesDue == 0 || std::find(m_laid.begin(), m_laid.end(), stroke) != m_laid.end())) now.push_back(stroke);
                }
            if (layer)
                for (RedrawLayer::SoftOne const& s : layer->For().softStrokes)
                {
                    PixelRect const& c = s.cells->cells; // of 2 x 2 pixels of the photo
                    if (s.laid && (!w.first || over({c.x * 8, c.y * 8, c.w * 8, c.h * 8})) && (m_patchesDue == 0 || std::find(m_laid.begin(), m_laid.end(), s.stroke) != m_laid.end()))
                        now.push_back(s.stroke);
                }
            auto const known = [&](uint64_t stroke) {
                RedrawLayer::Of const& of = layer->For();
                return std::find(of.strokes.begin(), of.strokes.end(), stroke) != of.strokes.end() ||
                       std::any_of(of.softStrokes.begin(), of.softStrokes.end(), [&](RedrawLayer::SoftOne const& s) { return s.stroke == stroke; });
            };
            // Nor is anything to come for those that are left out: the mask would lie on the finished picture for ever.
            std::wstring const wish = RedrawWishOf(m_current, false);
            bool const none = StrokesLeftOut(w) || (!wish.empty() && w.redrawFailed == wish);
            if (w.touch && (none || (layer && layer->For().wish == wish)))
                for (TouchActionPtr const& a : w.touch->touch.actions)
                    if (a->tool == TouchTool::Redraw && (none || !known(a->hash)))
                        now.push_back(a->hash);
        }
        m_laid = now;
        RepaintTouch(m_veil.Laid(std::move(now)));
    }

    // ---- the status line ---------------------------------------------------------------------------------------

    // What is under way for a file; "": nothing. `name`: in a run.
    std::wstring MainWindow::RedrawText(uint64_t id, std::wstring const& name)
    {
        if (m_redrawRun && m_redrawRun->item == id)
        {
            RedrawRun const& run = *m_redrawRun;
            std::wstring const total = std::to_wstring(run.total), now = std::to_wstring(std::min(run.total, run.Done() + 1));
            if (run.kind == RedrawKind::Soft && !run.total) // the photo is measured, or what was made
                return name.empty() ? std::wstring(Str(L"SoftFacesLooking")) : std::wstring(StrF(L"RunStatusSoftLooking", {name}));
            if (run.kind == RedrawKind::Soft) return std::wstring(name.empty() ? StrF(L"SoftFacesDrawing", {now, total}) : StrF(L"RunStatusSoftFaces", {name, now, total}));
            bool const faces = run.kind == RedrawKind::Faces;
            if (name.empty()) return std::wstring(StrF(faces ? L"SmallFacesDrawing" : L"RedrawPlaces", {now, total}));
            return std::wstring(StrF(faces ? L"RunStatusSmallFaces" : L"RunStatusRedrawPlaces", {name, now, total}));
        }
        auto const it = m_work.find(id);
        if (it == m_work.end() || !it->second.faces.search || !WantsSmallFaces(id)) return {};
        if (!m_running && !m_previewHeld.empty() && !RedrawWaited(id)) return {}; // cancelled: nothing follows from it
        return name.empty() ? std::wstring(Str(L"SmallFacesLooking")) : std::wstring(StrF(L"RunStatusFindingFaces", {name}));
    }

    // Outside a run, when no tiles are under way: the progress of the picture shown, or of the one that a Save as waits for. false: there is none.
    bool MainWindow::RedrawProgress()
    {
        if (m_previewRequest) return false;
        std::wstring text = RedrawText(m_redrawRun ? m_redrawRun->item : m_current, {});
        size_t done = m_redrawRun ? m_redrawRun->Done() : 0, total = m_redrawRun ? m_redrawRun->total : 0;
        int32_t tiles = 0;
        if (text.empty() && m_previewDue && TilesUnderView(nullptr, &tiles) == tiles) // in a moment: another stroke may follow (PreviewPaused)
        {
            auto const it = m_work.find(m_current);
            std::vector<size_t> const all = RedrawMissing(m_current, it != m_work.end() && it->second.first), strokes = StrokesMissing(m_current);
            std::vector<size_t> const& missing = strokes.empty() ? all : strokes;
            total = missing.size();
            if (total) text = StrF(it->second.redrawn->Pieces()[missing.front()].stroke ? L"RedrawPlaces" : L"SmallFacesDrawing", {L"1", std::to_wstring(total)});
        }
        if (text.empty()) return false;
        if (total) ShowProgress(int64_t(done), int64_t(total), true);
        else ClearProgress();
        RunStatusText().Text(text);
        return true;
    }

    bool MainWindow::RedrawComes()
    {
        auto const it = m_work.find(m_current);
        if (!m_previewHeld.empty() || m_ejected || m_modelState != ModelState::Loaded || it == m_work.end()) return false;
        return it->second.redrawMaking || (it->second.faces.search && WantsSmallFaces(m_current));
    }

    bool MainWindow::StrokesLeftOut(ItemWork const& w) { return w.touch && w.touch->key.redraw && !RedrawWorks(); }

    bool MainWindow::OfThisModel(ItemWork const& w) const { return w.base.starts_with(Ctx().settings.model + L"|"); }

    bool MainWindow::RedrawOfOtherModel(uint64_t id, ItemWork const& w)
    {
        if (OfThisModel(w)) return false;
        QueueItem const* const item = m_queue.Find(id);
        // (Heads that were looked at and turned out not to be soft are nothing to draw.)
        SoftOutcome const* const known = w.soft && w.soft->job == FirstJob(w)->Id() ? w.soft->outcome.get() : nullptr;
        bool const sharp = known && known->settled && !known->layer;
        bool const faces = item && item->kind == ItemKind::Picture && OptionsFor(id).smallFaces && SmallFacesHere(id) &&
                           !(w.faces.plan && w.faces.plan->heads.empty() && (w.faces.plan->soft.heads.empty() || sharp || !SoftAt(AskedScale(w))));
        if (!faces && !(w.touch && w.touch->key.redraw)) return false;
        auto const& models = m_catalog.transformers;
        return RedrawWorks() || std::any_of(models.begin(), models.end(), [&](ModelFile const& of) { return of.info.variant == SRUP_VARIANT_4B && w.base.starts_with(of.path + L"|"); });
    }

    // What is to be said of a finished picture: how many small faces were rebuilt, or that there are none, and what could not be drawn. "": nothing.
    std::wstring MainWindow::RedrawNote(uint64_t id, ItemWork const& w)
    {
        if (StrokesLeftOut(w)) return RedrawOff().first;
        RedrawLayer const* const layer = w.redrawn.get();
        std::wstring out;
        auto const add = [&](hstring const& text) { out += (out.empty() ? L"" : L" ") + std::wstring(text); };
        std::vector<SoftHead> const* const kept = layer ? layer->SoftHeads() : nullptr;
        SoftStand const soft = SoftStandOf(id, false);
        bool const softFails = soft == SoftStand::Failed;
        if (w.faces.failed && WantsSmallFaces(id)) add(Str(L"SmallFacesFailed"));
        // (Or the switch would seem to do nothing.)
        else if (auto const faces = SmallFacesOf(id, false); faces && faces->searched && faces->heads.empty() && !kept && (soft == SoftStand::None || soft == SoftStand::Settled)) add(Str(L"SmallFacesNone"));
        if (softFails) add(Str(L"SoftFacesFailed"));
        if (kept) add(kept->size() == 1 ? Str(L"SoftFacesDoneOne") : StrF(L"SoftFacesDone", {std::to_wstring(kept->size())}));
        if (!layer || !layer->Whole())
        {
            if (std::wstring const wish = RedrawWishOf(id, false); !wish.empty() && w.redrawFailed == wish) add(Str(L"RedrawStopped"));
            return out;
        }
        if (size_t const n = layer->FacesRebuilt()) add(layer->OfCrowd(true) ? Str(L"SmallFacesCrowd") : n == 1 ? Str(L"SmallFacesDoneOne") : StrF(L"SmallFacesDone", {std::to_wstring(n)}));
        if (size_t const n = layer->FacesLeft(); n && !(layer->OfCrowd(true) && layer->FacesRebuilt())) add(layer->OfCrowd(false) ? Str(L"SmallFacesLeftSome") : n == 1 ? Str(L"SmallFacesLeftOne") : StrF(L"SmallFacesLeft", {std::to_wstring(n)}));
        if (kRestoreTool && layer->PlacesOutOfFocus()) add(Str(L"RedrawOutOfFocus"));
        if (size_t const failed = layer->Failed()) add(StrF(L"RedrawFailedPlaces", {std::to_wstring(failed), std::to_wstring(layer->Pieces().size())}));
        if (size_t const n = layer->For().tooLarge) add(n == 1 ? Str(L"RedrawTooLargeOne") : StrF(L"RedrawTooLarge", {std::to_wstring(n)}));
        if (size_t const off = layer->For().off; off && !ClearAt(AskedScale(w))) add(off == 1 ? Str(L"RedrawScaleOffOne") : StrF(L"RedrawScaleOff", {std::to_wstring(off)}));
        else if (off) add(off == 1 ? Str(L"RedrawSoftOffOne") : StrF(L"RedrawSoftOff", {std::to_wstring(off)}));
        return out;
    }
}
