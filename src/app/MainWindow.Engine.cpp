// The window's side of the engine: srupengine.dll loaded off the UI thread at startup, the Engine object that owns
// every GPU call, the model list (UI design 7), the model loaded in the background, Eject (3.2), and what the window
// says about all of it.
#include "pch.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"
#include "EngineBridge.h"
#include "CrashLog.h"
#include "MemoryCheck.h"
#include "TileJoin.h"
#if SRUP_HAVE_VIDEO_MODULE
#include "video/F0Processor.h"
#endif

#include <thread>

#include <shlobj_core.h>

#include <filesystem>

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    void MainWindow::StartEngine()
    {
        // The engine's callbacks would reach a window that is going away: stop it while XAML still exists. The
        // destructor cancels what runs, unloads the model and waits (the engine's cancel latency, tens of ms).
        Closed([this](auto const&, auto const&) {
            m_closing = true;
            ShowWindow(m_hwnd, SW_HIDE); // gone at once, whatever still has to stop
            if (m_forward) // before the waits below: another start would wait for its answer
            {
                SetWindowLongPtrW(m_forward, GWLP_USERDATA, 0);
                DestroyWindow(m_forward);
                m_forward = nullptr;
            }
            StopVideosForClose(); // a video job writes what it has in hand and stays to be continued
            // Results of a rented GPU are paid for: those being written are finished, ten minutes at most.
            for (int i = 0; i < 30000 && m_paidWriters->load() > 0; ++i) Sleep(20);
            // Any other result still being written is given up, not waited for: its unfinished file goes with the program (image_write.h,
            // gone_with_the_program). For those just finished TakeWritten does not come any more.
            for (auto const& write : m_writesPending)
                try
                {
                    if (write.second) write.second();
                }
                catch (...)
                {
                }
            m_videoEngine->store(nullptr);
            SetTaskbarIdentity(false);
            if (m_running) SetThreadExecutionState(ES_CONTINUOUS);
            if (m_remoteTimer) m_remoteTimer.Stop();
            if (m_remotePlanStop) m_remotePlanStop->store(true);
            m_remote.reset(); // before the engine. No machine is there by now (RequestClose), or it is noted for the next start
            ++*m_afterGeneration; // what is being composed ends with the parts in hand
            m_composer.reset();
            m_softRun.reset(); // these two have requests on the engine
            m_redrawer.reset();
            m_engine.reset();
            m_fillWorker.reset();
            m_downloader.reset(); // stops the transfer; its .part stays for the next start
            m_modelsListener = nullptr;
            RemovePastedFiles();
            EndCrashLog(); // a clean exit
        });

        // Crash log on in the settings, but the program's folder could not be written at start (App.xaml.cpp): said once.
        if (!Ctx().crashLogRefused.empty())
            DispatcherQueue().TryEnqueue([weak = get_weak()] {
                if (auto self = weak.get(); self && !self->m_closing)
                    self->ShowMessage(StrF(L"MsgCrashLogOff", {CrashLogFolderText(Ctx().homeDir), Ctx().crashLogRefused}), InfoBarSeverity::Warning);
            });

        // A start before this one that did not close (a crash, or ended from outside): noted in the log, and said once
        // when Windows recorded a crash for it. Reads the Windows event log: off the UI thread. What such a start had
        // pasted is deleted.
        [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher) -> fire_and_forget {
            co_await resume_background();
            RemoveForgottenPastes();
            if (ReviewEarlierEnds() == 0) co_return;
            dispatcher.TryEnqueue([weak] {
                auto self = weak.get();
                if (!self || self->m_closing) return;
                self->ShowStartNote(std::wstring(Str(L"MsgCrashedLastTime")), true);
            });
        }(get_weak(), DispatcherQueue());

        // Loading a 70 MB library takes a moment and touches the disk: not on the UI thread.
        [](weak_ref<MainWindow> weak, std::wstring folder, Microsoft::UI::Dispatching::DispatcherQueue dispatcher) -> fire_and_forget {
            co_await resume_background();
            auto api = std::make_shared<EngineApi>();
            std::wstring detail;
            ApiLoad const result = LoadEngineApi(folder, *api, detail);
            dispatcher.TryEnqueue([weak, api, result, detail] {
                if (auto self = weak.get()) self->OnEngineApiLoaded(api, result, detail);
            });
        }(get_weak(), Ctx().exeDir, DispatcherQueue());
    }

    void MainWindow::OnEngineApiLoaded(std::shared_ptr<EngineApi> api, ApiLoad result, std::wstring detail)
    {
        // Files from the command line open once the engine's record reader is there (or known to be missing), so that
        // a single result restores its settings as when dropped.
        DispatcherQueue().TryEnqueue([weak = get_weak()] {
            if (auto self = weak.get()) self->OpenCommandLineFiles();
        });
        if (!m_closing) SetupRemote(); // whatever became of the engine: destroying a rented GPU needs none
        switch (result)
        {
        case ApiLoad::Ok:
        {
            Ctx().engine = *api;
            RefreshGpus();
            auto dispatcher = DispatcherQueue();
            Engine::Post const post = [dispatcher](std::function<void()> fn) { dispatcher.TryEnqueue(std::move(fn)); };
            m_engine = std::make_unique<Engine>(Ctx().engine, post);
            m_redrawer = std::make_unique<Redrawer>(*m_engine, post, m_redrawStore);
            m_softCard = std::make_shared<SoftCard>();
            JoinOn(m_softCard);
#if SRUP_HAVE_VIDEO_MODULE
            srup_video::g_join = JoinTiles;
#endif
            m_softRun = std::make_unique<SoftRun>(*m_engine, post, m_softCard);
            // A lost graphics device unloads the model by itself, in a run, a preview or a video's frame: it is loaded no more,
            // and Upscale loads it again.
            m_engine->StateChanged = [this](Engine::State state) {
                if (state != Engine::State::Empty || m_modelState != ModelState::Loaded || m_closing) return;
                m_modelState = ModelState::NotLoaded;
                m_loadedModel.clear();
                UpdateModelUi();
            };
            SetEngineBridge(Ctx().engine); // the video module's frame function calls the engine by name
            m_videoEngine->store(m_engine.get());
            m_composer = std::make_unique<SerialWorker>();
            LoadColorModels();
            OutputDebugStringW((L"SRUpscale: engine " + std::wstring(to_hstring(Ctx().engine.srup_engine_version())) + L" loaded\n").c_str());
            SetCrashLogEngine(Ctx().engine.srup_engine_version());
            RescanModels(true); // then the selected model loads in the background, now or with the first file (LoadsByItself)
            return;
        }
        case ApiLoad::Missing:
            m_engineProblemTitle = Str(L"EngineMissingTitle");
            m_engineProblem = Str(L"EngineMissingMessage");
            break;
        case ApiLoad::Unusable:
            m_engineProblemTitle = Str(L"EngineUnusableTitle");
            m_engineProblem = StrF(L"EngineUnusableMessage", {detail});
            break;
        case ApiLoad::WrongVersion:
            m_engineProblemTitle = Str(L"EngineUnusableTitle");
            m_engineProblem = StrF(L"EngineVersionMessage", {detail, std::to_wstring(SRUP_API_VERSION)});
            break;
        }
        m_modelState = ModelState::NoEngine;
        UpdateModelUi();
    }

    // ---- the model list ----------------------------------------------------------------------------------------

    // After the Settings dialog, and at startup: the list again, then the selected model loaded unless ejected or not
    // needed yet (LoadsByItself).
    void MainWindow::RefreshModelList()
    {
        if (!m_engine)
        {
            UpdateModelUi();
            return;
        }
        RescanModels(true);
    }

    // Identifies the files of the models folder off the UI thread (a few MiB read per new file).
    // `quiet`: the list is looked at again (the drop-down opened, the Settings dialog asked) and the window does not
    // say "looking for models" meanwhile.
    void MainWindow::RescanModels(bool loadAfter, bool quiet)
    {
        if (!m_engine) return;
        loadAfter = m_scanLoads = loadAfter || (m_scanPending && m_scanLoads);
        uint64_t const scan = ++m_scan;
        m_scanPending = true;
        if (!quiet && m_modelState != ModelState::Loading && m_modelState != ModelState::Loaded && m_modelState != ModelState::Ejected)
            m_modelState = ModelState::Scanning;
        if (!quiet) UpdateModelUi();
        auto const& s = Ctx().settings;
        // The application's own models folder is made when it is missing (at startup, Default, "Use the program's models
        // folder", Scan again); a folder chosen elsewhere never is (AppContext::EnsureDefaultModelsFolder).
        std::wstring const folder = Ctx().ModelsFolder();
        std::wstring createError = Ctx().IsDefaultModelsFolder(folder) ? Ctx().EnsureDefaultModelsFolder() : std::wstring();
        [](weak_ref<MainWindow> weak, std::shared_ptr<IdentifyCache> cache, std::wstring folder, std::wstring vaeFolder, bool manual,
           std::wstring createError, bool loadAfter, uint64_t scan, Microsoft::UI::Dispatching::DispatcherQueue dispatcher) -> fire_and_forget {
            co_await resume_background();
            auto catalog = std::make_shared<ModelCatalog>(ScanModels(Ctx().engine, *cache, folder, vaeFolder, manual));
            if (catalog->folderMissing) catalog->createError = std::move(createError);
            dispatcher.TryEnqueue([weak, catalog, loadAfter, scan] {
                if (auto self = weak.get(); self && scan == self->m_scan) self->OnModelsScanned(std::move(*catalog), loadAfter);
            });
        }(get_weak(), m_identify, folder, Ctx().ResolvedPath(s.vaeFolder), s.vaeFolderManual, std::move(createError), loadAfter, scan,
          DispatcherQueue());
    }

    void MainWindow::OnModelsScanned(ModelCatalog catalog, bool loadAfter)
    {
        std::wstring const keyBefore = JobKey();
        SettleSteps();
        m_catalog = std::move(catalog);
        auto& s = Ctx().settings;
        if (!s.vaeFolderManual && !m_catalog.vaeFolder.empty() && s.vaeFolder != Ctx().StoredPath(m_catalog.vaeFolder))
        {
            s.vaeFolder = Ctx().StoredPath(m_catalog.vaeFolder); // settled: not searched again (UI design 7)
            Ctx().Save();
        }

        m_scanPending = false;
        SettleHidden();
        RebuildModelCombo();
        if (ModelFile const* m = SelectedModel()) s.model = m->path;

        if (m_modelState == ModelState::Scanning) m_modelState = ModelState::NotLoaded;
        CheckScaleForModel();
        if (Ctx().settings.options.trueSize) UpdateSizesText(); // not with every model
        UpdateColorUi(); // the signals go by the model
        UpdateModelUi();
        // Video rows name their job's model as the list does, and estimate with the chosen one.
        if (std::any_of(m_queue.Items().begin(), m_queue.Items().end(), [](QueueItem const& q) { return q.kind == ItemKind::Video; }))
        {
            ReestimateVideos();
            RefreshQueueRows();
            UpdateSizesText();
            UpdateVideoUi(); // the Videos group's line on what a started job keeps names the model too
        }
        RenewSelectionModel(); // its folder is looked at whenever the models folder is
        NotifyModelsListener(true); // the dialog shows the folders too, which the drop-down does not
        RenewSteps(); // nobody chose what the scan has set
        // A dropped result that came in during the scan: its settings, and the model it names, now (before loading,
        // so that a different recorded model is not loaded first and then replaced).
        if (uint64_t const id = std::exchange(m_restoreAfterScan, 0); id != 0) ApplyDroppedSettings(id, std::exchange(m_restoreAfterScanUndo, std::nullopt));
        if (std::exchange(m_loadAfterScan, false) && !m_running) loadAfter = true; // a run has seen to its model itself
        if (loadAfter && !m_ejected && LoadsByItself()) LoadSelectedModel();
        else LoadForFiles(); // those that came in during the scan
        // TAEF1 found (its download done) or gone with Fast VAE on: the tiles made with the other VAE are not used again.
        if (JobKey() != keyBefore) OnJobOptionsChanged();
    }

    ModelFile const* MainWindow::SelectedModel() const
    {
        int32_t const i = const_cast<MainWindow*>(this)->ModelCombo().SelectedIndex();
        if (i < 0 || i >= static_cast<int32_t>(m_catalog.transformers.size())) return nullptr;
        return &m_catalog.transformers[i];
    }

    void MainWindow::OnModelChanged(IInspectable const&, SelectionChangedEventArgs const&)
    {
        if (m_loading) return;
        int32_t const index = ModelCombo().SelectedIndex();
        if (index >= static_cast<int32_t>(m_catalog.transformers.size()))
        {
            // A command (UI design 7): it never stays selected, and it runs only when chosen in the open list (a
            // click or Enter), never when the arrow keys pass over it in the closed box.
            auto item = ModelCombo().SelectedItem().try_as<ComboBoxItem>();
            std::wstring const tag = item && item.Tag() ? std::wstring(unbox_value_or<hstring>(item.Tag(), L"")) : std::wstring();
            bool const run = m_comboOpen;
            DispatcherQueue().TryEnqueue([weak = get_weak(), tag, run] {
                auto self = weak.get();
                if (!self) return;
                self->m_loading = true;
                self->ModelCombo().SelectedIndex(self->m_comboIndex);
                self->m_loading = false;
                if (run) self->RunModelCommand(tag);
            });
            return;
        }
        m_comboIndex = index;
        ModelFile const* m = SelectedModel();
        if (!m) return;
        Ctx().settings.model = m->path;
        if (m_adapters) m_adapters->UseModel(ModelForAdapters());
        CheckScaleForModel();
        StopColoring([](ColorRun const& c) { return !c.ofRun; }); // of upscales the old model made
        if (!m_running) StopRedraw(0);
        else
        {
            StopRedrawRun(0); // the new model must not go on with it; the run hears of that (StepRedraw)
            CancelRedraws(false);
        }
        UpdateColorUi(); // the signals go by the model
        RenewTrueSize();
        SwitchVersion(m_current); // what the model chosen now had made of the picture is there again
        // Switching is an unload and a load (UI design 10.1).
        if (!m_ejected && LoadsByItself()) LoadSelectedModel();
        else
        {
            if (m_modelState == ModelState::Failed) m_modelState = ModelState::NotLoaded; // that was the model chosen before
            UpdateModelUi();
        }
        SyncAfter();
        UpdateRunEstimate();
        NoteStep();
    }

    // The scales a checkpoint supports: generation A files have no 1x. A saved choice the model lacks becomes 2x, and
    // the status line says so (UI design 3.3).
    void MainWindow::CheckScaleForModel()
    {
        ModelFile const* m = SelectedModel();
        m_scaleNote.clear();
        auto& o = Ctx().settings.options;
        if (m && !SupportsScale(m->info, 4)) o.twice = false;
        UpdateScaleButtons(); // enabled as the model allows (and not at all in Auto)
        if (m && !SupportsScale(m->info, o.scale))
        {
            if (!Asked(!Ctx().settings.advanced).scaleAuto) m_scaleNote = StrF(L"ModelScaleFallback", {std::to_wstring(o.scale) + L"x"});
            o.scale = 2;
            UpdateScaleButtons();
            UpdateResizeUi();
        }
    }

    // ---- loading -----------------------------------------------------------------------------------------------

    // Whether the model is loaded without being asked for (Upscale and Eject ask). With Settings > Advanced > "Load the
    // model on demand" only once there is a file in the list, or for one that is on the graphics card already. While upscaling is
    // on a rented GPU this PC's card is left alone: only for one that is on it already, so that it is always the one chosen, and for
    // videos, which run here.
    bool MainWindow::LoadsByItself() const
    {
        if (m_modelState == ModelState::Loaded || m_modelState == ModelState::Loading) return true;
        if (Ctx().settings.remote.upscaleOn == UpscaleOn::RentedGpu) return m_videoRunning && m_videoBackend && m_videoBackend->NeedsModel();
        return !Ctx().settings.loadOnDemand || !m_queue.Items().empty();
    }

    // Files have come into the list: the model that waited for them. During a scan of the models OnModelsScanned does it.
    void MainWindow::LoadForFiles()
    {
        if (Ctx().settings.loadOnDemand && m_modelState == ModelState::NotLoaded && !m_ejected && !m_scanPending && !m_queue.Items().empty() && LoadsByItself())
            LoadSelectedModel();
    }

    // Loads the selected model unless it is loaded or loading. `then` (if set) runs when the model is ready (true) or
    // cannot be (false).
    void MainWindow::LoadSelectedModel(std::function<void(bool)> then)
    {
        if (then)
        {
            auto previous = std::move(m_afterLoad);
            m_afterLoad = [previous, then](bool ok) {
                if (previous) previous(ok);
                then(ok);
            };
        }
        auto finish = [this](bool ok) {
            if (auto fn = std::move(m_afterLoad)) fn(ok);
        };
        ModelFile const* m = SelectedModel();
        if (!m_engine || !m || m_catalog.vae.path.empty())
        {
            UpdateModelUi();
            finish(false);
            return;
        }
        std::wstring const vae = ActiveVae().path;
        bool const fused = Ctx().settings.int8Fused;
        VaePrecision const vaePrecision = Ctx().settings.vaePrecision;
        // The cards the model goes on: the chosen ones that are still there (Gpus.h). A different choice than the
        // model was loaded with unloads it and loads it again on the new cards.
        RefreshGpus();
        GpuChoice const gpus = ChosenGpus();
        m_gpuNote = {};
        if (gpus.dropped)
        {
            std::wstring const names = CardList(gpus.devices);
            m_gpuNote = names.empty() ? Str(L"ModelGpuMissing") : hstring(std::wstring(Str(L"ModelGpuMissing")) + L" " + std::wstring(StrF(L"ModelGpuUsing", {names})));
        }
        if (m_modelState == ModelState::Loaded && SamePath(m_loadedModel, m->path) && SamePath(m_loadedVae, vae) && m_loadedFused == fused &&
            m_loadedVaePrecision == vaePrecision && m_loadedDevices == gpus.devices)
        {
            finish(true);
            return;
        }
        if (m_modelState == ModelState::Loading && SamePath(m_loadingModel, m->path) && SamePath(m_loadingVae, vae) && m_loadingFused == fused &&
            m_loadingVaePrecision == vaePrecision && m_loadingDevices == gpus.devices)
            return; // `then` waits

        if (m_modelState == ModelState::Loading) m_engine->Cancel(m_loadRequest);
        m_ejected = false;
        EjectButton().IsChecked(false);
        m_modelState = ModelState::Loading;
        m_loadProgress = 0;
        m_loadingModel = m->path;
        m_loadingVae = vae;
        m_loadingFused = fused;
        m_loadingVaePrecision = vaePrecision;
        m_loadingDevices = gpus.devices;
        m_loadedModel.clear();
        m_loadedVae.clear();
        m_modelProblem.clear();
        UpdateModelUi();
        // On its way to a card the model takes as much memory as its file has bytes: room for that first.
        std::error_code unknown;
        if (auto const bytes = std::filesystem::file_size(m->path, unknown); !unknown) TrimVersions(uint64_t(bytes) * std::max<size_t>(1, gpus.devices.size()));

        Engine::LoadOptions options;
        options.transformer = m->path;
        options.vae = vae;
        options.int8 = Ctx().settings.int8Fused ? SRUP_INT8_DEFAULT : SRUP_INT8_DEQUANT;
        options.vaePrecision = vaePrecision == VaePrecision::Bf16 ? SRUP_VAE_BF16 : SRUP_VAE_FP16;
        options.devices = gpus.devices;
        auto request = std::make_shared<uint64_t>(0);
        std::wstring const model = m->path;
        bool const bf16 = m->info.precision == SRUP_PRECISION_BF16;
        Engine::LoadCallbacks callbacks;
        callbacks.progress = [this, request](double p) {
            if (*request != m_loadRequest) return;
            m_loadProgress = p;
            UpdateModelStatus();
        };
        callbacks.done = [this, request, model, vae, bf16](EngineError const& e) { OnModelLoaded(*request, e, model, vae, bf16); };
        *request = m_engine->Load(std::move(options), std::move(callbacks));
        m_loadRequest = *request;
    }

    void MainWindow::OnModelLoaded(uint64_t request, EngineError const& e, std::wstring const& model, std::wstring const& vae, bool bf16)
    {
        if (request != m_loadRequest || m_closing) return; // replaced by a later load
        bool ok = false;
        if (e.Ok())
        {
            m_modelState = ModelState::Loaded;
            m_loadedModel = model;
            m_loadedVae = vae;
            m_loadedFused = m_loadingFused;
            m_loadedVaePrecision = m_loadingVaePrecision;
            m_loadedDevices = m_loadingDevices;
            m_modelVram = 0;
            m_modelDevices.clear();
            ok = true;
            // From now on the card joins the tiles, and does the other work on finished pictures. Making the handle waits for the card.
            std::thread([card = m_softCard, device = ColorizeDevice(), releases = m_softCard->Releases()] { card->Open(device, releases); }).detach();
            RefreshModelMemory();
            ReestimateVideos(); // a video's estimate is the speed measured with this model
        }
        else if (e.Cancelled())
        {
            m_modelState = m_ejected ? ModelState::Ejected : ModelState::NotLoaded;
        }
        else
        {
            m_modelState = ModelState::Failed;
            if (e.status == SRUP_E_DEVICE_OUT_OF_MEMORY)
            {
                m_modelProblem = Str(L"ModelProblemMemory");
                std::wstring text = std::wstring(StrF(L"MsgModelNoMemory", {FormatBytes(e.neededBytes), FormatBytes(e.freeBytes), bf16 ? Str(L"MsgTryInt8") : hstring()}));
                // With several cards the engine's message says which one could not hold the models.
                if (m_loadingDevices.size() > 1 && !e.message.empty()) text += L" (" + std::wstring(to_hstring(e.message)) + L")";
                ShowMessage(hstring(text), InfoBarSeverity::Error);
            }
            else if (e.status == SRUP_E_HOST_OUT_OF_MEMORY)
            {
                // The system's memory, not the card's: the engine refuses before CUDA is called (engine API 8f0d083).
                m_modelProblem = Str(L"ModelProblemHostMemory");
                ShowMessage(Str(L"MsgHostMemory"), InfoBarSeverity::Error);
            }
            else
            {
                m_modelProblem = to_hstring(e.message);
                ShowMessage(StrF(L"MsgModelLoadFailed", {std::wstring(to_hstring(e.message))}), InfoBarSeverity::Error);
            }
        }
        UpdateModelUi();
        if (auto fn = std::move(m_afterLoad)) fn(ok);
        if (ok) OnModelReady();
    }

    // The model's share of the graphics card's memory, for the status line.
    void MainWindow::RefreshModelMemory()
    {
        if (!m_engine) return;
        m_engine->QueryMemory([weak = get_weak()](ModelMemory const& m, EngineError const& e) {
            auto self = weak.get();
            if (!self || !e.Ok() || self->m_modelState != ModelState::Loaded) return;
            self->m_modelVram = m.total.weights + m.total.scratch;
            self->m_modelDevices = m.devices;
            self->UpdateModelStatus();
        });
    }

    // ---- the graphics cards ------------------------------------------------------------------------------------

    void MainWindow::RefreshGpus() { m_gpus = ListGpus(Ctx().engine); }

    GpuChoice MainWindow::ChosenGpus() const { return ResolveGpus(Ctx().settings.gpus, m_gpus); }

    // A card's name for the status line, "RTX 5060 Ti"; "GPU 1" when the engine did not list it.
    std::wstring MainWindow::CardName(int32_t device) const
    {
        for (auto const& g : m_gpus)
            if (g.index == device) return FromUtf8(ShortGpuName(g.name));
        return L"GPU " + std::to_wstring(device);
    }

    // "RTX 5060 Ti + RTX 4060 Ti"
    std::wstring MainWindow::CardList(std::vector<int32_t> const& devices) const
    {
        std::wstring s;
        for (int32_t d : devices) s += (s.empty() ? L"" : L" + ") + CardName(d);
        return s;
    }

    // "Loaded, 11.2 GB on the graphics card" on a PC with one card (as it always was); with several cards in the PC the
    // cards used are named, and with several used each one's share is given: "Loaded, 11.2 GB + 11.2 GB on A + B".
    std::wstring MainWindow::LoadedStatusText() const
    {
        bool const several = m_gpus.size() > 1 || m_loadedDevices.size() > 1;
        if (!several) return m_modelVram ? std::wstring(StrF(L"ModelStatusLoaded", {FormatBytes(m_modelVram)})) : std::wstring(Str(L"ModelStatusLoadedPlain"));
        std::vector<int32_t> cards = m_loadedDevices;
        if (cards.empty()) cards.push_back(0);
        if (!m_modelVram) return std::wstring(StrF(L"ModelStatusLoadedOnCards", {CardList(cards)}));
        std::wstring memory = FormatBytes(m_modelVram);
        if (m_modelDevices.size() > 1)
        {
            memory.clear();
            cards.clear();
            for (auto const& d : m_modelDevices)
            {
                memory += (memory.empty() ? L"" : L" + ") + FormatBytes(d.memory.weights + d.memory.scratch);
                cards.push_back(d.device);
            }
        }
        return std::wstring(StrF(L"ModelStatusLoadedOn", {memory, CardList(cards)}));
    }

    // Eject (UI design 3.2) is a toggle: pressed, the model and the CUDA context are freed and preview tiles pause;
    // pressed again (or Upscale), the model loads. Disabled during a run.
    void MainWindow::OnEjectClick(IInspectable const&, RoutedEventArgs const&)
    {
        bool const eject = EjectButton().IsChecked().GetBoolean();
        if (!m_engine)
        {
            EjectButton().IsChecked(false);
            return;
        }
        if (eject)
        {
            m_ejected = true;
            m_afterLoad = nullptr;
            StopPreview();
            m_previewHeld.clear(); // with the model loaded again it goes on
            StopColoring();
            m_modelState = ModelState::Ejecting;
            m_loadedModel.clear();
            m_loadedVae.clear();
            UpdateModelUi();
            m_engine->Eject([weak = get_weak()] {
                auto self = weak.get();
                if (!self || !self->m_ejected) return;
                self->m_modelState = ModelState::Ejected;
                self->UpdateModelUi();
            });
        }
        else
        {
            m_ejected = false;
            if (m_modelState == ModelState::Ejected || m_modelState == ModelState::Ejecting) m_modelState = ModelState::NotLoaded; // stays when there is nothing to load
            LoadSelectedModel();
        }
    }

    // ---- what the window says ----------------------------------------------------------------------------------

    void MainWindow::UpdateModelUi()
    {
        bool const engine = m_engineProblem.empty();
        // The banner: one problem that stops everything, with the way out.
        hstring title, message;
        auto severity = InfoBarSeverity::Informational;
        if (!engine)
        {
            title = m_engineProblemTitle;
            message = m_engineProblem;
            severity = InfoBarSeverity::Error;
        }
        bool noModel = false, folderMissing = false;
        if (engine && m_modelState != ModelState::Scanning && m_engine)
        {
            if (m_catalog.folderMissing && !m_catalog.createError.empty())
            {
                title = Str(L"CreateFolderFailedTitle");
                message = StrF(L"CreateFolderFailedMessage", {m_catalog.modelsFolder, m_catalog.createError});
                severity = InfoBarSeverity::Warning;
                folderMissing = true;
            }
            else if (m_catalog.folderMissing)
            {
                title = Str(L"FolderMissingTitle");
                message = StrF(L"FolderMissingMessage", {m_catalog.modelsFolder});
                severity = InfoBarSeverity::Warning;
                folderMissing = true;
            }
            else if (m_catalog.transformers.empty())
            {
                // First run (UI design 7): the banner's buttons are the drop-down's commands.
                title = Str(L"NoModelTitle");
                message = Str(L"NoModelMessage");
                noModel = true;
            }
        }
        ModelBanner().IsOpen(!title.empty());
        if (!title.empty())
        {
            ModelBanner().Title(title);
            ModelBanner().Message(message);
            ModelBanner().Severity(severity);
        }
        UpdateBannerActions(noModel, folderMissing);
        EjectButton().IsChecked(m_ejected);
        UpdateModelStatus();
        UpdateUpscaleUi();
    }

    // Not while a picture or a video is made with the model, nor without one; one still on the card can always go.
    void MainWindow::UpdateEjectUi()
    {
        bool const video = m_videoRunning && (!m_videoJob || m_videoJob->State() != VideoJobState::Paused);
        bool const model = SelectedModel() || m_ejected || m_modelState == ModelState::Loaded || m_modelState == ModelState::Loading;
        EjectButton().IsEnabled(m_engineProblem.empty() && !m_running && !video && model);
    }

    void MainWindow::UpdateModelStatus()
    {
        hstring text;
        bool const rented = Ctx().settings.remote.upscaleOn == UpscaleOn::RentedGpu;
        switch (m_modelState)
        {
        case ModelState::NoEngine: text = Str(L"ModelStatusNoEngine"); break;
        case ModelState::Scanning: text = Str(L"ModelStatusScanning"); break;
        // Rounded down: 100% only once it has loaded.
        case ModelState::Loading: text = StrF(L"ModelStatusLoading", {std::to_wstring(int(std::floor(m_loadProgress * 100)))}); break;
        case ModelState::Loaded:
            text = LoadedStatusText();
            break;
        case ModelState::Ejecting: text = Str(L"ModelStatusEjecting"); break;
        case ModelState::Ejected: text = Str(L"ModelStatusEjected"); break;
        case ModelState::Failed: text = StrF(L"ModelStatusFailed", {m_modelProblem}); break;
        case ModelState::NotLoaded:
        default:
            if (m_catalog.folderMissing)
                text = StrF(m_catalog.createError.empty() ? L"ModelStatusFolderMissing" : L"ModelStatusCannotCreate", {m_catalog.modelsFolder});
            else if (m_catalog.transformers.empty()) text = Str(L"ModelStatusNone");
            else if (m_catalog.vae.path.empty()) text = Str(L"ModelStatusNoVae");
            else text = Str(rented ? L"ModelStatusRented" : LoadsByItself() ? L"ModelStatusNotLoaded" : L"ModelStatusOnDemand");
            break;
        }
        if (!m_scaleNote.empty()) text = text + L" " + m_scaleNote;
        if (!m_gpuNote.empty() && m_modelState != ModelState::NoEngine) text = text + L" " + m_gpuNote;
        UpdateDownloadUi();
        // Before a load: the checkpoint's estimate against the card's free memory (advisory, UI design 9). None is to come with a rented GPU.
        if (!rented && (m_modelState == ModelState::NotLoaded || m_modelState == ModelState::Ejected) && m_engine && !m_catalog.vae.path.empty())
            if (ModelFile const* m = SelectedModel())
            {
                // Every card holds a whole copy of the models: each chosen card is checked, and the one that is short is named.
                std::vector<int32_t> devices = ChosenGpus().devices;
                if (devices.empty()) devices.push_back(0);
                srup_memory_estimate estimate;
                // The adapter with the most to do. A second one is on the card only where there is room for it.
                UpscaleOptions const now = InEffect();
                Adapters::Entry const* adapter = now.colorRestore != ColorRestoreMode::Never ? SelectedAdapter() : nullptr;
                if (!adapter && now.colorRestore != ColorRestoreMode::Never) adapter = SelectedRestorer();
                if (!adapter) adapter = PainterIn(now);
                if (!adapter) adapter = ToneAdapter(now);
                if (EstimateMemory(Ctx().engine, m->info, ActiveVae().info, Ctx().settings.int8Fused ? SRUP_INT8_DEFAULT : SRUP_INT8_DEQUANT,
                                   JobAttention(), nullptr, estimate, adapter ? &adapter->info : nullptr))
                    for (int32_t device : devices)
                    {
                        uint64_t const free = FreeDeviceMemory(Ctx().engine, device);
                        if (!free || estimate.device_total <= free) continue;
                        if (m_gpus.size() > 1)
                            text = text + L" " + StrF(L"ModelMemoryWarningCard", {FormatBytes(estimate.device_total), FormatBytes(free), CardName(device)});
                        else
                            text = text + L" " + StrF(L"ModelMemoryWarning", {FormatBytes(estimate.device_total), FormatBytes(free)});
                    }
            }
        ModelStatusText().Text(text);
    }
}
