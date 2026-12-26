// Colour adapters in the window (Adapters.h): which entry of the Color model list is in use, and the colour step of a
// finished upscale. The step runs on the graphics card, seconds rather than milliseconds, so nothing waits for it with
// the window blocked: in a run it is the last part of each file (OnRunDone), for the picture shown it starts by itself
// as preview tiles do (EnsureColorEstimate), and Save as and Copy wait for it with progress and Cancel (WithColors).
#include "pch.h"
#include "MainWindow.xaml.h"
#include "TextFit.h"

#include "AppContext.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    namespace
    {
        std::wstring FileNameOf(std::wstring const& path)
        {
            size_t slash = path.find_last_of(L"\\/");
            return slash == std::wstring::npos ? path : path.substr(slash + 1);
        }
    }

    // ---- the entry in use --------------------------------------------------------------------------------------

    MainWindow::ColorKind MainWindow::SelectedColorKind() const { return ColorKindOf(Ctx().settings.options.colorModel); }

    MainWindow::ColorKind MainWindow::ColorKindOf(std::string const& id) const
    {
        if (!m_colorModels) return ColorKind::None; // the engine is not there yet
        if (id.empty()) return !kOldColor || m_colorModels->Entries().empty() ? ColorKind::None : ColorKind::Model; // the first one
        if (m_colorizers && m_colorizers->Find(id)) return ColorKind::Colorizer;
        if (Adapters::Entry const* a = m_adapters ? m_adapters->Find(id) : nullptr)
            return a->info.kind == SRUP_ADAPTER_COLORIZE || a->info.kind == SRUP_ADAPTER_GUIDED ? ColorKind::Adapter
                   : a->info.kind == SRUP_ADAPTER_RESTORE                                       ? ColorKind::Restorer
                   : a->info.kind == SRUP_ADAPTER_PAINT                                         ? ColorKind::Painter
                                                                                                : ColorKind::Missing; // one for tones or tiles is no colour model
        ColorModels::Entry const* model = kOldColor ? m_colorModels->Find(id) : nullptr; // without the earlier methods there is only the detector
        return model && model->id == id ? ColorKind::Model : ColorKind::Missing;
    }

    // The adapter in use: selected, with the 4B model and a card to run on.
    Adapters::Entry const* MainWindow::SelectedAdapter() const
    {
        if (SelectedColorKind() != ColorKind::Adapter || !AdaptersRun()) return nullptr;
        return m_adapters->Find(Ctx().settings.options.colorModel);
    }

    Adapters::Entry const* MainWindow::SelectedRestorer() const
    {
        if (SelectedColorKind() != ColorKind::Restorer || !AdaptersRun()) return nullptr;
        return m_adapters->Find(Ctx().settings.options.colorModel);
    }

    Adapters::Entry const* MainWindow::GuidedIn(UpscaleOptions const& o) const
    {
        if (o.colorRestore == ColorRestoreMode::Never || ColorKindOf(o.colorModel) != ColorKind::Adapter || !AdaptersRun()) return nullptr;
        Adapters::Entry const* const adapter = m_adapters->Find(o.colorModel);
        return adapter->info.kind == SRUP_ADAPTER_GUIDED ? adapter : nullptr;
    }

    Adapters::Entry const* MainWindow::AdapterFor(uint64_t id)
    {
        std::string const model = OptionsFor(id).colorModel;
        return ColorKindOf(model) == ColorKind::Adapter && AdaptersRun() ? m_adapters->Find(model) : nullptr;
    }

    // How much of an adapter's colours a picture gets. What a guided one's job was made for holds; before there is one, and for a
    // file under way when such an adapter was chosen, what the settings make of it.
    double MainWindow::AdapterWeight(UpscaleOptions const& o, Adapters::Entry const& adapter, ItemWork& w)
    {
        if (adapter.info.kind != SRUP_ADAPTER_GUIDED) return ColorizeWeight(o.colorRestore, BwResidue(w));
        if (w.job && w.greyed) return 1;
        ColorModels::Entry const* const model = m_colorModels->Detector();
        return GuidedWeight(o.colorRestore, BwResidue(w), model ? FindEstimate(w.colors, model->id) : nullptr);
    }

    // Always the latest version here, also for a result that another one made (ApplyDroppedSettings says so). A signal; with the
    // earlier methods the LoRA adapter, unless a signal or a style is chosen in the Color model list: a picture is made in one
    // way throughout.
    Adapters::Entry const* MainWindow::InstalledTone() const
    {
        if (!m_adapters) return nullptr;
        Adapters::Entry const* const signal = m_adapters->LatestTone(true);
        if constexpr (kOldColor)
            if (!signal || SelectedColorKind() != ColorKind::Painter) return m_adapters->LatestTone(false);
        return signal;
    }

    DownloadFile const* MainWindow::LaterTone() const
    {
        Adapters::Entry const* const here = m_adapters ? m_adapters->LatestTone(true) : nullptr;
        DownloadFile const* latest = nullptr;
        for (DownloadFile const* f : m_page.files)
            if (f->group == PageGroup::Tones && LaterVersion(f->id, latest ? latest->id : here ? here->info.id : "")) latest = f;
        return latest;
    }

    bool MainWindow::Superseded(DownloadFile const& f) const
    {
        if (f.group != PageGroup::Tones) return false;
        Adapters::Entry const* const here = m_adapters ? m_adapters->LatestTone(true) : nullptr;
        return (here && LaterVersion(here->info.id, f.id)) ||
               std::any_of(m_page.files.begin(), m_page.files.end(), [&](DownloadFile const* o) { return o->group == f.group && LaterVersion(o->id, f.id); });
    }

    Adapters::Entry const* MainWindow::ToneAdapter() const
    {
        auto const& o = Ctx().settings.options;
        return o.tone && (o.toneHighlights > 0 || o.toneShadows > 0) && AdaptersRun() ? InstalledTone() : nullptr;
    }

    bool MainWindow::AdaptersRun() const
    {
        ModelFile const* m = SelectedModel();
        return m && m->info.variant == SRUP_VARIANT_4B && ColorizeDevice() >= 0;
    }

    // The name of a colour or tone entry that is not here: as the page has it once that has been read, else its id.
    std::wstring MainWindow::MissingColorName(std::string const& id) const
    {
        DownloadFile const* f = FindDownload(id);
        return f ? PageRowName(*f) : std::wstring(to_hstring(id));
    }

    // A method of an earlier version, by the id of its file: "vintage-film-2" is "Vintage film 2".
    std::wstring MainWindow::EarlierMethodName(std::string id)
    {
        if (id.starts_with("ddcolor-")) id.replace(0, 8, "DDColor ");
        else if (!id.empty() && id[0] >= 'a' && id[0] <= 'z') id[0] = char(id[0] - 32);
        std::replace(id.begin(), id.end(), '-', ' ');
        return std::wstring(to_hstring(id));
    }

    // No colorizer in use: its memory on the card is given back (in the background: it waits for a prediction).
    void MainWindow::ReleaseColorizer()
    {
        if (!m_colorizers || (Ctx().settings.options.colorRestore != ColorRestoreMode::Never && !SelectedColorizer().empty())) return;
        [](std::shared_ptr<Colorizers> colorizers) -> fire_and_forget {
            co_await resume_background();
            colorizers->Release();
        }(m_colorizers);
    }

    // The black-and-white measure that Auto weighs, measured now if the picture was prepared without it.
    double MainWindow::BwResidue(ItemWork& w)
    {
        if (w.bwResidue < 0 && w.input)
        {
            EngineApi const& api = Ctx().engine;
            int32_t const iw = api.srup_image_width(w.input.get()), ih = api.srup_image_height(w.input.get());
            w.bwResidue = MeasureBlackAndWhite(api.srup_image_rgb8(w.input.get()), iw, ih, size_t(iw) * 3).residue;
        }
        return w.bwResidue;
    }

    // How much of a restoration of faded colours a picture gets, from a small model or an adapter. An adapter in Auto goes
    // by the detector (ColorModels), whose rule looks at the photo and not at the model that corrects it.
    double MainWindow::RestoredWeight(UpscaleOptions const& o, ItemWork& w, bool now)
    {
        ColorKind const kind = ColorKindOf(o.colorModel);
        bool const adapter = kind == ColorKind::Restorer;
        if (o.colorRestore == ColorRestoreMode::Never || (kind != ColorKind::Model && !adapter)) return 0;
        if (adapter && !SelectedRestorer()) return 0;
        if (adapter && o.colorRestore == ColorRestoreMode::Always) return 1;
        ColorModels::Entry const* const model = adapter ? m_colorModels->Detector() : m_colorModels->Find(o.colorModel);
        if (!model && !adapter) return 0;
        ColorEstimate const* estimate = model ? FindEstimate(w.colors, model->id) : nullptr;
        if (model && !estimate)
        {
            if (!now || !w.input) return -1;
            m_colorModels->PredictAll(w.input.get(), Ctx().settings.threadCount, w.colors);
            estimate = FindEstimate(w.colors, model->id);
        }
        if (estimate) return ColorWeight(o.colorRestore, *estimate);
        if (!adapter) return 0;
        double const residue = BwResidue(w);
        return residue < 0 ? -1 : residue <= kBwResidueMax ? 0 : 1;
    }

    // The adapter that recovers the tones of a file, the first step of all: whatever comes after it, the upscale, colours or
    // their restoration, is made of the photo healed. A file with a job has the one the job was made for, also when the
    // setting is changed during its run.
    Adapters::Entry const* MainWindow::TonePass(uint64_t id)
    {
        QueueItem const* item = m_queue.Find(id);
        auto it = m_work.find(id);
        if (!item || item->viewOnly || item->kind != ItemKind::Picture || it == m_work.end()) return nullptr;
        if (!it->second.job) return ToneAdapter();
        return !it->second.toneId.empty() && AdaptersRun() ? m_adapters->Find(it->second.toneId) : nullptr;
    }

    // The adapter that restores its faded colours. Whether they are faded is judged on the photo as it is.
    Adapters::Entry const* MainWindow::RestorePass(uint64_t id, bool now)
    {
        QueueItem const* item = m_queue.Find(id);
        auto it = m_work.find(id);
        if (!item || item->viewOnly || item->kind != ItemKind::Picture || it == m_work.end()) return nullptr;
        return RestoredWeight(OptionsFor(id), it->second, now) > 0 ? SelectedRestorer() : nullptr;
    }

    // The guided colorizer that makes its colours of it: on the photo as it is, with its tones recovered.
    Adapters::Entry const* MainWindow::GuidedPass(uint64_t id)
    {
        QueueItem const* item = m_queue.Find(id);
        auto it = m_work.find(id);
        if (!item || item->viewOnly || item->kind != ItemKind::Picture || it == m_work.end()) return nullptr;
        UpscaleOptions const o = OptionsFor(id);
        Adapters::Entry const* const adapter = GuidedIn(o);
        return adapter && AdapterWeight(o, *adapter, it->second) > 0 ? adapter : nullptr;
    }

    std::vector<MainWindow::Pass> MainWindow::PassesFor(uint64_t id, bool now)
    {
        std::vector<Pass> passes;
        if (Adapters::Entry const* const tone = TonePass(id)) passes.push_back({tone, tone->info.id});
        if (Adapters::Entry const* const restorer = RestorePass(id, now)) passes.push_back({restorer, ColorKey(id, restorer->info.id)});
        if (Adapters::Entry const* const guided = GuidedPass(id)) passes.push_back({guided, ColorKey(id, guided->info.id)});
        if (Adapters::Entry const* const painter = PaintPass(id)) passes.push_back({painter, ColorKey(id, painter->info.id)});
        return passes;
    }

    bool MainWindow::NeedsPass(uint64_t id)
    {
        auto const passes = PassesFor(id, true);
        return std::any_of(passes.begin(), passes.end(), [&](Pass const& p) { return !m_work[id].fields.count(p.key); });
    }

    // Up to two steps; before the file is prepared, those it could get. A guided colorizer's counts with its tiles (ColorSteps).
    int32_t MainWindow::PassSteps(uint64_t id)
    {
        QueueItem const* item = m_queue.Find(id);
        if (!item || item->viewOnly || item->kind != ItemKind::Picture) return 0;
        int32_t const tone = ((m_work.count(id) ? TonePass(id) : ToneAdapter()) ? 1 : 0) +
                             ((m_work.count(id) ? PaintPass(id) : PainterIn(Ctx().settings.options)) ? 1 : 0);
        if (!SelectedRestorer() || Ctx().settings.options.colorRestore == ColorRestoreMode::Never) return tone;
        auto it = m_work.find(id);
        if (it == m_work.end() || !it->second.job || RestoredWeight(OptionsFor(id), it->second, false) < 0) return tone + 1;
        return tone + (RestorePass(id) ? 1 : 0);
    }

    // With Recover tones on, a colorizer or a restoration adapter is shown the photo healed: what it gives is another then.
    std::string MainWindow::ColorKey(uint64_t id, std::string const& adapter)
    {
        Adapters::Entry const* const tone = TonePass(id);
        return tone ? adapter + "@" + tone->info.id : adapter;
    }

    // What a pass on a file gave, or will give once the passes queued by now are done; not valid when there is neither.
    Engine::PendingFields MainWindow::FieldsToCome(uint64_t id, std::string const& key)
    {
        auto const it = m_work.find(id);
        if (it == m_work.end()) return {};
        if (auto const made = it->second.fields.find(key); made != it->second.fields.end())
        {
            std::promise<Engine::Fields> ready;
            ready.set_value(made->second);
            return ready.get_future().share();
        }
        ColorRun const* const under = PassOf(id, key);
        return under ? under->fields : Engine::PendingFields{};
    }

    // Puts what a pass gave into the step of a picture; `weight` is the restoration's (RestoredWeight).
    void MainWindow::AddPass(ColorStep& color, Pass const& pass, Engine::Fields const& fields, UpscaleOptions const& o, double weight) const
    {
        if (pass.adapter->info.kind == SRUP_ADAPTER_TONE)
        {
            color.tone = {Ctx().engine.srup_tone_apply, fields, o.toneHighlights, o.toneShadows};
            return;
        }
        color.restore = Ctx().engine.srup_restore_apply;
        color.restored = fields;
        color.weight = weight;
        color.keepTint = o.keepTint;
    }

    // Whether the picture's upscale is complete and still lacks the colours the settings ask for.
    bool MainWindow::NeedsColoring(uint64_t id)
    {
        Adapters::Entry const* adapter = AdapterFor(id);
        UpscaleOptions const o = OptionsFor(id);
        QueueItem const* item = m_queue.Find(id);
        auto it = m_work.find(id);
        if (!adapter || o.colorRestore == ColorRestoreMode::Never || !item || item->viewOnly || item->kind != ItemKind::Picture || it == m_work.end()) return false;
        ItemWork& w = it->second;
        if (!w.job || FirstJob(w)->TilesDone() != FirstJob(w)->Grid().tile_count || w.chroma.count(ColorKey(id, adapter->info.id))) return false;
        return AdapterWeight(o, *adapter, w) > 0;
    }

    // The steps the adapters take for a file with the current settings (the pass of one, and the colour step's first pass
    // and every tile), 0 when the file gets none. Before a black-and-white measure is there it counts as one that does.
    int32_t MainWindow::ColorSteps(uint64_t id, srup_grid const* planned)
    {
        Adapters::Entry const* adapter = AdapterFor(id);
        UpscaleOptions const o = OptionsFor(id);
        QueueItem const* item = m_queue.Find(id);
        if (!adapter || o.colorRestore == ColorRestoreMode::Never || !item || item->viewOnly || item->kind != ItemKind::Picture) return PassSteps(id);
        int32_t const pass = PassSteps(id);
        srup_grid const* grid = planned;
        if (auto it = m_work.find(id); it != m_work.end() && it->second.job)
        {
            if (it->second.bwResidue >= 0 && AdapterWeight(o, *adapter, it->second) <= 0) return pass;
            grid = &FirstJob(it->second)->Grid();
        }
        srup_tiling const tiling = Ctx().settings.tiling == Tiling::Grid1024 ? SRUP_TILING_GRID1024 : SRUP_TILING_FITTED;
        int32_t steps = 0;
        if (grid && Ctx().engine.srup_adapter_step_count(&adapter->info, grid->output_width, grid->output_height, tiling, &steps) == SRUP_OK) return pass + steps;
        int32_t const tiles = Twice(id) ? item->tileCount / 17 : item->tileCount; // of 16x the first pass's, a sixteenth of the second's
        return pass + (item->tileCount > 0 ? tiles + 1 : 0); // about as many tiles as the upscale has
    }

    int32_t MainWindow::ColorStepsDone(uint64_t id, int32_t steps)
    {
        auto it = m_work.find(id);
        if (it == m_work.end()) return 0;
        int32_t passed = 0, first = 0; // a guided colorizer's first pass is the first of the colour step's own
        for (Pass const& p : PassesFor(id))
            if (it->second.fields.count(p.key)) ++(p.adapter->info.kind == SRUP_ADAPTER_GUIDED ? first : passed);
        if (ColorRun const* c = ColoringOf(id)) return std::min(passed + std::max(first, c->done), steps);
        Adapters::Entry const* const adapter = AdapterFor(id);
        std::string const key = adapter ? ColorKey(id, adapter->info.id) : std::string();
        if (it->second.chroma.count(key)) return steps;
        auto const part = it->second.parts.find(key); // one that was stopped
        return std::min(passed + std::max(first, part == it->second.parts.end() ? 0 : part->second->done), steps);
    }

    // ---- the colour step ---------------------------------------------------------------------------------------

    MainWindow::ColorRun const* MainWindow::ColoringOf(uint64_t id) const
    {
        for (auto const& c : m_colorings)
            if (c->item == id && !c->pass) return c.get();
        return nullptr;
    }

    MainWindow::ColorRun const* MainWindow::PassOf(uint64_t id, std::string const& key) const
    {
        for (auto const& c : m_colorings)
            if (c->item == id && c->pass && (key.empty() || c->key == key)) return c.get();
        return nullptr;
    }

    bool MainWindow::StepWanted(ColorRun const& c)
    {
        if (c.pass)
        {
            auto const passes = PassesFor(c.item);
            return std::any_of(passes.begin(), passes.end(), [&](Pass const& p) { return p.key == c.key; });
        }
        UpscaleOptions const o = OptionsFor(c.item);
        return o.colorRestore != ColorRestoreMode::Never && c.adapter == o.colorModel && c.key == ColorKey(c.item, c.adapter);
    }

    bool MainWindow::ColoringWaited() const
    {
        return std::any_of(m_colorings.begin(), m_colorings.end(), [](auto const& c) { return !c->waiters.empty(); });
    }

    // Colours the finished upscale of `id` with the selected adapter; `then` (if set) runs on the UI thread at its end.
    // The colours go to the file's work (ItemWork::chroma). The same step asked for twice runs once.
    void MainWindow::StartColoring(uint64_t id, std::function<void(EngineError const&)> then, bool ofRun)
    {
        Adapters::Entry const* adapter = AdapterFor(id);
        auto it = m_work.find(id);
        Engine::Fields first; // a guided colorizer's
        bool const guided = adapter && adapter->info.kind == SRUP_ADAPTER_GUIDED;
        if (guided && it != m_work.end())
            if (auto const made = it->second.fields.find(ColorKey(id, adapter->info.id)); made != it->second.fields.end()) first = made->second;
        if (!adapter || !m_engine || it == m_work.end() || !it->second.job || JobWaits(it->second) || (guided && !first))
        {
            EngineError e;
            e.status = SRUP_CANCELLED;
            if (then) then(e);
            return;
        }
        // Of 16x the first pass's result is coloured: at 16 times the size a step would see too little of the picture, and the
        // colours are as smooth enlarged.
        std::shared_ptr<EngineJob> const job = FirstJob(it->second);
        std::string const adapterId = adapter->info.id, key = ColorKey(id, adapterId);
        for (auto const& c : m_colorings)
            if (c->item == id && c->job == job && c->key == key && !c->pass)
            {
                if (then) c->waiters.push_back(std::move(then));
                c->ofRun = c->ofRun || ofRun;
                UpdateColoringUi();
                return;
            }
        auto run = std::make_shared<ColorRun>();
        run->item = id;
        run->adapter = adapterId;
        run->key = key;
        run->job = job;
        run->ofRun = ofRun;
        if (then) run->waiters.push_back(std::move(then));

        Engine::ColorizeRequest request;
        request.job = job;
        request.adapter = adapter->path;
        request.officialVae = m_catalog.vae.path; // used only when the model runs with Fast VAE
        request.first = first;
        request.tiling = Ctx().settings.tiling == Tiling::Grid1024 ? SRUP_TILING_GRID1024 : SRUP_TILING_FITTED;
        request.finish = [adapters = m_adapters, path = adapter->path, recipe = std::string(adapter->info.recipe),
                          version = adapter->info.recipe_version](ChromaPlanes& planes) {
            planes.recipe = recipe;
            planes.recipeVersion = version;
            planes.sha256 = adapters->Sha256(path);
        };
        // The picture shown takes its colours tile by tile, those in view first. A step stopped before goes on where it was.
        if (id == m_current)
        {
            static uint64_t parts = 0;
            std::shared_ptr<ColorPart>& part = it->second.parts[key];
            if (!part)
            {
                part = std::make_shared<ColorPart>();
                part->id = ++parts;
                part->live = std::make_shared<Engine::LiveChroma>();
                part->progress = m_engine->NewColorProgress();
            }
            run->part = part;
            run->done = part->done;
            run->total = part->total;
            request.live = part->live;
            request.progress = part->progress;
            if (HasImage(m_view) && m_shownReduction > 0)
            {
                srup_grid const& g = job->Grid();
                double const of = m_shownReduction * (it->second.job->Grid().output_width / g.output_width); // 16x: 4 of its pixels to one here
                request.focusX = std::clamp(int32_t((m_view.viewW / 2 - m_view.ox) / m_view.zoom / of), 0, g.output_width - 1);
                request.focusY = std::clamp(int32_t((m_view.viewH / 2 - m_view.oy) / m_view.zoom / of), 0, g.output_height - 1);
            }
        }
        Engine::ColorizeCallbacks callbacks;
        callbacks.step = [this, weak = std::weak_ptr<ColorRun>(run), again = run->done > 0](int32_t done, int32_t total, srup_rect const& changed) {
            auto run = weak.lock();
            if (!run || m_closing || std::find(m_colorings.begin(), m_colorings.end(), run) == m_colorings.end()) return;
            run->done = done;
            run->total = total;
            if (run->part)
            {
                run->part->done = done;
                run->part->total = total;
            }
            if (changed.width > 0 && run->item == m_current)
            {
                if (done <= 1 && !again) SyncAfter(); // the first pass: the whole picture's
                else OnColorsChanged(changed);
            }
            UpdateColoringUi();
        };
        callbacks.done = [this, run](EngineError const& e, ChromaMap chroma) { OnColored(run, e, chroma); };
        m_colorings.push_back(run);
        run->request = m_engine->Colorize(std::move(request), std::move(callbacks));
        TrimVersions(); // what another adapter's step has left is kept as long as there is room
        UpdateColoringUi();
    }

    // A step that was stopped, but at its last tile: it came to its end, and its colours are good.
    void MainWindow::OnColoredLate(std::shared_ptr<ColorRun> const& run, EngineError const& e, ChromaMap const& chroma)
    {
        auto it = m_work.find(run->item);
        if (!e.Ok() || !chroma || !run->part || run->item != m_current || it == m_work.end()) return;
        // Asked for again since: that one would find nothing to go on with, and has its result here.
        if (auto again = std::find_if(m_colorings.begin(), m_colorings.end(), [&](auto const& c) { return c->part == run->part; }); again != m_colorings.end())
        {
            std::shared_ptr<ColorRun> const next = *again;
            if (m_engine && next->request) m_engine->Cancel(next->request);
            return OnColored(next, e, chroma);
        }
        auto take = [&](Version& v) {
            auto const part = v.parts.find(run->key);
            if (part == v.parts.end() || part->second != run->part) return false;
            v.parts.erase(part);
            v.chroma.insert_or_assign(run->key, chroma);
            return true;
        };
        if (take(it->second))
        {
            SyncAfter();
            UpdateColoringUi();
        }
        else
            for (Version& v : it->second.kept)
                if (take(v)) break;
    }

    void MainWindow::OnColored(std::shared_ptr<ColorRun> const& run, EngineError const& e, ChromaMap const& chroma)
    {
        if (m_closing) return;
        auto at = std::find(m_colorings.begin(), m_colorings.end(), run);
        if (at == m_colorings.end()) return OnColoredLate(run, e, chroma); // stopped: whoever waited has been told
        m_colorings.erase(at);
        EngineError result = e;
        auto it = m_work.find(run->item);
        bool const kept = it != m_work.end() && FirstJob(it->second) == run->job;
        if (result.Ok() && chroma && kept) it->second.chroma.insert_or_assign(run->key, chroma);
        else if (result.Ok()) result.status = SRUP_CANCELLED; // its upscale is gone
        if (kept && !result.Cancelled()) it->second.parts.erase(run->key); // finished, or not to be gone on with
        if (!result.Ok() && kept) it->second.colorDeclined = run->key; // not again by itself
        if (result.Ok()) RefreshModelMemory();
        else if (result.status == SRUP_E_DEVICE_LOST && !run->ofRun)
        {
            m_modelState = ModelState::NotLoaded; // the engine has unloaded it (a run says so itself: OnRunDone)
            m_loadedModel.clear();
            UpdateModelUi();
        }
        if (run->item == m_current) SyncAfter();
        auto const waiters = std::move(run->waiters);
        run->waiters.clear();
        if (waiters.empty() && !result.Ok() && !result.Cancelled()) ShowMessage(ColoringErrorText(result), InfoBarSeverity::Error);
        for (auto const& fn : waiters) fn(result);
        ReleaseWork(run->item); // kept for this step only, if the window shows another file by now
        UpdateColoringUi();
    }

    // ---- the pass of a tone or restoration adapter, and a guided colorizer's first ------------------------------

    // Runs the passes the settings ask of `id` that it lacks; `then` (if set) runs on the UI thread at the end of the last, or
    // of one that fails. Each is one step on the input, a fraction of a second whatever the scale; what it gives goes to the
    // file's work (ItemWork::fields), and from there on every control works without the graphics card. The same pass asked
    // for twice runs once.
    void MainWindow::StartPasses(uint64_t id, std::function<void(EngineError const&)> then, bool ofRun, bool tones)
    {
        auto it = m_work.find(id);
        std::vector<Pass> missing = PassesFor(id, true);
        if (it != m_work.end()) std::erase_if(missing, [&](Pass const& p) { return it->second.fields.count(p.key) > 0; });
        if (missing.empty() || !m_engine || it == m_work.end() || !it->second.input)
        {
            EngineError e;
            e.status = SRUP_CANCELLED;
            if (then) then(e);
            return;
        }
        ItemWork& w = it->second;
        auto const told = std::make_shared<bool>(false);
        // `tones`: only what the job is made of, its tones and its paint, is waited for.
        auto const waited = [tones](Pass const& p) { return !tones || p.adapter->info.kind == SRUP_ADAPTER_TONE || p.adapter->info.kind == SRUP_ADAPTER_PAINT; };
        auto const end = std::find_if(missing.rbegin(), missing.rend(), waited);
        for (Pass const& pass : missing)
        {
            std::function<void(EngineError const&)> waiter;
            bool const last = end != missing.rend() && &pass == &*end;
            if (then && waited(pass))
                waiter = [then, told, last](EngineError const& e) {
                    if (*told || (e.Ok() && !last)) return;
                    *told = true;
                    then(e);
                };
            auto const same = std::find_if(m_colorings.begin(), m_colorings.end(), [&](auto const& c) { return c->pass && c->item == id && c->key == pass.key; });
            if (same != m_colorings.end())
            {
                if (waiter) (*same)->waiters.push_back(std::move(waiter));
                (*same)->ofRun = (*same)->ofRun || ofRun;
                continue;
            }
            auto run = std::make_shared<ColorRun>();
            run->pass = true;
            run->item = id;
            run->adapter = pass.adapter->info.id;
            run->key = pass.key;
            run->job = FirstJob(w);
            run->ofRun = ofRun;
            run->total = 1;
            if (waiter) run->waiters.push_back(std::move(waiter));
            if (!w.overlayInput) w.overlayInput = w.input;

            Engine::FieldsRequest request;
            request.picture = w.input;
            request.adapter = pass.adapter->path;
            request.officialVae = m_catalog.vae.path; // used only when the model runs with Fast VAE
            request.info = pass.adapter->info;
            request.grey = pass.adapter->Paints()                             ? PaintSeesGrey(w, pass.adapter->info)
                           : pass.adapter->Signal()                           ? PaintedFromGrey(w)
                           : pass.adapter->info.kind == SRUP_ADAPTER_TONE     ? BwResidue(w) <= kBwResidueMax
                                                                              : false;
            if (Adapters::Entry const* const tone = TonePass(id); tone && tone != pass.adapter) request.tone = FieldsToCome(id, tone->info.id);
            request.sha256 = [adapters = m_adapters, path = pass.adapter->path] { return adapters->Sha256(path); };
            m_colorings.push_back(run);
            run->request = m_engine->MakeFields(
                std::move(request), [this, run](EngineError const& e, Engine::Fields const& fields) { OnPassDone(run, e, fields); }, &run->fields);
        }
        UpdateColoringUi();
    }

    void MainWindow::OnPassDone(std::shared_ptr<ColorRun> const& run, EngineError const& e, Engine::Fields const& fields)
    {
        if (m_closing) return;
        auto at = std::find(m_colorings.begin(), m_colorings.end(), run);
        if (at == m_colorings.end()) return; // stopped: whoever waited has been told
        m_colorings.erase(at);
        EngineError result = e;
        auto it = m_work.find(run->item);
        if (it == m_work.end() && result.Ok()) result.status = SRUP_CANCELLED;
        if (it != m_work.end())
        {
            if (result.Ok())
            {
                it->second.fields.insert_or_assign(run->key, fields);
                if (fields->info.kind == SRUP_ADAPTER_GUIDED || fields->info.kind == SRUP_ADAPTER_PAINT) // for the viewer, until its tiles are there
                {
                    auto colors = std::make_shared<ChromaPlanes>();
                    colors->ab = fields->planes;
                    colors->width = fields->width;
                    colors->height = fields->height;
                    it->second.overlay.insert_or_assign(run->key, std::move(colors));
                }
            }
            else if (!result.noModel) it->second.passDeclined.insert(run->key); // not again by itself
        }
        if (result.Ok()) RefreshModelMemory();
        else if (result.status == SRUP_E_DEVICE_LOST && !run->ofRun)
        {
            m_modelState = ModelState::NotLoaded; // as in OnColored
            m_loadedModel.clear();
            UpdateModelUi();
        }
        auto const waiters = std::move(run->waiters);
        run->waiters.clear();
        if (waiters.empty() && !result.Ok() && !result.Cancelled()) ShowMessage(ColoringErrorText(result), InfoBarSeverity::Error);
        for (auto const& fn : waiters) fn(result);
        if (result.Ok()) HealJob(run->item); // the tones, or the paint: now its tiles can be computed
        if (run->item == m_current)
        {
            SyncAfter();
            EnsureColorEstimate(m_current); // the colours chosen on what it healed
        }
        ReleaseWork(run->item); // as in OnColored
        UpdateColoringUi();
    }

    void MainWindow::WithTones(uint64_t id, std::function<void(EngineError const&)> then, bool ofRun)
    {
        auto it = m_work.find(id);
        if (it == m_work.end() || !JobWaits(it->second) || InputsReady(id, it->second)) return HealJob(id, std::move(then));
        if ((!it->second.toneId.empty() && !TonePass(id)) || (!it->second.paintId.empty() && !PaintPass(id)))
        {
            EngineError e; // its file was removed since
            e.status = SRUP_E_NOT_FOUND;
            e.message = "the adapter is not installed";
            e.pass = true;
            DispatcherQueue().TryEnqueue([then, e] { then(e); }); // posted: a run's pump must not be re-entered
            return;
        }
        StartPasses(id, [this, id, then](EngineError const& e) {
            if (e.Ok()) HealJob(id, then);
            else then(e);
        }, ofRun, true);
    }

    void MainWindow::HealJob(uint64_t id, std::function<void(EngineError const&)> then)
    {
        auto it = m_work.find(id);
        if (it == m_work.end() || !it->second.job || (JobWaits(it->second) && !InputsReady(id, it->second)))
        {
            EngineError e;
            e.status = SRUP_CANCELLED; // gone, or without its pass
            if (then) then(e);
            return;
        }
        ItemWork& w = it->second;
        if (!JobWaits(w))
        {
            if (then) then({});
            return;
        }
        if (w.healing)
        {
            if (then) w.healing->waiters.push_back(std::move(then));
            return;
        }
        auto healing = std::make_shared<Healing>();
        healing->job = FirstJob(w); // of 16x the first pass; the second is made of its result
        if (then) healing->waiters.push_back(std::move(then));
        w.healing = healing;
        bool const inputStands = !InputWaits(w); // the job's own picture: only its tiles are to be others
        Engine::Fields const tones = w.toneId.empty() ? nullptr : inputStands ? w.toned : w.fields[w.toneId];
        Engine::Fields const paint = w.paintId.empty() ? nullptr : inputStands ? w.painted : w.fields[ColorKey(id, w.paintId)];
        Adapters::Entry const* const tiles = healing->job->UpscaleAdapter().empty() ? nullptr : m_adapters->Find(healing->job->UpscaleAdapter());
        [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher, uint64_t id, std::shared_ptr<Healing> healing,
           EngineImage input, Engine::Fields fields, Engine::Fields paint, std::optional<srup_adapter_info> tiles, double highlights, double shadows,
           bool grey, bool inputStands) -> fire_and_forget {
            co_await resume_background();
            EngineApi const& api = Ctx().engine;
            EngineError e;
            std::shared_ptr<EngineJob> job;
            try
            {
                srup_job_settings js{};
                api.srup_job_settings_init(&js);
                EngineImage healed = inputStands ? healing->job->Image() : fields ? HealedImage(api, input, fields, highlights, shadows, e) : input;
                if (e.Ok() && grey && !inputStands) healed = GreyImage(api, healed, e);
                if (e.Ok() && paint && !inputStands) healed = PaintedImage(api, healed, *paint, e);
                if (e.Ok()) e = CaptureError(api, api.srup_job_get_settings(healing->job->Get(), &js));
                if (e.Ok()) job = EngineJob::Create(api, healed, js, e, nullptr, healing->job->Chooser());
                if (e.Ok() && paint) e = job->HoldColors(*paint, tiles ? &*tiles : nullptr);
            }
            catch (std::bad_alloc const&)
            {
                e.status = SRUP_E_HOST_OUT_OF_MEMORY;
            }
            e.pass = !inputStands;
            dispatcher.TryEnqueue([weak, id, healing, job, fields, paint, e] {
                if (auto self = weak.get()) self->OnJobHealed(id, healing, job, fields, paint, e);
            });
        }(get_weak(), DispatcherQueue(), id, healing, w.input, tones, paint, tiles ? std::optional(tiles->info) : std::nullopt, w.options.toneHighlights, w.options.toneShadows, w.greyed,
          inputStands);
    }

    void MainWindow::OnJobHealed(uint64_t id, std::shared_ptr<Healing> const& healing, std::shared_ptr<EngineJob> const& job,
                                 Engine::Fields const& fields, Engine::Fields const& paint, EngineError const& e)
    {
        if (m_closing) return;
        EngineError result = e;
        auto it = m_work.find(id);
        if (it == m_work.end() || it->second.healing != healing) result.status = SRUP_CANCELLED; // another job is made by now
        else
        {
            ItemWork& w = it->second;
            w.healing = nullptr;
            if (result.Ok())
            {
                if (job->Crowded()) NoteTilesInstead("Other programs hold too much graphics memory for one pass: the picture is made in tiles.");
                for (auto const& c : m_colorings) // a restoration's pass under way is of this job too
                    if (c->job == FirstJob(w)) c->job = job;
                (w.first ? w.first : w.job) = job;
                if (EngineError none; w.first && w.job->IsPlanned())
                    if (auto const planned = EngineJob::Planned(job, none)) w.job = planned; // its tiles go by the first pass's
                if (QueueItem* item = m_queue.Find(id))
                {
                    item->tileCount = TileCount(w);
                    item->tileDone = TilesHeld(w);
                }
                w.toned = fields;
                w.painted = paint;
            }
            else w.passDeclined.insert(paint ? ColorKey(id, w.paintId) : w.toneId); // not again by itself
        }
        auto const waiters = std::move(healing->waiters);
        healing->waiters.clear();
        if (waiters.empty() && !result.Ok() && !result.Cancelled()) ShowMessage(ColoringErrorText(result), InfoBarSeverity::Error);
        for (auto const& fn : waiters) fn(result);
        if (!result.Ok() || id != m_current) return;
        SyncAfter();
        UpdateRunEstimate();
        UpdatePreview();
    }

    // The passes of the picture shown, by themselves: with the model loaded and nothing running, before its tiles, and not
    // again after a Cancel or a failure until something is chosen anew.
    void MainWindow::EnsurePasses(uint64_t id)
    {
        auto it = m_work.find(id);
        if (m_closing || m_running || OtherRun() || m_ejected || !m_engine || m_modelState != ModelState::Loaded ||
            !SamePath(m_loadedModel, Ctx().settings.model) || id != m_current || it == m_work.end() || !it->second.job || !it->second.input ||
            it->second.key != JobKey())
            return;
        ItemWork& w = it->second;
        if (RestoredWeight(OptionsFor(id), w, false) < 0) EstimateColors(id); // then here again
        bool start = false;
        for (Pass const& p : PassesFor(id))
        {
            if (w.fields.count(p.key)) continue;
            if (w.passDeclined.count(p.key)) return; // nor the one after it
            start = start || !PassOf(id, p.key);
        }
        if (!start) return;
        // Tiles under way already (it was switched on just now): they stop, and go on after it.
        bool const again = m_previewItem == id && m_previewRequest != 0;
        if (again) StopPreview();
        StartPasses(id, nullptr);
        if (again) RequestPreview();
    }

    hstring MainWindow::ColoringErrorText(EngineError const& e) const
    {
        switch (e.status)
        {
        case SRUP_E_DEVICE_OUT_OF_MEMORY:
            return StrF(e.pass ? L"MsgPassNoMemory" : L"MsgColoringNoMemory", {FormatBytes(e.neededBytes), FormatBytes(e.freeBytes)});
        case SRUP_E_HOST_OUT_OF_MEMORY: return Str(L"MsgHostMemory");
        case SRUP_E_DEVICE_LOST: return Str(L"MsgDeviceLost");
        default: return StrF(e.pass ? L"MsgPassFailed" : L"MsgColoringFailed", {e.noModel ? std::wstring(Str(L"ErrorNoModel")) : std::wstring(to_hstring(e.message))});
        }
    }

    // Stops the steps `which` picks; whoever waits for one hears that it was cancelled.
    void MainWindow::StopColoring(std::function<bool(ColorRun const&)> const& which)
    {
        std::vector<std::shared_ptr<ColorRun>> stopped;
        for (auto const& c : m_colorings)
            if (which(*c)) stopped.push_back(c);
        if (stopped.empty()) return;
        std::erase_if(m_colorings, [&](auto const& c) { return std::find(stopped.begin(), stopped.end(), c) != stopped.end(); });
        EngineError cancelled;
        cancelled.status = SRUP_CANCELLED;
        for (auto const& c : stopped)
        {
            if (m_engine && c->request) m_engine->Cancel(c->request);
            auto const waiters = std::move(c->waiters);
            c->waiters.clear();
            for (auto const& fn : waiters) fn(cancelled);
        }
        UpdateColoringUi();
    }

    void MainWindow::StopColoring() { StopColoring([](ColorRun const&) { return true; }); }
    void MainWindow::StopColoringOf(uint64_t id) { StopColoring([id](ColorRun const& c) { return c.item == id; }); }

    // Cancel outside a run: the colour steps stop, and do not start again by themselves.
    void MainWindow::CancelColoring()
    {
        for (auto const& c : m_colorings)
            if (auto it = m_work.find(c->item); it != m_work.end())
            {
                if (c->pass) it->second.passDeclined.insert(c->key);
                else it->second.colorDeclined = c->key;
            }
        StopColoring();
        SyncAfter(); // what the picture shown had of them goes
        if (!PictureRun() && !m_videoRunning) RunStatusText().Text(Str(L"RunStatusCancelled"));
    }

    // The colour step of the picture shown, by itself: with the model loaded and nothing running, as preview tiles, and
    // not again after a Cancel or a failure until the adapter is chosen again. While tiles are missing: the overlay.
    void MainWindow::ColorShown()
    {
        if (m_closing || m_running) return;
        EnsurePasses(m_current);
        if (!NeedsColoring(m_current) || NeedsPass(m_current)) return EnsureOverlay(m_current); // the pass comes back here
        if (OtherRun() || m_ejected || !m_engine || m_modelState != ModelState::Loaded || !SamePath(m_loadedModel, Ctx().settings.model) ||
            m_work[m_current].key != JobKey())
            return;
        std::string const key = ColorKey(m_current, AdapterFor(m_current)->info.id);
        if (m_work[m_current].colorDeclined == key) return;
        if (ColorRun const* c = ColoringOf(m_current); c && c->key == key) return;
        EnsureOverlay(m_current); // another adapter chosen: its colours to come, before the step itself
        StartColoring(m_current, nullptr);
    }

    // ---- the colours before they are finished ------------------------------------------------------------------

    // The colours of the step under way, or of one that was stopped with another version of the picture and is to go on.
    MainWindow::ColorPart const* MainWindow::ShownPart(uint64_t id, ItemWork const& w)
    {
        Adapters::Entry const* adapter = AdapterFor(id);
        if (!adapter) return nullptr;
        std::string const key = ColorKey(id, adapter->info.id);
        auto const part = w.parts.find(key);
        if (part == w.parts.end() || part->second->done < 1 || part->second->live->planes.width <= 0) return nullptr;
        ColorRun const* c = ColoringOf(id);
        return w.colorDeclined != key || (c && c->key == key) ? part->second.get() : nullptr;
    }

    // The overlay of the picture shown, asked for before its tiles: the adapter's first pass on the input, well under a
    // second. The viewer lays it over the source and over every tile that comes in, until the colour step. A guided colorizer's
    // is made by EnsurePasses, for its colour step needs it too.
    void MainWindow::EnsureOverlay(uint64_t id)
    {
        Adapters::Entry const* adapter = AdapterFor(id);
        UpscaleOptions const o = OptionsFor(id);
        QueueItem const* item = m_queue.Find(id);
        auto it = m_work.find(id);
        if (m_closing || OtherRun() || m_ejected || !m_engine || m_modelState != ModelState::Loaded || !SamePath(m_loadedModel, Ctx().settings.model) ||
            !adapter || adapter->info.kind == SRUP_ADAPTER_GUIDED || o.colorRestore == ColorRestoreMode::Never || id != m_current || !item || item->viewOnly || item->kind != ItemKind::Picture || it == m_work.end())
            return;
        ItemWork& w = it->second;
        std::string const key = ColorKey(id, adapter->info.id);
        if (!w.job || !w.input || w.key != JobKey() || w.chroma.count(key) || w.overlay.count(key) || w.overlayAsked == key ||
            AdapterWeight(o, *adapter, w) <= 0)
            return;
        // With Recover tones on: of the picture healed, by a pass queued before this one at the latest.
        Engine::PendingFields tone;
        if (Adapters::Entry const* const pass = TonePass(id))
        {
            tone = FieldsToCome(id, pass->info.id);
            if (!tone.valid()) return;
        }
        // Tiles under way already (the adapter was chosen just now): they stop, and go on after it.
        bool const again = m_previewItem == id && m_previewRequest != 0;
        if (again) StopPreview();
        w.overlayAsked = key;
        w.overlayPending = true;
        w.overlayInput = w.input;
        m_engine->FirstColors({w.input, adapter->path, m_catalog.vae.path, std::move(tone)}, [this, id, key, input = w.input](EngineError const& e, ChromaMap chroma) {
            auto it = m_work.find(id);
            if (m_closing || it == m_work.end() || it->second.overlayInput != input) return;
            ItemWork& w = it->second;
            if (w.overlayAsked == key)
            {
                w.overlayPending = false;
                if (e.Cancelled() || e.noModel) w.overlayAsked.clear();
            }
            // Only a preview: of a failure the colour step tells.
            if (e.Ok() && chroma) w.overlay.insert_or_assign(key, chroma);
            if (id == m_current) SyncAfter();
        });
        if (again) RequestPreview();
    }

    bool MainWindow::ColorsToCome(uint64_t id, ItemWork& w)
    {
        Adapters::Entry const* adapter = AdapterFor(id);
        UpscaleOptions const o = OptionsFor(id);
        if (!adapter || o.colorRestore == ColorRestoreMode::Never) return false;
        // Not without the pass before it, when that was cancelled or failed.
        if (Adapters::Entry const* const tone = TonePass(id); tone && w.passDeclined.count(tone->info.id) && !w.fields.count(tone->info.id) && !PassOf(id))
            return false;
        std::string const key = ColorKey(id, adapter->info.id);
        if (w.passDeclined.count(key) && !w.fields.count(key) && !PassOf(id)) return false; // a guided colorizer's
        return !w.chroma.count(key) && (w.colorDeclined != key || ColoringOf(id)) && AdapterWeight(o, *adapter, w) > 0;
    }

    bool MainWindow::PreviewColors(uint64_t id, ItemWork const& w, ColorStep& color)
    {
        Adapters::Entry const* adapter = AdapterFor(id);
        if (!adapter) return false;
        if (ColorPart const* part = ShownPart(id, w))
        {
            color.chroma = ChromaMap(part->live, &part->live->planes);
            color.guard = std::shared_ptr<std::shared_mutex>(part->live, &part->live->mutex);
            return true;
        }
        auto const overlay = w.overlay.find(ColorKey(id, adapter->info.id));
        if (overlay == w.overlay.end()) return false;
        color.chroma = overlay->second;
        return true;
    }

    std::wstring MainWindow::ColorState(uint64_t id, ItemWork const& w)
    {
        if (ColorReady(id, w)) return L",c";
        ColorStep color;
        if (!PreviewColors(id, w, color)) return {};
        return color.guard ? L",l" + std::to_wstring(ShownPart(id, w)->id) : L",o" + std::to_wstring(reinterpret_cast<uintptr_t>(color.chroma.get()));
    }

    // A tile of the shown picture's colours is there.
    void MainWindow::OnColorsChanged(srup_rect changed)
    {
        auto it = m_work.find(m_current);
        if (it == m_work.end() || !it->second.job) return;
        srup_grid const& g = it->second.job->Grid();
        if (it->second.first) // 16x: the rectangle is of the first pass's result
        {
            int32_t const by = g.scale;
            changed = {changed.x * by, changed.y * by, changed.width * by, changed.height * by};
        }
        // A step that goes on: what it had is on screen already, but for a tile that came as it was stopped.
        bool const whole = changed.width >= g.output_width && changed.height >= g.output_height;
        if (whole && m_patchesDue != 0)
        {
            m_recolorAll = true;
            return;
        }
        if (!m_afterPlain || m_patchesDue != 0) return ComposeAfter(m_current, changed);
        if (whole) return PostRecolor(true);
        double const fx = double(m_afterPlain->w) / g.output_width, fy = double(m_afterPlain->h) / g.output_height;
        RecolorPart(uint32_t(std::floor(changed.x * fx)), uint32_t(std::floor(changed.y * fy)),
                    std::min(m_afterPlain->w, uint32_t(std::ceil((changed.x + changed.width) * fx))),
                    std::min(m_afterPlain->h, uint32_t(std::ceil((changed.y + changed.height) * fy))));
    }

    // Where no tile is computed yet the "after" side shows the source as it will be: with its tones recovered or its faded
    // colours restored by an adapter, and in the colours to come, a colorizer's or an adapter's overlay. Of 16x the first pass's result,
    // once it is there. Made on a worker thread; the one before stays until then, unless it is another picture's.
    void MainWindow::SyncAfterSource()
    {
        std::wstring key, place;
        ColorStep color;
        SourceRect region;
        bool pending = false, passing = false; // something is to come; an adapter's pass is
        QueueItem const* item = m_queue.Find(m_current);
        auto it = m_work.find(m_current);
        UpscaleOptions const o = OptionsFor(m_current);
        std::shared_ptr<ImagePyramid const> const second = it != m_work.end() && it->second.key == JobKey() ? it->second.firstView : nullptr;
        std::shared_ptr<ImagePyramid const> const source = second ? second : m_image;
        if (m_image && HasImage(m_view) && item && item->kind == ItemKind::Picture && !item->viewOnly && it != m_work.end() &&
            (o.colorRestore != ColorRestoreMode::Never || o.tone || second || it->second.skinStep.Active()))
        {
            ItemWork& w = it->second;
            std::wstring fields;
            for (Pass const& pass : PassesFor(m_current))
            {
                auto const made = w.fields.find(pass.key);
                if (made == w.fields.end() || (second && pass.adapter->info.kind == SRUP_ADAPTER_TONE)) continue; // the first pass has the tones
                fields += std::to_wstring(reinterpret_cast<uintptr_t>(made->second.get())) + L",";
                if (pass.adapter->info.kind == SRUP_ADAPTER_PAINT) AddPaint(color, w, made->second, second ? nullptr : w.overlay[pass.key], o);
                else if (pass.adapter->info.kind == SRUP_ADAPTER_GUIDED)
                {
                    color.grey = true; // its colours, as the overlay below, on the photo's tones alone
                    if (o.contrast > 0) color.curve = made->second, color.contrast = o.contrast;
                }
                else AddPass(color, pass, made->second, o, RestoredWeight(o, w, false));
            }
            Adapters::Entry const* adapter = o.colorRestore != ColorRestoreMode::Never ? AdapterFor(m_current) : nullptr;
            ChromaMaps const& maps = adapter && !(second && w.chroma.count(ColorKey(m_current, adapter->info.id))) ? w.overlay : w.chroma;
            std::string const colorizer = o.colorRestore == ColorRestoreMode::Never ? std::string() : adapter ? std::string(adapter->info.id) : SelectedColorizer();
            if (auto const chroma = colorizer.empty() ? maps.end() : maps.find(ColorKey(m_current, colorizer)); chroma != maps.end())
            {
                color.colorize = Ctx().engine.srup_colorize_apply;
                color.chroma = chroma->second;
                color.weight = adapter ? AdapterWeight(o, *adapter, w) : ColorizeWeight(o.colorRestore, BwResidue(w));
                color.keepTint = color.grey ? 0 : o.keepTint;
            }
            if (w.job && w.job->TilesDone() < w.job->Grid().tile_count) color.skin = w.skinStep;
            region = second ? SourceRect{0, 0, double(second->Width()), double(second->Height())} : PlanInput({m_image->Width(), m_image->Height()}, o).region;
            place = std::to_wstring(m_current) + L"|" + std::to_wstring(reinterpret_cast<uintptr_t>(source.get())) + L"|" + std::to_wstring(region.x) + L"," +
                    std::to_wstring(region.y) + L"," + std::to_wstring(region.w) + L"," + std::to_wstring(region.h);
            passing = PassOf(m_current) != nullptr;
            pending = passing || (adapter && w.overlayPending);
            if (color.Active())
                key = place + L"|" + std::to_wstring(reinterpret_cast<uintptr_t>(color.chroma.get())) + L"|" + std::to_wstring(color.weight) + L"|" +
                      std::to_wstring(color.keepTint) + L"|" + fields + L"|" + std::to_wstring(color.contrast) + L"," + std::to_wstring(color.strength) + L"|" +
                      std::to_wstring(color.tone.highlights) + L"|" + std::to_wstring(color.tone.shadows) + (color.skin.Active() ? L"|" + color.skin.Key() : L"");
            else if (second) key = place;
        }
        if (key == m_afterSourceKey || ((passing || (key.empty() && pending)) && place == m_afterSourcePlace)) return;
        m_afterSourceKey = key;
        if (key.empty() || place != m_afterSourcePlace)
        {
            m_renderer->SetAfterSource(nullptr, {});
            RequestRender();
        }
        m_afterSourcePlace = place;
        if (key.empty()) return;
        if (!color.Active()) // the first result as it is
        {
            m_renderer->SetAfterSource(source, region);
            RequestRender();
            return;
        }
        [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher, std::shared_ptr<ImagePyramid const> source, SourceRect region,
           ColorStep color, std::wstring key) -> fire_and_forget {
            co_await resume_background();
            SourceRect placed;
            std::shared_ptr<ImagePyramid> colored = ColorSource(*source, region, color, placed);
            dispatcher.TryEnqueue([weak, colored, placed, key] {
                auto self = weak.get();
                if (!self || self->m_closing || self->m_afterSourceKey != key || !self->m_renderer) return;
                self->m_renderer->SetAfterSource(colored, placed);
                self->RequestRender();
            });
        }(get_weak(), DispatcherQueue(), source, region, color, key);
    }

    // Runs `then` once the finished upscale of `id` has its tones and colours: at once when it needs none, else after the
    // adapters' steps (and the model's load, if it is not loaded). Not Ok: cancelled, or why there are none.
    void MainWindow::WithColors(uint64_t id, std::function<void(EngineError const&)> then)
    {
        if (!NeedsPass(id) && !NeedsColoring(id))
        {
            then({});
            return;
        }
        auto again = [this, id, then](EngineError const& e) {
            if (e.Ok()) WithColors(id, then); // the step after it; another adapter may have been chosen meanwhile
            else then(e);
        };
        auto step = [this, id, again] {
            if (NeedsPass(id)) StartPasses(id, again);
            else StartColoring(id, again);
        };
        if (m_modelState == ModelState::Loaded && SamePath(m_loadedModel, Ctx().settings.model))
        {
            step();
            return;
        }
        if (!PictureRun()) RunStatusText().Text(Str(L"RunStatusLoading"));
        LoadSelectedModel([this, id, then, step](bool ok) {
            if (ok && (NeedsPass(id) || NeedsColoring(id)))
            {
                step();
                return;
            }
            EngineError e;
            if (!ok)
            {
                e.status = SRUP_E_BUSY; // as the engine thread says it
                e.noModel = true;
            }
            UpdateRunEstimate();
            then(e);
        });
    }

    // The colour step where a run's progress is shown. In a run it is part of that progress.
    void MainWindow::UpdateColoringUi()
    {
        if (m_closing) return;
        UpdateUpscaleUi();
        if (m_running)
        {
            if (m_runItem) RefreshRow(m_runItem);
            UpdateRunProgress();
            return;
        }
        if (OtherRun()) return;
        ColorRun const* c = m_colorings.empty() ? nullptr : m_colorings.front().get();
        QueueItem const* item = c ? m_queue.Find(c->item) : nullptr;
        if (!c) return UpdateRunEstimate(); // the preview's progress, or none
        ShowProgress(c->done, std::max(1, c->total));
        if (item) RunStatusText().Text(ColoringText(*c, ShortenMiddle(FileNameOf(item->path), kStatusName)));
    }

    // "name: coloring, tile 3 of 9"; before the first tile, the pass over the whole picture. "name: recovering tones".
    hstring MainWindow::ColoringText(ColorRun const& c, std::wstring const& name, std::wstring const& left) const
    {
        if (c.pass)
        {
            Adapters::Entry const* const adapter = m_adapters->Find(c.adapter);
            return StrF(!adapter                                      ? L"RunStatusColoringFirst"
                        : adapter->info.kind == SRUP_ADAPTER_TONE    ? L"RunStatusTones"
                        : adapter->info.kind == SRUP_ADAPTER_RESTORE ? L"RunStatusRestoring"
                                                                     : L"RunStatusColoringFirst",
                        {name});
        }
        if (c.total <= 1 || c.done < 1) return StrF(L"RunStatusColoringFirst", {name});
        std::wstring const n = std::to_wstring(c.done - 1), m = std::to_wstring(c.total - 1);
        return left.empty() ? StrF(L"RunStatusColoring", {name, n, m}) : StrF(L"RunStatusColoringLeft", {name, n, m, left});
    }
}
