// Colour adapters in the window (Adapters.h): which entry of the Color model list is in use, and the colour step of a
// finished upscale. The step runs on the graphics card, seconds rather than milliseconds, so nothing waits for it with
// the window blocked: in a run it is the last part of each file (OnRunDone), for the picture shown it starts by itself
// as preview tiles do (EnsureColorEstimate), and Save as and Copy wait for it with progress and Cancel (WithColors).
#include "pch.h"
#include "MainWindow.xaml.h"
#include "TextFit.h"

#include "AppContext.h"
#include "PhotoEdits.h"
#include "TouchMerge.h"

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

    // The adapter in use: selected, for the model chosen, with a card to run on.
    Adapters::Entry const* MainWindow::SelectedAdapter() const
    {
        if (SelectedColorKind() != ColorKind::Adapter || !AdaptersRun()) return nullptr;
        return m_adapters->ForRun(Ctx().settings.options.colorModel);
    }

    Adapters::Entry const* MainWindow::SelectedRestorer() const
    {
        if (SelectedColorKind() != ColorKind::Restorer || !AdaptersRun()) return nullptr;
        return m_adapters->ForRun(Ctx().settings.options.colorModel);
    }

    Adapters::Entry const* MainWindow::GuidedIn(UpscaleOptions const& o) const
    {
        if (o.colorRestore == ColorRestoreMode::Never || ColorKindOf(o.colorModel) != ColorKind::Adapter || !AdaptersRun()) return nullptr;
        Adapters::Entry const* const adapter = m_adapters->ForRun(o.colorModel);
        return adapter && adapter->info.kind == SRUP_ADAPTER_GUIDED ? adapter : nullptr;
    }

    Adapters::Entry const* MainWindow::AdapterFor(uint64_t id)
    {
        std::string const model = OptionsFor(id).colorModel;
        return ColorKindOf(model) == ColorKind::Adapter && AdaptersRun() ? m_adapters->ForRun(model) : nullptr;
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
            if (f->group == PageGroup::Tones && f->variant == ModelForAdapters() && LaterVersion(f->id, latest ? latest->id : here ? here->info.id : "")) latest = f;
        return latest;
    }

    bool MainWindow::Superseded(DownloadFile const& f) const
    {
        if (f.group != PageGroup::Tones && f.group != PageGroup::Selection) return false;
        Adapters::Entry const* const here = f.group == PageGroup::Tones && f.variant == ModelForAdapters() && m_adapters ? m_adapters->LatestTone(true) : nullptr;
        return (here && LaterVersion(here->info.id, f.id)) ||
               std::any_of(m_page.files.begin(), m_page.files.end(), [&](DownloadFile const* o) { return o->group == f.group && o->variant == f.variant && LaterVersion(o->id, f.id); });
    }

    Adapters::Entry const* MainWindow::ToneAdapter(UpscaleOptions const& o) const
    {
        return o.tone && (o.toneHighlights > 0 || o.toneShadows > 0) && AdaptersRun() ? InstalledTone() : nullptr;
    }

    bool MainWindow::AdaptersRun() const
    {
        ModelFile const* m = SelectedModel();
        return m && HasSignals(m->info.variant) && ColorizeDevice() >= 0;
    }

    int32_t MainWindow::ModelForAdapters() const
    {
        ModelFile const* const m = SelectedModel();
        return m && m->info.variant == SRUP_VARIANT_FLASH ? SRUP_VARIANT_FLASH : SRUP_VARIANT_4B;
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
        if (!m_colorizers || (InEffect().colorRestore != ColorRestoreMode::Never && !SelectedColorizer().empty())) return;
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
        if (!it->second.job) return ToneAdapter(InEffect(id));
        return !it->second.toneId.empty() && AdaptersRun() ? m_adapters->ForRun(it->second.toneId) : nullptr;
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
        if (Adapters::Entry const* const tone = TonePass(id)) passes.push_back({tone, tone->Key()});
        if (Adapters::Entry const* const restorer = RestorePass(id, now)) passes.push_back({restorer, ColorKey(id, restorer->Key())});
        if (Adapters::Entry const* const guided = GuidedPass(id)) passes.push_back({guided, ColorKey(id, guided->Key())});
        if (Adapters::Entry const* const painter = PaintPass(id)) passes.push_back({painter, ColorKey(id, painter->Key())});
        if (Adapters::Entry const* const strokes = StrokePass(id)) passes.push_back({strokes, StrokeKey(id, strokes->Key())});
        return passes;
    }

    bool MainWindow::NeedsPass(uint64_t id)
    {
        auto const passes = PassesFor(id, true);
        return std::any_of(passes.begin(), passes.end(), [&](Pass const& p) { return !m_work[id].fields.count(p.key); });
    }

    // Up to three steps; before the file is prepared, those it could get. A guided colorizer's counts with its tiles (ColorSteps).
    int32_t MainWindow::PassSteps(uint64_t id)
    {
        QueueItem const* item = m_queue.Find(id);
        if (!item || item->viewOnly || item->kind != ItemKind::Picture) return 0;
        int32_t const tone = ((m_work.count(id) ? TonePass(id) : ToneAdapter(InEffect(id))) ? 1 : 0) +
                             ((m_work.count(id) ? PaintPass(id) : PainterIn(InEffect(id))) ? 1 : 0) +
                             ((m_work.count(id) ? StrokePass(id) : StrokeSignal(TouchOf(id))) ? 1 : 0);
        if (!SelectedRestorer() || InEffect(id).colorRestore == ColorRestoreMode::Never) return tone;
        auto it = m_work.find(id);
        if (it == m_work.end() || !it->second.job || RestoredWeight(OptionsFor(id), it->second, false) < 0) return tone + 1;
        return tone + (RestorePass(id) ? 1 : 0);
    }

    // With Recover tones on, a colorizer or a restoration adapter is shown the photo healed: what it gives is another then. And another
    // after the touch-up's sliders for the tones; what follows the pass it does not see.
    std::string MainWindow::ColorKey(uint64_t id, std::string const& adapter, bool lines)
    {
        Adapters::Entry const* const tone = m_work.count(id) ? TonePass(id) : ToneAdapter(InEffect(id)); // (without work it is shown from its saved file)
        std::string key = tone ? adapter + "@" + tone->Key() : adapter;
        Adapters::Entry const* const painter = m_adapters ? m_adapters->Find(adapter) : nullptr;
        auto const it = m_work.find(id);
        if (TouchStatePtr const touch = it != m_work.end() && it->second.job ? it->second.touch : TouchOf(id); touch && touch->key.tones)
            key += "|touch " + ToUtf8(touch->tones);
        if (!painter || !painter->Paints() || it == m_work.end()) return key;
        UpscaleOptions const o = it->second.job ? it->second.options : InEffect(id);
        if (o.colorInput != ColorInput::Auto) key += std::string("|") + ColorInputKey(o.colorInput);
        if (lines && LinesBy(id) == painter) // with the strokes on it, it is another photo; and whether there is a network that finds the things under them
        {
            std::wstring const things = it->second.job ? it->second.things : SelectionModelFile();
            key += "|lines " + std::to_string((it->second.job ? it->second.touch : TouchOf(id))->wishes);
            if (!things.empty()) key += "|by " + ToUtf8(FileNameOf(things));
        }
        if (RedrawsPhoto(painter->info)) // drawn as freely as Creativity says, of the photo healed as far as the sliders say
            key += "|" + std::to_string(PassCreativity(o)) + (tone ? "|" + std::to_string(o.toneHighlights) + "," + std::to_string(o.toneShadows) : std::string());
        return key;
    }

    int32_t MainWindow::PassCreativity(UpscaleOptions const& o) { return o.resize.mode == ResizeMode::Auto ? o.buckets.creativity : o.creativity; }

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
        if (!w.job || FirstJob(w)->TilesDone() != FirstJob(w)->Grid().tile_count || w.chroma.count(ColorKey(id, adapter->Key()))) return false;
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
        int32_t const second = SecondScale(id), tiles = item->tileCount / (1 + second * second); // of two passes the first one's: of 16x a sixteenth of the second's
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
        std::string const key = adapter ? ColorKey(id, adapter->Key()) : std::string();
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
        return o.colorRestore != ColorRestoreMode::Never && IdOf(c.adapter) == o.colorModel && c.key == ColorKey(c.item, c.adapter);
    }

    bool MainWindow::ColoringWaited() const
    {
        return RedrawWaited(0) || std::any_of(m_colorings.begin(), m_colorings.end(), [](auto const& c) { return !c->waiters.empty(); });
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
            if (auto const made = it->second.fields.find(ColorKey(id, adapter->Key())); made != it->second.fields.end()) first = made->second;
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
        std::string const adapterId = adapter->Key(), key = ColorKey(id, adapterId);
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
        // `tones`: only what the job is made of, its tones, its paint and the colors its strokes ask for, is waited for.
        auto const waited = [tones](Pass const& p) {
            int32_t const kind = p.adapter->info.kind;
            return !tones || kind == SRUP_ADAPTER_TONE || kind == SRUP_ADAPTER_PAINT || kind == SRUP_ADAPTER_STROKES;
        };
        // (Not the last of the list: one that was asked for before can come to its end after it.)
        auto const left = std::make_shared<ptrdiff_t>(std::count_if(missing.begin(), missing.end(), waited));
        for (Pass const& pass : missing)
        {
            std::function<void(EngineError const&)> waiter;
            if (then && waited(pass))
                waiter = [then, left](EngineError const& e) {
                    if (*left == 0 || (e.Ok() && --*left > 0)) return;
                    *left = 0;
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
            run->adapter = pass.adapter->Key();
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
            if (Adapters::Entry const* const tone = TonePass(id); tone && tone != pass.adapter) request.tone = FieldsToCome(id, tone->Key());
            request.sha256 = [adapters = m_adapters, path = pass.adapter->path] { return adapters->Sha256(path); };
            request.creativity = PassCreativity(w.options);
            request.highlights = w.options.toneHighlights;
            request.shadows = w.options.toneShadows;
            if (EngineApi const& api = Ctx().engine; RedrawsPhoto(pass.adapter->info) && w.source && api.srup_image_deep(w.source.get()))
                request.exact = [&api, from = SourceOf(api, w.source, w.input, w.options, w.measures, w.alpha)] { return ReadPhoto(api, from).px; };
            if (w.touch && w.touch->key.tones) request.touch = w.touch, request.light = w.light;
            if (pass.adapter->Paints() && LinesBy(id))
            {
                request.touch = w.touch ? w.touch : TouchOf(id);
                request.light = w.light;
                request.place = PlaceOf(Ctx().engine, SourceOf(Ctx().engine, w.source, w.input, w.options, w.measures, nullptr));
                request.lines = true;
                // The coloring without them: from the pass that the photo was shown with, or made with the first stroke, and kept for all.
                std::string const before = ColorKey(id, pass.adapter->Key(), false);
                if (!w.unpainted || w.unpaintedKey != before || w.unpaintedOf != w.input)
                    w.unpainted = std::make_shared<Engine::Unpainted>(), w.unpaintedKey = before, w.unpaintedOf = w.input;
                request.unpainted = w.unpainted;
                request.before = FieldsToCome(id, before);
                Adapters::Entry const& finder = *m_adapters->GrayHelper(*pass.adapter);
                std::string const grays = ColorKey(id, finder.Key(), false);
                if (!w.grays || w.graysKey != grays || w.graysOf != w.overlayInput) // (that stays while the pixels do)
                    w.grays = std::make_shared<Engine::GrayPasses>(), w.graysKey = grays, w.graysOf = w.overlayInput;
                request.grayBy = finder.path, request.grayInfo = finder.info, request.grays = w.grays;
                request.card = m_softCard, request.releases = m_softCard ? m_softCard->Releases() : 0;
                request.finder = m_objects;
                request.things = w.job ? w.things : SelectionModelFile();
            }
            if (pass.adapter->info.kind == SRUP_ADAPTER_STROKES)
            {
                request.touch = w.touch ? w.touch : TouchOf(id);
                request.light = w.light;
                request.place = PlaceOf(Ctx().engine, SourceOf(Ctx().engine, w.source, w.input, w.options, w.measures, nullptr));
                std::string const plain = ColorKey(id, pass.adapter->Key()) + "|" + std::to_string(reinterpret_cast<uintptr_t>(w.overlayInput.get()));
                if (!w.plain || w.plainKey != plain) w.plain = std::make_shared<Engine::PlainColors>(), w.plainKey = plain;
                request.plain = w.plain;
                if (!w.unpainted || w.unpaintedKey != "strokes|" + plain) w.unpainted = std::make_shared<Engine::Unpainted>(), w.unpaintedKey = "strokes|" + plain, w.unpaintedOf = w.input;
                request.unpainted = w.unpainted;
                request.finder = m_objects;
                request.things = w.job ? w.things : SelectionModelFile();
            }
            if (QueueItem const* const item = m_queue.Find(id); item && item->kind == ItemKind::Picture && w.source && w.source != w.input)
            {
                EngineApi const& api = Ctx().engine;
                SourceRect const region =
                    PlanInput({uint32_t(api.srup_image_width(w.source.get())), uint32_t(api.srup_image_height(w.source.get()))}, w.options, w.measures).region;
                if (region.w > api.srup_image_width(w.input.get()) && region.h > api.srup_image_height(w.input.get()))
                    request.whole = w.source, request.region = region;
            }
            request.step = [this, run](int32_t done, int32_t total) {
                if (m_closing || std::find(m_colorings.begin(), m_colorings.end(), run) == m_colorings.end()) return;
                run->done = done;
                run->total = total;
                UpdateColoringUi();
            };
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
                LimitPasses(it->second, fields);
                TouchNote("passes kept: " + std::to_string(it->second.fields.size()));
                if (auto const& t = fields->strokesTook; !fields->strokesBy.empty())
                    TouchNote("with strokes, ms: photo without them " + std::to_string(int(t[0])) + ", with them " + std::to_string(int(t[1])) + ", things " + std::to_string(int(t[2])) + ", mask " +
                              std::to_string(int(t[3])) + ", drawing " + std::to_string(int(t[4])) + ", laid together " + std::to_string(int(t[5])) + (fields->thingsMissed ? "; the network could not say what they are on" : ""));
                if (!fields->matched.empty()) TouchNote("colors matched: " + fields->matched);
                if (fields->info.kind == SRUP_ADAPTER_STROKES)
                    TouchNote("strokes, ms: the model " + std::to_string(int(fields->strokesTook[1])) + ", things " + std::to_string(int(fields->strokesTook[2])) + ", their edges " +
                              std::to_string(int(fields->strokesTook[3])) + (fields->thingsMissed ? "; the network could not say what they are on" : ""));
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
        if (result.Ok() && run->item == m_current) DrawLayers(); // the colors for the strokes: the job takes them from there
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
        if ((!it->second.toneId.empty() && !TonePass(id)) || (!it->second.paintId.empty() && !PaintPass(id)) || (!it->second.strokesId.empty() && !LinesBy(id) && !StrokePass(id)))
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
        if (w.rented) // never (it has neither tones nor paint of its own, nor a touch-up: TouchChanged), and never to be replaced: it is paid for
        {
            EngineError e;
            e.status = SRUP_CANCELLED;
            if (then) then(e);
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
        // What the file holds is another handle on it: whoever lets go of that, wherever that is, tells the worker thread to stop.
        w.healing = std::shared_ptr<Healing>(healing.get(), [healing](Healing*) {
            healing->dropped = true;
            healing->layers = nullptr;
        });
        bool const inputStands = !InputWaits(w); // the job's own picture: only its tiles are to be others
        Engine::Fields const strokes = w.strokesId.empty() || inputStands || LinesBy(id) ? nullptr : w.fields[StrokeKey(id, w.strokesId)];
        LayersWish layers = inputStands ? LayersWish{} : LayersFor(id, w.touch, strokes);
        healing->layers = std::move(layers.held);
        Engine::Fields const tones = w.toneId.empty() ? nullptr : inputStands ? w.toned : w.fields[w.toneId];
        Engine::Fields const paint = w.paintId.empty() ? nullptr : inputStands ? w.painted : w.fields[ColorKey(id, w.paintId)];
        Adapters::Entry const* const tiles = healing->job->UpscaleAdapter().empty() ? nullptr : m_adapters->ForRun(healing->job->UpscaleAdapter());
        // Another touch-up: the tiles it leaves as they are come from the job before, or from those kept for undo (TileStore.h).
        std::shared_ptr<TileStore> const undo = id == m_current ? m_undoTiles : std::make_shared<TileStore>();
        bool const keepTiling = !inputStands && (healing->job->TilesDone() > 0 || undo->Bytes() > 0);
        // With something painted on it (AdapterFields::without), the tiles stay as they are without that wherever it is not. Those are of a job of their own: the
        // one there is, when that was made without it, or the one that it has for this already. Not when anything else of the photo changed.
        std::shared_ptr<EngineJob> unpainted;
        if (paint && paint->without && !inputStands && w.painted && w.toned == tones && w.strength == w.strengthIn)
        {
            auto const colorsAlone = [](TouchStatePtr const& t) {
                return !t || std::all_of(t->touch.actions.begin(), t->touch.actions.end(), [](TouchActionPtr const& a) { return a->tool != TouchTool::Dodge && a->tool != TouchTool::Burn; });
            };
            TouchKey const was = w.touched ? w.touched->key : TouchKey{}, is = w.touch ? w.touch->key : TouchKey{};
            if (was.tones == is.tones && was.colors == is.colors && colorsAlone(w.touched) && colorsAlone(w.touch))
            {
                if (w.painted == paint->unpainted && !was.local) unpainted = healing->job;
                else if (w.painted->unpainted == paint->unpainted) unpainted = healing->job->Before();
            }
        }
        // The same for strokes and fills over a photo's own colors, whoever gave theirs.
        else if (!(paint && paint->without) && !inputStands && w.touch && w.touch->wishes && w.painted == paint && w.toned == tones && w.strength == w.strengthIn && SameButForColors(w.touched, w.touch))
            unpainted = w.touched && w.touched->wishes ? healing->job->Before() : healing->job;
        [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher, uint64_t id, std::shared_ptr<Healing> healing,
           EngineImage source, EngineImage input, UpscaleOptions options, PictureMeasures measures, std::shared_ptr<std::vector<uint8_t> const> alpha,
           InputEdits edits, std::shared_ptr<TouchedPicture const> touched, std::optional<srup_adapter_info> tiles, bool inputStands,
           std::shared_ptr<TileStore> undo, bool keepTiling, std::wstring settings, std::shared_ptr<EngineJob> unpainted) -> fire_and_forget {
            co_await resume_background();
            EngineApi const& api = Ctx().engine;
            TileStore::Taken taken;
            EngineError e;
            std::shared_ptr<EngineJob> job;
            try
            {
                srup_job_settings js{};
                api.srup_job_settings_init(&js);
                TouchedPicture made;
                EngineImage const seen = inputStands ? healing->job->Image()
                                                     : EditedInput(api, SourceOf(api, source, input, options, measures, alpha), edits, e, &made,
                                                                   [&] { return healing->dropped.load(); });
                if (e.Ok() && !inputStands && edits.touch && !(edits.touch->touch.tones == ToneSliders{})) // the viewer shows its tiles with other sliders, too
                    if (auto const light = edits.light->Of(api, *input, e)) made.sliders = PositionOf(api, *light, edits.touch->touch.tones, e);
                if (!inputStands) touched = edits.touch ? std::make_shared<TouchedPicture const>(std::move(made)) : nullptr;
                if (e.Ok()) e = CaptureError(api, api.srup_job_get_settings(healing->job->Get(), &js));
                js.gentle = edits.paint ? edits.paint->gentle : 0;
                if (e.Ok()) job = EngineJob::Create(api, seen, js, e, nullptr, healing->job->Chooser(), keepTiling);
                if (job) job->SetEdited(inputStands ? healing->job->Edited() : edits.Any());
                if (job && inputStands) job->SetUncolored(healing->job->UncoloredBy());
                else if (job && edits.touch && std::any_of(edits.touch->touch.actions.begin(), edits.touch->touch.actions.end(), [](TouchActionPtr const& a) { return HasColor(a->tool); }))
                    job->SetUncolored([&api, from = SourceOf(api, source, input, options, measures, alpha), bare = edits.WithoutColors()](EngineError& error) {
                        return EditedInput(api, from, bare, error);
                    });
                if (e.Ok() && edits.paint) e = job->HoldColors(*edits.paint, tiles ? &*tiles : nullptr, touched ? touched->held.get() : nullptr);
                if (e.Ok() && touched) e = job->HoldHints(touched->hints);
                // Outside of what is painted the picture stays as it is without that. Of a photo colored from black and white the coloring says where that is; of
                // any other the colors that are laid on it.
                bool const lines = edits.paint && edits.paint->without;
                EngineJob::Mask around;
                if (lines) around = {edits.paint->around, edits.paint->width, edits.paint->height};
                else if (touched && touched->hints)
                {
                    PixelSize const size{uint32_t(api.srup_image_width(seen.get())), uint32_t(api.srup_image_height(seen.get()))};
                    double const k = std::min(1.0, 1024.0 / std::max(size.w, size.h));
                    around.w = std::max(1, int32_t(std::lround(size.w * k))), around.h = std::max(1, int32_t(std::lround(size.h * k)));
                    around.values.resize(size_t(around.w) * around.h);
                    touched->drawn.HintWeights({0, 0, around.w, around.h}, around.w, around.h, around.values.data());
                    around.values = AroundMask(around.values, around.w, around.h);
                }
                if (e.Ok() && !around.values.empty() && !healing->dropped)
                {
                    srup_job_settings same{};
                    api.srup_job_settings_init(&same);
                    e = CaptureError(api, api.srup_job_get_settings(job->Get(), &same)); // the tiling, too
                    if (unpainted && unpainted->Grid().tiling != same.tiling) unpainted = nullptr;
                    if (e.Ok() && !unpainted)
                    {
                        EngineImage plain = inputStands && healing->job->Before() ? healing->job->Before()->Image() : nullptr;
                        if (!plain)
                        {
                            InputEdits was = lines ? edits : WithoutColors(edits);
                            if (lines) was.paint = edits.paint->without;
                            plain = EditedInput(api, SourceOf(api, source, input, options, measures, alpha), was, e, nullptr, [&] { return healing->dropped.load(); });
                        }
                        if (e.Ok() && plain) unpainted = EngineJob::Create(api, plain, same, e);
                        if (unpainted && keepTiling) undo->Fill(*unpainted, healing->job.get(), settings);
                    }
                    if (e.Ok() && unpainted) e = job->KeepOutside(unpainted, around.values, around.w, around.h);
                }
                if (e.Ok() && keepTiling && !healing->dropped) taken = undo->Fill(*job, healing->job.get(), settings), taken.alike = job->GoOn(*healing->job);
            }
            catch (std::bad_alloc const&)
            {
                e.status = SRUP_E_HOST_OUT_OF_MEMORY;
            }
            e.pass = !inputStands && (edits.tones || edits.paint);
            e.touchUp = !inputStands && !e.pass;
            dispatcher.TryEnqueue([weak, id, healing, job, edits, touched, taken, e] {
                if (auto self = weak.get()) self->OnJobHealed(id, healing, job, edits, touched, taken, e);
            });
        }(get_weak(), DispatcherQueue(), id, healing, w.source, w.input, w.options, w.measures, w.alpha,
          InputEdits{tones, w.options.toneHighlights, w.options.toneShadows, w.greyed, paint, paint ? PaintStrength(w, paint->info, w.options) : 1.0, w.touch, w.light, strokes, std::move(layers.drawn)},
          w.touchPicture, tiles ? std::optional(tiles->info) : std::nullopt, inputStands, undo, keepTiling, FirstBase(w), unpainted);
    }

    void MainWindow::OnJobHealed(uint64_t id, std::shared_ptr<Healing> const& healing, std::shared_ptr<EngineJob> const& job, InputEdits const& edits,
                                 std::shared_ptr<TouchedPicture const> const& touched, TileStore::Taken const& taken, EngineError const& e)
    {
        if (m_closing) return;
        EngineError result = e;
        auto it = m_work.find(id);
        if (it == m_work.end() || it->second.healing != healing) result.status = SRUP_CANCELLED; // another job is made by now
        else
        {
            ItemWork& w = it->second;
            w.healing = nullptr;
            w.healFailed = !result.Ok(); // then not again by itself
            if (result.Ok())
            {
                bool const otherInput = InputWaits(w);
                if (otherInput && id == m_current) m_undoTiles->Replace(*healing->job, taken, FirstBase(w));
                if (id == m_current) m_touchLineJob = taken.before.empty() && taken.kept.empty() ? 0 : job->Id();
                if (otherInput && w.first && !w.job->IsPlanned()) w.before = w.job;
                if (otherInput && w.middle && !w.middle->IsPlanned()) w.middleBefore = w.middle;
                TouchNote("the job is there: " + std::to_string(taken.before.size()) + " tiles from the one before, " + std::to_string(taken.kept.size()) + " from undo, " + std::to_string(taken.alike) + " nearly as before, of " +
                          std::to_string(job->Grid().tile_count) + ", to compute " + std::to_string(int(job->Share() * 100)) + " %");
                if (job->Crowded()) NoteTilesInstead("Other programs hold too much graphics memory for one pass: the picture is made in tiles.");
                for (auto const& c : m_colorings) // a restoration's pass under way is of this job too
                    if (c->job == FirstJob(w)) c->job = job;
                if (otherInput && !w.first && id == m_current)
                {
                    StepAfter(*w.job, *w.job, *job, taken.before);
                    SoftLayer const* const soft = w.redrawn && w.redrawn->For().soft && w.redrawn->JobId() == w.job->Id() ? w.redrawn->For().soft.get() : nullptr;
                    std::vector<int32_t> same; // to the pixel, with the colors that are held
                    for (int32_t i = 0; soft && m_afterStep.to == job->Id() && i < job->Grid().tile_count; ++i)
                        if (std::find(m_afterStep.changed.begin(), m_afterStep.changed.end(), i) == m_afterStep.changed.end()) same.push_back(i);
                    w.softLook = same.empty() ? nullptr : SoftLook(*soft, *job, same);
                }
                (w.first ? w.first : w.job) = job;
                if (EngineError none; w.first && (w.job->IsPlanned() || otherInput)) // its tiles go by the first pass's, and it is made of that one's result
                    if (Version passes = w; PlanPasses(passes, job, none, w.before.get()))
                    {
                        if (w.before && id == m_current) StepAfter(*w.job, *w.before, *passes.job, {}); // what is on screen waits for the second one
                        w.job = passes.job;
                        w.middle = passes.middle;
                        w.firstView = nullptr;
                        w.second = nullptr;
                        w.secondFailed = false;
                    }
                if (QueueItem* item = m_queue.Find(id))
                {
                    item->tileCount = TileCount(w);
                    item->tileDone = TilesHeld(w);
                }
                w.toned = edits.tones;
                w.painted = edits.paint;
                w.touched = edits.touch;
                w.strokesOf = edits.strokes;
                w.thingsIn = w.things;
                w.strengthIn = w.strength;
                w.strokesIn = w.strokesId;
                w.touchPicture = touched;
            }
        }
        auto const waiters = std::move(healing->waiters);
        healing->waiters.clear();
        if (waiters.empty() && !result.Ok() && !result.Cancelled()) ShowMessage(ColoringErrorText(result), InfoBarSeverity::Error);
        for (auto const& fn : waiters) fn(result);
        if (!result.Ok() || id != m_current) return;
        SyncAfter();
        UpdateRunEstimate();
        UpdatePreview();
        if (!m_previewRequest && !m_previewDue) ResyncComplete(id); // no tile is to come: all from undo, or no model
        UpdateUpscaleUi();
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
        default: return StrF(e.pass ? L"MsgPassFailed" : e.touchUp ? L"MsgTouchUpFailed" : L"MsgColoringFailed", {e.noModel ? std::wstring(Str(L"ErrorNoModel")) : std::wstring(to_hstring(e.message))});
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

    void MainWindow::StopColoring()
    {
        StopColoring([](ColorRun const&) { return true; });
        StopRedraw(0);
    }
    void MainWindow::StopColoringOf(uint64_t id)
    {
        StopColoring([id](ColorRun const& c) { return c.item == id; });
        StopRedraw(id);
    }

    // Cancel outside a run: the colour steps stop, and do not start again by themselves.
    void MainWindow::CancelColoring()
    {
        for (auto const& c : m_colorings)
            if (auto it = m_work.find(c->item); it != m_work.end())
            {
                if (c->pass) it->second.passDeclined.insert(c->key);
                else it->second.colorDeclined = c->key;
            }
        if (RedrawWaited(0)) m_previewHeld = PreviewView(); // or the preview would go on with it
        StopColoring();
        SyncAfter(); // what the picture shown had of them goes
        UpdateRunEstimate(); // the progress and the button, now that nobody waits any more
        UpdateUpscaleUi();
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
        std::string const key = ColorKey(m_current, AdapterFor(m_current)->Key());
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
        std::string const key = ColorKey(id, adapter->Key());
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
        std::string const key = ColorKey(id, adapter->Key());
        if (!w.job || !w.input || w.key != JobKey() || w.chroma.count(key) || w.overlay.count(key) || w.overlayAsked == key ||
            AdapterWeight(o, *adapter, w) <= 0)
            return;
        // With Recover tones on: of the picture healed, by a pass queued before this one at the latest.
        Engine::PendingFields tone;
        if (Adapters::Entry const* const pass = TonePass(id))
        {
            tone = FieldsToCome(id, pass->Key());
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
        if (Adapters::Entry const* const tone = TonePass(id); tone && w.passDeclined.count(tone->Key()) && !w.fields.count(tone->Key()) && !PassOf(id))
            return false;
        std::string const key = ColorKey(id, adapter->Key());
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
        auto const overlay = w.overlay.find(ColorKey(id, adapter->Key()));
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
            double const by = double(g.output_width) / FirstJob(it->second)->Grid().output_width; // (Ultra upscale: less than 1)
            int32_t const x0 = int32_t(std::floor(changed.x * by)), y0 = int32_t(std::floor(changed.y * by));
            changed = {x0, y0, std::min(g.output_width, int32_t(std::ceil((changed.x + changed.width) * by))) - x0, std::min(g.output_height, int32_t(std::ceil((changed.y + changed.height) * by))) - y0};
        }
        // A step that goes on: what it had is on screen already, but for a tile that came as it was stopped.
        bool const whole = changed.width >= g.output_width && changed.height >= g.output_height;
        if (whole && m_patchesDue != 0)
        {
            m_recolor.Again();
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
    // once it is there. Made on a worker thread; the one before stays until then, unless it is another picture's. Strokes are not in it, but for
    // those that the first pass's result has, and best without the touch-up's sliders: all of that is laid over it (TouchShow.h). So a slider that
    // moves asks for nothing here.
    void MainWindow::SyncAfterSource()
    {
        std::wstring key, place, part; // part: of which photo, whatever it is made from
        ColorStep color;
        SourceRect region;
        bool pending = false, passing = false; // something is to come; an adapter's pass is
        QueueItem const* item = m_queue.Find(m_current);
        auto it = m_work.find(m_current);
        UpscaleOptions const o = OptionsFor(m_current);
        TouchStatePtr const shown = ShownTouch(), settled = TouchOf(m_current);
        std::shared_ptr<ImagePyramid const> const second = it != m_work.end() && it->second.key == JobKey() ? it->second.firstView : nullptr; // of 16x
        std::shared_ptr<ImagePyramid const> const source = second ? second : m_image;
        SourceTouch touch; // the sliders of the photo's touch-up, if they are to be in it
        bool const picture = m_image && HasImage(m_view) && item && item->kind == ItemKind::Picture && !item->viewOnly;
        // A touch-up, or a tool that makes strokes, needs a picture here in any case: on the photo itself it may be hidden (Show original).
        bool const drawn = picture && (shown || Draws(ActiveTool()));
        bool bare = true;
        Engine::Fields lines; // colors that were made with strokes on the photo: they have these in them
        ItemWork nothing; // a photo with a touch-up shows it at once, before anything has been made of it
        if (picture && (drawn || (it != m_work.end() && (o.colorRestore != ColorRestoreMode::Never || o.tone || second || it->second.skinStep.Active()))))
        {
            ItemWork& w = it != m_work.end() ? it->second : nothing;
            std::wstring fields;
            for (Pass const& pass : PassesFor(m_current))
            {
                if (pass.adapter->info.kind == SRUP_ADAPTER_STROKES) continue; // laid over it, as the strokes
                auto made = w.fields.find(pass.key);
                if (made == w.fields.end() && pass.adapter->info.kind == SRUP_ADAPTER_PAINT) // it is to see other tones: until then the colors it gave before
                    made = std::find_if(w.fields.begin(), w.fields.end(), [&](auto const& f) { return f.second == w.painted; });
                if (made == w.fields.end() || (second && pass.adapter->info.kind == SRUP_ADAPTER_TONE)) continue; // the first pass has the tones
                fields += std::to_wstring(reinterpret_cast<uintptr_t>(made->second.get())) + L",";
                if (pass.adapter->info.kind == SRUP_ADAPTER_PAINT) AddPaint(color, w, made->second, second ? nullptr : w.overlay[made->first], o), lines = !second && made->second->strokes ? made->second : nullptr;
                else if (pass.adapter->info.kind == SRUP_ADAPTER_GUIDED)
                {
                    color.grey = true; // its colours, as the overlay below, on the photo's tones alone
                    if (o.contrast > 0) color.curve = made->second, color.contrast = o.contrast;
                }
                else AddPass(color, pass, made->second, o, RestoredWeight(o, w, false));
            }
            Adapters::Entry const* adapter = o.colorRestore != ColorRestoreMode::Never ? AdapterFor(m_current) : nullptr;
            ChromaMaps const& maps = adapter && !(second && w.chroma.count(ColorKey(m_current, adapter->Key()))) ? w.overlay : w.chroma;
            std::string const colorizer = o.colorRestore == ColorRestoreMode::Never ? std::string() : adapter ? adapter->Key() : SelectedColorizer();
            if (auto const chroma = colorizer.empty() ? maps.end() : maps.find(ColorKey(m_current, colorizer)); chroma != maps.end())
            {
                color.colorize = Ctx().engine.srup_colorize_apply;
                color.chroma = chroma->second;
                color.weight = adapter ? AdapterWeight(o, *adapter, w) : ColorizeWeight(o.colorRestore, BwResidue(w));
                color.keepTint = color.grey ? 0 : o.keepTint;
            }
            if (w.job && w.job->TilesDone() < w.job->Grid().tile_count) color.skin = w.skinStep;
            // Where the colors depend on the light, or on other colors, the sliders have to be below them: those that have settled.
            if (!second && settled && !(settled->touch.tones == ToneSliders{}) && (color.Tones() || color.curve || color.lighter || color.restored || color.apply || color.skin.Active()))
                touch.state = StateOf(TouchUp{settled->touch.tones, {}});
            if (second && w.touchPicture) color.hints = w.touchPicture->hints; // `place` tells it from that of another touch-up
            region = PlanInput({m_image->Width(), m_image->Height()}, o).region;
            part = std::to_wstring(m_current) + L"|" + std::to_wstring(region.x) + L"," + std::to_wstring(region.y) + L"," + std::to_wstring(region.w) + L"," +
                   std::to_wstring(region.h);
            place = std::to_wstring(reinterpret_cast<uintptr_t>(source.get())) + L"|" + part;
            if (second) region = {0, 0, double(second->Width()), double(second->Height())};
            passing = std::any_of(m_colorings.begin(), m_colorings.end(), [&](auto const& c) { // one that this picture gets something of
                Adapters::Entry const* const by = c->pass && c->item == m_current ? m_adapters->Find(c->adapter) : nullptr;
                return by && by->info.kind != SRUP_ADAPTER_STROKES;
            });
            pending = passing || (adapter && w.overlayPending);
            if (touch.state)
            {
                touch.api = &Ctx().engine;
                LightOf const of = ShownLight();
                touch.light = of.light;
                touch.input = of.input;
                fields += (touch.input ? L"touch " : L"touch of the photo ") + touch.state->text;
            }
            if (color.Active() || touch.state)
                key = place + L"|" + std::to_wstring(reinterpret_cast<uintptr_t>(color.chroma.get())) + L"|" + std::to_wstring(color.weight) + L"|" +
                      std::to_wstring(color.keepTint) + L"|" + fields + L"|" + std::to_wstring(color.contrast) + L"," + std::to_wstring(color.strength) + L"," + std::to_wstring(color.grainAmount) + L"|" +
                      std::to_wstring(color.tone.highlights) + L"|" + std::to_wstring(color.tone.shadows) + (color.skin.Active() ? L"|" + color.skin.Key() : L"");
            else if (second) key = place;
            bare = key.empty();
            if (bare && drawn) key = place + L"|the photo";
        }
        if (key == m_afterSourceKey || ((passing || (bare && pending)) && place == m_afterSourcePlace)) return;
        m_afterSourceKey = key;
        if (m_afterSourceStop) *m_afterSourceStop = true;
        m_afterSourceStop = std::make_shared<std::atomic<bool>>(false);
        ++m_standInAsked;
        // (Not when only its source is another, as when of 16x the first pass's result gives way to the photo.)
        if (key.empty() || part != m_afterSourcePart) drawn && !second ? SetStandIn(m_image, region) : SetStandIn(nullptr, {});
        TouchMade made; // what it is made with, but for the sliders of `touch`
        if (second) made = MadeOf(it->second);
        else made.laid = color.colorize != nullptr, made.inside = lines ? TouchPaint(lines->strokes, &lines->strokes->actions) : nullptr;
        m_afterSourcePlace = place;
        m_afterSourcePart = part;
        if (key.empty() || (!color.Active() && !touch.state)) // the photo or the first result as it is
        {
            m_standInShown = m_standInAsked; // those under way are not wanted
            if (!key.empty()) SetStandIn(source, region, made, second != nullptr);
            return;
        }
        MakeStandIn({source, region, color, touch, place, made, m_standInAsked, second != nullptr, lines});
    }

    // The one before was told to stop.
    void MainWindow::MakeStandIn(StandInWork work)
    {
        [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher, StandInWork work, std::shared_ptr<std::atomic<bool>> stop) -> fire_and_forget {
            co_await resume_background();
            SourceRect placed;
            work.touch.stop = [stop] { return stop->load(); };
            std::shared_ptr<ImagePyramid> colored = *stop ? nullptr : ColorSource(*work.source, work.region, work.color, placed, work.touch);
            if (colored && (work.touch.state || work.colored))
                try
                {
                    if (work.colored && (work.made.drawn = work.colored->strokes->Drawn(work.touch.stop), *stop)) co_return;
                    LightOf const of{work.touch.light, work.touch.input, work.source, work.region};
                    if (work.touch.state && !(work.made.sliders = of.Position(Ctx().engine, work.touch.state->touch.tones))) colored = nullptr;
                }
                catch (std::bad_alloc const&)
                {
                    colored = nullptr;
                }
            if (!colored && *stop) co_return;
            dispatcher.TryEnqueue([weak, colored, placed, work] {
                auto self = weak.get();
                if (!self || self->m_closing) return;
                if (work.place != self->m_afterSourcePlace || work.number <= self->m_standInShown || !self->m_renderer) return;
                self->m_standInShown = work.number;
                self->SetStandIn(colored, placed, work.made, work.first);
                TouchNote("the source side is on screen");
            });
        }(get_weak(), DispatcherQueue(), std::move(work), m_afterSourceStop);
    }

    // Runs `then` once the finished upscale of `id` has its tones and colours: at once when it needs none, else after the
    // adapters' steps (and the model's load, if it is not loaded). Not Ok: cancelled, or why there are none.
    void MainWindow::WithColors(uint64_t id, std::function<void(EngineError const&)> then)
    {
        if (!NeedsPass(id) && !NeedsColoring(id) && !RedrawLacks(id))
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
            else if (NeedsColoring(id)) StartColoring(id, again);
            else WithRedraw(id, again); // the strokes of the Restore brush, and the small faces
        };
        if (m_modelState == ModelState::Loaded && SamePath(m_loadedModel, Ctx().settings.model))
        {
            step();
            return;
        }
        if (!PictureRun()) RunStatusText().Text(Str(L"RunStatusLoading"));
        auto const work = m_work.find(id);
        bool const has = work != m_work.end() && work->second.job;
        std::weak_ptr<EngineJob> const job = has ? FirstJob(work->second) : nullptr;
        LoadSelectedModel([this, id, then, step, has, job, base = has ? work->second.base : std::wstring()](bool ok) {
            if (auto const w = m_work.find(id); ok && has && (w == m_work.end() || !w->second.job || FirstJob(w->second) != job.lock() || w->second.base != base))
            {
                EngineError gone; // the settings are others by now: nobody else would say that nothing is written
                gone.status = SRUP_CANCELLED;
                UpdateRunEstimate();
                return then(gone);
            }
            if (ok && (NeedsPass(id) || NeedsColoring(id) || RedrawLacks(id)))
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
            if (adapter && RedrawsPhoto(adapter->info))
                return c.done < 1 ? StrF(L"RunStatusRedrawingFirst", {name}) : StrF(L"RunStatusRedrawing", {name, std::to_wstring(c.done), std::to_wstring(c.total)});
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
