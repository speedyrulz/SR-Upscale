// A dropped or opened upscaled PNG, JPEG or WebP (UI design 6.2): its record restores the settings, its original is looked for
// beside it, and the message offers Undo and "Use as source".
#include "pch.h"
#include "FacesAt.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"
#include "CrashLog.h"
#include "OutputSize.h"

#include <shlobj_core.h>

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;

namespace winrt::SRUpscale::implementation
{
    using namespace srup_app;

    namespace
    {
        // A file type that can carry the parameter record: PNG, JPEG or WebP.
        bool IsRecordTypePath(std::wstring const& path)
        {
            size_t const dot = path.find_last_of(L'.');
            if (dot == std::wstring::npos) return false;
            wchar_t const* ext = path.c_str() + dot;
            return _wcsicmp(ext, L".png") == 0 || _wcsicmp(ext, L".jpg") == 0 || _wcsicmp(ext, L".jpeg") == 0 ||
                   _wcsicmp(ext, L".webp") == 0;
        }

        // Whether the picture of the record (16x: that of its first pass) is a single tile of the plan fitted by area.
        bool OneTile(RecordSettings const& r)
        {
            int32_t const scale = r.options.twice || r.ultra ? 4 : std::max(1, r.options.scale), by = r.options.twice ? 16 : std::max(1, r.options.scale);
            srup_grid g{};
            g.size = sizeof(g);
            if (r.trueInput.w > 0)
                return Ctx().engine.srup_grid_compute_ex &&
                       Ctx().engine.srup_grid_compute_ex(int32_t(r.trueInput.w), int32_t(r.trueInput.h), 4, kMinOverlap, SRUP_TILING_AREA, &g) == SRUP_OK && g.tile_count == 1;
            return Ctx().engine.srup_grid_compute_ex &&
                   Ctx().engine.srup_grid_compute_ex(r.outputWidth / by, r.outputHeight / by, scale, kMinOverlap, SRUP_TILING_AREA, &g) == SRUP_OK && g.tile_count == 1;
        }

        std::wstring FileNameOnly(std::wstring const& path)
        {
            size_t const p = path.find_last_of(L"\\/");
            return p == std::wstring::npos ? path : path.substr(p + 1);
        }

        // "BF16 (diffusion_pytorch_model.safetensors)" from the record's model section.
        std::wstring RecordModelText(RecordSettings const& r)
        {
            std::wstring kind = r.modelPrecision == "bf16" ? L"BF16" : r.modelPrecision.rfind("int8", 0) == 0 ? L"INT8" : FromUtf8(r.modelPrecision);
            if (r.modelGeneration == "A") kind += L" art0123";
            if (r.modelName.empty()) return kind;
            return kind.empty() ? FromUtf8(r.modelName) : kind + L" (" + FromUtf8(r.modelName) + L")";
        }
    }

    // On a worker thread: the record of a single PNG, JPEG or WebP, if it has one; the original looked for by name and hash.
    // A file whose record there is no memory for is one without a record.
    DroppedResult ReadDroppedResult(std::wstring const& path)
    try
    {
        DroppedResult d;
        d.path = path;
        EngineApi const& api = Ctx().engine;
        if (!api.srup_image_read_record || !IsRecordTypePath(path)) return d;
        srup_record_state state = SRUP_RECORD_NONE;
        srup_record* record = nullptr;
        if (api.srup_image_read_record(path.c_str(), &state, &record) != SRUP_OK) return d;
        d.state = state;
        if (record)
        {
            if (state == SRUP_RECORD_VALID) d.parsed = ReadRecordSettings(api.srup_record_json(record), d.settings);
            api.srup_record_destroy(record);
        }
        if (d.parsed) d.original = FindOriginal(path, d.settings.sourceName, d.settings.sourceSha256);
        return d;
    }
    catch (std::exception const&)
    {
        DroppedResult d;
        d.path = path;
        return d;
    }

    bool HasResultRecord(std::wstring const& path)
    {
        EngineApi const& api = Ctx().engine;
        if (!api.srup_image_read_record || !IsRecordTypePath(path)) return false;
        srup_record_state state = SRUP_RECORD_NONE;
        srup_record* record = nullptr;
        if (api.srup_image_read_record(path.c_str(), &state, &record) != SRUP_OK) return false;
        if (record) api.srup_record_destroy(record);
        return state == SRUP_RECORD_VALID || state == SRUP_RECORD_NEWER; // a damaged record makes an ordinary image
    }

    void MainWindow::OnResultDropped(DroppedResult d, bool append)
    {
        // The row: the original with the dropped file as its saved result, or the result alone, shown as it is.
        QueueItem item;
        bool const withOriginal = !d.original.empty();
        item.path = withOriginal ? d.original : d.path;
        AddPlan plan;
        plan.files.push_back(item);
        bool const replacing = !PictureRun() && !AnyRentedKept() && (!append || m_queue.Items().empty());
        if (replacing)
        {
            StopPreview();
            StopColoring();
            m_work.clear();
            ForgetTouches();
            ForgetSizes();
            m_current = 0;
        }
        auto added = m_queue.Add(std::move(plan), !replacing);
        if (replacing) // as ApplyPlan: the files of the videos are closed, and one that is kept has its size again
        {
            ClosePlayer();
            m_videoSources.clear();
            ProbeVideos();
        }
        if (added.empty())
        {
            // Already in the queue (during a run, or handed over by another start): show it, its state and its tiles
            // untouched. Outside a run the settings are offered.
            auto const& items = m_queue.Items();
            auto const queued = std::find_if(items.begin(), items.end(), [&](QueueItem const& q) { return SamePath(q.path, item.path); });
            if (queued == items.end()) return;
            uint64_t const id = queued->id;
            ShowItem(id);
            UpdateRunEstimate();
            if (PictureRun()) return;
            std::wstring const name = FileNameOnly(d.path);
            if (d.state == SRUP_RECORD_NEWER || !d.parsed)
            {
                ShowMessage(StrF(L"MsgResultNewer", {name}), InfoBarSeverity::Informational);
                return;
            }
            m_dropped[id] = std::move(d);
            ShowMessageActions(StrF(L"MsgResultQueued", {name}), InfoBarSeverity::Informational,
                               {{Str(L"ApplySettingsButton"), [this, id] { ApplyOfferedSettings(id); }}});
            return;
        }
        uint64_t const id = added.front();
        QueueItem* row = m_queue.Find(id);
        if (withOriginal)
        {
            row->state = ItemState::Saved;
            row->outputPath = d.path;
        }
        else row->viewOnly = true;
        if (replacing) NewPicture();
        m_dropped[id] = d;
        RefreshQueueRows();
        if (replacing || m_current == 0) ShowItem(id);
        UpdateQueueSummary();
        UpdateRunEstimate();

        std::wstring const name = FileNameOnly(d.path);
        if (d.state == SRUP_RECORD_NEWER || !d.parsed)
        {
            ShowMessage(StrF(L"MsgResultNewer", {name}), InfoBarSeverity::Informational);
            LoadForFiles();
            return;
        }
        if (!replacing)
        {
            // Settings do not change under a running job, nor under the files already queued: the message offers them.
            ShowMessageActions(StrF(PictureRun() ? L"MsgResultDuringRun" : L"MsgResultJoined", {name}), InfoBarSeverity::Informational,
                               {{Str(L"ApplySettingsButton"), [this, id] { ApplyOfferedSettings(id); }}, {Str(L"UseAsSourceButton"), [this, id] { UseAsSource(id); }}});
            LoadForFiles();
            return;
        }
        ApplyDroppedSettings(id);
        LoadForFiles(); // last: the settings may have chosen another model, which is loading then
    }

    // The button beside a photo that was in the list, or came into it: its own touch-up, or the lack of one, gives way to the picture's.
    void MainWindow::ApplyOfferedSettings(uint64_t id, std::optional<SettingsStep> const& undoTo)
    {
        auto const found = m_dropped.find(id);
        if (found == m_dropped.end() || !m_queue.Find(id)) return;
        TouchUp const& its = found->second.settings.touch.touch;
        auto const apply = [this, id, undoTo] {
            if (!PictureRun() && m_queue.Find(id) && id != m_current) ShowItem(id); // so that it is a step of the photo
            ApplyDroppedSettings(id, undoTo);
        };
        if (PictureRun() || !Ctx().settings.advanced || SameTouch(TouchOf(id), its.Empty() ? nullptr : StateNow(its))) apply(); // (in a run it only says "later")
        else BeforeTouchLoss({.only = id}, apply);
    }

    // The same file by fingerprint, else one of the same name and precision.
    int32_t MainWindow::ModelOf(RecordSettings const& r) const
    {
        for (size_t i = 0; i < m_catalog.transformers.size(); ++i)
            if (!r.modelFingerprint.empty() && r.modelFingerprint == m_catalog.transformers[i].info.fingerprint) return int32_t(i);
        for (size_t i = 0; i < m_catalog.transformers.size(); ++i)
        {
            auto const& m = m_catalog.transformers[i];
            if (!r.modelName.empty() && _wcsicmp(FileNameOnly(m.path).c_str(), FromUtf8(r.modelName).c_str()) == 0 &&
                (r.modelPrecision != "bf16") == (m.info.precision != SRUP_PRECISION_BF16))
                return int32_t(i);
        }
        return -1;
    }

    // With Advanced off: the model, the scale and Creativity, which are on screen, and nothing that is not.
    void MainWindow::TakeSimpleSettings(uint64_t id)
    {
        DroppedResult const& d = m_dropped.find(id)->second;
        RecordSettings const& r = d.settings;
        auto& s = Ctx().settings;
        SettleSteps(); // a change made just before is a step of its own
        m_restoreUndo = CurrentStep();
        m_restoreUndoOf = m_current;
        SettingsStep const own = OwnStep(m_current);
        m_restoreTouch.reset();
        if (!r.automatic) // (else they are the mode's)
        {
            s.options.creativity = r.options.creativity;
            s.options.twice = r.options.twice;
            s.options.evenBlur = r.options.evenBlur;
            if (!r.options.twice) s.options.scale = r.options.scale; // 16x: what it goes back to stays
            OutputSettings const was = std::exchange(s.options.output, r.options.output);
            if (r.options.output.mode != OutputMode::Area) s.options.output.area = was.area;
            if (!r.options.output.Numbered() || r.options.output.mode == OutputMode::Area) s.options.output.pixels = was.pixels;
            s.options.scaleAuto = false; // the scale that was used
            s.options.trueSize = r.options.trueSize;
        }
        LoadOptionsToUi();
        std::wstring modelNote;
        if (int32_t const match = ModelOf(r); match >= 0 && match != ModelCombo().SelectedIndex()) ModelCombo().SelectedIndex(match); // loads it (OnModelChanged)
        else if (match < 0 && !r.modelName.empty())
        {
            ModelFile const* current = SelectedModel();
            modelNote = std::wstring(StrF(L"MsgModelNotInstalled", {RecordModelText(r), current ? DescribeModel(current->info) : std::wstring(Str(L"ModelNone"))}));
        }
        CheckScaleForModel();
        UpdateScaleButtons();
        // Shown as the result of these settings only when nothing but them has made it.
        bool const more = NeedsAdvanced(r);
        m_restoreOffer = more ? id : 0;
        bool const otherChain = !more && OtherTrueSize(r), same = !more && !otherChain && r.passes == 1 && !UnevenTiles(r, OneTile(r)) && TilingOf(r, s.tiling, OneTile(r)) == s.tiling &&
                          (!r.hasOverlap || std::abs(SnapToStep(r.overlap, MinOverlap(s.tiling), 0.75, 0.05) - s.overlap) < 1e-6) &&
                          (r.vaePrecision == "fp16") == (s.vaePrecision == VaePrecision::Fp16);
        // (Else the key stays: a new row has none, and one that was here before fits its file again with Advanced on.)
        if (QueueItem* item = m_queue.Find(id); same && item && item->state == ItemState::Saved && SamePath(item->outputPath, d.path)) item->resultKey = JobKey(id), item->resultOutput = s.options.output;
        Ctx().Save();
        UpdateViewerGeometry();
        UpdateSizesText();
        SwitchVersion(m_current);
        SyncAfter();
        UpdateRunEstimate();
        RequestPreview();
        NoteStep();

        QueueItem const* item = m_queue.Find(id);
        std::wstring text = std::wstring(StrF(item && item->viewOnly ? L"MsgResultSimpleAlone" : L"MsgResultSimple", {FileNameOnly(d.path)})) + modelNote;
        if (otherChain) text += Str(L"MsgTrueSizeOther");
        if (r.passes > 1) text += StrF(L"MsgPassesGone", {std::to_wstring(r.passes)});
        std::vector<std::pair<hstring, std::function<void()>>> actions;
        if (more)
        {
            text += Str(L"MsgResultMadeAdvanced");
            actions.push_back({Str(L"TurnOnAdvancedButton"), [this, id, own] {
                                   if (PictureRun()) return ShowMessage(Str(L"MsgRestoreAfterRun"), InfoBarSeverity::Informational);
                                   SetAdvanced(true);
                                   ApplyOfferedSettings(id, own); // which asks before a touch-up of its own is lost
                               }});
        }
        actions.push_back({Str(L"UndoButton"), [this] { UndoRestore(); }});
        actions.push_back({Str(L"UseAsSourceButton"), [this, id] { UseAsSource(id); }});
        ShowMessageActions(hstring(text), more || !modelNote.empty() ? InfoBarSeverity::Warning : InfoBarSeverity::Success, std::move(actions));
        m_restoreShown = true;
    }

    // Advanced was turned on with a picture there that was opened without it: what it still has is offered, whichever button was pressed.
    void MainWindow::OfferTheRest()
    {
        auto const found = m_dropped.find(m_restoreOffer);
        if (found == m_dropped.end() || found->second.applied || !m_queue.Find(m_restoreOffer)) return void(m_restoreOffer = 0);
        ShowMessageActions(StrF(L"MsgResultRest", {FileNameOnly(found->second.path)}), InfoBarSeverity::Informational,
                           {{Str(L"ApplySettingsButton"), [this, id = m_restoreOffer] { ApplyOfferedSettings(id); }}});
        m_restoreShown = true; // it closes when Advanced is turned off again
    }

    void MainWindow::ApplyDroppedSettings(uint64_t id, std::optional<SettingsStep> const& undoTo)
    {
        auto found = m_dropped.find(id);
        if (found == m_dropped.end() || !found->second.parsed) return;
        if (PictureRun())
        {
            ShowMessage(Str(L"MsgRestoreAfterRun"), InfoBarSeverity::Informational);
            return;
        }
        if (m_scanPending)
        {
            // The model list is not in yet (a result opened at start-up): the recorded model could not be matched, so
            // the restore waits for OnModelsScanned instead of reporting the model as not installed.
            m_restoreAfterScan = id;
            m_restoreAfterScanUndo = undoTo;
            return;
        }
        m_restoreAfterScan = 0;
        if (!Ctx().settings.advanced) return TakeSimpleSettings(id);
        found->second.applied = true;
        std::wstring const baseWas = JobKeyBase(id);
        TouchStatePtr const touchWas = TouchOf(id);
        std::wstring facesWas;
        if (auto const w = m_work.find(id); w != m_work.end() && w->second.job) facesWas = FacesMadeWith(w->second);
        if (auto const w = m_work.find(id); w != m_work.end()) w->second.faces.plan = nullptr, w->second.faces.search = nullptr; // SmallFacesOf asks the record first
        DroppedResult const& d = found->second;
        RecordSettings const& r = d.settings;
        auto& s = Ctx().settings;

        SettleSteps(); // a change made just before is a step of its own
        m_restoreUndo = undoTo ? *undoTo : CurrentStep();
        m_restoreUndoOf = m_current;
        int64_t const seed = s.options.seed;
        UpscaleOptions const before = s.options;
        s.options = r.options;
        SetKeep(id, std::exchange(s.options.resize.keep, 0.0));
        // A result of Auto (training buckets): the mode and its settings; the ordinary Scale, Creativity, Sharpen
        // and Resize back (not used in the mode) stay as they were, for when the mode is left.
        if (r.automatic)
        {
            s.options.scale = before.scale;
            s.options.creativity = before.creativity;
            s.options.sharpen = before.sharpen;
            s.options.sharpenMethod = before.sharpenMethod;
            s.options.output = before.output;
            s.options.scaleAuto = before.scaleAuto;
            s.options.trueSize = before.trueSize;
        }
        else s.options.buckets = before.buckets; // and the other way round: such a record has no settings of the mode
        // The number of the other kind of size stays; and of Input size what True size leaves out, for when it is switched off.
        if (r.options.output.mode != OutputMode::Area) s.options.output.area = before.output.area;
        if (!r.options.output.Numbered() || r.options.output.mode == OutputMode::Area) s.options.output.pixels = before.output.pixels;
        if (s.options.trueSize && before.resize.mode != ResizeMode::Auto) s.options.resize = before.resize;
        if (r.options.twice) s.options.scale = before.scale; // 16x: what it goes back to
        // Where no small faces are rebuilt (1x, Ultra upscale): that the picture has none says nothing of the switch.
        if ((r.ultra || !FacesAt(r.FirstScale())) && !r.smallFaces) s.options.smallFaces = before.smallFaces;
        // Colours by a method of an earlier version, which this one does not have: said, with nothing to download. The step is off
        // then, and the entry chosen before stays, as it does for a result without colours.
        std::wstring methodNote;
        if (!kOldColor && !IsSignalOrStyle(s.options.colorModel))
        {
            if (s.options.colorRestore != ColorRestoreMode::Never && r.colorWeight != 0 && !s.options.colorModel.empty())
                methodNote = std::wstring(StrF(L"MsgColorMethodGone", {EarlierMethodName(s.options.colorModel)}));
            s.options.colorRestore = ColorRestoreMode::Never;
            s.options.colorModel = before.colorModel;
        }
        // A signal or style that is neither here nor to be had, but a later version of it is here: that one, and said.
        std::string const colorMade = s.options.colorModel;
        if (m_adapters && (!FindDownload(colorMade) || !ReplacedBy(colorMade).empty())) s.options.colorModel = InstalledVersion(m_adapters->Entries(), colorMade);
        std::wstring colorOther;
        if (s.options.colorRestore != ColorRestoreMode::Never && s.options.colorModel != colorMade)
            colorOther = std::wstring(StrF(L"MsgColorOther", {to_hstring(colorMade), to_hstring(s.options.colorModel)}));
        // An update can put a new version of a signal in the place of the old one, under its id. (Under 2 MB; a style's 300 MB are not read here.)
        else if (Adapters::Entry const* const now = m_adapters ? m_adapters->Find(colorMade) : nullptr;
                 now && now->Signal() && s.options.colorRestore != ColorRestoreMode::Never && !r.colorSha256.empty() && r.colorSha256 != m_adapters->Sha256(now->path))
            colorOther = std::wstring(StrF(L"MsgColorNewer", {to_hstring(now->info.name)}));
        // The drawn seed, never -1 (UI design 6.1); a seed that changes no pixels is not taken from the record.
        if (!EngineStochastic()) s.options.seed = seed;
        // The tile plan the picture was made with, so that the same settings make the same tiles; said when it changes the
        // setting of Settings, Advanced.
        std::wstring tilingNote;
        if (Tiling const tiling = TilingOf(r, s.tiling, OneTile(r)); tiling != s.tiling)
        {
            tilingNote = std::wstring(Str(tiling == Tiling::Grid1024      ? L"MsgTilingGrid1024"
                                          : tiling == Tiling::Fitted896   ? L"MsgTilingFitted896"
                                          : tiling == Tiling::FittedTiles ? L"MsgTilingFittedTiles"
                                                                          : L"MsgTilingFitted"));
            s.tiling = tiling;
        }
        if (r.hasOverlap) s.overlap = SnapToStep(r.overlap, MinOverlap(s.tiling), 0.75, 0.05);
        bool const uneven = UnevenTiles(r, OneTile(r));
        if (uneven) tilingNote += Str(L"MsgTilesUneven");
        bool const otherChain = OtherTrueSize(r);
        if (otherChain) tilingNote += Str(L"MsgTrueSizeOther");
        if (r.passes > 1) tilingNote += StrF(L"MsgPassesGone", {std::to_wstring(r.passes)});

        // The VAE's precision, which changes the pixels too: set before the model is chosen, so that a load uses it.
        VaePrecision const vaePrecision = r.vaePrecision == "fp16" ? VaePrecision::Fp16 : VaePrecision::Bf16;
        std::wstring vaeNote;
        if (vaePrecision != s.vaePrecision) vaeNote = std::wstring(StrF(L"MsgVaePrecision", {VaePrecisionLabel(r.vaePrecision)}));
        s.vaePrecision = vaePrecision;

        // The same for the strength of a recoloured photo's colours; a record that says nothing of it leaves the setting alone, and so does
        // one of a photo made black-and-white.
        std::wstring strengthNote;
        Adapters::Entry const* const painter = m_adapters ? m_adapters->Find(s.options.colorModel) : nullptr;
        if (r.recolorStrength < 0 || (painter && MakesBlackAndWhite(painter->info))) s.options.recolorStrength = before.recolorStrength;
        else if (s.options.recolorStrength != before.recolorStrength)
            strengthNote = std::wstring(StrF(L"MsgRecolorStrength", {std::to_wstring(s.options.recolorStrength)}));

        // A picture without rebuilt faces is made again without them. That holds for the next photos too, so it is said.
        std::wstring const facesNote = before.smallFaces && !s.options.smallFaces ? std::wstring(Str(L"MsgSmallFacesOff")) : std::wstring();

        int32_t const match = ModelOf(r);

        std::string const toneMade = std::exchange(s.options.toneModel, {}); // for the message; the latest version here is used

        // Hidden, Fidelity is 0: said, with the way to have what the record says.
        double const fidelity = SnapToStep(s.options.fidelity, 0, 1, 0.05);
        bool const noFidelity = fidelity > 0 && !s.showFidelity;
        if (noFidelity) s.options.fidelity = 0;

        LoadOptionsToUi();
        std::wstring modelNote;
        if (match >= 0 && match != ModelCombo().SelectedIndex()) ModelCombo().SelectedIndex(match); // loads it (OnModelChanged)
        else if (match < 0 && !r.modelName.empty())
        {
            ModelFile const* current = SelectedModel();
            modelNote = std::wstring(StrF(L"MsgModelNotInstalled", {RecordModelText(r), current ? DescribeModel(current->info) : std::wstring(Str(L"ModelNone"))}));
        }
        CheckScaleForModel();
        UpdateScaleButtons();
        // The same model with the other VAE precision: loaded again (a model chosen above is loaded with it already).
        if (!vaeNote.empty() && !m_ejected && (m_modelState == ModelState::Loaded || m_modelState == ModelState::Loading)) LoadSelectedModel();

        // The colour entry it was made with is not here: the colour step stays off, and its download is offered.
        std::wstring colorNote;
        DownloadFile const* colorFile = nullptr;
        if (s.options.colorRestore != ColorRestoreMode::Never && SelectedColorKind() == ColorKind::Missing)
        {
            colorNote = std::wstring(StrF(L"MsgColorModelMissing", {MissingColorName(s.options.colorModel)}));
            colorFile = FindDownload(s.options.colorModel);
        }

        // No adapter for tones is here: the latest one is offered. Another version than the one it was made with: said.
        std::wstring toneNote, toneOther;
        if (s.options.tone && !InstalledTone())
        {
            toneNote = std::wstring(Str(L"MsgToneNone"));
            if (!colorFile) colorFile = LaterTone();
        }
        else if (Adapters::Entry const* const tone = ToneAdapter(s.options); tone && !toneMade.empty() && toneMade != tone->info.id)
            toneOther = std::wstring(StrF(L"MsgToneOther", {to_hstring(toneMade), to_hstring(tone->info.id)}));

        // The kernel choices are about the machine, not the picture: shown when they differ, not applied.
        std::wstring engineNote;
        char const* attention = JobAttention() == SRUP_ATTENTION_INT8 ? "int8" : JobAttention() == SRUP_ATTENTION_FLASH2 ? "flash2" : "mea";
        bool const int8Model = r.modelPrecision.rfind("int8", 0) == 0;
        if ((!r.engineAttention.empty() && r.engineAttention != attention) ||
            (int8Model && !r.engineInt8.empty() && r.engineInt8 != (s.int8Fused ? "fused" : "dequant")))
            engineNote = std::wstring(StrF(L"MsgEngineChoices", {FromUtf8(r.engineAttention), FromUtf8(r.engineInt8.empty() ? "-" : r.engineInt8)}));

        // The strokes and sliders of Touch-up. Colored by another signal, or not at all: the picture made now will be another one.
        std::wstring const touchNote = RestoreTouch(id, d);
        TouchStatePtr const touchNow = TouchOf(id);
        bool const sameStrokes = !touchNow || !touchNow->wishes || StrokesAs(r);

        // The dropped file is the result of these settings: the viewer shows it on the "after" side (when it is the
        // row's result: a file already queued can have another one). Not when another tone adapter or color model is used now, or
        // when its tiles were joined as they came: those made now would not go with the file's.
        if (QueueItem* item = m_queue.Find(id); item && item->state == ItemState::Saved && SamePath(item->outputPath, d.path))
            item->resultOutput = s.options.output, item->resultKey = toneOther.empty() && colorOther.empty() && touchNote.empty() && sameStrokes && !uneven && !otherChain && r.passes == 1 ? JobKey(id) : std::wstring();
        Ctx().Save();
        UpdateViewerGeometry();
        UpdateSizesText();
        // With other settings than its own the photo keeps the small faces it had for them; with the same ones it has the record's now.
        if (!facesWas.empty() && (JobKeyBase(id) != baseWas || !SamePhoto(TouchOf(id), touchWas))) found->second.own.insert(facesWas);
        else found->second.own.erase(facesWas);
        SwitchVersion(m_current); // of a file already in the list: its upscale so far stays among the earlier ones
        SyncAfter();
        UpdateRunEstimate();
        RequestPreview(); // the picture on screen may have no saved result with these settings
        NoteStep();

        QueueItem const* item = m_queue.Find(id);
        std::wstring const name = FileNameOnly(d.path);
        std::wstring text = std::wstring(StrF(item && item->viewOnly ? L"MsgResultRestoredAlone" : L"MsgResultRestored", {name})) + touchNote + tilingNote + vaeNote + strengthNote + facesNote + modelNote + methodNote + colorNote + colorOther + toneNote + toneOther + engineNote;
        std::vector<std::pair<hstring, std::function<void()>>> actions = {{Str(L"UndoButton"), [this] { UndoRestore(); }},
                                                                          {Str(L"UseAsSourceButton"), [this, id] { UseAsSource(id); }}};
        if (colorFile && !DownloadState(*colorFile))
            actions.insert(actions.begin(), {StrF(L"MsgColorModelDownload", {DownloadName(*colorFile)}), [this, colorFile] { StartDownload(*colorFile); }});
        else if (!colorFile && !(colorNote.empty() && toneNote.empty())) // not known here: the page is read when its list is opened
            actions.insert(actions.begin(), {Str(L"ColorDownloadKandinsky"),
                                             [this, group = colorNote.empty() ? PageGroup::Tones : PageGroup::None] { OpenSettings(true, false, group); }});
        if (noFidelity)
        {
            text += StrF(L"MsgFidelityHidden", {std::wstring(MakeValueFormatter(2).FormatDouble(fidelity))});
            actions.insert(actions.begin(), {Str(L"ShowFidelityButton"), [this, fidelity] {
                                                 Ctx().settings.showFidelity = true;
                                                 Ctx().settings.options.fidelity = fidelity;
                                                 SyncValueControls();
                                                 OnPostOptionsChanged(true);
                                                 Ctx().Save();
                                                 MessageBar().IsOpen(false);
                                             }});
        }
        ShowMessageActions(hstring(text), touchNote.empty() && modelNote.empty() && methodNote.empty() && colorNote.empty() && toneNote.empty() && !noFidelity ? InfoBarSeverity::Success : InfoBarSeverity::Warning, std::move(actions));
        m_restoreShown = true;
    }

    void MainWindow::UndoRestore()
    {
        if (!m_restoreUndo || PictureRun()) return;
        UndoRestoredTouch(); // first: a step with the settings before it as they are now
        SettingsStep step = *std::exchange(m_restoreUndo, std::nullopt);
        if (m_restoreUndoOf != m_current) // Keep is the one setting that is a photo's own
        {
            if (Ctx().settings.advanced && m_queue.Find(m_restoreUndoOf)) SetKeep(m_restoreUndoOf, step.options.resize.keep);
            step.options.resize.keep = KeepOf(m_current);
        }
        ApplyStep(step);
        MessageBar().IsOpen(false);
    }

    // The dropped result becomes an ordinary source picture, to be upscaled again on purpose.
    void MainWindow::UseAsSource(uint64_t id)
    {
        BeforeTouchLoss({.only = id}, [this, id] { SourceIs(id); });
    }

    void MainWindow::SourceIs(uint64_t id)
    {
        auto found = m_dropped.find(id);
        if (found == m_dropped.end() || m_remoteItems.count(id)) return; // not while the picture is in a run on a rented GPU
        if (HeldPaid(id) || RemoteQueued(id))
        {
            ShowMessage(Str(L"RemoteSourceHeld"), InfoBarSeverity::Warning);
            return;
        }
        std::wstring const resultPath = found->second.path;
        m_dropped.erase(found);
        QueueItem* item = m_queue.Find(id);
        if (!item || item->state == ItemState::Running || item->state == ItemState::Saving) return;
        item->path = resultPath;
        item->viewOnly = false;
        item->state = ItemState::Waiting;
        item->outputPath.clear();
        item->resultKey.clear();
        item->tileDone = item->tileCount = 0;
        StopColoringOf(id);
        m_work.erase(id);
        ForgetTouch(id);
        ForgetSize(id);
        if (id == m_previewItem) StopPreview();
        // The row keeps its id but not its picture: the viewer decodes the new source instead of keeping the original.
        if (id == m_imageId)
        {
            m_image = nullptr;
            m_imageId = 0;
        }
        MessageBar().IsOpen(false);
        m_rowById.erase(id); // a new row, with the new file's name and folder
        RefreshQueueRows();
        NewPicture();
        ShowItem(id);
        UpdateQueueSummary();
        UpdateUpscaleUi();
    }

    void MainWindow::ShowMessageActions(hstring const& text, InfoBarSeverity severity, std::vector<std::pair<hstring, std::function<void()>>> actions)
    {
        ShowMessage(text, severity);
        StackPanel panel;
        panel.Orientation(Orientation::Horizontal);
        panel.Spacing(8);
        panel.Margin(ThicknessHelper::FromLengths(0, 0, 0, 8));
        for (auto& [label, action] : actions)
        {
            Button b;
            b.Content(box_value(label));
            b.Click([action = std::move(action)](auto const&, auto const&) { action(); });
            panel.Children().Append(b);
        }
        MessageBar().Content(panel);
    }

    // What the last start left to tell: a crash, with a way to the log, and a rented run that was cut off. They come in any order,
    // each once, and often both: the second one is added to the first if that is still shown.
    void MainWindow::ShowStartNote(std::wstring text, bool crash)
    {
        if (!m_startNote.empty() && MessageBar().IsOpen() && MessageBar().Message() == m_startNote)
        {
            text = crash ? m_startNote + L" " + text : text + L" " + m_startNote;
            crash = crash || m_startNoteCrash;
        }
        m_startNote = text, m_startNoteCrash = crash;
        if (!crash)
        {
            ShowMessage(hstring(text), InfoBarSeverity::Warning);
            return;
        }
        std::wstring const log = CrashLogPath();
        ShowMessageActions(hstring(text), InfoBarSeverity::Warning,
                           {{Str(L"ShowLogButton"), [log] {
                                 if (PIDLIST_ABSOLUTE pidl = ILCreateFromPathW(log.c_str()))
                                 {
                                     SHOpenFolderAndSelectItems(pidl, 0, nullptr, 0);
                                     ILFree(pidl);
                                 }
                             }}});
    }
}
