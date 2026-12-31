// True size (TrueSize.h) in the window: each photo is measured once, reduced to the detail it holds, and upscaled from there in one pass or two. The two
// are those of 16x (TwoPasses.h) with values of their own; what goes by Version::first, Version::pass and InputPlan::second fits both.
#include "pch.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"
#include "OutputSize.h"
#include "TouchPane.xaml.h"
#include "Ultra.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    // ---- the measure -------------------------------------------------------------------------------------------

    bool MainWindow::MeasureInto(EngineImage const& photo, TrueSizeMeasure& measure, EngineError& error)
    try
    {
        EngineApi const& api = Ctx().engine;
        int32_t const w = api.srup_image_width(photo.get()), h = api.srup_image_height(photo.get());
        measure = MeasureTrueSize(api.srup_image_rgb8(photo.get()), w, h, size_t(w) * 3);
        return true;
    }
    catch (std::exception const&) // no memory for it, or for its threads
    {
        error.status = SRUP_E_HOST_OUT_OF_MEMORY;
        error.message = ToUtf8(Str(L"ErrorNoHostMemory"));
        return false;
    }

    std::optional<TrueSizeMeasure> MainWindow::MeasureOf(uint64_t id) const
    {
        auto const it = m_trueSizes.find(id);
        return it == m_trueSizes.end() ? std::nullopt : std::optional(it->second);
    }

    // A photo gets its measure with its job. Where none comes (no model, a run of other files, a saved result that is shown as it is) it is only measured:
    // after a moment, when a job that comes has begun.
    void MainWindow::MeasureLater(uint64_t id, bool soon)
    {
        QueueItem const* const item = m_queue.Find(id);
        auto const work = m_work.find(id);
        auto const prepared = [this](uint64_t id) {
            auto const w = m_work.find(id);
            return w != m_work.end() && w->second.preparing;
        };
        bool const asked = Ctx().settings.options.trueSize; // else it is only to say that it may help: once the photo is on screen
        if (!m_engine || !item || m_measuring == id || m_unmeasured == id || (asked && prepared(id)) || m_closing) return;
        if (prepared(id)) soon = false; // (a job without True size measures nothing: after it)
        m_measuring = id;
        if (!soon && (!asked || (m_modelState == ModelState::Loaded && !m_ejected && !m_running && !m_videoRunning)))
        {
            [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher, uint64_t id) -> fire_and_forget {
                co_await resume_after(std::chrono::milliseconds(600));
                dispatcher.TryEnqueue([weak, id] {
                    auto const self = weak.get();
                    if (!self || self->m_measuring != id) return;
                    self->m_measuring = 0;
                    if (id == self->m_current && !self->MeasureOf(id) && self->WantsMeasure(id)) self->MeasureLater(id, true);
                });
            }(get_weak(), DispatcherQueue(), id);
            return;
        }
        [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher, uint64_t id, std::wstring path, EngineImage photo) -> fire_and_forget {
            co_await resume_background();
            EngineError error;
            int const was = GetThreadPriority(GetCurrentThread());
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            if (!photo) photo = LoadEngineImage(Ctx().engine, path, error);
            TrueSizeMeasure measure;
            bool const ok = photo && MeasureInto(photo, measure, error);
            SetThreadPriority(GetCurrentThread(), was);
            dispatcher.TryEnqueue([weak, id, path, measure, ok] {
                auto const self = weak.get();
                if (!self || self->m_measuring != id) return;
                QueueItem const* const item = self->m_queue.Find(id);
                if (ok && item && item->path == path) self->m_trueSizes[id] = measure;
                self->m_measuring = 0;
                if (!ok) self->m_unmeasured = id;
                if (id == self->m_current && !self->m_closing) self->UpdateSizesText(), self->UpdateSmallFacesUi();
            });
        }(get_weak(), DispatcherQueue(), id, item->path, work == m_work.end() ? nullptr : work->second.file); // not without its red eyes: the measure is of the file, whatever is switched on
    }

    // The files of a run, one after another while the card works, so that the time left counts both passes of those that get two. One that is prepared
    // meanwhile has its measure from there.
    void MainWindow::MeasureRun(bool anew)
    {
        if (anew) m_measureTried.clear();
        if (m_closing || !m_running || !m_engine) return;
        for (uint64_t const id : m_runIds)
        {
            QueueItem const* const item = m_queue.Find(id);
            if (!item || item->state != ItemState::Waiting || m_measureTried.contains(id) || MeasureOf(id) || KeepOf(id) > 0) continue;
            if (auto const w = m_work.find(id); w != m_work.end() && (w->second.preparing || w->second.job)) continue;
            if (StillOptions(id).resize.mode != ResizeMode::TrueSize) continue;
            m_measureTried.insert(id);
            [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher, uint64_t id, std::wstring path, uint64_t generation) -> fire_and_forget {
                co_await resume_background();
                TrueSizeMeasure measure;
                EngineError error;
                bool ok = false;
                if (EngineImage const photo = LoadEngineImage(Ctx().engine, path, error)) ok = MeasureInto(photo, measure, error);
                dispatcher.TryEnqueue([weak, id, path, measure, ok, generation] {
                    auto const self = weak.get();
                    if (!self || self->m_closing) return;
                    if (ok) self->TakeMeasure(id, path, measure);
                    if (generation == self->m_runGeneration) self->MeasureRun(false);
                });
            }(get_weak(), DispatcherQueue(), id, item->path, m_runGeneration);
            return;
        }
    }

    void MainWindow::TakeMeasure(uint64_t id, std::wstring const& path, TrueSizeMeasure const& measure)
    {
        QueueItem* const item = m_queue.Find(id);
        if (!item || item->path != path) return;
        m_trueSizes.try_emplace(id, measure);
        auto const w = m_work.find(id);
        auto const known = m_sizeById.find(id);
        if (item->state == ItemState::Waiting && (w == m_work.end() || !w->second.job) && known != m_sizeById.end() && known->second.w)
        {
            item->tileCount = PlannedTiles(id, known->second);
            if (m_running) UpdateRunProgress();
        }
        if (id == m_current) UpdateSizesText(), UpdateSmallFacesUi();
    }

    void MainWindow::RenewTrueSize()
    {
        auto const& o = Ctx().settings.options;
        if (o.trueSize || o.output.Numbered()) UpdateSizesText();
    }

    void MainWindow::ForgetSize(uint64_t id)
    {
        m_sizeById.erase(id);
        m_trueSizes.erase(id);
        m_trueKeep.erase(id);
        if (m_measuring == id) m_measuring = 0;
        if (m_unmeasured == id) m_unmeasured = 0;
    }

    void MainWindow::ForgetSizes()
    {
        m_sizeById.clear();
        m_trueSizes.clear();
        m_trueKeep.clear();
        m_measuring = m_unmeasured = 0;
    }

    // ---- what it comes to --------------------------------------------------------------------------------------

    double MainWindow::KeepOf(uint64_t id) const
    {
        auto const it = m_trueKeep.find(id);
        return it == m_trueKeep.end() ? 0.0 : it->second;
    }

    void MainWindow::SetKeep(uint64_t id, double percent)
    {
        if (percent > 0 && id != 0) m_trueKeep[id] = percent;
        else m_trueKeep.erase(id);
    }

    hstring MainWindow::TrueSizeOff(uint64_t id, UpscaleOptions const& o) const
    {
        if (id != 0 && IsVideo(id)) return Str(L"TrueSizeOffVideo");
        if (o.twice) return Str(L"TrueSizeOff16x");
        if (EarlierPasses(o) > 0) return Str(L"TrueSizeOffPasses"); // each has a size of its own (PassInput)
        ModelFile const* const model = SelectedModel();
        if (model && (model->info.variant == SRUP_VARIANT_FLASH || !SupportsScale(model->info, 4) || !SupportsScale(model->info, 2))) return Str(L"TrueSizeOffFlash");
        if (Adapters::Entry const* const painter = PainterIn(o); painter && RedrawsPhoto(painter->info)) return StrF(L"TrueSizeOffRedraws", {to_hstring(painter->info.name)});
        return {};
    }

    bool MainWindow::WantsMeasure(uint64_t id) const
    {
        QueueItem const* const item = const_cast<Queue&>(m_queue).Find(id);
        UpscaleOptions const o = Asked(!Ctx().settings.advanced);
        return item && item->kind == ItemKind::Picture && !item->viewOnly && o.resize.mode != ResizeMode::Auto && TrueSizeOff(id, o).empty();
    }

    UpscaleOptions MainWindow::WithTrueSize(uint64_t id, UpscaleOptions o, bool simple) const
    {
        o.resize.keep = 0;
        if (o.resize.mode != ResizeMode::TrueSize) return o;
        if (TrueSizeOff(id, o).empty()) o.resize.keep = simple ? 0 : KeepOf(id); // (the box is one that Advanced hides)
        else o.resize.mode = ResizeMode::None;
        return o;
    }

    InputPlan MainWindow::PlanFor(uint64_t id, PixelSize source, UpscaleOptions const& o) const
    {
        auto const measure = o.resize.mode == ResizeMode::TrueSize ? MeasureOf(id) : std::nullopt;
        double const keep = o.resize.keep;
        InputPlan plan;
        if (o.resize.mode != ResizeMode::TrueSize || (!measure && keep <= 0)) plan = PlanInput(source, o);
        else
        {
            UpscaleOptions const passes = o.ultra ? BeforeUltra(o) : o;
            TrueSizePlan const sized = PlanTrueSize(source, passes.scale, measure.value_or(TrueSizeMeasure{}), keep / 100, {}, TrueSizeAim(source, passes.scale, passes.output));
            plan = PlanInput(source, o, {}, &sized);
            if (sized.Active() && o.output.Numbered() && !o.ultra) plan.result = Least(Upscaled(source, o.scale), sized.made); // what is shown: only the file is smaller
        }
        if (o.ultra)
        {
            UltraPlan const ultra = PlanUltra(plan.input, o.scale, plan.sized);
            plan.scale = 4;
            plan.modelOutput = ultra.result;
            plan.result = Least(Upscaled(plan.sized.Active() ? source : plan.input, o.scale), ultra.result);
            plan.shrink = ultra.shrink;
        }
        return plan;
    }

    // The passes themselves, not the size that is asked of them: with another size that takes the same ones the upscale stays.
    std::wstring MainWindow::ChainPart(uint64_t id, UpscaleOptions const& asked) const
    {
        UpscaleOptions const o = asked.ultra ? BeforeUltra(asked) : asked;
        auto const known = m_sizeById.find(id);
        auto const measure = MeasureOf(id);
        if (known == m_sizeById.end() || (!measure && o.resize.keep <= 0)) return L"|c?";
        return ChainText(PlanTrueSize(known->second, o.scale, measure.value_or(TrueSizeMeasure{}), o.resize.keep / 100, {}, TrueSizeAim(known->second, o.scale, o.output)));
    }

    std::wstring MainWindow::Chained(std::wstring key, uint64_t id, UpscaleOptions const& o) const
    {
        size_t const at = o.resize.mode == ResizeMode::TrueSize ? key.find(L"|c?") : std::wstring::npos;
        return at == std::wstring::npos ? key : key.replace(at, 3, ChainPart(id, o));
    }

    // The same for the file of a result that was opened before its photo was measured.
    void MainWindow::ChainResult(uint64_t id)
    {
        if (QueueItem* const item = m_queue.Find(id); item && item->resultKey.find(L"|c?") != std::wstring::npos) item->resultKey = Chained(item->resultKey, id, InEffect(id));
    }

    int32_t MainWindow::SecondScale(uint64_t id) const
    {
        if (auto const it = m_work.find(id); it != m_work.end() && it->second.job && it->second.key == JobKey(id)) return it->second.first ? it->second.pass.scale : 0;
        if (Twice(id) || StillOptions(id).ultra) return 4;
        auto const known = m_sizeById.find(id);
        return known == m_sizeById.end() || known->second.w == 0 ? 0 : PlanFor(id, known->second, StillOptions(id)).second;
    }

    double MainWindow::SecondsPerTile(srup_grid const& last, srup_grid const& first) const
    {
        double const a = SecondsPerTile(last.scale);
        if (first.tile_count <= 0 || first.scale == last.scale) return a;
        double const b = SecondsPerTile(first.scale);
        return a <= 0 ? b : b <= 0 ? a : (a * last.tile_count + b * first.tile_count) / (double(last.tile_count) + first.tile_count);
    }

    double MainWindow::SecondsPerJobTile(uint64_t id) const
    {
        auto const it = m_work.find(id);
        return it != m_work.end() && it->second.job && it->second.first ? SecondsPerTile(it->second.job->Grid(), it->second.first->Grid()) : SecondsPerTile(JobScale(id));
    }

    // ---- the result --------------------------------------------------------------------------------------------

    std::string MainWindow::TrueSizeRecord(uint64_t id, Version const& v, OutputSettings const& out) const
    {
        if (!v.sized.Active()) return {};
        TrueSizePlan sized = v.sized; // the size asked for can have changed since, with the same passes
        sized.aim = TrueSizeAim(sized.photo, v.options.scale, out);
        sized.result = sized.aim.w ? Least(sized.aim, sized.made) : Least(Upscaled(sized.photo, v.options.scale), sized.made);
        srup_job_settings first{}, last{};
        EngineApi const& api = Ctx().engine;
        api.srup_job_settings_init(&first);
        api.srup_job_settings_init(&last);
        api.srup_job_get_settings(FirstJob(v)->Get(), &first);
        api.srup_job_get_settings((v.middle ? v.middle : v.job)->Get(), &last);
        return TrueSizeJson(sized, MeasureOf(id).value_or(TrueSizeMeasure{}), v.options.scale, v.options.resize.keep > 0, {first.timestep, first.creativity, FirstJob(v)->Grid().tiling, first.upscale_adapter},
                            last.timestep);
    }

    // ---- on screen ---------------------------------------------------------------------------------------------

    void MainWindow::ShowTrueSize(QueueItem const* item, PixelSize source, InputPlan const& plan)
    {
        ShowOutput(item, source, plan);
        auto const& s = Ctx().settings;
        UpscaleOptions const o = Asked(!s.advanced);
        bool const buckets = o.resize.mode == ResizeMode::Auto, on = o.trueSize && !buckets, photo = item && item->kind == ItemKind::Picture && !item->viewOnly && source.w;
        hstring const off = item ? TrueSizeOff(item->id, o) : hstring();
        double const keep = photo && s.advanced ? KeepOf(item->id) : 0;
        auto const measure = photo ? MeasureOf(item->id) : std::nullopt;

        bool const was = std::exchange(m_loading, true);
        TrueSizeSwitch().IsEnabled(!buckets);
        TrueSizeSwitch().IsOn(on);
        hstring const tip = buckets ? Str(L"NotWithBuckets") : Str(L"TrueSizeTip");
        ToolTipService::SetToolTip(TrueSizeRow(), box_value(tip)); // the row's: a switch that is off limits shows none
        Automation::AutomationProperties::SetHelpText(TrueSizeSwitch(), tip);

        // The box shows what is measured until it is set by hand; an empty one: not known.
        double shown = std::numeric_limits<double>::quiet_NaN();
        if (on && photo && off.empty())
        {
            if (keep > 0) shown = keep;
            else if (measure && plan.sized.Active()) shown = std::round(measure->share * 100);
            else if (measure && plan.sized.why == TrueSizeWhy::Sharp) shown = 100;
        }
        TrueSizeKeepRow().Visibility(on ? Visibility::Visible : Visibility::Collapsed);
        double const now = TrueSizeKeepBox().Value();
        if (!(now == shown || (std::isnan(now) && std::isnan(shown)))) TrueSizeKeepBox().Value(shown);
        // Not before the measure is there, which would come between what is being typed.
        TrueSizeKeepBox().IsEnabled(on && photo && off.empty() && (measure || keep > 0));
        m_loading = was;

        hstring text;
        bool soft = false;
        if (on && item && !item->viewOnly && !off.empty()) text = off;
        else if (photo && off.empty() && !buckets)
        {
            if (!measure && (keep <= 0 || !on))
            {
                if (on && m_engine) text = Str(m_unmeasured == item->id ? L"TrueSizeFailed" : L"TrueSizeMeasuring");
                MeasureLater(item->id);
            }
            else if (!on)
            {
                soft = measure && PlanTrueSize(source, std::max(1, plan.scale), *measure).Active();
                if (soft) text = Str(L"TrueSizeSoft");
            }
            else if (plan.sized.Active() || keep > 0) text = StrF(L"TrueSizeShare", {std::to_wstring(std::lround(plan.sized.share * 100))});
            else text = Str(plan.sized.why == TrueSizeWhy::Sharp ? L"TrueSizeSharp" : L"TrueSizeFailed");
        }
        TrueSizeText().Text(text);
        ToolTipService::SetToolTip(TrueSizeText(), soft ? box_value(Str(L"TrueSizeSoftTip")) : nullptr);
    }

    // As TouchPane::TakeTypedValue, before another photo is shown: the number is this one's.
    void MainWindow::TakeTypedKeep()
    {
        TakeTypedOutput();
        if (Ctx().settings.options.trueSize && TrueSizeKeepBox().IsEnabled()) TouchPane::TakeTyped(TrueSizeKeepBox());
    }

    void MainWindow::OnTrueSizeKeepChanged(NumberBox const&, NumberBoxValueChangedEventArgs const& e)
    {
        if (m_loading) return;
        double const v = e.NewValue(), keep = std::isfinite(v) ? std::clamp(std::round(v), 5.0, 100.0) : 0.0; // emptied: as measured
        bool const same = keep == KeepOf(m_current);
        SetKeep(m_current, keep);
        UpdateResizeUi();
        if (!same) OnJobOptionsChanged();
    }

    void MainWindow::OnTrueSizeToggled(IInspectable const&, RoutedEventArgs const&)
    {
        if (m_loading) return;
        Ctx().settings.options.trueSize = TrueSizeSwitch().IsOn();
        UpdateResizeUi();
        UpdateSmallFacesUi();
        OnJobOptionsChanged();
    }
}
