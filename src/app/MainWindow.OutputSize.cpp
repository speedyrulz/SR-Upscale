// Output size (OutputSize.h) in the window: the last step of what is saved and copied. And Auto of Scale, which gives each photo the scale that reaches it.
#include "pch.h"
#include "MainWindow.xaml.h"

#include <set>

#include "AppContext.h"
#include "ImageInfo.h"
#include "OutputSize.h"

using namespace winrt;
using namespace Microsoft::UI::Xaml;
using namespace Microsoft::UI::Xaml::Controls;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    // ---- in effect ---------------------------------------------------------------------------------------------

    UpscaleOptions MainWindow::Asked(bool simple) const
    {
        UpscaleOptions o = simple ? SimpleOptions(Ctx().settings.options) : Ctx().settings.options;
        o.scaleAuto = o.scaleAuto && !o.twice && o.output.Numbered() && o.resize.mode != ResizeMode::Auto && EarlierPasses(o) == 0; // (16x: until it is pressed again; several passes: each has the scale of the button)
        return o;
    }

    UpscaleOptions MainWindow::Resolved(uint64_t id, UpscaleOptions o, bool simple) const
    {
        if (o.resize.mode == ResizeMode::Auto) o.output.mode = OutputMode::Upscaled, o.trueSize = false; // (the result is its bucket)
        else if (o.trueSize) o.resize.mode = ResizeMode::TrueSize;
        o = WithTrueSize(id, std::move(o), simple);
        if (!o.scaleAuto || id == 0 || IsVideo(id)) return o;
        auto const known = m_sizeById.find(id);
        o.scale = known == m_sizeById.end() ? 0 : ScaleFor(known->second, o); // 0: not known yet (PrepareJob waits for it)
        return o;
    }

    int32_t MainWindow::ScaleFor(PixelSize source, UpscaleOptions const& o) const
    {
        return ScaleFor(source, o, ScalesHere());
    }

    int32_t MainWindow::ScaleFor(PixelSize source, UpscaleOptions const& o, int32_t scales)
    {
        return source.w == 0 ? 4 : PickScale(PreResize(source, o.resize), o.output, scales);
    }

    int32_t MainWindow::ScalesHere() const
    {
        int32_t can = 0;
        ModelFile const* const model = SelectedModel();
        for (int32_t const scale : {1, 2, 4})
            if (!model || SupportsScale(model->info, scale)) can |= scale;
        return can;
    }

    void MainWindow::ReadSizeFirst(uint64_t id, std::function<void(bool)> then)
    {
        QueueItem const* const item = m_queue.Find(id);
        [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher, uint64_t id, std::wstring path, std::function<void(bool)> then) -> fire_and_forget {
            co_await resume_background();
            PixelSize const size = ReadImageSize(path);
            dispatcher.TryEnqueue([weak, id, size, then = std::move(then)]() mutable {
                auto const self = weak.get();
                if (!self || self->m_closing) return;
                self->m_sizeById.try_emplace(id, size);
                self->PrepareJob(id, std::move(then));
            });
        }(get_weak(), DispatcherQueue(), id, item->path, std::move(then));
    }

    // ---- the result --------------------------------------------------------------------------------------------

    PixelSize MainWindow::SavedSize(ItemWork const& w, OutputSettings const& out)
    {
        if (w.automatic || !w.job) return {};
        srup_grid const &g = w.job->Grid(), &in = FirstJob(w)->Grid();
        PixelSize const made{uint32_t(g.output_width), uint32_t(g.output_height)};
        PixelSize to;
        if (w.sized.Active()) to = Least(TrueSizeResult(w.sized, w.options.scale, out), made);
        else if (w.source && out.mode != OutputMode::Upscaled)
        {
            EngineApi const& api = Ctx().engine;
            PixelSize const source{uint32_t(api.srup_image_width(w.source.get())), uint32_t(api.srup_image_height(w.source.get()))};
            to = out.mode == OutputMode::Original ? OriginalSize(source, w.options.resize)
                                                  : OutputOf(source, w.options.resize, out, {uint32_t(in.width), uint32_t(in.height)}, w.options.twice ? 16 : w.options.scale);
        }
        return to == made ? PixelSize{} : to;
    }

    PixelSize MainWindow::SavedSize(InputPlan const& plan, PixelSize source, UpscaleOptions const& o)
    {
        if (plan.automatic || o.output.mode == OutputMode::Upscaled) return {};
        if (plan.sized.Active()) return Least(TrueSizeResult(plan.sized, o.scale, o.output), plan.modelOutput);
        return o.output.mode == OutputMode::Original ? OriginalSize(source, o.resize) : OutputOf(source, o.resize, o.output, plan.input, o.twice ? 16 : o.scale);
    }

    // ---- on screen ---------------------------------------------------------------------------------------------

    void MainWindow::UpdateOutputUi()
    {
        auto const& s = Ctx().settings;
        auto const& o = s.options;
        bool const was = std::exchange(m_loading, true);
        bool const buckets = Asked(!s.advanced).resize.mode == ResizeMode::Auto, area = o.output.mode == OutputMode::Area;
        OutputModeCombo().SelectedIndex(static_cast<int32_t>(o.output.mode));
        OutputModeCombo().IsEnabled(!buckets);
        hstring const tip = buckets ? Str(L"NotWithBuckets") : Str(L"OutputSizeTip");
        ToolTipService::SetToolTip(OutputSizeRow(), box_value(tip));
        Automation::AutomationProperties::SetHelpText(OutputModeCombo(), tip);
        OutputNumberRow().Visibility(o.output.Numbered() ? Visibility::Visible : Visibility::Collapsed);
        OutputNumberCombo().IsEnabled(!buckets);
        ScaleAutoButton().IsEnabled(!buckets && EarlierPasses(Asked(!s.advanced)) == 0);
        ScaleAutoButton().IsChecked(Asked(!s.advanced).scaleAuto);

        static constexpr int32_t kSides[] = {1920, 2560, 3840, 7680}, kAreas[] = {1024, 1536, 2048, 4096};
        // A number of one's own is a row too: before the box is on screen, it keeps no text that is none of its rows.
        std::set<int32_t> list(std::begin(area ? kAreas : kSides), std::end(area ? kAreas : kSides));
        list.insert(o.output.Number());
        std::vector<winrt::Windows::Foundation::IInspectable> rows;
        for (int32_t const n : list) rows.push_back(box_value(to_hstring(n)));
        auto const items = OutputNumberCombo().Items();
        bool same = items.Size() == rows.size();
        for (uint32_t i = 0; same && i < rows.size(); ++i) same = unbox_value_or<hstring>(items.GetAt(i), L"") == unbox_value<hstring>(rows[i]);
        if (!same) items.ReplaceAll(rows);
        // What is being typed stays while something else brings the panel up to date.
        if (int32_t const n = o.output.Number(); std::exchange(m_outputShown, n) != n || !same || !m_outputBox)
        {
            OutputNumberCombo().SelectedIndex(int32_t(std::distance(list.begin(), list.find(n))));
            OutputNumberCombo().Text(to_hstring(n));
            if (m_outputBox && m_outputBox.Text() != to_hstring(n)) m_outputBox.Text(to_hstring(n));
        }
        ToolTipService::SetToolTip(OutputNumberCombo(), area ? box_value(Str(L"OutputAreaTip")) : nullptr);
        Automation::AutomationProperties::SetHelpText(OutputNumberCombo(), area ? Str(L"OutputAreaTip") : hstring());
        m_loading = was;
    }

    // Under the rows only what is not as it was asked for.
    void MainWindow::ShowOutput(QueueItem const* item, PixelSize source, InputPlan const& plan)
    {
        UpscaleOptions const o = StillOptions(item ? item->id : 0);
        bool const photo = item && item->kind == ItemKind::Picture && !item->viewOnly && source.w, sized = photo && o.output.Numbered();
        if (o.scaleAuto) UpdateSmallFacesUi(); // each photo has its own scale
        hstring text, more;
        // (with True size not before the photo is measured)
        if (sized && !(o.resize.mode == ResizeMode::TrueSize && !MeasureOf(item->id) && o.resize.keep <= 0))
        {
            PixelSize const saved = SavedSize(plan, source, o), to = OutputTarget(source, o.resize, o.output);
            bool const reached = plan.sized.Active() ? saved.w >= to.w && saved.h >= to.h : Reaches(plan.input, o.twice ? 16 : o.scale, o.output);
            if (!reached)
            {
                text = StrF(L"OutputOnly", {std::to_wstring(saved.w) + L" x " + std::to_wstring(saved.h)});
                if (o.scale < 4 && !o.twice && !o.scaleAuto) more = Str(L"OutputOnlyTip");
            }
        }
        OutputText().Text(text);
        OutputText().Visibility(text.empty() ? Visibility::Collapsed : Visibility::Visible);
        ToolTipService::SetToolTip(OutputText(), more.empty() ? nullptr : box_value(more));
        hstring const tip = o.scaleAuto && sized && o.scale > 0 ? StrF(L"ScaleAutoTipHere", {std::to_wstring(o.scale)}) : EarlierPasses(o) > 0 ? Str(L"TrueSizeOffPasses") : Str(L"ScaleAutoTip");
        ToolTipService::SetToolTip(ScaleAutoButton(), box_value(tip));
        Automation::AutomationProperties::SetName(ScaleAutoButton(), tip);
    }

    void MainWindow::OnScaleAutoClick(IInspectable const&, RoutedEventArgs const&)
    {
        auto& o = Ctx().settings.options;
        bool const was = std::exchange(o.scaleAuto, true) && !o.twice;
        o.twice = false;
        UpdateScaleButtons(); // (a click on the one that is chosen leaves it chosen)
        UpdateResizeUi();
        if (was) return;
        m_scaleNote.clear();
        UpdateModelStatus();
        UpdateSmallFacesUi();
        OnJobOptionsChanged();
    }

    void MainWindow::SetOutputNumber(double n)
    {
        auto& out = Ctx().settings.options.output;
        int32_t& field = out.mode == OutputMode::Area ? out.area : out.pixels;
        int32_t const to = std::isfinite(n) && n > 0 ? static_cast<int32_t>(std::clamp(std::round(n), 16.0, 65536.0)) : field;
        bool const same = std::exchange(field, to) == to;
        m_outputShown = 0; // the box too: what was typed may be out of range, or no number
        UpdateResizeUi();
        if (same) return;
        UpdateSmallFacesUi();
        OnJobOptionsChanged();
    }

    void MainWindow::OnOutputNumberPicked(IInspectable const&, SelectionChangedEventArgs const&)
    {
        if (m_loading) return;
        // Later: the list is in the middle of its own change.
        if (auto const picked = OutputNumberCombo().SelectedItem())
            DispatcherQueue().TryEnqueue([weak = get_weak(), text = unbox_value_or<hstring>(picked, L"")] {
                if (auto self = weak.get(); self && !self->m_closing) self->SetOutputNumber(std::wcstod(text.c_str(), nullptr));
            });
    }

    void MainWindow::OnOutputNumberTyped(ComboBox const&, ComboBoxTextSubmittedEventArgs const& e)
    {
        e.Handled(true); // it does not become a row
        if (m_loading) return;
        DispatcherQueue().TryEnqueue([weak = get_weak(), text = e.Text()] {
            if (auto self = weak.get(); self && !self->m_closing) self->SetOutputNumber(std::wcstod(text.c_str(), nullptr));
        });
    }

    // The combo box does not always tell what was typed (no TextSubmitted, and its Text stays): its text box is read itself, on Enter and when it is left.
    void MainWindow::OnOutputNumberFocus(IInspectable const&, RoutedEventArgs const& e)
    {
        auto const box = e.OriginalSource().try_as<TextBox>();
        if (!box || box == m_outputBox) return;
        m_outputBox = box;
        box.LostFocus([weak = get_weak()](auto&&, auto&&) {
            if (auto self = weak.get(); self && !self->m_closing && !self->OutputNumberCombo().IsDropDownOpen()) self->TakeTypedOutput();
        });
        box.PreviewKeyDown([weak = get_weak()](auto&&, Input::KeyRoutedEventArgs const& key) {
            if (auto self = weak.get(); self && !self->m_closing && key.Key() == winrt::Windows::System::VirtualKey::Enter) self->TakeTypedOutput();
        });
    }

    // What is still being typed counts, as in the other boxes.
    void MainWindow::TakeTypedOutput()
    {
        auto const& out = Ctx().settings.options.output;
        if (m_loading || !m_outputBox || !out.Numbered() || !OutputNumberCombo().IsEnabled()) return;
        hstring const text = m_outputBox.Text();
        if (!text.empty() && text != to_hstring(out.Number())) SetOutputNumber(std::wcstod(text.c_str(), nullptr));
    }
}
