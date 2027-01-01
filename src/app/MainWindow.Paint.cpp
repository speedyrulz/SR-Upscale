// Colours before the upscale: the signals of res\signals\ and the styles of res\styles\ (Adapters.h). A painting adapter (SRUP_ADAPTER_PAINT) sees the whole photo
// once, small, after Recover tones when that is on. Its colours are laid on the photo's black-and-white copy, the job is made of that,
// and the tiles run with an adapter of their own (SRUP_ADAPTER_UPSCALE) that fits the colours to the borders of things. The
// job holds the broad colours at the painted ones. So the colours are there with the upscale, and nothing follows it but the
// contrast that goes with them and, for a photo painted from its own colours or drawn anew, their strength (Recolor strength): both instant.
//
// A signal that redraws the photo (RedrawsPhoto) goes on after its pass, before the upscale: the photo with its colours and half of the
// tones it proposed, enlarged, is drawn in tiles, as freely as Creativity says, and reduced to its own size again (Engine::DrawOnWorker).
// The job is made of that; Contrast is laid on the upscale, from the same tones, at once.
//
// The viewer lays the painted colours over the source as soon as the pass is done (SyncAfterSource), and the tiles over that.
//
// What came before is in a build for comparison only (OldColor.h): a colorizer, an adapter that colours the finished upscale in
// tiles, a guided colorizer (MainWindow.Color.cpp). The two ways share the passes (StartPasses) and the job made anew of what they gave
// (HealJob), and nothing else.
#include "pch.h"
#include "MainWindow.xaml.h"

#include "AppContext.h"

using namespace winrt;
using namespace srup_app;

namespace winrt::SRUpscale::implementation
{
    Adapters::Entry const* MainWindow::PainterIn(UpscaleOptions const& o) const
    {
        return o.colorRestore != ColorRestoreMode::Never && ColorKindOf(o.colorModel) == ColorKind::Painter && AdaptersRun() ? m_adapters->ForRun(o.colorModel) : nullptr;
    }

    Adapters::Entry const* MainWindow::TileAdapter() const
    {
        if (!m_adapters) return nullptr;
        if constexpr (kOldColor)
            if (Adapters::Entry const* const named = m_adapters->ForRun(Ctx().settings.upscaleAdapter); named && named->info.kind == SRUP_ADAPTER_UPSCALE) return named;
        return m_adapters->LatestUpscale();
    }

    std::wstring MainWindow::TileAdapterFile(EngineJob const& job) const
    {
        Adapters::Entry const* const adapter = job.UpscaleAdapter().empty() || !m_adapters ? nullptr : m_adapters->ForRun(job.UpscaleAdapter());
        return adapter ? adapter->path : std::wstring();
    }

    // The adapter that paints a file: the one its job was made for; before there is one, the one chosen.
    Adapters::Entry const* MainWindow::PaintPass(uint64_t id)
    {
        QueueItem const* item = m_queue.Find(id);
        auto it = m_work.find(id);
        if (!item || item->viewOnly || item->kind != ItemKind::Picture || it == m_work.end()) return nullptr;
        if (!it->second.job) return PainterIn(OptionsFor(id));
        return Painted(it->second) && AdaptersRun() ? m_adapters->ForRun(it->second.paintId) : nullptr;
    }

    bool MainWindow::InputsReady(uint64_t id, ItemWork const& w)
    {
        return (w.toneId.empty() || w.fields.count(w.toneId)) && (w.paintId.empty() || w.fields.count(ColorKey(id, w.paintId))) &&
               (w.strokesId.empty() || LinesBy(id) || w.fields.count(StrokeKey(id, w.strokesId)));
    }

    // A black-and-white photo, or a toned print: a signal sees it without its tone, and its contrast is left alone. A faded colour
    // photo is not one, even when hardly more than one hue is left of it.
    bool MainWindow::PaintedFromGrey(ItemWork& w)
    {
        return Measured(w).colourless;
    }

    BwMeasure MainWindow::Measured(ItemWork& w)
    {
        if (!w.measured && w.input)
        {
            EngineApi const& api = Ctx().engine;
            int32_t const iw = api.srup_image_width(w.input.get()), ih = api.srup_image_height(w.input.get());
            w.measured = MeasureBlackAndWhite(api.srup_image_rgb8(w.input.get()), iw, ih, size_t(iw) * 3);
        }
        return w.measured.value_or(BwMeasure());
    }

    TreatedAs MainWindow::Treated(ItemWork& w, srup_adapter_info const& painter)
    {
        BwMeasure photo = Measured(w);
        // (The Restore brush asks as well, and for a photo that is not colored nothing is to change.)
        if (w.options.colorRestore == ColorRestoreMode::Never) photo.neutral = false;
        return TreatPhoto(w.options.colorInput, painter, photo);
    }

    // What a painting adapter sees of a photo.
    bool MainWindow::PaintSeesGrey(ItemWork& w, srup_adapter_info const& painter) { return Treated(w, painter).grey; }

    // Whether all of the photo's colors are the painting adapter's: the strokes go to it, on the black-and-white photo (LinesBy).
    bool MainWindow::ColoredFromGrey(ItemWork& w, srup_adapter_info const& painter) { return !MakesBlackAndWhite(painter) && Treated(w, painter).blackAndWhite; }

    // "Treat as": Auto says what it is for the photo shown, with the look chosen now. Only "Auto" while there is no answer: no photo, a video, a
    // result without its original, nothing that colors, and until the photo is measured.
    void MainWindow::UpdateTreatAs()
    {
        if (m_closing) return;
        QueueItem const* const item = m_queue.Find(m_current);
        Adapters::Entry const* const painter = item && item->kind == ItemKind::Picture && !item->viewOnly ? PainterIn(InEffect(m_current)) : nullptr;
        std::optional<BwMeasure> const photo = painter ? MeasuredShown() : std::nullopt;
        hstring const text = Str(!painter || !photo ? L"TreatAuto" : TreatPhoto(ColorInput::Auto, painter->info, *photo).blackAndWhite ? L"TreatAutoGrey" : L"TreatAutoColor");
        if (TreatAutoText().Text() == text) return;
        TreatAutoText().Text(text);
        Microsoft::UI::Xaml::Automation::AutomationProperties::SetName(TreatAutoItem(), text);
    }

    // The measure of the photo shown: its job's, or before there is one that of the picture on screen. nullopt: under way.
    std::optional<BwMeasure> MainWindow::MeasuredShown()
    {
        if (auto const it = m_work.find(m_current); it != m_work.end() && it->second.input && it->second.measured) return it->second.measured;
        if (!m_image || m_imageId != m_current) return std::nullopt;
        if (m_measuredOf.lock() == m_image) return m_measuredShown;
        m_measuredOf = m_image;
        m_measuredShown.reset();
        [](weak_ref<MainWindow> weak, Microsoft::UI::Dispatching::DispatcherQueue dispatcher, std::shared_ptr<ImagePyramid const> image) -> fire_and_forget {
            co_await resume_background();
            BwMeasure measured;
            try
            {
                HostImage const& from = image->levels[0];
                std::vector<uint8_t> rgb(size_t(from.w) * from.h * 3);
                for (uint32_t y = 0; y < from.h; ++y)
                {
                    uint8_t const* bgra = from.px.get() + size_t(y) * from.stride;
                    uint8_t* to = &rgb[size_t(y) * from.w * 3];
                    for (uint32_t x = 0; x < from.w; ++x, bgra += 4, to += 3) to[0] = bgra[2], to[1] = bgra[1], to[2] = bgra[0];
                }
                measured = MeasureBlackAndWhite(rgb.data(), int32_t(from.w), int32_t(from.h), size_t(from.w) * 3);
            }
            catch (std::bad_alloc const&) // its job will tell
            {
                co_return;
            }
            dispatcher.TryEnqueue([weak, image, measured] {
                auto const self = weak.get();
                if (!self || self->m_measuredOf.lock() != image) return;
                self->m_measuredShown = measured;
                self->UpdateTouchUi(); // and "Treat as"
                self->DrawLayers();    // (LinesOn)
            });
        }(get_weak(), DispatcherQueue(), m_image);
        return std::nullopt;
    }

    // The look that colors the photo shown with its strokes on it (LinesBy), whether there are any yet or not, and before there is a job too. nullptr:
    // they go to a signal of their own. nullopt: it is not known yet.
    std::optional<Adapters::Entry const*> MainWindow::LinesShown()
    {
        auto const it = m_work.find(m_current);
        if (it != m_work.end() && it->second.job)
        {
            Adapters::Entry const* const painter = PaintPass(m_current);
            return painter && ColoredFromGrey(it->second, painter->info) ? painter : nullptr;
        }
        return LinesChosen();
    }

    // The same for the look that is chosen now, also when the photo's job was made for another one.
    std::optional<Adapters::Entry const*> MainWindow::LinesChosen()
    {
        UpscaleOptions const o = InEffect(m_current);
        Adapters::Entry const* const painter = PainterIn(o);
        if (!painter || MakesBlackAndWhite(painter->info)) return nullptr;
        std::optional<BwMeasure> const photo = MeasuredShown();
        if (!photo) return std::nullopt;
        // (One taught with black-and-white photos only leaves a color photo alone in Auto, as its job does: PrepareJob.)
        if (painter->GreyOnly() && !RedrawsPhoto(painter->info) && PaintWeight(o.colorRestore, photo->residue, nullptr, true) <= 0) return nullptr;
        return TreatPhoto(o.colorInput, painter->info, *photo).blackAndWhite ? painter : nullptr;
    }

    // Of the next stroke or fill. One on a photo that is colored from black and white has no Strength (StrokesOnGrey.h), and the panel shows none.
    int32_t MainWindow::HintStrength()
    {
        if (auto const lines = LinesChosen()) m_hintHasStrength = *lines == nullptr;
        return m_hintHasStrength ? Ctx().settings.touch.strength : 100;
    }

    // Recolor strength for the colors that a painting adapter gave: 0..1.
    double MainWindow::PaintStrength(ItemWork& w, srup_adapter_info const& painter, UpscaleOptions const& o)
    {
        if (RedrawsPhoto(painter)) return MakesBlackAndWhite(painter) ? 0.0 : o.recolorStrength / 100.0;
        return PaintSeesGrey(w, painter) ? 1.0 : o.recolorStrength / 100.0;
    }

    // What a painting adapter gave, put into the colour step of what is shown or saved. `overlay`: its colours, for the source; nullptr
    // for the upscale, which has them.
    void MainWindow::AddPaint(ColorStep& color, ItemWork& w, Engine::Fields const& paint, ChromaMap const& overlay, UpscaleOptions const& o)
    {
        // One that redraws the photo has put its colours right, and a black-and-white result stays neutral; how far its tones go is the slider's.
        if (RedrawsPhoto(paint->info))
        {
            color.toned = Ctx().engine.srup_paint_tones;
            color.tones = paint;
            color.drawn = !overlay;
            color.contrast = o.contrast;
            if (color.drawn && !paint->grain.empty()) // the photo has its own
            {
                color.grained = Ctx().engine.srup_grain_apply;
                color.grain = paint;
                color.grainAmount = o.filmGrain;
            }
        }
        // Shown a photo's own colours, a signal makes them stronger than they were; from a black-and-white copy it does not.
        else if (!PaintSeesGrey(w, paint->info))
        {
            if (o.contrast > 0) color.curve = paint, color.contrast = o.contrast;
        }
        // The upscale may have it already (TouchedPicture).
        color.strength = !overlay && w.touchPicture && w.touchPicture->strengthInside ? 1.0 : PaintStrength(w, paint->info, o);
        if (!overlay)
        {
            if (color.curve || color.strength != 1) color.contrasted = Ctx().engine.srup_contrast_apply_kept;
            return;
        }
        color.lighter = paint->lighter;
        color.grey = true;
        color.colorize = Ctx().engine.srup_colorize_apply;
        color.chroma = overlay;
        color.weight = 1;
        color.keepTint = 0;
    }
}
