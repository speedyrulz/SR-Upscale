// Colours before the upscale: the signals of res\signals\ and the styles of res\styles\ (Adapters.h). A painting adapter (SRUP_ADAPTER_PAINT) sees the whole photo
// once, small, after Recover tones when that is on. Its colours are laid on the photo's black-and-white copy, the job is made of that,
// and the tiles run with an adapter of their own (SRUP_ADAPTER_UPSCALE) that fits the colours to the borders of things. The
// job holds the broad colours at the painted ones. So the colours are there with the upscale, and nothing follows it but the
// contrast that goes with them and, for a photo painted from its own colours, their strength (Recolor strength): both instant.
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
        return o.colorRestore != ColorRestoreMode::Never && ColorKindOf(o.colorModel) == ColorKind::Painter && AdaptersRun() ? m_adapters->Find(o.colorModel) : nullptr;
    }

    Adapters::Entry const* MainWindow::TileAdapter() const
    {
        if (!m_adapters) return nullptr;
        if constexpr (kOldColor)
            if (Adapters::Entry const* const named = m_adapters->Find(Ctx().settings.upscaleAdapter); named && named->info.kind == SRUP_ADAPTER_UPSCALE) return named;
        return m_adapters->LatestUpscale();
    }

    std::wstring MainWindow::TileAdapterFile(EngineJob const& job) const
    {
        Adapters::Entry const* const adapter = job.UpscaleAdapter().empty() || !m_adapters ? nullptr : m_adapters->Find(job.UpscaleAdapter());
        return adapter ? adapter->path : std::wstring();
    }

    // The adapter that paints a file: the one its job was made for; before there is one, the one chosen.
    Adapters::Entry const* MainWindow::PaintPass(uint64_t id)
    {
        QueueItem const* item = m_queue.Find(id);
        auto it = m_work.find(id);
        if (!item || item->viewOnly || item->kind != ItemKind::Picture || it == m_work.end()) return nullptr;
        if (!it->second.job) return PainterIn(OptionsFor(id));
        return Painted(it->second) && AdaptersRun() ? m_adapters->Find(it->second.paintId) : nullptr;
    }

    bool MainWindow::InputsReady(uint64_t id, ItemWork const& w)
    {
        return (w.toneId.empty() || w.fields.count(w.toneId)) && (w.paintId.empty() || w.fields.count(ColorKey(id, w.paintId)));
    }

    // A black-and-white photo, or a toned print: a signal sees it without its tone, and its contrast is left alone. A faded colour
    // photo is not one, even when hardly more than one hue is left of it.
    bool MainWindow::PaintedFromGrey(ItemWork& w)
    {
        if (!w.colourless && w.input)
        {
            EngineApi const& api = Ctx().engine;
            int32_t const iw = api.srup_image_width(w.input.get()), ih = api.srup_image_height(w.input.get());
            w.colourless = MeasureBlackAndWhite(api.srup_image_rgb8(w.input.get()), iw, ih, size_t(iw) * 3).colourless;
        }
        return w.colourless.value_or(false);
    }

    // What a painting adapter sees of a photo: such a one without its colours. A style that was taught with black-and-white photos only
    // sees none in their colours.
    bool MainWindow::PaintSeesGrey(ItemWork& w, srup_adapter_info const& painter)
    {
        return painter.pass_input == SRUP_PASS_INPUT_GREY || PaintedFromGrey(w);
    }

    // What a painting adapter gave, put into the colour step of what is shown or saved. `overlay`: its colours, for the source; nullptr
    // for the upscale, which has them.
    void MainWindow::AddPaint(ColorStep& color, ItemWork& w, Engine::Fields const& paint, ChromaMap const& overlay, UpscaleOptions const& o)
    {
        // Shown a photo's own colours, a signal makes them stronger than they were; from a black-and-white copy it does not.
        if (!PaintSeesGrey(w, paint->info))
        {
            if (o.contrast > 0) color.curve = paint, color.contrast = o.contrast;
            color.strength = o.recolorStrength / 100.0;
        }
        if (!overlay)
        {
            if (color.curve || color.strength != 1) color.contrasted = Ctx().engine.srup_contrast_apply;
            return;
        }
        color.grey = true;
        color.colorize = Ctx().engine.srup_colorize_apply;
        color.chroma = overlay;
        color.weight = 1;
        color.keepTint = 0;
    }
}
